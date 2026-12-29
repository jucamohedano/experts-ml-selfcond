"""
A language model whose units can be held at a value while it reads or writes, on the GPU when there is one.

Units are numbered in one long vector, layer after layer in the order of the layer mapping. A held unit is replaced in
the output of its linear layer, the value on which the pipeline computes the AP. Used by sections 6.2 to 6.4 of
module 6.

Explanations: documentation/module_6_written_form_units.md.
"""

import contextlib
import gc
import logging

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger(__name__)

# No probing sentence has more tokens in either model. One length for all, so that equal openings tie exactly.
SENTENCE_TOKENS = 40
# Share of the probability from which each token of a continuation is drawn.
NUCLEUS = 0.9
_CHUNK = 1024


def average_precision(x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """AP of every column of x (sentences by units), tied values sharing one threshold as in scikit-learn."""
    result, ranks = [], torch.arange(1, len(labels) + 1, device=x.device, dtype=torch.float32)[:, None]
    for block in x.split(16384, dim=1):
        ordered, order = block.sort(dim=0, descending=True)
        hit = labels[order].float()
        precision = hit.cumsum(0) / ranks
        last = torch.ones_like(ordered, dtype=torch.bool)
        last[:-1] = ordered[1:] != ordered[:-1]
        tie_end = torch.where(last, torch.arange(len(labels), device=x.device)[:, None], len(labels) - 1)
        tie_end = tie_end.flip(0).cummin(0).values.flip(0)
        result.append((precision.gather(0, tie_end) * hit).sum(0) / labels.sum())
    return torch.cat(result)


def free_memory() -> None:
    """Give back the memory of a model that is no longer used."""
    gc.collect()
    torch.cuda.empty_cache()


class ModelReader:
    """A causal language model with the units of the given layers numbered in one long vector."""

    def __init__(self, name: str, layer_names: list = (), device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name).float().eval().to(self.device)
        modules = dict(self.model.named_modules())
        self.layers = [modules[layer] for layer in layer_names]
        self.sizes = np.array([layer.nf if hasattr(layer, "nf") else layer.out_features for layer in self.layers],
                              dtype=int)
        self.start = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)
        self.unit_layer = np.repeat(np.arange(len(self.layers)), self.sizes)
        log.info(f"    {name} loaded on {self.device}, {self.start[-1]:,} units")

    @contextlib.contextmanager
    def _hooked(self, hooks: list):
        """The (layer, hook) pairs registered in order while the context is open, a later one seeing earlier changes."""
        handles = [self.layers[k].register_forward_hook(hook) for k, hook in hooks]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def _holding(self, units, values, first: int = 0) -> list:
        """The hooks that hold the units at their entry of values on every token from position first on."""
        if units is None or not len(units):
            return []
        units, hooks = np.sort(units), []
        for k in np.unique(self.unit_layer[units]):
            own = units[self.unit_layer[units] == k]
            columns = torch.tensor(own - self.start[k], device=self.device)
            held = torch.tensor(np.asarray(values)[own], device=self.device)

            def hook(module, inputs, output, columns=columns, held=held):
                output = output.clone()
                output[:, first:, columns] = held.to(output.dtype)
                return output
            hooks.append((k, hook))
        return hooks

    def _token_loss(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Next-token loss of rows of hidden states, in chunks that fit in memory."""
        return torch.cat([torch.nn.functional.cross_entropy(self.model.lm_head(h), t, reduction="none")
                          for h, t in zip(hidden.split(_CHUNK), targets.split(_CHUNK))])

    @torch.no_grad()
    def read(self, sentences: list, labels: np.ndarray, off=None, values=None, keep_first: bool = False,
             means: bool = False, batch: int = 64) -> dict:
        """The AP of every unit and the next-token loss of the negative sentences, with the units off held at values,
        on every token or on every token but the first. With means, also every unit's mean over the tokens of the
        negative sentences but the first."""
        y = torch.tensor(labels, device=self.device, dtype=torch.long)
        pooled = torch.empty((len(sentences), self.start[-1]), device=self.device)
        total, count = torch.zeros(self.start[-1], device=self.device, dtype=torch.float64), 0
        now, loss, n_tokens = {}, 0.0, 0

        def pool(k):
            a, b = self.start[k], self.start[k + 1]

            def hook(module, inputs, output):
                pooled[now["rows"], a:b] = output.masked_fill(~now["mask"][..., None], -torch.inf).amax(1)
                if means:
                    total[a:b] += (output[:, 1:] * now["negative"][..., None]).sum((0, 1)).double()
            return hook

        hooks = self._holding(off, values, int(keep_first)) + [(k, pool(k)) for k in range(len(self.layers))]
        with self._hooked(hooks):
            order = np.argsort([len(s) for s in sentences], kind="stable")
            for rows in np.array_split(order, -(-len(order) // batch)):
                encoded = self.tokenizer([sentences[r] for r in rows], return_tensors="pt", padding="max_length",
                                         max_length=SENTENCE_TOKENS, padding_side="right").to(self.device)
                rows = torch.tensor(rows, device=self.device)
                mask = encoded["attention_mask"].bool()
                negative = mask[:, 1:] & (y[rows] == 0)[:, None]
                now.update(rows=rows, mask=mask, negative=negative)
                hidden = self.model.base_model(**encoded, use_cache=False).last_hidden_state
                losses = self._token_loss(hidden[:, :-1][negative], encoded["input_ids"][:, 1:][negative]) \
                    if negative.any() else torch.zeros(0)
                loss, n_tokens = loss + float(losses.sum()), n_tokens + len(losses)
                count += int(negative.sum())
        result = {"ap": average_precision(pooled, y).cpu().numpy(), "loss": loss / max(n_tokens, 1)}
        if means:
            result["mean"] = (total / count).float().cpu().numpy()
        return result

    @torch.no_grad()
    def word_loss(self, table: pd.DataFrame, off=None, values=None, means: bool = False, batch: int = 32) -> dict:
        """Next-token loss of every text of the table, over the rest of its word (tokens first to stop) and over the
        whole text, with the units off held at values on every token. With means, also every unit's mean over the
        tokens but the first."""
        rest, whole = np.zeros(len(table)), np.zeros(len(table))
        total, count, now = torch.zeros(self.start[-1], device=self.device, dtype=torch.float64), 0, {}

        def average(k):
            a, b = self.start[k], self.start[k + 1]

            def hook(module, inputs, output):
                total[a:b] += (output[:, 1:] * now["mask"][:, 1:, None]).sum((0, 1)).double()
            return hook

        hooks = self._holding(off, values) + [(k, average(k)) for k in range(len(self.layers)) if means]
        with self._hooked(hooks):
            order = np.argsort(table["text"].str.len().to_numpy(), kind="stable")
            for rows in np.array_split(order, -(-len(order) // batch)):
                encoded = self.tokenizer(table["text"].iloc[rows].tolist(), return_tensors="pt", padding=True,
                                         padding_side="right").to(self.device)
                now["mask"] = mask = encoded["attention_mask"].bool()
                count += int(mask[:, 1:].sum())
                logits = self.model(**encoded, use_cache=False).logits[:, :-1]
                loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), encoded["input_ids"][:, 1:],
                                                         reduction="none") * mask[:, 1:]
                position = torch.arange(1, mask.shape[1], device=self.device)[None]
                first, stop = (torch.tensor(table[c].to_numpy()[rows], device=self.device)[:, None]
                               for c in ("first", "stop"))
                inside = (position >= first) & (position < stop)
                rest[rows] = ((loss * inside).sum(1) / inside.sum(1)).cpu().numpy()
                whole[rows] = (loss.sum(1) / mask[:, 1:].sum(1)).cpu().numpy()
        return {"rest": rest, "whole": whole, **({"mean": (total / count).float().cpu().numpy()} if means else {})}

    def _forcing(self, tables: list) -> list:
        """The hooks that hold, in every row of a batch, the units (position) of its own table at their value."""
        table = pd.concat([t[["position", "value"]].assign(row=r) for r, t in enumerate(tables)], ignore_index=True)
        layer, hooks = self.unit_layer[table["position"].to_numpy(int)] if len(table) else np.empty(0, int), []
        for k in np.unique(layer):
            part = table[layer == k]
            row = torch.tensor(part["row"].to_numpy(int), device=self.device)
            column = torch.tensor(part["position"].to_numpy(int) - self.start[k], device=self.device)
            held = torch.tensor(part["value"].to_numpy(np.float32), device=self.device)

            def hook(module, inputs, output, row=row, column=column, held=held):
                output = output.clone()
                output[row, :, column] = held[:, None].to(output.dtype)
                return output
            hooks.append((k, hook))
        return hooks

    @torch.no_grad()
    def write(self, tables: list, openings: list, samples: int, n_tokens: int, seed: int = 0,
              batch: int = 256) -> list:
        """The (opening, continuation) pairs written with the units of each table forced, samples per opening."""
        texts, rng = [[] for _ in tables], torch.Generator(self.device).manual_seed(seed)
        rows = [j for j in range(len(tables)) for _ in range(samples)]
        for opening in openings:
            ids = self.tokenizer(opening, return_tensors="pt")["input_ids"].to(self.device)
            for begin in range(0, len(rows), batch):
                part = rows[begin:begin + batch]
                with self._hooked(self._forcing([tables[j] for j in part])):
                    step, cache, new = ids.expand(len(part), -1), None, []
                    for _ in range(n_tokens):
                        output = self.model(input_ids=step, past_key_values=cache, use_cache=True)
                        cache = output.past_key_values
                        top, order = output.logits[:, -1].softmax(-1).sort(-1, descending=True)
                        top[top.cumsum(-1) - top > NUCLEUS] = 0
                        step = order.gather(1, torch.multinomial(top, 1, generator=rng))
                        new.append(step)
                for j, text in zip(part, self.tokenizer.batch_decode(torch.cat(new, 1), skip_special_tokens=True)):
                    texts[j].append((opening, text))
        return texts

    @torch.no_grad()
    def continuation_loss(self, openings: list, texts: list, batch: int = 64) -> np.ndarray:
        """Mean next-token loss of every continuation after its opening, NaN when it is blank."""
        result = np.full(len(texts), np.nan)
        order = np.argsort([len(self.tokenizer(t)["input_ids"]) for t in texts], kind="stable")
        for rows in np.array_split(order, -(-len(order) // batch)):
            rows = [r for r in rows if texts[r].strip()]
            if not rows:
                continue
            encoded = self.tokenizer([openings[r] + texts[r] for r in rows], return_tensors="pt", padding=True,
                                     padding_side="right").to(self.device)
            skip = torch.tensor([len(self.tokenizer(openings[r])["input_ids"]) for r in rows], device=self.device)
            hidden = self.model.base_model(**encoded, use_cache=False).last_hidden_state[:, :-1]
            position = torch.arange(1, encoded["input_ids"].shape[1], device=self.device)[None]
            mask = encoded["attention_mask"][:, 1:].bool() & (position >= skip[:, None])
            loss = torch.zeros(mask.shape, device=self.device)
            loss[mask] = self._token_loss(hidden[mask], encoded["input_ids"][:, 1:][mask]).float()
            result[rows] = (loss.sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
        return result
