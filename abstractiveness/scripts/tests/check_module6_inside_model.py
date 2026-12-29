"""
Sections 6.2 to 6.4 of module 6 hold units at a value inside the model, match their controls, and test the difference.

A two-block GPT-2 with random weights stands in for the models, so no response is recomputed.

Checks:
  1. average_precision equals scikit-learn's with ties, and an intact read gives the AP of the max-pooled layer outputs
     without the padding.
  2. A unit that is off has the given value on every token, or on every token but the first, other units of its layer
     do not change, and no hook survives the call.
  3. word_loss equals the model's own loss over the whole text, and holding units off at their own values changes
     nothing. A forced unit changes only the rows of its own table.
  4. The random sets of section 6.2 hold no written-form unit, as many units per sub-layer type as the written-form
     set, and as many per layer where the layer offers enough. Half of the units is half of each set.
  5. WordBootstrap gives the four Jaccard measures of section 6.1 on the observed words, and a drawn word counts as
     often as it is drawn. Switched off units that change nothing beyond their deletion give five main tests of 0.
  6. "Without" rankings of section 6.4 keep the order of the AP. The control never passes over a written-form unit nor
     over more units than the written-form side, and makes up in later windows for one that offers too few.
  7. reading_tests and steering_tests find a planted difference with the right sign, and corrected_tests corrects the
     six tests of the checks and the four of the main study apart, and leaves out a family that misses a model.
  8. sign_flip_p of two values has its exact share, and the sections that run the model never run by default.

Usage, from scripts/:
    python tests/check_module6_inside_model.py
"""

import pathlib
import sys
import types

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from core.expert_data_loading import LAYER_ARCHITECTURES
from core.human_similarity_ratings import load_human_similarity
from core.model_interventions import SENTENCE_TOKENS, ModelReader, average_precision
from modules import module_6_written_form_units as module_6
from utils.statistics import correlation, corrected_resampled_t, sign_flip_p
from _report import run

SUBLAYERS = LAYER_ARCHITECTURES["gpt2"]["sublayers"]


class WordTokenizer:
    """Every word is one token, padding is token 0."""

    def __call__(self, texts, return_tensors=None, padding=False, max_length=None, padding_side="right"):
        single = isinstance(texts, str)
        ids = [[1 + sum(map(ord, w)) % 98 for w in t.split()] for t in ([texts] if single else texts)]
        if return_tensors is None:
            return {"input_ids": ids[0] if single else ids}
        width = max_length if padding == "max_length" else max(map(len, ids))
        table = torch.tensor([row + [0] * (width - len(row)) for row in ids])
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids])
        batch = types.SimpleNamespace(input_ids=table, attention_mask=mask)
        return Batch(vars(batch))

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(map(str, row.tolist())) for row in ids]


class Batch(dict):
    """A dictionary of tensors that can be sent to a device."""

    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


def tiny_reader() -> ModelReader:
    """A ModelReader around a two-block GPT-2 with random weights, on the CPU."""
    torch.manual_seed(0)
    reader = ModelReader.__new__(ModelReader)
    reader.device, reader.tokenizer = "cpu", WordTokenizer()
    reader.model = GPT2LMHeadModel(GPT2Config(vocab_size=100, n_positions=64, n_embd=16, n_layer=2, n_head=2)).eval()
    modules = dict(reader.model.named_modules())
    reader.layers = [modules[f"transformer.h.{b}.{s}"] for b in range(2) for s in SUBLAYERS]
    reader.sizes = np.array([layer.nf for layer in reader.layers])
    reader.start = np.concatenate([[0], np.cumsum(reader.sizes)]).astype(int)
    reader.unit_layer = np.repeat(np.arange(8), reader.sizes)
    return reader


def layer_outputs(reader, batch, layer: int) -> torch.Tensor:
    """What a layer returns for a batch, seen by a hook registered after those of the reader."""
    seen = []
    handle = reader.layers[layer].register_forward_hook(lambda module, inputs, output: seen.append(output.clone()))
    with torch.no_grad():
        reader.model(**batch)
    handle.remove()
    return seen[0]


def check_model(failures: list, rng) -> None:
    """Checks 1 to 3."""
    ties, labels = rng.integers(0, 6, (200, 30)), rng.integers(0, 2, 200)
    ours = average_precision(torch.tensor(ties).float(), torch.tensor(labels)).numpy()
    if not np.allclose(ours, [average_precision_score(labels, ties[:, k]) for k in range(30)], atol=1e-6):
        failures.append("average_precision differs from scikit-learn")

    reader, words = tiny_reader(), [f"w{k}" for k in range(60)]
    texts = [" ".join(rng.choice(words, rng.integers(3, 12))) for _ in range(90)]
    y = np.repeat([0, 1], [60, 30])
    intact = reader.read(texts, y, means=True)
    batch = reader.tokenizer(texts, return_tensors="pt", padding="max_length", max_length=SENTENCE_TOKENS)
    raw = layer_outputs(reader, batch, 6)
    pooled = raw.masked_fill(batch["attention_mask"][..., None] == 0, -np.inf).amax(1).numpy()
    a = reader.start[6]
    if not np.allclose(intact["ap"][a:a + 5], [average_precision_score(y, pooled[:, k]) for k in range(5)], atol=1e-5):
        failures.append("an intact read does not give the AP of the pooled outputs")

    off, values = np.array([a + 2, a + 7]), np.full(reader.start[-1], 0.25, np.float32)
    for first in (0, 1):
        with reader._hooked(reader._holding(off, values, first)):
            held = layer_outputs(reader, batch, 6)
        others = np.setdiff1d(np.arange(held.shape[2]), [2, 7])
        if not (held[:, first:, [2, 7]] == 0.25).all() or not torch.equal(held[..., others], raw[..., others]) or (
                first and not torch.equal(held[:, 0], raw[:, 0])):
            failures.append(f"units held from token {first} on are not as asked")
    share = y.mean()
    if not np.allclose(reader.read(texts, y, off=off, values=values)["ap"][off], share, atol=1e-6):
        failures.append("a constant unit does not have the AP of chance")
    if any(layer._forward_hooks for layer in reader.layers) or not torch.equal(layer_outputs(reader, batch, 6), raw):
        failures.append("a hook survives the call")

    table = pd.DataFrame({"text": texts, "first": 1, "stop": 3})
    whole = reader.word_loss(table)["whole"]
    with torch.no_grad():
        direct = [float(reader.model(**(e := reader.tokenizer([t], return_tensors="pt", padding=True)),
                                     labels=e["input_ids"]).loss) for t in texts[:12]]
    if not np.allclose(whole[:12], direct, atol=1e-5):
        failures.append("word_loss differs from the loss of the model")
    if np.allclose(reader.word_loss(table, off, values)["rest"], reader.word_loss(table)["rest"], atol=1e-7):
        failures.append("units held at a value do not change the loss")

    forced = [pd.DataFrame({"position": [], "value": []}), pd.DataFrame({"position": [a + 3], "value": [9.0]})]
    two = reader.tokenizer([texts[0], texts[0]], return_tensors="pt", padding=True)
    with reader._hooked(reader._forcing(forced)):
        out = layer_outputs(reader, two, 6)
    if (out[0, :, 3] == 9).any() or not (out[1, :, 3] == 9).all():
        failures.append("a forced unit reaches another row of the batch")
    written = reader.write(forced, ["w1 w2", "w3"], samples=2, n_tokens=4)
    if [len(t) for t in written] != [4, 4] or written != reader.write(forced, ["w1 w2", "w3"], 2, 4):
        failures.append("the continuations are too few, or change with the same seed")


def synthetic_study(rng) -> tuple:
    """The real members with random expert sets, the first units of every layer being written-form units."""
    ratings = load_human_similarity()
    pairs = pd.concat([ratings[["concept_a", "category"]].set_axis(["concept", "category"], axis=1),
                       ratings[["concept_b", "category"]].set_axis(["concept", "category"], axis=1)])
    members = pairs.drop_duplicates().set_index("concept").sort_index()
    sizes = np.array([300, 80, 400, 80] * 3)
    form = pd.DataFrame([(layer + 1, unit) for layer, size in enumerate(sizes)
                         for unit in range(50 if layer == 1 else size // 8)], columns=["layer_idx", "unit"])
    form = form.assign(group="letter_t", removed=True)
    category = pd.Categorical(members["category"])
    items = [*members.index, *category.categories]
    text = rng.random((len(items), len(items)))
    study = module_6.FormStudy(
        "gpt2", [], sizes, (), pathlib.Path(),
        members.assign(word=members.index, human_typicality=rng.normal(size=len(members)),
                       zipf=rng.normal(size=len(members))),
        pd.DataFrame({"n_tokens": rng.integers(1, 4, len(members))}, index=members.index), pd.DataFrame(), form, 0.6,
        pd.DataFrame((text + text.T) / 2, index=items, columns=items), "zipf")
    pools = [rng.choice(sizes.sum(), 500, replace=False) for _ in category.categories]
    experts = {w: np.unique(np.r_[rng.choice(sizes.sum(), 200), rng.choice(pools[c], 60)])
               for w, c in zip(items, [*category.codes, *range(len(pools))])}
    return study, experts, ratings


def check_switched_off(failures: list, rng, folder: pathlib.Path) -> None:
    """Checks 4 and 5."""
    study, experts, ratings = synthetic_study(rng)
    sets, table = module_6.switched_off_units(study, experts)
    own, layers = sets["written_form"], lambda units: np.bincount(study.unit_layer[units], minlength=12)
    for name in list(sets)[1:]:
        counts, wanted = layers(sets[name]), layers(own)
        rich = [k for k in range(12) if k % 4 != 1]
        by_type = [counts[t::4].sum() == wanted[t::4].sum() for t in range(4)]
        if np.isin(sets[name], study.units_of()).any() or len(np.unique(sets[name])) != len(own) or not all(by_type) \
                or (counts[rich] != wanted[rich]).any():
            failures.append(f"{name} is not matched to the written-form units: {counts} against {wanted}")
    if not table["from_another_layer"].iloc[1:].gt(0).all():
        failures.append("the poor layer did not take units from its neighbors")
    halves = module_6.switched_off_units(study, experts, 0.5)[0]
    if any(len(units) != round(len(own) / 2) for units in halves.values()):
        failures.append("half of the units is not half")

    pairs = module_6.WordBootstrap(study.members, study.text, draws=60)
    jaccard = module_6._jaccard_of(experts, pairs.items, len(study.unit_layer))
    value = pd.Series(jaccard[pairs.a, pairs.b]).rank()
    n1, n0 = pairs.same.sum(), (~pairs.same).sum()
    auc = (value[pairs.same].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    index = pd.Index(pairs.words)
    rho = correlation(jaccard[index.get_indexer(ratings["concept_a"]), index.get_indexer(ratings["concept_b"])],
                      ratings["mean_rating"], groups=ratings["category"].to_numpy())
    if abs(pairs.category_auc(jaccard)[0] - auc) > 1e-9 or abs(pairs.human_rho(jaccard)[0] - rho) > 1e-6:
        failures.append("the bootstrap does not start from the observed measures")
    a, b = index.get_indexer(ratings["concept_a"]), index.get_indexer(ratings["concept_b"])
    text = np.array([study.text.loc[x, y] for x, y in zip(ratings["concept_a"], ratings["concept_b"])])
    category = study.members.loc[pairs.words, "category"].to_numpy()
    to_name = np.array([jaccard[i, pairs.items.index(name)] for i, name in enumerate(category)])
    found = pairs.measures(jaccard)
    for draw in (0, 7):
        words, rated = pairs.counts[draw].astype(int), (pairs.counts[draw][a] * pairs.counts[draw][b]).astype(int)
        partial = typical = 0
        for name in np.unique(category):
            rows = np.repeat(np.arange(len(a)), np.where(ratings["category"] == name, rated, 0))
            partial += (ratings["category"] == name).sum() / len(a) * correlation(
                jaccard[a[rows], b[rows]], ratings["mean_rating"].to_numpy()[rows], [text[rows]])
            rows = np.repeat(np.arange(len(words)), np.where(category == name, words, 0))
            typical += (category == name).mean() * correlation(
                to_name[rows], study.members.loc[pairs.words, "human_typicality"].to_numpy()[rows])
        if abs(found["human_rho_given_text"][draw] - partial) > 1e-9 or \
                abs(found["typicality_rho"][draw] - typical) > 1e-9:
            failures.append(f"draw {draw} does not count a word as often as it is drawn")
    folds = rng.normal(0.02, 0.05, (10, 5))
    row = module_6.fold_row(folds)
    t, p = corrected_resampled_t(folds.ravel(), 0.25)
    if abs(row["p"] - p) > 1e-12 or (row["low"] > 0) != (t > 0 and p < 0.05):
        failures.append("the interval of the decoding test does not match its p")

    conditions = {name: name for name in sets}
    for name, units in {"intact": np.array([], int), **sets}.items():
        (folder / name).mkdir()
        for word, held in experts.items():
            np.savez(folder / name / f"{word}.npz", units=np.setdiff1d(held, units), loss=1.0)
    tests = module_6.switched_off_tables(study, folder, list(experts), sets, conditions)[1]
    main = tests[tests["main_test"]]
    if tuple(main["measure"]) != module_6.MAIN_MEASURES or main["difference"].abs().max() > 1e-12 or \
            main["p"].min() < 1:
        failures.append(f"a deletion without any other change gives {main['difference'].tolist()}")


def check_steering(failures: list, rng) -> None:
    """Check 6, on a ranking that opens with 50 written-form units, more than its first windows can make up for."""
    study = synthetic_study(rng)[0]
    order, form = rng.permutation(study.start[-1]), study.units_of()
    scores = pd.DataFrame({"position": np.r_[form[:50], order[~np.isin(order, form[:50])]]})
    scores = scores.assign(ap=np.linspace(1, 0.4, len(scores)), on_p50=1.0)
    fake = types.SimpleNamespace(scores=lambda concept: scores.sample(frac=1, random_state=1), architecture="gpt2",
                                 units_of=study.units_of, form_units=study.form_units, tau=0.6)
    sets = module_6.steering_rankings(fake, "x", 0)
    form, full = np.isin(sets["full"]["position"], study.units_of()), sets["full"]["position"].to_numpy()
    if any(not t["ap"].is_monotonic_decreasing for t in sets.values()) or \
            np.isin(sets["without_written_form"]["position"], study.units_of()).any():
        failures.append("a ranking loses the order of the AP or keeps a written-form unit")
    for draw in range(module_6.SKIPPED_DRAWS):
        skipped = ~np.isin(full, sets[f"without_random_{draw + 1}"]["position"])
        ends = np.arange(module_6.RANK_WINDOW, len(full), module_6.RANK_WINDOW)
        passed, due = np.cumsum(skipped)[ends - 1], np.cumsum(form)[ends - 1]
        if (skipped & form).any() or (passed > due).any() or (passed != due)[ends >= 300].any() or passed[0]:
            failures.append(f"control {draw + 1} does not pass over as many units, or passes over a written-form unit")


def check_tests(failures: list, rng) -> None:
    """Checks 7 and 8."""
    groups, rows = [f"letter_{c}" for c in "abcdefghijkl"], []
    for way in ("zero", "average"):
        for measure in ("rest", "whole"):
            for g in groups:
                rows += [(g, "own", way, measure, t, 2.0 * (t == g) + rng.normal(0, 0.1)) for t in groups]
                rows += [(g, f"random_{k}", way, measure, g, rng.normal(0, 0.1)) for k in range(4)]
    matrix = pd.DataFrame(rows, columns=["units_of", "set", "held_at", "measure", "text_of", "loss_added"])
    words = pd.DataFrame([(w, c, 0.7 - 0.3 * (c == "own")) for w in range(9)
                          for c in ("own", "other", "random_0", "random_1")], columns=["word", "condition", "kept"])
    reading = module_6.reading_tests(matrix, words)
    main = reading[reading["main_test"]]
    if len(main) != 1 or main["own_higher_in"].iloc[0] != 12 or abs(main["own"].iloc[0] - 2) > 0.1 or \
            abs(main["control_mean"].iloc[0]) > 0.05 or \
            main["p"].iloc[0] > 0.01 or reading["own_higher_in"].tolist()[-2:] != [0, 0]:
        failures.append(f"reading_tests {main.to_dict('records')}")

    texts = pd.DataFrame([(c, s, k, float(rng.random() < p)) for c in range(16) for k in (5, 10) for s, p in
                          (("full", .5), ("without_written_form", .6), ("without_random_1", .2)) for _ in range(20)]
                         + [(c, "none", 0, 0.0) for c in range(16)], columns=["concept", "set", "k", "related"])
    texts = texts.assign(word=0.0, listed=texts["related"].where(texts["concept"] < 12), loss=1.0, repetition=0.0,
                         related_and_readable=texts["related"])
    skipped = pd.DataFrame([(c, k, 10, 9 if c < 14 else 2) for c in range(16) for k in (5, 10)],
                           columns=["concept", "k", "written_form", "control"])
    steering = module_6.steering_tests(texts, skipped).set_index("outcome")
    related = steering.loc["related word"]
    if steering["n_concepts"].tolist()[:5] != [16, 16, 12, 16, 14] or not 0.3 < related["difference"] < 0.5 or \
            related["p"] > 0.01 or steering.loc["the word itself", "p"] != 1 or steering["main_test"].sum() != 2:
        failures.append(f"steering_tests {steering[['n_concepts', 'difference', 'p']].to_dict()}")

    study = pd.DataFrame({"measure": module_6.MAIN_MEASURES, "p": [0.01, 0.5, 0.5, 0.5, 0.5], "main_test": True})
    given = {(s, m): t for m in ("A", "B") for s, t in
             (("6.2", study), ("6.3", reading), ("6.4", steering.reset_index()))}
    corrected = module_6.corrected_tests(given)
    if corrected["family"].value_counts().to_dict() != {"checks": 6, "main study": 10} or \
            corrected.loc[corrected["family"] == "main study", "p_holm"].min() != 0.1:
        failures.append(f"corrected_tests {corrected.to_dict('records')}")
    if set(module_6.corrected_tests({k: t for k, t in given.items() if k != ("6.2", "B")})["family"]) != {"checks"}:
        failures.append("a family that misses a model is corrected")
    if abs(sign_flip_p([1.0, 1.0, np.nan]) - 0.5) > 0.01:
        failures.append("sign_flip_p of two equal differences is not one half")
    if module_6.DEFAULT_SECTIONS != {"6.1"}:
        failures.append("a section that runs the model runs by default")


def checks(failures: list) -> str:
    import tempfile
    rng = np.random.default_rng(0)
    check_model(failures, rng)
    with tempfile.TemporaryDirectory() as folder:
        check_switched_off(failures, rng, pathlib.Path(folder))
    check_steering(failures, rng)
    check_tests(failures, rng)
    return "units are held and forced as asked, controls match, planted differences are found"


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
