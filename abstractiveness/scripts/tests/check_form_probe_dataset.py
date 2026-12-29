"""
The probe dataset of the written-form units holds, per model, words that share how they open or end as tokens.

Every property is read from the tokens of the full sentences, not from the builder's word table.

Checks:
  1. GPT-2 has 37 groups and Qwen3-1.7B-Base 36, each with a discovery and a confirmation half of 400 positives
     and 1,000 negatives, every frame used equally often on both sides, one use more or less among the negatives.
  2. Every positive carries its group's property inside its sentence: the first token (single letters, two-letter
     openings, un, non), a single token opening with t, the last token (ly, ness), the first letter (vowel,
     consonant), or being split or whole.
  3. No negative sentence holds the group's token anywhere, in either form (with or without a leading space),
     and no negative of an affix begins or ends with it in letters.
  4. Positives and negatives agree in token count, length, Zipf frequency and concreteness, the absolute
     standardized mean difference staying below 0.25, except the token count of split and whole words.
  5. The two halves of a group share no word, and no word is one of the 206 concepts or their plurals.
  6. The files have the keys of the pipeline's datasets, and the same seed gives the same words.

Usage, from scripts/ (tokenizers read offline):
    HF_HUB_OFFLINE=1 python tests/check_form_probe_dataset.py
"""
import collections
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer

from core.data_preparation.build_concept_tokens import METADATA_PATH, TOKENIZERS
from core.data_preparation.build_context_only_dataset import SOURCE_DIR
from core.data_preparation.build_form_probe_dataset import FRAMES, HALVES, build_dataset, word_table
from core.data_preparation.frequency_covariates import inflected_forms
from _report import run

GROUPS = {"gpt2": 37, "qwen3": 36}
MAX_DIFFERENCE = 0.25
PATTERNS = [re.compile(re.escape(frame).replace(r"\{\}", "([a-z]+)")) for frame in FRAMES]


def parsed(sentence: str) -> tuple[int, str, int, int]:
    """Frame number, word and the word's character span of one sentence."""
    for number, pattern in enumerate(PATTERNS):
        match = pattern.fullmatch(sentence)
        if match:
            return number, match[1], *match.span(1)
    raise ValueError(f"no frame gives {sentence!r}")


def has_property(group: str, word: str, pieces: list) -> bool:
    """Whether a word with these tokens belongs to the group."""
    kind, _, value = group.partition("_")
    split = len(pieces) > 1
    return {"letter": split and pieces[0] == value, "prefix": split and pieces[0] == value,
            "whole": not split and (value == "" or word.startswith(value)), "split": split,
            "vowel": word[0] in "aeiou", "consonant": word[0] not in "aeiou",
            "affix": split and (pieces[-1] if value in ("ly", "ness") else pieces[0]) == value}[kind]


def checks(failures: list) -> str:
    concepts = {form for entry in json.load(open(METADATA_PATH, encoding="utf-8")) if entry["concept"]
                for form in inflected_forms(entry["word"])}
    keys = set(json.load(open(next(SOURCE_DIR.glob("custom/*.json")), encoding="utf-8")))
    largest, n_sentences = 0.0, 0
    for architecture, name in TOKENIZERS.items():
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        words = word_table(tokenizer)
        dataset, chosen = build_dataset(words)
        groups = sorted({concept.rsplit("_", 1)[0] for concept in dataset})
        if len(groups) != GROUPS[architecture] or set(dataset) != {f"{g}_{h}" for g in groups for h in HALVES}:
            failures.append(f"{architecture}: {len(groups)} groups, {len(dataset)} files")
        covariates = words.set_index("word")[["n_tokens", "length", "zipf", "concreteness"]]
        used = {}
        for concept, data in dataset.items():
            group, sides = concept.rsplit("_", 1)[0], data["sentences"]
            if (
                set(data) != keys
                or data["concept"] != concept
                or {k: len(v) for k, v in sides.items()} != {"positive": 400, "negative": 1000}
            ):
                failures.append(
                    f"{architecture}, {concept}: keys {sorted(data)}, sizes {[len(v) for v in sides.values()]}"
                )
            token = group.partition("_")[2] if group.partition("_")[0] in ("letter", "prefix", "affix") else None
            values = {}
            for side, sentences in sides.items():
                n_sentences += len(sentences)
                found = [parsed(sentence) for sentence in sentences]
                uses = collections.Counter(frame for frame, *_ in found)
                if len(uses) != len(FRAMES) or max(uses.values()) - min(uses.values()) > (side == "negative"):
                    failures.append(f"{architecture}, {concept}, {side}: frame uses {sorted(uses.values())}")
                encoded = tokenizer(sentences, add_special_tokens=False, return_offsets_mapping=True)
                for (_, word, start, end), offsets, sentence in zip(found, encoded["offset_mapping"], sentences):
                    all_pieces = [sentence[a:b].strip() for a, b in offsets]
                    pieces = [sentence[max(a, start):b] for a, b in offsets if b > start and a < end]
                    if side == "positive" and not has_property(group, word, pieces):
                        failures.append(f"{architecture}, {concept}: positive {word} is {pieces}")
                    if side == "negative" and (
                        token in all_pieces
                        or (token is None and has_property(group, word, pieces))
                        or (
                            group.startswith("affix")
                            and (word.endswith(token) if token in ("ly", "ness") else word.startswith(token))
                        )
                    ):
                        failures.append(f"{architecture}, {concept}: negative {word} is {all_pieces}")
                used[concept, side] = {word for _, word, _, _ in found}
                values[side] = covariates.loc[sorted(used[concept, side])]
            spread = np.sqrt((values["positive"].var() + values["negative"].var()) / 2).replace(0, 1)
            gap = ((values["positive"].mean() - values["negative"].mean()) / spread).abs()
            gap = gap.drop("n_tokens") if group in ("split", "whole") else gap
            largest = max(largest, gap.max())
            if gap.max() >= MAX_DIFFERENCE:
                failures.append(f"{architecture}, {concept}: standardized differences {gap.round(2).to_dict()}")
        for group in groups:
            halves = [used[f"{group}_{half}", "positive"] | used[f"{group}_{half}", "negative"] for half in HALVES]
            if halves[0] & halves[1] or (halves[0] | halves[1]) & concepts:
                failures.append(
                    f"{architecture}, {group}: shared {halves[0] & halves[1]}, "
                    f"concepts {(halves[0] | halves[1]) & concepts}"
                )
        if not chosen.equals(build_dataset(words)[1]):
            failures.append(f"{architecture}: the same seed gives other words")
    return (
        f"{sum(GROUPS.values())} groups in two halves, {n_sentences:,} sentences read as tokens, largest standardized "
        f"difference {largest:.2f}"
    )


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
