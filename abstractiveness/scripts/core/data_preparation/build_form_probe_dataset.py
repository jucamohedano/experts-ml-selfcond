"""
Templated probe dataset of the written-form units, one per model, since the groups are defined on its tokens.

A group holds words that share how they open or end as tokens (a single-letter first token, a two-letter one, an
affix), or a contrast of whole words (vowel against consonant, split against whole). Positives and negatives stand
in the same neutral frames, matched on token count, length, frequency and concreteness, in two halves without a
shared word, the first to find units and the second to confirm them. Read by scripts/run_expertise_pipeline.py.

Usage, from scripts/ (tokenizers read offline, no generation):
    HF_HUB_OFFLINE=1 python -m core.data_preparation.build_form_probe_dataset

Explanations: documentation/dataset_and_metadata.md, section 14.
"""

import json
import re
import zlib

import numpy as np
import pandas as pd

from core.data_preparation.build_concept_tokens import METADATA_PATH, TOKENIZERS
from core.data_preparation.frequency_covariates import ASSETS_DIR, inflected_forms

NORMS_PATH = ASSETS_DIR / "Concreteness_ratings_Brysbaert_et_al_BRM.csv"
SUBTLEX_MILLIONS = 51.0

# No quotation marks, they change how a word opens as tokens, and no token of any group.
FRAMES = ["The word is {}.", "The next word is {}.", "The word here was {}.", "They wrote the word {}.",
          "She read the word {} aloud.", "The list contained the word {}.", "Then came the word {}.",
          "The page showed the word {}.", "Someone typed the word {}.", "The screen displayed the word {}.",
          "He spelled the word {}.", "The answer was the word {}.", "They printed the word {} twice.",
          "The last word was {}.", "We noticed the word {}.", "The label said {}."]
HALVES = ("discovery", "confirmation")
N_POSITIVE, N_NEGATIVE = 400, 1000
POSITIVE_WORDS = N_POSITIVE // len(FRAMES)
NEGATIVE_WORDS = -(-N_NEGATIVE // len(FRAMES))
MIN_GROUP_WORDS = 2 * POSITIVE_WORDS

START_AFFIXES, END_AFFIXES = ("un", "non"), ("ly", "ness")
# First letter and first sound disagree, a unicorn and an hour.
VOWEL_EXCEPTIONS = re.compile(r"eu|ewe|ubi|uku|unanim|uni|ur[ai]|us[aeu]|ut[eio]|uvu|one|once|heir|herb|hono|hour")
COVARIATES = ["length", "zipf", "concreteness"]


def word_table(tokenizer) -> pd.DataFrame:
    """Every lower-case word of the concreteness norms of three or more letters, without the 206 concepts and their
    plurals, with its tokens after a space and the covariates of the matching. Words that open with a bare space token
    are left out."""
    norms = pd.read_csv(NORMS_PATH)
    words = norms[norms["Word"].astype(str).str.fullmatch(r"[a-z]{3,}")].drop_duplicates("Word")
    concepts = {
        form
        for word in pd.read_json(METADATA_PATH).dropna(subset=["concept"])["word"]
        for form in inflected_forms(word)
    }
    words = words[~words["Word"].isin(concepts)].sort_values("Word", ignore_index=True)
    encoded = tokenizer([" " + word for word in words["Word"]], add_special_tokens=False)["input_ids"]
    text = {token: tokenizer.decode([token]).strip() for ids in encoded for token in ids}
    pieces = [[text[token] for token in ids] for ids in encoded]
    table = pd.DataFrame({"word": words["Word"], "pieces": pieces, "n_tokens": [len(p) for p in pieces],
                          "length": words["Word"].str.len(), "concreteness": words["Conc.M"].astype(float),
                          "zipf": np.log10((words["SUBTLEX"] + 1) / SUBTLEX_MILLIONS) + 3})
    return table[table["pieces"].map(all)].reset_index(drop=True)


def probe_groups(words: pd.DataFrame) -> dict:
    """Each group's positive and negative candidates, and whether the two are matched on token count."""
    word, split = words["word"], words["n_tokens"] > 1
    first, last = words["pieces"].str[0], words["pieces"].str[-1]
    without = lambda token: ~words["pieces"].map(lambda pieces: token in pieces)
    opening = first[split].value_counts()
    opening = sorted(opening[opening >= MIN_GROUP_WORDS].index, key=lambda token: (len(token), token))
    groups = {}
    for token in opening:
        if token.isalpha() and len(token) <= 2 and token not in START_AFFIXES:
            groups[f"{'letter' if len(token) == 1 else 'prefix'}_{token}"] = (
                split & (first == token),
                without(token),
                True,
            )
    for affix in START_AFFIXES:
        groups[f"affix_{affix}"] = (split & (first == affix), without(affix) & ~word.str.startswith(affix), True)
    for affix in END_AFFIXES:
        groups[f"affix_{affix}"] = (split & (last == affix), without(affix) & ~word.str.endswith(affix), True)
    regular, vowel = ~word.str.match(VOWEL_EXCEPTIONS), word.str[0].isin(list("aeiou"))
    groups |= {
        "whole_t": (~split & word.str.startswith("t"), ~split & ~word.str.startswith("t"), True),
        "vowel": (vowel & regular, ~vowel & regular, True),
        "consonant": (~vowel & regular, vowel & regular, True),
        "split": (split, ~split, False),
        "whole": (~split, split, False),
    }
    return groups


def matched_words(words: pd.DataFrame, positive: pd.Series, negative: pd.Series, match_tokens: bool,
                  rng: np.random.Generator) -> pd.DataFrame:
    """Positive and negative words of both halves. Among the positives with close matches a random set is drawn, and
    each takes its nearest unused negatives in turn, of the same token count with match_tokens."""
    scores = ((words[COVARIATES] - words[COVARIATES].mean()) / words[COVARIATES].std()).to_numpy()
    tokens, pool = words["n_tokens"].to_numpy(), np.flatnonzero(negative)
    candidates = rng.permutation(np.flatnonzero(positive))[:20 * MIN_GROUP_WORDS]
    distance = np.linalg.norm(scores[candidates][:, None] - scores[pool][None], axis=2)
    if match_tokens:
        distance[tokens[candidates][:, None] != tokens[pool][None]] = np.inf
    nearest = np.sort(distance, axis=1)[:, :3].mean(axis=1)
    close = np.argsort(nearest, kind="stable")[:max(MIN_GROUP_WORDS, len(candidates) // 2)]
    drawn = rng.permutation(close)[:MIN_GROUP_WORDS]
    rows, distance = [], distance[drawn]
    halves = np.repeat(HALVES, POSITIVE_WORDS)
    rows += [(half, "positive", candidates[index]) for half, index in zip(halves, drawn)]
    for turn in range(-(-NEGATIVE_WORDS // POSITIVE_WORDS)):
        needed = min(POSITIVE_WORDS, NEGATIVE_WORDS - turn * POSITIVE_WORDS)
        for row in (offset + k for k in range(needed) for offset in (0, POSITIVE_WORDS)):
            match = int(np.argmin(distance[row]))
            if not np.isfinite(distance[row, match]):
                raise ValueError(
                    f"no negative of the same token count left for {words['word'][candidates[drawn[row]]]}"
                )
            distance[:, match] = np.inf
            rows.append((halves[row], "negative", pool[match]))
    chosen = pd.DataFrame(rows, columns=["half", "role", "row"])
    return chosen.join(words, on="row").drop(columns="row")


def framed_sentences(words: list, n: int) -> list:
    """Every word in every frame, cut to n sentences by leaving the last word out of the last frames."""
    sentences = [frame.format(word) for word in words[:-1] for frame in FRAMES]
    return sentences + [frame.format(words[-1]) for frame in FRAMES[:n - len(sentences)]]


def build_dataset(words: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """The data of every group and half in the pipeline's format, and the table of the words chosen."""
    dataset, tables = {}, []
    for group, (positive, negative, match_tokens) in probe_groups(words).items():
        rng = np.random.default_rng(zlib.crc32(group.encode()))
        chosen = matched_words(words, positive, negative, match_tokens, rng)
        tables.append(chosen.assign(group=group))
        for half, rows in chosen.groupby("half", sort=False):
            concept = f"{group}_{half}"
            sides = {role: framed_sentences(rows.loc[rows.role == role, "word"].tolist(), n)
                     for role, n in (("positive", N_POSITIVE), ("negative", N_NEGATIVE))}
            dataset[concept] = {"concept": concept, "word": group, "category": None, "group": "custom",
                                "source": "templates_form_probe", "sentences": sides}
    return dataset, pd.concat(tables, ignore_index=True)


def main() -> None:
    """Write both models' datasets, their concept lists and the words of every group."""
    from transformers import AutoTokenizer
    for architecture, name in TOKENIZERS.items():
        dataset, chosen = build_dataset(word_table(AutoTokenizer.from_pretrained(name, local_files_only=True)))
        folder = ASSETS_DIR / f"form_probe_{architecture}"
        (folder / "custom").mkdir(parents=True, exist_ok=True)
        for concept, data in dataset.items():
            with (folder / "custom" / f"{concept}.json").open("w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=1)
        pd.DataFrame([{key: data[key] for key in ("group", "concept", "word", "category")} for data in dataset.values()]
                     ).to_csv(folder / "concept_list.csv", index=False)
        chosen.assign(pieces=chosen["pieces"].str.join("|")).to_csv(folder / "probe_words.csv", index=False)
        print(f"wrote {folder}: {len(dataset)} files, {chosen['group'].nunique()} groups")


if __name__ == "__main__":
    main()
