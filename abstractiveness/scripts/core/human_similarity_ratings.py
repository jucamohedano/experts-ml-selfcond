"""
Richie and Bhatia Study 1 pairwise similarity ratings, per pair, with their split-half reliability and noise ceiling.

Used by module 2's human validation (section 2.3) and module 5's pair-similarity study.

Explanations: documentation/dataset_and_metadata.md.
"""

import functools
import json
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from utils.statistics import noise_ceiling, ranking_ceiling, spearman_brown


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

DATA_DIR = (REPO_ROOT / "abstractiveness/assets/Richie_and_Bhatia-HSJ"
            / "study1_pairwise_data/data_individual_level")

METADATA_FILE = REPO_ROOT / "abstractiveness/assets/metadata_Richie_HSJ.json"

CATEGORY_FILES = {
    "birds": "Birds_pairwise.csv",
    "clothing": "Clothing_pairwise.csv",
    "fruit": "Fruit_pairwise.csv",
    "furniture": "Furniture_pairwise.csv",
    "professions": "Professions_pairwise.csv",
    "sports": "Sports_pairwise.csv",
    "vegetables": "Vegetables_pairwise.csv",
    "vehicles": "Vehicles_pairwise.csv",
}

MIN_SPLIT_OVERLAP = 10


def _parse_pair(column: str) -> tuple:
    """Column headers read "word_a \\ word_b"."""
    left, right = [part.strip() for part in column.split("\\")]
    return (left, right) if left < right else (right, left)


@functools.lru_cache(maxsize=1)
def _concept_keys() -> dict:
    """(category, word) to the concept key that pair member joins on."""
    with open(METADATA_FILE, "r", encoding="utf-8") as handle:
        return {(e["category"], e.get("word", e["concept"])): e["concept"]
                for e in json.load(handle) if e["category"]}


def concept_for(category: str, word: str) -> str:
    """The concept key for one pair member, falling back to the bare word."""
    return _concept_keys().get((category, word), word)


def _category_frame(category: str) -> tuple:
    """The raw subject-by-pair frame for one category, and its usable column names."""
    frame = pd.read_csv(DATA_DIR / CATEGORY_FILES[category], index_col=0)
    return frame, list(frame.columns)


@functools.lru_cache(maxsize=1)
def load_human_similarity() -> pd.DataFrame:
    """One row per rated within-category pair."""
    rows = []
    for category in CATEGORY_FILES:
        frame, columns = _category_frame(category)
        for column in columns:
            word_a, word_b = _parse_pair(column)
            values = frame[column].dropna()
            rows.append({"category": category, "word_a": word_a, "word_b": word_b,
                         "concept_a": concept_for(category, word_a),
                         "concept_b": concept_for(category, word_b),
                         "mean_rating": float(values.mean()), "n_raters": int(len(values))})
    return pd.DataFrame(rows)


@functools.lru_cache(maxsize=1)
def human_pair_lookup() -> dict:
    """(concept_a, concept_b) concept keys in sorted order -> mean rating, for per-pair joins."""
    pairs = load_human_similarity()
    return {tuple(sorted((a, b))): r for a, b, r in zip(pairs.concept_a, pairs.concept_b, pairs.mean_rating)}


@functools.lru_cache(maxsize=8)
def human_split_half_reliability(n_splits: int = 200, seed: int = 0) -> dict:
    """Per-category split-half reliability of the mean ratings, Spearman-Brown corrected."""
    rng = np.random.default_rng(seed)
    reliabilities = {}
    for category in CATEGORY_FILES:
        frame, columns = _category_frame(category)
        subset = frame[columns]
        rhos = []
        for _ in range(n_splits):
            order = rng.permutation(len(subset))
            first = subset.iloc[order[: len(subset) // 2]].mean()
            second = subset.iloc[order[len(subset) // 2:]].mean()
            usable = first.notna() & second.notna()
            if int(usable.sum()) > MIN_SPLIT_OVERLAP:
                rhos.append(spearmanr(first[usable], second[usable]).statistic)
        reliabilities[category] = float(spearman_brown(float(np.mean(rhos))))
    return reliabilities


def human_half_ratings(category: str, rng: np.random.Generator) -> tuple[dict, dict]:
    """Mean rating of every pair of a category in two random halves of its raters, keyed by the sorted concept keys."""
    frame, columns = _category_frame(category)
    order, middle = rng.permutation(len(frame)), len(frame) // 2
    keys = [tuple(sorted(concept_for(category, word) for word in _parse_pair(column))) for column in columns]
    return tuple(dict(zip(keys, frame.iloc[side][columns].mean())) for side in (order[:middle], order[middle:]))


def human_noise_ceiling(n_splits: int = 200, seed: int = 0) -> dict:
    """Per-category noise ceiling, the highest correlation a predictor free of rater noise can reach with the mean
    ratings, the square root of the split-half reliability."""
    return {category: noise_ceiling(reliability)
            for category, reliability in human_split_half_reliability(n_splits, seed).items()}


def _typicality(ratings: dict) -> pd.Series:
    """Mean rating of every member with the other members, from the ratings of the pairs."""
    pairs = pd.Series(ratings).dropna()
    both = pd.concat([pairs.set_axis(pairs.index.get_level_values(side)) for side in (0, 1)])
    return both.groupby(level=0).mean()


def human_typicality_ceiling(n_splits: int = 100, seed: int = 0) -> dict:
    """Per category, how often two halves of the raters order two members alike in typicality (halves) and the highest
    accuracy a predictor free of rater noise can reach (ceiling), from the reliability of the typicality."""
    rng, result = np.random.default_rng(seed), {}
    for category in CATEGORY_FILES:
        agreements, correlations = [], []
        for _ in range(n_splits):
            first, second = (_typicality(half) for half in human_half_ratings(category, rng))
            first, second = first.align(second, join="inner")
            i, j = np.triu_indices(len(first), k=1)
            a, b = (np.sign(side.to_numpy()[i] - side.to_numpy()[j]) for side in (first, second))
            agreements.append(np.where(a == 0, 0.5, a == b)[b != 0].mean())
            correlations.append(np.corrcoef(first, second)[0, 1])
        reliability = spearman_brown(float(np.mean(correlations)))
        result[category] = {"halves": float(np.mean(agreements)), "ceiling": ranking_ceiling(reliability),
                            "n_pairs": len(i)}
    return result


@functools.lru_cache(maxsize=1)
def mean_typicality_ceiling() -> float:
    """The typicality ceiling averaged over the categories, weighted by their pairs."""
    table = pd.DataFrame(human_typicality_ceiling()).T
    return float(np.average(table["ceiling"], weights=table["n_pairs"]))
