"""
Module 5's triplet test: of two other members, which one is more similar to the anchor.

Checks:
  1. triplet_agreement on every pair of one category gives 1 for the ratings themselves, 0 for
     their reverse and 0.5 for a constant prediction, over n (n - 1) (n - 2) / 2 triplets.
  2. Triplets tied in the ratings are left out, a tie of the prediction counts one half, and the
     clear triplets are those whose two ratings differ by at least the margin, all counted by hand
     on four words.
  3. A missing pair removes only the triplets that need it.
  4. Triplets never mix categories.
  5. rater_split_triplets reads every category of the ratings, squash included under its concept
     key, lies between chance and 1, and is identical for the same seed.
  6. run_pair_triplets scores the held-out cells and the single features in one table, the gain of
     the quarters being that of within_fit_summary weighted by the triplets.

Usage, from scripts/:
    python tests/check_module5_triplets.py
"""
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from core.human_similarity_ratings import human_half_ratings, load_human_similarity
from modules.module_5_typicality_prediction import (BAND_COLUMNS, rater_split_triplets, run_pair_triplets,
                                                    triplet_agreement, within_fit_summary)
from _report import run


def pair_frame(category: str, words: list, ratings) -> pd.DataFrame:
    """Every pair of the words with its rating, in the pair table's columns."""
    first, second = zip(*itertools.combinations(words, 2))
    return pd.DataFrame({"category": category, "word_a": first, "word_b": second, "human_similarity": ratings})


def checks(failures: list) -> str:
    rng = np.random.default_rng(3)
    words = [f"w{i:02d}" for i in range(9)]
    table = pair_frame("a", words, rng.permutation(36) / 5.0)
    rated = table.human_similarity.to_numpy()
    expected = {"itself": (rated, 1.0), "reversed": (-rated, 0.0), "constant": (np.ones(36), 0.5)}
    for name, (prediction, value) in expected.items():
        row = triplet_agreement(prediction, table).loc["a"]
        if not (row.agreement == value and row.triplets == 9 * 8 * 7 / 2):
            failures.append(f"{name}: {row.to_dict()}")

    # ab 5, ac 5, ad 3, bc 1, bd 4.5, cd 4: twelve triplets, the anchor-a tie of ab and ac left out.
    four = pair_frame("a", list("abcd"), [5.0, 5.0, 3.0, 1.0, 4.5, 4.0])
    row = triplet_agreement(np.array([2.0, 1.0, 1.0, 0.0, 3.0, 1.0]), four).loc["a"]
    human = {"a": [(5, 3), (5, 3)], "b": [(5, 1), (5, 4.5), (1, 4.5)], "c": [(5, 1), (5, 4), (1, 4)],
             "d": [(3, 4.5), (3, 4), (4.5, 4)]}
    model = {"a": [(2, 1), (1, 1)], "b": [(2, 0), (2, 3), (0, 3)], "c": [(1, 0), (1, 1), (0, 1)],
             "d": [(1, 3), (1, 1), (3, 1)]}
    hits, clear = [], []
    for anchor, triplets in human.items():
        for (left, right), (p, q) in zip(triplets, model[anchor]):
            hits.append(0.5 if p == q else float((p > q) == (left > right)))
            clear.append(abs(left - right) >= 1.0)
    by_hand = (len(hits), np.mean(hits), sum(clear), np.mean(np.array(hits)[clear]))
    if not np.allclose((row.triplets, row.agreement, row.clear_triplets, row.agreement_clear), by_hand):
        failures.append(f"four words: {row.to_dict()} against {by_hand}")

    without = triplet_agreement(rated[1:], table.iloc[1:].reset_index(drop=True)).loc["a"]
    if without.triplets != 9 * 8 * 7 / 2 - 2 * 7:
        failures.append(f"one missing pair leaves {without.triplets} triplets")

    both = pd.concat([table, table.assign(category="b", human_similarity=rated[::-1])], ignore_index=True)
    split = triplet_agreement(np.concatenate([rated, -rated[::-1]]), both)
    if list(split.agreement) != [1.0, 0.0] or list(split.triplets) != [252, 252]:
        failures.append(f"two categories: {split.to_dict()}")

    halves = rater_split_triplets(splits=2, seed=4)
    categories = sorted(load_human_similarity().category.unique())
    first, second = human_half_ratings("vegetables", np.random.default_rng(0))
    if not (sorted(halves.index) == categories and halves.between(0.55, 1.0).all()
            and halves.equals(rater_split_triplets(splits=2, seed=4))):
        failures.append(f"rater halves: {halves.round(3).to_dict()}")
    if not any("squash__vegetables" in pair for pair in first) or set(first) != set(second):
        failures.append("the rater halves do not carry squash under its concept key")

    frames = [pair_frame(category, words, rng.permutation(36) / 5.0) for category in "abcd"]
    pairs = pd.concat(frames, ignore_index=True)
    pairs["jaccard_pct"] = pairs.human_similarity + rng.normal(scale=3, size=len(pairs))
    for column in BAND_COLUMNS:
        pairs[column] = pairs.human_similarity + rng.normal(scale=3, size=len(pairs))
    summary, detail = run_pair_triplets(pairs, with_text=False)
    scores = detail.pivot(index="category", columns="model", values="agreement")
    sizes = detail.drop_duplicates("category").set_index("category").triplets
    row = summary.set_index("model").loc["jaccard_bands"]
    gain = within_fit_summary(scores[["jaccard", "jaccard_bands"]], sizes).set_index("model").loc["jaccard_bands"]
    if not (set(summary.model) == {"jaccard", "jaccard_bands", "band_1", "band_2", "band_3", "band_4"}
            and np.isclose(row.agreement, gain.score) and np.isclose(row.delta_mean, gain.delta_mean)
            and row.compared_with == "jaccard"):
        failures.append(f"summary:\n{summary.to_string()}")

    return (f"1, 0 and 0.5 on 252 triplets, {by_hand[0]} of 12 triplets of four words with {by_hand[2]} clear, "
            f"rater halves {halves.min():.2f} to {halves.max():.2f}, {len(summary)} predictors")


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
