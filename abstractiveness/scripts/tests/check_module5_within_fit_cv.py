"""
Module 5 also fits its cells inside every category, tested on new pairs, on new words and on new members.

Checks:
  1. A feature whose slope flips sign between categories follows the target inside every category
     under both within-category fits, while the leave-one-category-out predictions miss it.
  2. A feature constant in one category gives NaN there and finite values elsewhere, as does a
     category with too few words to split, and neither raises.
  3. Random word-level features unrelated to the target score well above zero on new pairs, which
     share words with the training pairs, and within 0.1 of zero on new words.
  4. No test pair of the new-words split shares a word with a training pair of its fold, and every
     word is tested once per split.
  5. With one feature of positive slope, the new-words rho equals the feature's own rho averaged
     over the same test folds.
  6. The ranker fitted inside a category orders unseen members almost perfectly on a feature that
     follows typicality, stays near chance on eight random ones, tests only the pairs of unseen
     members, and gives NaN on a constant feature.
  7. within_fit_summary weights categories by their pairs and gives each gain over its base cell
     with its interval, its paired p and the number of categories improved.

Usage, from scripts/:
    python tests/check_module5_within_fit_cv.py
"""
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules.module_5_typicality_prediction import (within_category_predictions, within_fit_summary,
                                                    within_member_fold_accuracy, within_pair_fold_rho,
                                                    within_word_fold_rho, word_fold_pairs)
from utils.statistics import mean_difference_interval, spearman_test
from _report import run


def word_pairs(n_categories: int, n_words: int) -> tuple:
    """Every within-category word pair as category labels, first words and second words."""
    rows = [(f"c{c}", f"c{c}_w{a}", f"c{c}_w{b}") for c in range(n_categories)
            for a, b in itertools.combinations(range(n_words), 2)]
    return tuple(np.array(column) for column in zip(*rows))


def checks(failures: list) -> str:
    rng = np.random.default_rng(11)
    groups, first, second = word_pairs(6, 18)
    sign = np.array([1.0 if int(group[1:]) % 2 == 0 else -1.0 for group in groups])
    x = rng.normal(size=len(groups))
    y = sign * x + 0.5 * rng.normal(size=len(groups))
    new_pairs = within_pair_fold_rho(x[:, None], y, groups, seeds=range(2))
    new_words = within_word_fold_rho(x[:, None], y, groups, first, second, seeds=range(4))
    held_out = spearman_test(within_category_predictions(x[:, None], y, groups, ["x"])[0], y,
                             groups=groups, n_draws=0)["rho"]
    if not (new_pairs.min() > 0.7 and new_words.min() > 0.6 and held_out < 0.3):
        failures.append(f"flipped slope: new pairs {new_pairs.min():.2f}, new words {new_words.min():.2f}, "
                        f"held out {held_out:.2f}")

    flat = x.copy()
    flat[groups == "c0"] = 1.0
    small = (groups == "c1") & ~np.isin(second, ["c1_w1", "c1_w2"])
    for name, rho in (("new pairs", within_pair_fold_rho(flat[:, None], y, groups, seeds=range(2))),
                      ("new words", within_word_fold_rho(flat[:, None], y, groups, first, second, seeds=range(2)))):
        if not (np.isnan(rho["c0"]) and np.isfinite(rho.drop("c0")).all()):
            failures.append(f"constant category, {name}: {rho.round(2).to_dict()}")
    few = within_word_fold_rho(x[~small][:, None], y[~small], groups[~small], first[~small], second[~small],
                               seeds=range(2))
    if not (np.isnan(few["c1"]) and np.isfinite(few.drop("c1")).all()):
        failures.append(f"category of three words: {few.round(2).to_dict()}")

    groups8, first8, second8 = word_pairs(8, 24)
    words = np.unique(np.concatenate([first8, second8]))
    effect = pd.Series(rng.normal(size=len(words)), words)
    traits = pd.DataFrame(rng.normal(size=(len(words), 5)), index=words)
    ratings = effect[first8].to_numpy() + effect[second8].to_numpy() + 0.5 * rng.normal(size=len(groups8))
    noise = traits.loc[first8].to_numpy() + traits.loc[second8].to_numpy()
    leaked = within_pair_fold_rho(noise, ratings, groups8, seeds=range(2)).mean()
    clean = within_word_fold_rho(noise, ratings, groups8, first8, second8, seeds=range(10)).mean()
    if not (leaked > 0.2 and abs(clean) < 0.1):
        failures.append(f"word-level noise: new pairs {leaked:.3f}, new words {clean:.3f}")

    one = groups8 == "c0"
    tested = []
    for train, test in word_fold_pairs(first8[one], second8[one], 3, seed=0):
        train_words = set(first8[one][train]) | set(second8[one][train])
        test_words = set(first8[one][test]) | set(second8[one][test])
        tested += sorted(test_words)
        if train_words & test_words or not len(train) or not len(test):
            failures.append(f"new-words fold shares {sorted(train_words & test_words)}")
    if sorted(tested) != sorted(set(first8[one]) | set(second8[one])):
        failures.append("the new-words folds do not test every word exactly once")

    steep = ratings + 0.5 * rng.normal(size=len(ratings))
    fitted = within_word_fold_rho(steep[:, None], ratings, groups8, first8, second8, seeds=range(3))
    for category in np.unique(groups8):
        rows = np.flatnonzero(groups8 == category)
        own = np.mean([stats.spearmanr(steep[rows][test], ratings[rows][test]).statistic for seed in range(3)
                       for _, test in word_fold_pairs(first8[rows], second8[rows], 3, seed)])
        if not np.isclose(fitted[category], own):
            failures.append(f"one feature, {category}: {fitted[category]:.4f} against its own {own:.4f}")

    member_category = np.repeat([f"c{c}" for c in range(6)], 20)
    typicality = rng.normal(size=120)
    follows = typicality + 0.05 * rng.normal(size=120)
    follows[member_category == "c0"] = 1.0
    ordered = within_member_fold_accuracy(follows[:, None], typicality, member_category, seeds=range(2))
    random = within_member_fold_accuracy(rng.normal(size=(120, 8)), typicality, member_category, seeds=range(10))
    if not (np.isnan(ordered.accuracy["c0"]) and ordered.accuracy.drop("c0").min() > 0.9
            and abs(random.accuracy.mean() - 0.5) < 0.1 and (random.n_pairs == 10 * 5 * 6).all()):
        failures.append(
            f"members: following {ordered.accuracy.round(2).to_dict()}, random {random.accuracy.mean():.2f}"
        )

    scores = pd.DataFrame({"jaccard": [0.1, 0.3, 0.5, np.nan], "jaccard_bands": [0.2, 0.3, 0.9, np.nan]},
                          index=["a", "b", "c", "d"])
    summary = within_fit_summary(scores, pd.Series({"a": 100, "b": 200, "c": 100, "d": 50})).set_index("model")
    gain = scores.jaccard_bands - scores.jaccard
    expected = mean_difference_interval(gain)
    row = summary.loc["jaccard_bands"]
    if not (np.isclose(summary.loc["jaccard", "score"], (10 + 60 + 50) / 400) and np.isclose(row.score, 170 / 400)
            and np.allclose([row.delta_mean, row.delta_ci_low, row.delta_ci_high], expected)
            and np.isclose(row.paired_t_p, stats.ttest_1samp(gain.dropna(), 0).pvalue)
            and row.compared_with == "jaccard" and row.categories_improved == 2 and row.categories_tested == 3
            and pd.isna(summary.loc["jaccard", "delta_mean"])):
        failures.append(f"summary:\n{summary.to_string()}")

    return (
        f"flipped slope {new_pairs.mean():.2f} on new pairs and {new_words.mean():.2f} on new words against "
        f"{held_out:.2f} held out, word-level noise {leaked:.2f} on new pairs and {clean:.2f} on new words, "
        f"constant and tiny categories NaN, members {ordered.accuracy.mean():.2f} against {random.accuracy.mean():.2f}"
    )


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
