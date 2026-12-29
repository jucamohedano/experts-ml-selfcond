"""
Module 5's word-level bootstrap of the gains over the Jaccard index.

Checks:
  1. weighted_spearman with integer weights equals Spearman's rho of the rows repeated that many
     times, ties included, a weight of 0 leaves a row out, and rows left constant give NaN.
  2. Identical predictions give a gain of 0 with the interval [0, 0] in every category.
  3. A clearly better prediction has an interval above 0, and a gain carried by the pairs of one
     single word has a wider interval than the same words drawn as if pairs were independent.
  4. A category whose prediction is constant gives NaN and leaves the weighted mean finite.
  5. Resampling the categories too widens the interval of the weighted mean when the gain differs
     between categories, and the same seed gives the same table.
  6. The observed column is the difference of the two Spearman coefficients, and the weighted mean
     weights the categories by their pairs.

Usage, from scripts/:
    python tests/check_module5_word_bootstrap.py
"""
import itertools
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules.module_5_typicality_prediction import WEIGHTED_MEAN_ROW, word_bootstrap_gain
from utils.statistics import weighted_spearman
from _report import run


def checks(failures: list) -> str:
    rng = np.random.default_rng(8)
    x, y = rng.integers(0, 6, 40).astype(float), rng.integers(0, 6, 40).astype(float)
    weights = rng.integers(0, 4, size=(25, 40))
    direct = [stats.spearmanr(np.repeat(x, w), np.repeat(y, w)).statistic for w in weights]
    if not np.allclose(weighted_spearman(x, y, weights), direct):
        failures.append("weighted_spearman differs from Spearman's rho of the repeated rows")
    single = np.zeros((1, 40), dtype=int)
    single[0, :1] = 3
    if not np.isnan(weighted_spearman(x, y, single)[0]):
        failures.append("a constant sample must give NaN")

    rows = [(f"c{c}", f"c{c}_w{a}", f"c{c}_w{b}") for c in range(5) for a, b in itertools.combinations(range(14), 2)]
    groups, first, second = (np.array(column) for column in zip(*rows))
    target = rng.normal(size=len(rows))
    weak, strong = target + 2.0 * rng.normal(size=len(rows)), target + 0.4 * rng.normal(size=len(rows))
    same = word_bootstrap_gain(weak, weak, target, groups, first, second, draws=100)
    if not np.allclose(same[["observed", "low", "high"]], 0.0):
        failures.append(f"identical predictions:\n{same.to_string()}")

    better = word_bootstrap_gain(weak, strong, target, groups, first, second, draws=300)
    if not (better.low > 0).all():
        failures.append(f"better prediction:\n{better.to_string()}")
    one = groups == "c0"
    rho = [stats.spearmanr(p[one], target[one]).statistic for p in (weak, strong)]
    sizes = np.array([(groups == c).sum() for c in np.unique(groups)])
    mean = np.average(better.observed.drop(WEIGHTED_MEAN_ROW), weights=sizes)
    if not (np.isclose(better.loc["c0", "observed"], rho[1] - rho[0])
            and np.isclose(better.loc[WEIGHTED_MEAN_ROW, "observed"], mean)):
        failures.append("the observed gain is not the difference of the Spearman coefficients")

    anchor = (first == "c0_w0") | (second == "c0_w0")
    carried = np.where(anchor, target * 4, weak)
    by_word = word_bootstrap_gain(weak[one], carried[one], target[one], groups[one], first[one], second[one], draws=400)
    pair_draws = rng.multinomial(one.sum(), np.full(one.sum(), 1 / one.sum()), size=400)
    by_pair = weighted_spearman(carried[one], target[one], pair_draws) - weighted_spearman(
        weak[one], target[one], pair_draws
    )
    width = by_word.loc["c0", "high"] - by_word.loc["c0", "low"]
    if width <= np.ptp(np.percentile(by_pair, [2.5, 97.5])):
        failures.append(
            f"one word's gain: width {width:.3f} by word, {np.ptp(np.percentile(by_pair, [2.5, 97.5])):.3f} by pair"
        )

    flat = strong.copy()
    flat[one] = 1.0
    constant = word_bootstrap_gain(weak, flat, target, groups, first, second, draws=100)
    if not (constant.loc["c0"].isna().all() and np.isfinite(constant.drop("c0").to_numpy()).all()):
        failures.append(f"constant category:\n{constant.to_string()}")

    uneven = np.where(np.isin(groups, ["c0", "c1"]), strong, weak)
    fixed = word_bootstrap_gain(weak, uneven, target, groups, first, second, draws=300)
    drawn = word_bootstrap_gain(weak, uneven, target, groups, first, second, draws=300, resample_categories=True)
    widths = [frame.loc[WEIGHTED_MEAN_ROW, "high"] - frame.loc[WEIGHTED_MEAN_ROW, "low"] for frame in (fixed, drawn)]
    if not (
        widths[1] > widths[0]
        and fixed.equals(word_bootstrap_gain(weak, uneven, target, groups, first, second, draws=300))
    ):
        failures.append(f"category resampling: widths {widths}")

    return (
        f"25 weighted samples equal the repeated rows, identical predictions 0 [0, 0], one word's gain spans "
        f"{width:.2f} by word, weighted-mean interval {widths[0]:.2f} wide with fixed and {widths[1]:.2f} with drawn "
        f"categories"
    )


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
