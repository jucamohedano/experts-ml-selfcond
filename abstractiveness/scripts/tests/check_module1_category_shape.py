"""
Module 1's per-category entropy and Geary's C summary compares each label with its own members correctly.

Checks:
  1. Percentile: a label equal to the member median sits at 0.5, below every member at 0, above every member at 1.
  2. Synthetic profiles: normalised entropy lies in [0, 1], an even label profile gets entropy 1, and the summary
     reproduces scipy's entropy and the shared gearys_c on every member.
  3. Pairwise count matching: every member is compared at the smaller of its and the label's expert counts, so
     a member smaller than the label stays in, the exceedance matrices are complementary, a pair of equal counts
     compares raw values, and the matched values repeat exactly under the same seed.
  4. Mean-rank test: every concept's percentile among the rest of its category averages 0.5, labels at the top of
     every category give a small p and labels at their members' middle a p near 1.

Usage, from scripts/:
    python tests/check_module1_category_shape.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import entropy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules.module_1_expert_distribution import (category_rank_test, category_shape_summary, exceedance_matrix,
                                                  label_percentile, pairwise_matched_exceedance)
from modules.shared_layer_distribution_measures import gearys_c
from _report import run

N_BLOCKS = 6


def synthetic() -> tuple:
    """Expert rows on a block axis for one label and four members, plus their metadata."""
    profiles = {"fruit": [5] * N_BLOCKS, "apple": [20, 10, 4, 2, 1, 3], "pear": [2, 4, 10, 10, 4, 2],
                "plum": [30, 0, 0, 0, 0, 30], "fig": [1, 1, 1, 0, 0, 0]}
    names = [f"{b + 1}.B.{b}" for b in range(N_BLOCKS)]
    rows = [(concept, names[b], b + 1, unit) for concept, counts in profiles.items()
            for b, count in enumerate(counts) for unit in range(count)]
    frame = pd.DataFrame(rows, columns=["concept", "layer_name", "layer_idx", "unit"])
    frame["layer_name"] = pd.Categorical(frame["layer_name"], categories=names, ordered=True)
    meta = pd.DataFrame({"concept": list(profiles), "category": [None, "fruit", "fruit", "fruit", "fruit"],
                         "abstraction_level": [1, 2, 2, 2, 2]})
    return frame, meta, profiles


def check_percentile() -> str:
    members = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert label_percentile(3.0, members) == 0.5, "median label must sit at 0.5"
    assert label_percentile(0.0, members) == 0.0 and label_percentile(9.0, members) == 1.0, "extremes"
    assert np.isnan(label_percentile(np.nan, members)), "undefined label must give NaN"
    return "percentile: 0.5 at the median, 0 and 1 at the extremes"


def check_summary() -> str:
    frame, meta, profiles = synthetic()
    summary, members, _ = category_shape_summary(frame, meta, n_draws=50, seed=0, test_draws=1_000)
    row = summary.iloc[0]
    assert abs(row["entropy_norm_label"] - 1.0) < 1e-12, f"even label entropy {row['entropy_norm_label']}"
    entropy_norm, geary = members["fruit"]
    assert np.all((entropy_norm >= 0) & (entropy_norm <= 1)), "normalised entropy outside [0, 1]"
    for value, concept in zip(entropy_norm, sorted(["apple", "pear", "plum", "fig"])):
        counts = np.array(profiles[concept], dtype=float)
        expected = entropy(counts / counts.sum(), base=2) / np.log2(N_BLOCKS)
        assert abs(value - expected) < 1e-12, f"{concept}: entropy {value} against scipy {expected}"
    for value, concept in zip(geary, sorted(["apple", "pear", "plum", "fig"])):
        counts = np.array(profiles[concept], dtype=float)
        assert abs(value - gearys_c(counts / counts.sum())) < 1e-12, f"{concept}: Geary's C"
    return f"summary: label entropy 1.0, member values match scipy and gearys_c, label percentile {row['entropy_norm_label_percentile']:.2f}"


def check_matching() -> str:
    frame, meta, _ = synthetic()
    first, _, first_tests = category_shape_summary(frame, meta, n_draws=50, seed=0, test_draws=1_000)
    second, _, second_tests = category_shape_summary(frame, meta, n_draws=50, seed=0, test_draws=1_000)
    row = first.iloc[0]
    assert int(row["n_members_smaller"]) == 1, "fig is the only member with fewer experts than the label"
    assert np.isfinite(row["entropy_norm_label_percentile_matched"]), "fig must stay in the matched comparison"
    assert first.equals(second) and first_tests.equals(second_tests), "matched values must repeat under the same seed"
    counts = np.array([[5] * N_BLOCKS, [20, 10, 4, 2, 1, 3], [10, 5, 5, 5, 5, 0]], dtype=np.int64)
    profiles = counts / counts.sum(axis=1, keepdims=True)
    bits = -np.where(profiles > 0, profiles * np.log2(np.where(profiles > 0, profiles, 1)), 0.0).sum(axis=1)
    geary = np.array([np.nan if np.allclose(p, p.mean()) else gearys_c(p) for p in profiles])
    matched_bits, matched_geary = pairwise_matched_exceedance(counts, bits, geary, np.random.default_rng(0), 50)
    off = ~np.eye(3, dtype=bool)
    assert np.allclose((matched_bits + matched_bits.T)[off], 1.0), "entropy exceedances must be complementary"
    assert np.isnan(matched_geary[0]).all(), "an even profile has no Geary's C and no comparison"
    assert matched_bits[0, 2] == exceedance_matrix(bits)[0, 2], "equal counts must compare the raw values"
    return "matching: fig kept at its own 3 experts, complementary pairs, raw values at equal counts, repeatable"


def check_rank_test() -> str:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(8, 20))
    pools = [np.nanmean(exceedance_matrix(v), axis=1) for v in values]
    assert all(abs(pool.mean() - 0.5) < 1e-12 for pool in pools), "percentiles among the rest must average 0.5"
    top = category_rank_test([pool.max() for pool in pools], pools, np.random.default_rng(0), 20_000)
    middle = category_rank_test([0.5] * 8, pools, np.random.default_rng(0), 20_000)
    assert top["p_value"] < 0.001 and top["n_above_half"] == 8, f"labels on top: p {top['p_value']}"
    assert middle["p_value"] > 0.9 and middle["null_low"] < 0.5 < middle["null_high"], f"labels in the middle: p {middle['p_value']}"
    return f"rank test: p {top['p_value']:.5f} for labels on top, {middle['p_value']:.2f} in the middle"


def checks(failures: list) -> str:
    return ", ".join([check_percentile(), check_summary(), check_matching(), check_rank_test()])


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
