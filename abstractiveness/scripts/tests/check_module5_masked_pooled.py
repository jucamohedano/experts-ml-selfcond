"""
Module 5 compares intact and masked sentences on identical pairs and reports the pooled agreement beside rho_W.

Checks:
  1. pooled_agreement equals Spearman's rho over all pairs, and its centred form removes each category's mean
     rank: 1 when the order inside every category is the same and the categories do not overlap, where the raw
     value is below 1 because the categories are ordered differently by the two variables.
  2. A difference between categories alone gives a high raw and a centred value near 0.
  3. common_pair_cells scores both conditions on the pairs present in both tables, whatever their order, leaves
     out a category without masked pairs or with fewer than ten, and its intact value differs from the one of the
     full table and equals a refit on the common pairs.
  4. With identical tables the two conditions have identical values in every cell.
  5. Every cell has its four values (intact, masked, pooled, pooled_centred) under each selected metric, and the
     pooled values of a cell with one feature are the pooled agreement of that feature.
  6. The figure always has two panels. With the common pairs, the second draws all their values at the row of their
     cell, with a filled, a hollow, a tinted and a dotted marker for the four conditions, and the noise ceiling
     and chance are drawn on both axes, each at its own value.

Usage, from scripts/:
    python tests/check_module5_masked_pooled.py
"""
import itertools
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules.module_5_typicality_prediction import (BAND_COLUMNS, CHANCE_ACCURACY, GRID_CELLS,
                                                    common_pair_cells, plot_selected_metric_comparison,
                                                    pooled_agreement, profile_columns, selected_metric_table,
                                                    within_category_predictions)
from modules.shared_layer_profile_measures import REPRESENTATIVE_PROFILE_METRICS
from utils.statistics import spearman_test
from check_module5_metric_groups import fixtures
from _figures import closed_figures, points
from _report import run


def pair_table(rng, sizes: dict, noise: float) -> pd.DataFrame:
    """Every pair of each category's words with a rating and every feature the grid reads."""
    rows = [(category, f"{category}{a:02d}", f"{category}{b:02d}") for category, n in sizes.items()
            for a, b in itertools.combinations(range(n), 2)]
    table = pd.DataFrame(rows, columns=["category", "word_a", "word_b"])
    table["human_similarity"] = rng.normal(size=len(table))
    profiles = [column for metric in REPRESENTATIVE_PROFILE_METRICS for column in profile_columns(metric).values()]
    for column in ["jaccard_pct", *BAND_COLUMNS, "text_similarity", *profiles]:
        table[column] = table.human_similarity + noise * rng.normal(size=len(table))
    return table


def checks(failures: list) -> str:
    rng = np.random.default_rng(6)
    groups = np.repeat(np.arange(4), 30)
    order = rng.normal(size=120)
    x, y = order + 100 * groups, order + 100 * np.array([2, 0, 3, 1])[groups]
    raw, centred = (pooled_agreement(x, y, groups, centred=flag) for flag in (False, True))
    if not (np.isclose(raw, stats.spearmanr(x, y).statistic) and np.isclose(centred, 1.0) and raw < 0.9):
        failures.append(f"same order inside the categories: raw {raw}, centred {centred}")
    apart = [
        pooled_agreement(rng.normal(size=120) + 10 * groups, rng.normal(size=120) + 10 * groups, groups, centred=flag)
        for flag in (False, True)
    ]
    if not (apart[0] > 0.8 and abs(apart[1]) < 0.25):
        failures.append(f"difference between categories alone: {apart}")

    intact = pair_table(rng, {"a": 12, "b": 11, "c": 10, "d": 9, "e": 8}, noise=1.0)
    masked = intact.copy()
    masked["jaccard_pct"] = masked.human_similarity + 4 * rng.normal(size=len(masked))
    small = masked.index[masked.category == "d"][5:]
    masked = masked.drop(
        index=[*masked.index[masked.category == "e"], *small, *masked.index[masked.category == "a"][:30]]
    )
    cells = common_pair_cells(intact, masked.sample(frac=1, random_state=1))
    common = intact.merge(masked[["category", "word_a", "word_b"]]).query("category != 'd'").reset_index(drop=True)
    refit = within_category_predictions(common[["jaccard_pct"]].to_numpy(), common.human_similarity.to_numpy(),
                                        common.category.to_numpy(), ["jaccard_pct"])[0]
    expected = spearman_test(refit, common.human_similarity, groups=common.category, n_draws=0)["rho"]
    value = cells.set_index(["condition", "model", "metric"]).value.sort_index()
    full = common_pair_cells(intact, intact).set_index(["condition", "model", "metric"]).value.sort_index()
    if not (set(cells.n_pairs) == {len(common)} and set(cells.n_categories) == {3}
            and np.isclose(value["intact", "jaccard", "none"], expected)
            and not np.isclose(expected, full["intact", "jaccard", "none"])
            and value["masked", "jaccard", "none"] < value["intact", "jaccard", "none"] and set(cells.model) == set(GRID_CELLS)):
        failures.append(f"common pairs, expected {expected} on {len(common)}:\n{cells.to_string()}")
    if not np.allclose(full["intact"], full["masked"][full["intact"].index]):
        failures.append("identical tables give different conditions")
    sizes = cells.groupby("condition").size().to_dict()
    if sizes != dict.fromkeys(("intact", "masked", "pooled", "pooled_centred"), 19):
        failures.append(f"cells per condition: {sizes}")
    single = {("jaccard", "none"): "jaccard_pct", ("text", "none"): "text_similarity",
              **{("profile", metric): profile_columns(metric)["S"] for metric in REPRESENTATIVE_PROFILE_METRICS}}
    for (model, metric), column in single.items():
        for condition, flag in (("pooled", False), ("pooled_centred", True)):
            direct = pooled_agreement(common[column], common.human_similarity, common.category, centred=flag)
            if not np.isclose(value[condition, model, metric], direct):
                failures.append(f"{condition} {model} {metric}: {value[condition, model, metric]}, expected {direct}")

    table = selected_metric_table(*fixtures())
    with tempfile.TemporaryDirectory() as tmp:
        plain, merged = (
            closed_figures(
                plot_selected_metric_comparison,
                table,
                pathlib.Path(tmp) / "a.png",
                print_width=6.6,
                ceilings={"A": 0.93, "B": 0.94},
                common_pairs=frame,
            )[1][0].axes
            for frame in (None, cells)
        )
    if [len(plain), len(merged)] != [2, 2]:
        failures.append(f"{len(plain)} and {len(merged)} panels")
        return "panels missing"
    drawn, models = np.unique(points(merged[1]), axis=0), list(GRID_CELLS)
    rows = np.round(drawn[:, 1]).astype(int)
    if not (
        set(np.round(drawn[:, 0], 9)) == set(np.round(cells.value, 9))
        and all(np.isclose(cells[cells.model == models[row]].value, x_).any() for x_, row in zip(drawn[:, 0], rows))
    ):
        failures.append(f"pair panel draws {drawn.tolist()}")
    hollow = {
        float(x_)
        for c in merged[1].collections
        for x_ in c.get_offsets()[:, 0]
        if to_hex(c.get_facecolor()[0]) == "#ffffff"
    }
    expected_hollow = cells[cells.condition.isin(["masked", "pooled_centred"])].value
    if {round(x_, 9) for x_ in hollow} != set(np.round(expected_hollow, 9)):
        failures.append(f"hollow markers at {sorted(hollow)}")
    lines = [{round(float(line.get_xdata()[0]), 4) for line in axis.lines} for axis in merged]
    if not (lines[0] >= {CHANCE_ACCURACY, 0.93} and 0.94 not in lines[0]
            and lines[1] >= {0.0, 0.94} and not {CHANCE_ACCURACY, 0.93} & lines[1]
            and all(axis.get_xlim()[1] > 0.93 for axis in merged)):
        failures.append(f"reference lines {lines}, ranges {[axis.get_xlim() for axis in merged]}")
    return (
        f"raw {raw:.2f} and centred {centred:.2f} for one order inside the categories, {apart[0]:.2f} and "
        f"{apart[1]:.2f} for a difference between them, {len(common)} common pairs in 3 of 5 categories, 19 cells under 4 conditions"
    )


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
