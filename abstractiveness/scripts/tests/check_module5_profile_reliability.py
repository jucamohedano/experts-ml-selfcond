"""
Module 5's split-half reliability of the profile similarity S and the per-category agreement figure.

Checks:
  1. S of two count rows equals 100 (1 - JSD in bits) computed with scipy, and empty blocks give a finite S.
  2. Words with clearly different profiles and very large expert sets give a reliability near 1.
  3. Words drawn from one shared profile give a reliability near 0 when their sets have equal size and a high
     one when their sizes differ, which cutting every set to one size removes.
  4. The same seed gives the same table, and the similarity of a word's two halves is above that of two words.
  5. per_category_agreement copies the rho_k of {J}, {J, J_1..J_4} and {S}, adds the partial of S given J as
     spearman_test gives it, and closes on the pair-weighted mean.
  6. The figure draws every value of the table at its category's row, in every series, the noise ceiling and
     the weighted mean included, and the same comparison fails with two categories swapped.
  7. At half print width the figure has five legend entries, is 3.25 in wide, and lists the categories
     alphabetically from the top with the weighted mean last.

Usage, from scripts/:
    python tests/check_module5_profile_reliability.py
"""
import itertools
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules.module_5_typicality_prediction import (AGREEMENT_SERIES, WEIGHTED_MEAN_ROW, count_profile_similarity,
                                                    per_category_agreement, plot_per_category_agreement,
                                                    profile_split_half_reliability)
from utils.plotting import PRINT_WIDTH
from utils.statistics import spearman_test
from _figures import closed_figures, same_points
from _report import run

BLOCKS = 12


def word_pairs(n: int, category: str = "a") -> pd.DataFrame:
    """Every pair of n words of one category."""
    first, second = zip(*itertools.combinations([f"{category}{i:02d}" for i in range(n)], 2))
    return pd.DataFrame({"category": category, "word_a": first, "word_b": second})


def drawn_counts(rng, profiles: np.ndarray, sizes) -> pd.DataFrame:
    """Multinomial block counts, one row per word."""
    counts = np.vstack([rng.multinomial(size, profile) for size, profile in zip(sizes, profiles)])
    return pd.DataFrame(counts, index=[f"a{i:02d}" for i in range(len(counts))])


def checks(failures: list) -> str:
    rng = np.random.default_rng(1)
    a, b = np.array([[5, 0, 3, 2]]), np.array([[0, 0, 4, 9]])
    direct = 100 * (1 - jensenshannon(a[0] / a.sum(), b[0] / b.sum(), base=2) ** 2)
    if not np.isclose(count_profile_similarity(a, b)[0], direct):
        failures.append(f"S {count_profile_similarity(a, b)[0]} against {direct}")

    pairs = word_pairs(14)
    different = profile_split_half_reliability(drawn_counts(rng, rng.dirichlet(np.full(BLOCKS, 0.5), 14), [40000] * 14),
                                               pairs, splits=20).loc["a"]
    shared, sizes = np.tile(rng.dirichlet(np.full(BLOCKS, 5.0)), (14, 1)), np.geomspace(80, 3000, 14).astype(int)
    mean = lambda set_sizes, **options: float(
        np.mean(
            [
                profile_split_half_reliability(
                    drawn_counts(rng, shared, set_sizes), pairs, splits=20, seed=s, **options
                ).loc["a", "reliability"]
                for s in range(6)
            ]
        )
    )
    values = {"different": different.reliability, "equal": mean([400] * 14), "unequal": mean(sizes),
              "cut": mean(sizes, units=80)}
    if not (values["different"] > 0.98 and abs(values["equal"]) < 0.3 and values["unequal"] > 0.7
            and abs(values["cut"]) < 0.3):
        failures.append(f"reliabilities {values}")
    if not different.same_word > different.different_words + 5:
        failures.append(f"same-word S not above different-word S: {different.to_dict()}")
    sparse = drawn_counts(rng, np.eye(BLOCKS)[rng.integers(0, 3, 14)] * 0.9 + 0.1 / BLOCKS, [12] * 14)
    first, second = (profile_split_half_reliability(sparse, pairs, splits=5, seed=3) for _ in range(2))
    if not (np.isfinite(first[["same_word", "different_words"]].to_numpy()).all() and first.equals(second)):
        failures.append("empty blocks give a missing S, or the same seed another table")

    categories = ["birds", "clothing", "fruit", "tools"]
    table = pd.concat([word_pairs(9, category) for category in categories[:3]] + [word_pairs(6, "tools")],
                      ignore_index=True)
    table["human_similarity"] = rng.normal(size=len(table))
    table["jaccard_pct"] = table.human_similarity + rng.normal(size=len(table))
    table["profile_js_divergence"] = table.jaccard_pct + rng.normal(size=len(table))
    source = pd.DataFrame([{"model": model, "metric": metric, "category": category, "rho": rng.uniform(-0.3, 0.8),
                            "noise_ceiling": 0.9 + 0.01 * k, "n_pairs": int((table.category == category).sum())}
                           for model, metric in (("jaccard", "none"), ("jaccard_bands", "none"),
                                                 ("profile", "js_divergence"), ("profile", "cosine"))
                           for k, category in enumerate(categories)])
    agreement = per_category_agreement(source.sample(frac=1, random_state=0), table)
    given = spearman_test(table.profile_js_divergence, table.human_similarity, controls=(table.jaccard_pct,),
                          groups=table.category, n_draws=0)
    stored = source[(source.model == "profile") & (source.metric == "js_divergence")].set_index("category").rho
    body = agreement.drop(WEIGHTED_MEAN_ROW)
    if not (list(agreement.index) == [*categories, WEIGHTED_MEAN_ROW] and np.allclose(body.profile, stored[categories])
            and np.allclose(body.profile_given_jaccard, given["rho_k"])
            and all(np.isclose(agreement.loc[WEIGHTED_MEAN_ROW, name], np.average(body[name], weights=body.n_pairs))
                    for name in [*AGREEMENT_SERIES, "noise_ceiling"])):
        failures.append(f"table:\n{agreement.to_string()}")

    with tempfile.TemporaryDirectory() as tmp:
        figure = closed_figures(plot_per_category_agreement, agreement, pathlib.Path(tmp) / "a.png",
                                print_width=PRINT_WIDTH["half"])[1][0]
    axis = figure.axes[0]
    names, ticks = [label.get_text() for label in axis.get_yticklabels()], axis.get_yticks()
    if names != [*categories, "Weighted mean"] or not axis.yaxis_inverted() or (np.diff(ticks) <= 0).any():
        failures.append(f"rows {names} at {ticks}")
    drawn = {c.get_label(): np.asarray(c.get_offsets()) for c in axis.collections if not c.get_label().startswith("_")}
    swapped = agreement.rename(index={"birds": "fruit", "fruit": "birds"}).loc[agreement.index]
    offsets = {name: style["offset"] for name, style in AGREEMENT_SERIES.items()} | {"noise_ceiling": 0.0}
    on_values = {
        label: [name for name, offset in offsets.items() if same_points(drawn[name], frame[name], ticks + offset)]
        for label, frame in (("table", agreement), ("swapped", swapped))
    }
    if on_values != {"table": list(offsets), "swapped": []}:
        failures.append(f"series on their values: {on_values}")
    face = next(to_hex(c.get_facecolor()[0]) for c in axis.collections if c.get_label() == "profile_given_jaccard")
    entries = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
    if len(entries) != 5 or not np.isclose(figure.get_size_inches()[0], 3.25) or face != "#ffffff":
        failures.append(f"{len(entries)} entries, {figure.get_size_inches()[0]} in wide, partial drawn in {face}")
    return (f"reliability {values['different']:.2f} for different profiles, {values['equal']:.2f} for one profile at "
            f"equal size, {values['unequal']:.2f} at unequal size and {values['cut']:.2f} once cut, "
            f"{len(offsets)} series on their values")


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
