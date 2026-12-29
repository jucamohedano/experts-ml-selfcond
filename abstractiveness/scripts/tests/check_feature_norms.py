"""
The feature-norm control: how many listed features two concepts share, on the rated pairs the norms cover.

Checks:
  1. The loader covers 149 of the 198 members and 1,387 of the 2,418 rated pairs, leaves out the four words whose
     entry has another sense (date, swallow, boxers, squash as a sport) and keeps squash as a vegetable.
  2. The weight of a feature is its mentions per 100 participants of the cue, over every source, by hand for two
     features of airplane.
  3. feature_overlap_matrix is the cosine of the weights, symmetric, 1 on the diagonal, 0 without a shared feature and
     NaN for a concept without norms.
  4. meaning_control_table uses the covered pairs alone in every row, its J row equals scipy's Spearman per category on
     them, and its partial given two controls equals the correlation of the rank residuals.

Usage, from scripts/:
    python tests/check_feature_norms.py
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from core.feature_norms import WRONG_SENSE, load_feature_norms
from core.human_similarity_ratings import load_human_similarity
from modules.module_2_similarities import WEIGHTED_MEAN, meaning_control_table
from modules.shared_text_measures import feature_overlap_matrix
from _report import run

METADATA = pathlib.Path(__file__).resolve().parents[2] / "assets/metadata_Richie_HSJ.json"


def checks(failures: list) -> str:
    entries = [entry for entry in json.load(METADATA.open()) if entry["concept"]]
    members = [entry["concept"] for entry in entries if entry["category"]]
    word_of = {entry["concept"]: entry["word"] for entry in entries}
    norms = load_feature_norms(word_of)
    covered = set(norms["concept"]) & set(members)
    pairs = load_human_similarity()
    both = pairs["concept_a"].isin(covered) & pairs["concept_b"].isin(covered)
    if len(covered) != 149 or both.sum() != 1387:
        failures.append(f"{len(covered)} members and {both.sum()} pairs covered")
    if WRONG_SENSE & covered or len(WRONG_SENSE) != 4 or "squash__vegetables" not in covered:
        failures.append(f"wrong-sense words {sorted(WRONG_SENSE & covered)}")
    plane = load_feature_norms({"airplane": "airplane"}).set_index("feature")["weight"]
    rows = pd.read_csv(METADATA.parent / "feature_norms/buchanan2019_final_words_2017.csv", encoding="latin1")
    sizes = rows[rows["cue"] == "airplane"].groupby("where")["n"].max().to_dict()
    by_hand = {"big": 100 * 16 / sum(sizes.values()), "crash": 100 * 9 / sum(sizes.values())}
    if any(abs(plane[feature] - value) > 1e-9 for feature, value in by_hand.items()) or not (norms["weight"] > 0).all():
        failures.append(f"weights {plane[list(by_hand)].to_dict()} against {by_hand}, sources {sizes}")

    toy = pd.DataFrame(
        {"concept": ["a", "a", "b", "b", "c"], "feature": ["x", "y", "x", "z", "w"], "weight": [30, 40, 60, 80, 5.0]}
    )
    overlap = feature_overlap_matrix(toy, ["a", "b", "c", "d"])
    if (
        abs(overlap[0, 1] - 30 * 60 / (50 * 100)) > 1e-12
        or overlap[0, 2] != 0
        or not np.allclose(np.diag(overlap)[:3], 1)
        or not np.allclose(overlap[:3, :3], overlap[:3, :3].T)
        or not (np.isnan(overlap[3]).all() and np.isnan(overlap[:, 3]).all())
    ):
        failures.append(f"overlap {overlap.round(3).tolist()}")

    rng = np.random.default_rng(2)
    concepts = [entry["concept"] for entry in entries]
    symmetric = lambda: (lambda m: (m + m.T) / 2)(rng.uniform(0, 1, (len(concepts), len(concepts))))
    jaccard, text, features = symmetric(), symmetric(), feature_overlap_matrix(norms, concepts)
    table = meaning_control_table(concepts, jaccard, text, {"features": features}, None, n_draws=99)
    if set(table["n_pairs"][table["category"] == WEIGHTED_MEAN]) != {1387}:
        failures.append(f"pairs per row {sorted(set(table['n_pairs'][table['category'] == WEIGHTED_MEAN]))}")
    used = pairs[both]
    a, b = (pd.Index(concepts).get_indexer(used[side]) for side in ("concept_a", "concept_b"))
    birds = (used["category"] == "birds").to_numpy()
    pick = lambda controls: table[
        (table["x"] == "jaccard") & (table["y"] == "human") & (table["controls"] == controls)
    ].set_index("category")
    if (
        abs(pick("none").loc["birds", "rho"] - spearmanr(jaccard[a, b][birds], used["mean_rating"][birds]).statistic)
        > 1e-12
    ):
        failures.append("the plain correlation differs from scipy's on the covered pairs")
    ranked = [
        rankdata(values[birds])
        for values in (jaccard[a, b], used["mean_rating"].to_numpy(), text[a, b], features[a, b])
    ]
    design = np.column_stack([np.ones(birds.sum()), *ranked[2:]])
    left, right = (y - design @ np.linalg.lstsq(design, y, rcond=None)[0] for y in ranked[:2])
    if abs(pick("text + features").loc["birds", "rho"] - np.corrcoef(left, right)[0, 1]) > 1e-9:
        failures.append("the partial given both controls differs from the residuals'")
    return (f"{len(covered)} members, {both.sum()} pairs, {norms['feature'].nunique()} features, "
            f"mean overlap {np.nanmean(features[a, b]):.2f}")


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
