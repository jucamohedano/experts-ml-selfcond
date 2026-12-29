"""
Module 6 keeps the units that recognize a written form in both halves of the probe words, and tests what their removal
from the expert sets changes against units removed at random.

Checks:
  1. stable_form_units keeps the units above the threshold in both halves, and chance_confirmation has the mean of
     random lists of the same size per layer, sum over layers of n_discovery n_confirmation / n_units.
  2. form_unit_stability passes the planted groups, not a group without units of its own nor one whose units another
     group of its kind confirms more often, and never removes the units of an affix, of an opening that is also a
     prefix with a meaning (re), or of the whole-token control.
  3. Removing no unit changes nothing, and the measures after a removal equal those of the pipeline's functions on
     the expert sets without the units, with the members in the order of the metadata, which sets Study E's folds.
  4. Every random removal has the count of the form units in every layer and sharing bin, without a repeated unit.
  5. two_sided_p is twice the smaller tail, and random_same_units is the share of random units that are the form units
     themselves. Random units in the place of the form units pass the corrected test in at most 5% of 200 runs, the
     allowance of the binomial error added, while units shared by unrelated words pass it.
  6. written_form_gate corrects the eight p values together and needs both conditions.
  7. The executor runs module 6 on request only, and both v3 configs name their probe responses.

Usage, from scripts/:
    python tests/check_module6_written_form.py
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import abstractiveness_executor as executor
from core.expert_data_loading import LAYER_ARCHITECTURES
from modules.module_5_typicality_prediction import (
    concept_confounds,
    decode,
    decoding_counts,
    representation_features,
)
from modules.module_6_written_form_units import (
    MAIN_MEASURES,
    chance_confirmation,
    form_unit_stability,
    matched_random_removal,
    removal_measures,
    removal_state,
    removal_test,
    remove_units,
    sharing_bin,
    stable_form_units,
    two_sided_p,
    unit_table,
    written_form_gate,
)
from modules.shared_expert_set_measures import category_alignment_metrics, expert_set_overlap_matrices
from utils.statistics import correlation, holm, spearman_test
from _report import run

UNITS_PER_LAYER, FAST = 400, ("category_auc", "human_rho")
SUBLAYERS = LAYER_ARCHITECTURES["gpt2"]["sublayers"]
LAYERS = [f"{b * 4 + s + 1}.L.{b}.{name}" for b in range(12) for s, name in enumerate(SUBLAYERS)]


def probe_rows(rng, planted: dict, n_noise: int) -> pd.DataFrame:
    """Probe units per group and half, the planted ones in both halves and n_noise others in each."""
    rows = []
    for group, units in planted.items():
        for half in ("discovery", "confirmation"):
            noise = np.column_stack([rng.integers(1, 49, n_noise), rng.integers(0, UNITS_PER_LAYER, n_noise)])
            for layer, unit in np.unique(np.vstack([units, noise]), axis=0):
                rows.append((f"{group}_{half}", layer, unit, 0.7))
    return pd.DataFrame(rows, columns=["concept", "layer_idx", "unit", "ap"])


def synthetic_experts(rng) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """48 members of 4 categories and their names, units shared inside a category, 120 units shared by a third of the
    words of every category, human ratings that follow the category units, and the shared units."""
    meta = pd.DataFrame(
        [{"concept": f"c{k}", "word": f"c{k}", "category": None, "abstraction_level": 1} for k in range(4)]
        + [
            {"concept": f"w{i:02d}", "word": f"w{i:02d}", "category": f"c{i % 4}", "abstraction_level": 2}
            for i in range(48)
        ]
    )
    form = np.unique(np.column_stack([rng.integers(1, 49, 120), rng.integers(0, 40, 120)]), axis=0)
    pools = [
        np.unique(
            np.column_stack(
                [
                    np.concatenate([rng.integers(1 + 8 * k, 25 + 8 * k, 60), rng.integers(1, 49, 240)]),
                    rng.integers(40, 200, 300),
                ]
            ),
            axis=0,
        )
        for k in range(4)
    ]
    held = [np.where(rng.random(len(pool)) < 0.3, 0.9, 0.08) for pool in pools]
    rows = []
    for i, concept in enumerate(meta["concept"]):
        k = int(concept[1]) if len(concept) == 2 else (i - 4) % 4
        own = np.column_stack([rng.integers(1, 49, 40), rng.integers(200, UNITS_PER_LAYER, 40)])
        sets = [pools[k][rng.random(len(pools[k])) < held[k]], own] + ([form] if i >= 4 and i % 3 == 0 else [])
        rows += [(concept, layer, unit) for layer, unit in np.unique(np.vstack(sets), axis=0)]
    experts = pd.DataFrame(rows, columns=["concept", "layer_idx", "unit"])
    experts["layer_name"] = pd.Categorical(
        [LAYERS[i - 1] for i in experts["layer_idx"]], categories=LAYERS, ordered=True
    )
    members = meta["concept"][4:].tolist()
    _, jaccard, _ = expert_set_overlap_matrices(experts[~experts["unit"].lt(40)], members)
    pairs = [(a, b) for a in range(48) for b in range(a + 1, 48) if a % 4 == b % 4]
    ratings = pd.DataFrame([{"concept_a": members[a], "concept_b": members[b], "category": f"c{a % 4}",
                             "mean_rating": jaccard[a, b] + 0.03 * rng.standard_normal()} for a, b in pairs])
    return experts, meta, ratings, pd.DataFrame(form, columns=["layer_idx", "unit"])


def checks(failures: list) -> str:
    rng = np.random.default_rng(0)
    sizes = pd.Series(UNITS_PER_LAYER, index=range(1, 49))

    left = pd.DataFrame({"layer_idx": [1, 1, 2, 3], "unit": [5, 6, 5, 7], "ap": [0.9, 0.55, 0.7, 0.8]})
    right = pd.DataFrame({"layer_idx": [1, 1, 2, 4], "unit": [5, 6, 5, 7], "ap": [0.6, 0.9, 0.59, 0.8]})
    kept = stable_form_units(left, right, tau=0.6)
    if kept[["layer_idx", "unit"]].values.tolist() != [[1, 5]] or kept[
        ["ap_discovery", "ap_confirmation"]
    ].values.tolist() != [[0.9, 0.6]]:
        failures.append(f"stable units {kept.to_dict('records')}")
    left = pd.DataFrame({"layer_idx": [1] * 100 + [2] * 40, "unit": [*range(100), *range(40)]})
    right = pd.DataFrame({"layer_idx": [1] * 80 + [2] * 200, "unit": [*range(80), *range(200)]})
    chance = chance_confirmation(left, right, sizes, draws=4000)
    if abs(chance.mean() - (100 * 80 + 40 * 200) / 400) > 0.3 or len(chance) != 4000:
        failures.append(f"chance confirmation {chance.mean():.2f}, expected 40")

    draw = lambda n: np.unique(np.column_stack([rng.integers(1, 49, n), rng.integers(0, UNITS_PER_LAYER, n)]), axis=0)
    twin = draw(40)
    planted = {"letter_a": draw(40), "letter_b": draw(0), "letter_c": twin, "letter_d": twin, "prefix_sh": draw(30),
               "prefix_st": draw(25), "prefix_re": draw(30), "affix_un": draw(30), "affix_ly": draw(30),
               "whole_t": draw(30),
               "split": draw(50), "whole": draw(20), "vowel": draw(0), "consonant": draw(0)}
    probe = probe_rows(rng, planted, n_noise=200)
    lost = (
        probe.merge(
            pd.DataFrame(twin[:15], columns=["layer_idx", "unit"]).assign(concept="letter_c_confirmation"),
            how="left",
            indicator=True,
        )["_merge"]
        .eq("both")
        .to_numpy()
    )
    probe = probe[~lost]
    stability, rates, units = form_unit_stability(probe, sizes, 12, tau=0.6, draws=10000)
    table = stability.set_index("group")
    passing = {"letter_a", "letter_d", "prefix_sh", "prefix_st", "prefix_re", "affix_un", "affix_ly", "whole_t",
               "split", "whole"}
    if set(table.index[table["passes"]]) != passing:
        failures.append(f"passing groups {sorted(table.index[table['passes']])}")
    if not np.allclose(table["p_holm"], holm(table["p"])) or table.loc["letter_a", "p"] != 1 / 10001:
        failures.append("the p of the groups are not Holm-corrected together")
    if (
        table.loc["letter_c", "best_other"] != "letter_d"
        or table.loc["letter_c", "p_holm"] > 0.05
        or abs(rates.loc["letter_a", "letter_a"] - table.loc["letter_a", "confirmed_own"]) > 1e-12
    ):
        failures.append("the confirmation rates do not match the table")
    if set(units.loc[units["removed"], "group"]) != {
        "letter_a",
        "letter_d",
        "prefix_sh",
        "prefix_st",
        "split",
        "whole",
    }:
        failures.append(f"removed groups {sorted(set(units.loc[units['removed'], 'group']))}")
    quarters = table.loc["letter_a", [f"quarter_{q}_share" for q in range(1, 5)]].astype(float)
    if abs(quarters.sum() - 1) > 1e-9:
        failures.append("the depth shares of the stable units do not sum to 1")

    experts, meta, ratings, form = synthetic_experts(rng)
    tokens = pd.DataFrame(
        {"n_tokens": rng.integers(1, 4, len(meta)), "first_token_id": range(len(meta)), "first_piece": "x"},
        index=pd.Index(meta["concept"], name="concept"),
    )
    meta["zipf"], meta["human_typicality"] = rng.normal(4, 1, len(meta)), rng.normal(3, 1, len(meta))
    text = pd.DataFrame(rng.random((len(meta), len(meta))), index=meta["concept"], columns=meta["concept"])
    text = (text + text.T) / 2
    ordered, meta = meta, meta.sample(frac=1, random_state=5).reset_index(drop=True)
    state = removal_state(experts, meta, ratings, tokens, "zipf", text)
    intact = removal_measures(state, np.array([], dtype=int))
    direct = remove_units(experts, form)
    if len(direct) != len(experts) - experts.merge(form).shape[0] or len(remove_units(experts, form[:0])) != len(
        experts
    ):
        failures.append("remove_units does not drop the units' rows alone")
    after = removal_measures(state, state.positions(form))
    plain = removal_state(direct, meta, ratings, tokens, "zipf", text)
    again = removal_measures(plain, np.array([], dtype=int))
    if any(abs(after[m] - again[m]) > 1e-12 for m in MAIN_MEASURES) or after == intact:
        failures.append(f"removal by columns {after} against rows {again}")
    members = ordered["concept"][4:].tolist()
    categories = ordered["category"][4:].to_numpy()
    _, jaccard, _ = expert_set_overlap_matrices(direct, members)
    where = pd.Index(members)
    by_hand = {
        "category_auc": category_alignment_metrics(jaccard[np.triu_indices(48, 1)], categories, n_draws=0)["roc_auc"],
        "human_rho": correlation(
            jaccard[where.get_indexer(ratings.concept_a), where.get_indexer(ratings.concept_b)],
            ratings.mean_rating,
            groups=ratings.category.to_numpy(),
        ),
    }
    items = ordered["concept"].tolist()
    square = expert_set_overlap_matrices(direct, items)[1]
    a, b = where.get_indexer(ratings.concept_a), where.get_indexer(ratings.concept_b)
    control = [[text.loc[x, y] for x, y in zip(ratings.concept_a, ratings.concept_b)]]
    by_hand["human_rho_given_text"] = spearman_test(jaccard[a, b], ratings.mean_rating, control,
                                                    ratings.category.to_numpy(), n_draws=0)["rho"]
    to_name = [square[items.index(member), items.index(category)] for member, category in zip(members, categories)]
    by_hand["typicality_rho"] = spearman_test(to_name, ordered["human_typicality"][4:], groups=categories,
                                              n_draws=0)["rho"]
    rows = meta[meta["abstraction_level"] == 2].reset_index(drop=True)
    profiles, confounds = representation_features(decoding_counts(direct, rows["concept"].tolist())[0]["whole_model"],
                                                  concept_confounds(rows, tokens, "zipf")[0], np.arange(48))
    by_hand["decoding_accuracy"] = decode((np.hstack([profiles, confounds]), "adjusted", 3),
                                          rows["category"].str[1].astype(int).to_numpy(), range(10))["pooled"].mean()
    for measure, value in by_hand.items():
        if abs(after[measure] - value) > 1e-12:
            failures.append(f"{measure}: {after[measure]:.6f} against {value:.6f} by the pipeline's functions")

    units_held = unit_table(experts)
    draws = matched_random_removal(experts, form, draws=300, seed=1)
    strata = pd.Series(list(zip(units_held["layer_idx"], sharing_bin(units_held["n_concepts"]))))
    wanted = strata[state.positions(form)].value_counts()
    if any(
        len(set(row)) != len(form) or not strata[row].value_counts().sort_index().equals(wanted.sort_index())
        for row in draws
    ):
        failures.append("a random removal misses a layer or a sharing bin, or repeats a unit")
    if list(sharing_bin(np.array([1, 2, 3, 4, 5, 8, 9, 40]))) != [0, 1, 2, 2, 3, 3, 4, 4]:
        failures.append("sharing bins")

    tails = [two_sided_p(value, np.arange(1.0, 100.0)) for value in (0.0, 100.0, 97.0, 50.0, np.nan)]
    if not np.allclose(tails, [0.02, 0.02, 0.08, 1.0, np.nan], equal_nan=True):
        failures.append(f"two-sided p {tails}")

    runs, hits = 200, 0
    held = units_held[["layer_idx", "unit"]]
    for i in range(runs):
        chosen = held.iloc[rng.choice(len(held), 30, replace=False)]
        result = removal_test(state, chosen, draws=99, seed=1000 + i, measures=FAST, jobs=1)[0]
        hits += bool((holm(result["p"]) < 0.05).any())
    if hits > 0.05 * runs + 2 * np.sqrt(runs * 0.05 * 0.95):
        failures.append(f"random units pass in {hits} of {runs} runs")
    result = removal_test(state, form, draws=199, seed=0, measures=FAST, jobs=1)[0].set_index("measure")
    if (
        abs(
            result["random_same_units"].iloc[0]
            - np.isin(matched_random_removal(experts, form, 199, 0), state.positions(form)).mean()
        )
        > 1e-12
    ):
        failures.append("random_same_units")
    if result.loc["category_auc", "p"] > 0.02 or result.loc["category_auc", "change"] <= 0:
        failures.append(f"planted units: {result.loc['category_auc'].to_dict()}")

    tests = {model: pd.DataFrame({"measure": MAIN_MEASURES, "p": p}) for model, p in
             {"A": [0.0048, 0.2, 0.5, 0.6, 0.9], "B": [0.3, 0.4, 0.6, 0.7, 0.8]}.items()}
    found = {
        model: pd.DataFrame({"group": ["letter_a"], "passes": [ok], "removable": [True]})
        for model, ok in {"A": True, "B": False}.items()
    }
    gate, holds = written_form_gate(found, tests)
    if not holds or abs(gate["p_holm"].min() - 0.048) > 1e-12 or len(gate) != 10:
        failures.append(f"gate {holds}, smallest corrected p {gate['p_holm'].min():.3f}")
    tests["A"].loc[0, "p"] = 0.0056
    if written_form_gate(found, tests)[1]:
        failures.append("the gate opens at a corrected p of 0.056")
    tests["A"].loc[0, "p"], found["A"]["passes"] = 0.001, False
    if written_form_gate(found, tests)[1]:
        failures.append("the gate opens without a stable group")

    v3 = ["qwen3_base_richie_hsj_v3", "gpt2_richie_hsj_v3"]
    if 6 not in executor.MODULE_DIRS or 6 in executor.ENABLED_MODULES or not all(
            executor.MODEL_CONFIGS[c].get("form_probe_responses_subdir") for c in v3):
        failures.append("module 6 is not registered, or runs by default")
    return (
        f"9 of 13 planted groups pass, chance mean {chance.mean():.1f}, five measures equal to the pipeline's after "
        f"a removal, random units pass in {hits} of {runs} runs, planted units change the AUC by "
        f"{result.loc['category_auc', 'change']:+.3f}"
    )


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
