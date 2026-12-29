"""
Module 6: units that recognize the written form of a word, and what the results lose without them.

Words of different categories that open with the same token share many expert units. The templated probe words of
core/data_preparation/build_form_probe_dataset.py find such units, one half of the words discovering them and the other
confirming them. Four sections follow, the first two being the main study and the last two supporting checks.

  6.1  the units, and five results of modules 2 and 5 once they are deleted from the expert sets of the 206 concepts,
       against units deleted at random, matched on layer and on how many expert sets hold them
  6.2  the same results with the units switched off inside the model and every expert set found again, against random
       units switched off
  6.3  check 1, the next-token loss on the rest of a word without the units of its opening token
  6.4  check 2, the texts written with the best units of a concept forced on, with and without the written-form units

Whole model only, on request (--modules 6). Section 6.1 needs the probe responses. Sections 6.2 to 6.4 run the model on
a GPU, only when named (--sections 6.2), store what it gives, and rewrite their tables from it when run again.
core/written_form_gate.py corrects the tests over both models.

Explanations: documentation/module_6_written_form_units.md.
"""

import collections
import dataclasses
import functools
import itertools
import logging
import os
import pathlib
import random
import re
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse, stats
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from core.concept_tokens import load_concept_tokens
from core.data_preparation.build_concept_tokens import TOKENIZERS
from core.data_preparation.frequency_covariates import ASSETS_DIR
from core.expert_data_loading import LAYER_ARCHITECTURES, load_experts_data, load_unit_scores
from core.feature_norms import load_feature_norms
from core.human_similarity_ratings import load_human_similarity
from core.probing_sentences import load_labeled_sentences, load_positive_documents
from modules.module_2_similarities import FREQUENCY_CORPORA
from modules.module_5_typicality_prediction import (DECODING_FOLDS, DECODING_REPEATS, DEPTH_BANDS, block_coordinates,
                                                    concept_confounds, decode, depth_bands, representation_features,
                                                    shared_unit_depth)
from modules.shared_layer_profile_measures import MIN_PROFILE_EXPERTS
from modules.shared_text_measures import text_similarity_frame
from utils.logging_and_io import save_dataframe
from utils.statistics import correlation, corrected_resampled_t, holm, sign_flip_p, weighted_spearman

log = logging.getLogger(__name__)

# Section 6.1 writes into the module folder itself.
SECTION_DIRS = {"6.1": "", "6.2": "6.2_switched_off", "6.3": "6.3_reading", "6.4": "6.4_steering"}
DEFAULT_SECTIONS = {"6.1"}
# The only threshold at which sections 6.2 to 6.4 run, that of the thesis.
MODEL_SECTIONS_AP = 0.6

UNIT = ["layer_idx", "unit"]
RATED = ["concept_a", "concept_b"]
HALVES = ("discovery", "confirmation")
CHANCE_DRAWS = 10000
REMOVAL_DRAWS = 1000
REMOVAL_JOBS = 6
ALPHA = 0.05

# The kind of every group without a value of its own in its name. A group is compared with the others of its kind.
CONTRAST_KINDS = {"vowel": "opening", "consonant": "opening", "split": "split", "whole": "split", "whole_t": "control"}
REMOVED_KINDS = {"letter", "prefix", "opening", "split"}
# Two-letter openings that are also prefixes with a meaning, measured like the affixes and never removed.
MEANINGFUL_PREFIXES = {"prefix_co", "prefix_de", "prefix_ex", "prefix_in", "prefix_re"}
# The whole-token control has no other group of its kind and is compared with the single letters.
COMPARED_KIND = {"control": "letter"}

# Lower edges of the sharing bins, the number of expert sets that hold a unit.
SHARING_EDGES = np.array([2, 3, 5, 9])
# The results that sections 6.1 and 6.2 test: the separation of the categories by J, its agreement with the ratings, the
# same given the text, typicality with J of member and category name, and the category decoded from the depth profile.
MAIN_MEASURES = ("category_auc", "human_rho", "human_rho_given_text", "typicality_rho", "decoding_accuracy")

# Random draws of units in sections 6.2 and 6.3.
MODEL_DRAWS = 4

# Section 6.2. Half of the units are switched off instead if random units take more than half of the AUC above chance.
SWITCHED_OFF_SHARE = 1.0
OFF_CONDITIONS = ("written_form", *(f"random_{seed}" for seed in range(MODEL_DRAWS)))
AVERAGE_EVERY = 10
WORD_DRAWS = 2000
DAMAGE_WORDS, DAMAGE_SENTENCES = 24, 8

# Section 6.3, the limits of the held-out text.
SENTENCES_PER_WORD, SENTENCES_PER_GROUP, MIN_HELD_OUT_WORDS = 5, 150, 7

# Section 6.4. The numbers of forced units are the same seven shares of both models, 0.006% to 0.6%. The tests average
# all but the last.
FORCED_UNITS = {"gpt2": [5, 10, 25, 50, 100, 200, 500], "qwen3": [35, 70, 175, 350, 700, 1400, 3500]}
OPENINGS = ["Once upon a time", "The story begins with", "In the beginning,", "Yesterday, we", "I would like to"]
TEXTS_PER_OPENING, TEXT_TOKENS = 4, 40
CONCEPTS_PER_CATEGORY, SKIPPED_DRAWS, RANK_WINDOW = 5, 3, 20
# Looked at while the check was built, so never part of it.
TRIAL_CONCEPT = "trolley"
RELATED_WORDS, MIN_LISTED_WORDS = 30, 5
# A text is broken above twice the unsteered perplexity or above this share of repeated word pairs.
MAX_PERPLEXITY_RATIO, MAX_REPETITION = 2, 0.2
# A control that passes over at least this share of the units counts as matched.
MATCHED_SKIPS = 0.8


# ---------------------------------------------------------------------------------------------------------------------
# Section 6.1: the units, and their deletion from the expert sets
# ---------------------------------------------------------------------------------------------------------------------


def group_kind(group: str) -> str:
    """The kind of a probe group, from its name."""
    return CONTRAST_KINDS.get(group, group.split("_")[0])


def stable_form_units(discovery: pd.DataFrame, confirmation: pd.DataFrame, tau: float = 0.6) -> pd.DataFrame:
    """The units at or above tau in both halves, with their AP in each."""
    left, right = (half.loc[half["ap"] >= tau, [*UNIT, "ap"]] for half in (discovery, confirmation))
    return left.merge(right, on=UNIT, suffixes=("_discovery", "_confirmation")).sort_values(UNIT, ignore_index=True)


def chance_confirmation(discovery: pd.DataFrame, confirmation: pd.DataFrame, layer_sizes: pd.Series,
                        draws: int = CHANCE_DRAWS, seed: int = 0) -> np.ndarray:
    """How many units of the confirmation half random lists hold, each as long as the discovery half in every layer."""
    found, confirmed = (half["layer_idx"].value_counts().reindex(layer_sizes.index, fill_value=0).to_numpy()
                        for half in (discovery, confirmation))
    sizes, rng = layer_sizes.to_numpy(), np.random.default_rng(seed)
    return rng.hypergeometric(confirmed, sizes - confirmed, found, size=(draws, len(sizes))).sum(axis=1)


def form_unit_stability(probe: pd.DataFrame, layer_sizes: pd.Series, n_blocks: int, tau: float = 0.6,
                        draws: int = CHANCE_DRAWS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One row per group, the share of each group's discovered units that every group confirms, and the stable units.
    A group passes when more of its units are confirmed than in random lists, Holm-corrected over the groups, and more
    than in the second half of any other group of its kind."""
    probe = probe[probe["ap"] >= tau]
    halves = {concept: rows for concept, rows in probe.groupby("concept")}
    empty = probe.iloc[:0]
    groups = sorted({concept.rsplit("_", 1)[0] for concept in halves}, key=lambda g: (group_kind(g), g))
    half = {(group, name): halves.get(f"{group}_{name}", empty) for group in groups for name in HALVES}
    stable = {group: stable_form_units(half[group, "discovery"], half[group, "confirmation"], tau) for group in groups}
    rates = pd.DataFrame([[len(half[a, "discovery"][UNIT].merge(half[b, "confirmation"][UNIT])) for b in groups]
                          for a in groups], index=groups, columns=groups, dtype=float)
    rates = rates.div([len(half[group, "discovery"]) or np.nan for group in groups], axis=0)
    rows = []
    for number, group in enumerate(groups):
        found, confirmed, kept = half[group, "discovery"], half[group, "confirmation"], stable[group]
        chance = chance_confirmation(found, confirmed, layer_sizes, draws, seed=number)
        kind = group_kind(group)
        others = [g for g in groups if g != group and group_kind(g) == COMPARED_KIND.get(kind, kind)]
        best = rates.loc[group, others].idxmax() if others and rates.loc[group, others].notna().any() else None
        blocks = (kept["layer_idx"].to_numpy() - 1) * n_blocks // len(layer_sizes)
        share = np.bincount(depth_bands(blocks, n_blocks), minlength=DEPTH_BANDS) / max(len(kept), 1)
        rows.append({"group": group, "kind": kind, "n_discovery": len(found), "n_confirmation": len(confirmed),
                     "n_stable": len(kept), "chance_mean": chance.mean(), "chance_p95": np.percentile(chance, 95),
                     "p": (1 + (chance >= len(kept)).sum()) / (1 + draws), "confirmed_own": rates.loc[group, group],
                     "confirmed_best_other": rates.loc[group, best] if best else np.nan, "best_other": best,
                     "removable": kind in REMOVED_KINDS and group not in MEANINGFUL_PREFIXES,
                     **{f"quarter_{q + 1}_share": share[q] if len(kept) else np.nan for q in range(DEPTH_BANDS)}})
    table = pd.DataFrame(rows)
    table.insert(table.columns.get_loc("p") + 1, "p_holm", holm(table["p"]))
    table["passes"] = (table["p_holm"] < ALPHA) & (table["confirmed_own"] > table["confirmed_best_other"])
    removed = set(table.loc[table["passes"] & table["removable"], "group"])
    units = pd.concat([kept.assign(group=group, removed=group in removed) for group, kept in stable.items()],
                      ignore_index=True)
    return table, rates, units


def remove_units(expert_df: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """The expert rows without those of the given units."""
    listed = pd.MultiIndex.from_frame(units[UNIT])
    return expert_df[~pd.MultiIndex.from_frame(expert_df[UNIT]).isin(listed)]


def unit_table(expert_df: pd.DataFrame) -> pd.DataFrame:
    """Every unit of the expert sets, in order of layer and unit, with the number of sets that hold it."""
    return expert_df.groupby(UNIT, observed=True)["concept"].nunique().rename("n_concepts").reset_index()


def sharing_bin(n_concepts: np.ndarray) -> np.ndarray:
    """The bin of a unit by the number of sets that hold it: 1, 2, 3 to 4, 5 to 8, 9 or more."""
    return np.digitize(n_concepts, SHARING_EDGES)


def _positions(table: pd.DataFrame, units: pd.DataFrame) -> np.ndarray:
    """The rows of the unit table that hold the given units, those in no expert set left out."""
    found = pd.MultiIndex.from_frame(table[UNIT]).get_indexer(pd.MultiIndex.from_frame(units[UNIT].drop_duplicates()))
    return np.sort(found[found >= 0])


def matched_random_removal(expert_df: pd.DataFrame, units: pd.DataFrame, draws: int = REMOVAL_DRAWS, seed: int = 0
                           ) -> np.ndarray:
    """Rows of unit_table drawn at random, (draws, n units), as many as the given units in every layer and sharing
    bin."""
    table = unit_table(expert_df)
    stratum = table["layer_idx"].to_numpy() * 10 + sharing_bin(table["n_concepts"].to_numpy())
    wanted, counts = np.unique(stratum[_positions(table, units)], return_counts=True)
    pools, rng = {s: np.flatnonzero(stratum == s) for s in wanted}, np.random.default_rng(seed)
    if not len(wanted):
        return np.empty((draws, 0), dtype=int)
    return np.array([np.concatenate([rng.choice(pools[s], n, replace=False) for s, n in zip(wanted, counts)])
                     for _ in range(draws)])


def _decoder_input(counts: np.ndarray, confounds: np.ndarray, rows: np.ndarray) -> tuple:
    """Study E's features of the given members, their block profiles with the confounds to regress out."""
    profiles, confounds = representation_features(counts, confounds, rows)
    return np.hstack([profiles, confounds]), "adjusted", confounds.shape[1]


@dataclasses.dataclass(frozen=True, eq=False)
class RemovalState:
    """Everything the main measures need, prepared once: the presence of every unit in every word's expert set."""
    items: list
    units: pd.DataFrame
    presence: sparse.csc_matrix
    shared: np.ndarray
    unit_blocks: sparse.csr_matrix
    meta: pd.DataFrame
    members: np.ndarray
    categories: np.ndarray
    rated: tuple
    ratings: np.ndarray
    rated_categories: np.ndarray
    rated_text: np.ndarray
    names: np.ndarray
    typicality: np.ndarray
    confounds: np.ndarray
    decoded: np.ndarray
    labels: np.ndarray

    def positions(self, units: pd.DataFrame) -> np.ndarray:
        """The columns of the given units."""
        return _positions(self.units, units)

    def block_counts(self, removed: np.ndarray) -> np.ndarray:
        """Each member's expert units per block without the removed ones."""
        kept = np.ones(len(self.units))
        kept[removed] = 0
        return (self.presence[self.members] @ sparse.diags(kept) @ self.unit_blocks).toarray()

    def profile_features(self, removed: np.ndarray) -> tuple | None:
        """The decoder's input, block profiles and their confounds, None when a member has no unit left."""
        counts = self.block_counts(removed)
        if (counts[self.decoded].sum(axis=1) == 0).any():
            return None
        return _decoder_input(counts, self.confounds, self.decoded)


def removal_state(expert_df: pd.DataFrame, concept_metadata: pd.DataFrame, ratings: pd.DataFrame, tokens: pd.DataFrame,
                  frequency_column: str | None, text: pd.DataFrame) -> RemovalState:
    """The prepared state of one run: words in the order of Study C, the members among them in that of Study E, whose
    folds depend on it, their expert units, the rated pairs with their text similarity, the category name and the
    typicality of every member, and the confounds."""
    present = set(expert_df["concept"])
    meta = concept_metadata.assign(row=range(len(concept_metadata))).sort_values(["abstraction_level", "concept"])
    meta = meta[meta["concept"].isin(present)].reset_index(drop=True)
    items, units = meta["concept"].tolist(), unit_table(expert_df[expert_df["concept"].isin(meta["concept"])])
    index = pd.Index(items)
    columns = pd.MultiIndex.from_frame(units[UNIT]).get_indexer(pd.MultiIndex.from_frame(expert_df[UNIT]))
    rows = index.get_indexer(expert_df["concept"])
    known = (rows >= 0) & (columns >= 0)
    presence = sparse.csc_matrix((np.ones(known.sum()), (rows[known], columns[known])), shape=(len(items), len(units)))
    presence.data[:] = 1
    blocks, n_blocks = block_coordinates(expert_df)
    block_of = dict(zip(expert_df["layer_idx"], blocks))
    unit_block = units["layer_idx"].map(block_of).to_numpy()
    unit_blocks = sparse.csr_matrix(
        (np.ones(len(units)), (np.arange(len(units)), unit_block)), shape=(len(units), n_blocks)
    )
    members = np.flatnonzero((meta["abstraction_level"] == 2) & meta["category"].notna())
    members = members[np.argsort(meta["row"].to_numpy()[members])]
    member_rows = meta.iloc[members].reset_index(drop=True)
    confounds, _ = concept_confounds(member_rows, tokens, frequency_column)
    sizes = np.asarray(presence.sum(axis=1)).ravel()[members]
    decoded = np.flatnonzero((sizes >= MIN_PROFILE_EXPERTS) & np.isfinite(confounds).all(axis=1))
    a, b = index.get_indexer(ratings["concept_a"]), index.get_indexer(ratings["concept_b"])
    both = (a >= 0) & (b >= 0)
    labels = pd.Categorical(member_rows["category"]).codes.astype(int)[decoded]
    return RemovalState(items, units, presence, (presence @ presence.T).toarray(), unit_blocks, meta, members,
                        member_rows["category"].to_numpy(), (a[both], b[both]), ratings["mean_rating"].to_numpy()[both],
                        ratings["category"].to_numpy()[both],
                        text.to_numpy()[tuple(text.index.get_indexer(ratings[c][both]) for c in RATED)],
                        index.get_indexer(member_rows["category"]),
                        member_rows["human_typicality"].to_numpy(dtype=float),
                        confounds, decoded, labels)


def _jaccard_without(state: RemovalState, removed: np.ndarray) -> np.ndarray:
    """The Jaccard index of every two words once the removed columns are gone."""
    gone = state.presence[:, removed]
    shared = state.shared - (gone @ gone.T).toarray()
    sizes = np.diag(shared)
    union = sizes[:, None] + sizes[None, :] - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def removal_measures(state: RemovalState, removed: np.ndarray, measures: tuple = MAIN_MEASURES) -> dict:
    """The requested measures of the expert sets without the removed columns of the unit table."""
    jaccard, values = _jaccard_without(state, removed), {}
    if "category_auc" in measures:
        rows, cols = np.triu_indices(len(state.members), k=1)
        same = state.categories[rows] == state.categories[cols]
        ranks = stats.rankdata(jaccard[np.ix_(state.members, state.members)][rows, cols])
        n1, n0 = same.sum(), (~same).sum()
        values["category_auc"] = float((ranks[same].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    if "human_rho" in measures:
        values["human_rho"] = correlation(jaccard[state.rated], state.ratings, groups=state.rated_categories)
    if "human_rho_given_text" in measures:
        values["human_rho_given_text"] = correlation(jaccard[state.rated], state.ratings, [state.rated_text],
                                                     state.rated_categories)
    if "typicality_rho" in measures:
        values["typicality_rho"] = correlation(jaccard[state.members, state.names], state.typicality,
                                               groups=state.categories)
    if "decoding_accuracy" in measures:
        features = state.profile_features(removed)
        values["decoding_accuracy"] = (float(decode(features, state.labels, range(DECODING_REPEATS))["pooled"].mean())
                                       if features else np.nan)
    return values


def two_sided_p(observed: float, null: np.ndarray) -> float:
    """Twice the smaller tail of the observed value among the random ones, itself counted, at most 1."""
    if not np.isfinite(observed) or not np.isfinite(null).all():
        return np.nan
    tails = (null >= observed - 1e-12).sum(), (null <= observed + 1e-12).sum()
    return min(1.0, 2 * (1 + min(tails)) / (1 + len(null)))


def removal_test(state: RemovalState, units: pd.DataFrame, draws: int = REMOVAL_DRAWS, seed: int = 0,
                 measures: tuple = MAIN_MEASURES, jobs: int = REMOVAL_JOBS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each measure before and after the removal of the units, against removals of as many random units matched on layer
    and sharing bin, with the two-sided p, and the values of every random removal. random_same_units is the share of the
    random units that are the given ones, near 1 where hardly any other unit matches and the test cannot detect a
    change.
    """
    chosen = state.positions(units)
    held = pd.DataFrame(
        {
            "concept": state.presence.indices,
            **{column: np.repeat(state.units[column].to_numpy(), np.diff(state.presence.indptr)) for column in UNIT},
        }
    )
    random_sets = matched_random_removal(held, units, draws, seed)
    before, after = (removal_measures(state, removed, measures) for removed in (chosen[:0], chosen))
    null = pd.DataFrame(
        Parallel(n_jobs=jobs)(delayed(removal_measures)(state, removed, measures) for removed in random_sets)
    )
    same = float(np.isin(random_sets, chosen).mean()) if random_sets.size else np.nan
    rows = [
        {
            "measure": measure,
            "n_units": len(chosen),
            "random_same_units": same,
            "intact": before[measure],
            "removed": after[measure],
            "change": after[measure] - before[measure],
            "random_mean": null[measure].mean(),
            "random_low": null[measure].quantile(0.025),
            "random_high": null[measure].quantile(0.975),
            "p": two_sided_p(after[measure], null[measure].to_numpy()),
        }
        for measure in measures
    ]
    return pd.DataFrame(rows), null.rename_axis("draw").reset_index()


def written_form_gate(stability: dict, removal: dict) -> tuple[pd.DataFrame, bool]:
    """The gate over both models: a removable group with stable units, and a measure changed by their removal at a p
    Holm-corrected over the main measures of the two models."""
    table = pd.concat([tests.assign(model=model) for model, tests in removal.items()], ignore_index=True)
    table["p_holm"] = holm(table["p"])
    stable = any((groups["passes"] & groups["removable"]).any() for groups in stability.values())
    return table, bool(stable and (table["p_holm"] < ALPHA).any())


def _opening_groups(tokens: pd.DataFrame, members, groups: list) -> dict:
    """The members split into tokens whose first token has one of the groups, with that group."""
    of_token = {group.split("_")[1]: group for group in groups}
    pieces = tokens.loc[tokens["n_tokens"] > 1, "first_piece"].str.replace("Ġ", "").str.strip()
    opened = pieces.map(of_token).dropna()
    return opened[opened.index.isin(members)].to_dict()


def _tested_forms(stability: pd.DataFrame) -> list:
    """The letters and prefixes that pass, those that are never removed included."""
    return stability.loc[stability["kind"].isin(["letter", "prefix"]) & stability["passes"], "group"].tolist()


def single_form_removal(state: RemovalState, stability: pd.DataFrame, units: pd.DataFrame, tokens: pd.DataFrame
                        ) -> pd.DataFrame:
    """The change of the category AUC and of the agreement with the ratings when the units of one letter or prefix
    are removed alone, and how many members open with it."""
    names, measures = _tested_forms(stability), ("category_auc", "human_rho")
    opened = pd.Series(_opening_groups(tokens, state.meta["concept"].iloc[state.members], names)).value_counts()
    intact, rows = removal_measures(state, np.array([], dtype=int), measures), []
    for name in names:
        chosen = state.positions(units[units["group"] == name])
        after = removal_measures(state, chosen, measures)
        rows.append({"group": name, "n_units": len(chosen), "members_opening_with_it": int(opened.get(name, 0)),
                     **{f"{m}_change": after[m] - intact[m] for m in measures}})
    return pd.DataFrame(rows)


def _same_token_rows(expert_df: pd.DataFrame, members: pd.DataFrame, tokens: pd.DataFrame, label: str) -> pd.DataFrame:
    """Study D's overlap of the pairs opening with one token, under a label."""
    return shared_unit_depth(expert_df, members, tokens)[2].assign(expert_sets=label)


def run_units_and_removal(expert_df: pd.DataFrame, concept_metadata: pd.DataFrame, out_dir, probe_dir, model: str,
                          ap: float, layer_mapping: pd.DataFrame, architecture: str, frequency_corpus: str,
                          sentences_dir, draws: int = REMOVAL_DRAWS) -> None:
    """Section 6.1: find the units of every written form and test their deletion from the expert sets."""
    probe = load_experts_data(probe_dir, model, ap) if probe_dir and probe_dir.exists() else pd.DataFrame()
    if probe.empty:
        log.warning(f"  Skipping section 6.1: no probe units in {probe_dir}, run scripts/run_expertise_pipeline.py on "
                    f"the form_probe dataset first.")
        return
    layers = layer_mapping.set_index("layer")["layer_idx"].astype(int)
    one = pd.read_csv(next((probe_dir / model).glob("**/expertise/expertise.csv")), usecols=["layer"])
    layer_sizes = one["layer"].map(layers).value_counts().sort_index()
    probe["layer_idx"] = probe["layer"].map(layers)
    stability, rates, units = form_unit_stability(probe, layer_sizes, block_coordinates(expert_df)[1], tau=ap)
    save_dataframe(stability, out_dir / "form_unit_stability.csv")
    save_dataframe(rates.rename_axis("discovery").reset_index(), out_dir / "form_unit_confirmation_rates.csv")
    save_dataframe(units, out_dir / "stable_form_units.csv")
    removed = units.loc[units["removed"], UNIT].drop_duplicates()
    log.info(f"    {int(stability['passes'].sum())} of {len(stability)} groups pass, {len(removed)} units to remove")

    tokens = load_concept_tokens(architecture)
    state = removal_state(
        expert_df, concept_metadata, load_human_similarity(), tokens, FREQUENCY_CORPORA[frequency_corpus][0],
        text_similarity_frame(sentences_dir, concept_metadata["concept"])
    )
    if state.positions(removed).size == 0:
        log.warning("    No unit of the expert sets to remove, the removal test is empty.")
        save_dataframe(
            pd.DataFrame({"measure": MAIN_MEASURES, "n_units": 0, "p": np.nan}), out_dir / "removal_test.csv"
        )
        return
    tests, null = removal_test(state, removed, draws)
    save_dataframe(tests, out_dir / "removal_test.csv")
    save_dataframe(null, out_dir / "removal_random_draws.csv")
    save_dataframe(single_form_removal(state, stability, units, tokens), out_dir / "single_form_removal.csv")
    members = concept_metadata[(concept_metadata["abstraction_level"] == 2) & concept_metadata["category"].notna()]
    members = members[members["concept"].isin(expert_df["concept"])]
    save_dataframe(
        pd.concat(
            [
                _same_token_rows(expert_df, members, tokens, "intact"),
                _same_token_rows(remove_units(expert_df, removed), members, tokens, "form units removed"),
            ]
        ),
        out_dir / "same_token_after_removal.csv",
    )
    log.info(
        "    "
        + ", ".join(
            f"{row.measure} {row.intact:.3f} to {row.removed:.3f} (p {row.p:.3f})" for row in tests.itertuples()
        )
    )


# ---------------------------------------------------------------------------------------------------------------------
# Sections 6.2 to 6.4: the units inside the model
# ---------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class FormStudy:
    """What sections 6.2 to 6.4 share: the model's layers and units, the words, and the units of every written form.
    Units are numbered in one long vector, layer after layer."""
    architecture: str
    layer_names: list
    layer_sizes: np.ndarray
    responses: tuple
    sentences_dir: pathlib.Path
    members: pd.DataFrame
    tokens: pd.DataFrame
    stability: pd.DataFrame
    form_units: pd.DataFrame
    tau: float
    text: pd.DataFrame
    frequency_column: str

    @functools.cached_property
    def start(self) -> np.ndarray:
        """The first unit of every layer, and the number of units at the end."""
        return np.concatenate([[0], np.cumsum(self.layer_sizes)]).astype(int)

    @functools.cached_property
    def unit_layer(self) -> np.ndarray:
        """The layer of every unit, from 0."""
        return np.repeat(np.arange(len(self.layer_sizes)), self.layer_sizes)

    def positions(self, layer_idx, unit) -> np.ndarray:
        """The number of each unit, given its layer from 1 and its index in the layer."""
        return self.start[np.asarray(layer_idx, dtype=int) - 1] + np.asarray(unit, dtype=int)

    def units_of(self, rows=slice(None)) -> np.ndarray:
        """The written-form units of the given rows of the table, each once."""
        table = self.form_units.loc[rows]
        return np.unique(self.positions(table["layer_idx"], table["unit"]))

    def scores(self, concept: str) -> pd.DataFrame:
        """The stored AP and median response of every unit for a concept, with its number."""
        table = load_unit_scores(*self.responses, concept)
        number = {name: k + 1 for k, name in enumerate(self.layer_names)}
        layer = table["layer"].str.replace(":0", "", regex=False).map(number)
        return table.assign(position=self.positions(layer, table["unit"]))

    def read(self, reader, concept: str, **options) -> dict:
        """The AP of every unit on a concept's own sentences, read by the model under the given options."""
        return reader.read(*load_labeled_sentences(self.sentences_dir, concept), **options)

    def open_model(self):
        """The model on its device, once it is shown to give the stored AP of the first member."""
        from core.model_interventions import ModelReader
        reader, concept = ModelReader(TOKENIZERS[self.architecture], self.layer_names), self.members.index[0]
        if reader.device == "cpu":
            log.warning("    No GPU, sections 6.2 to 6.4 take days on the CPU")
        assert (reader.sizes == self.layer_sizes).all(), "the layers differ from those of the stored responses"
        stored = self.scores(concept)
        gap = np.abs(self.read(reader, concept)["ap"][stored["position"]] - stored["ap"])
        assert np.quantile(gap, 0.999) < 0.005, f"the stored AP of {concept} do not come back"
        return reader


# --- 6.2 The main study again, with the units switched off inside the model ------------------------------------------


def _draw_by_sharing(rng, wanted: np.ndarray, pool: np.ndarray, sharing: np.ndarray) -> np.ndarray:
    """At most as many units of the pool as wanted, at the same sharing level, then in any expert set, then any."""
    taken = np.concatenate([rng.choice(p, min(len(p), (sharing[wanted] == b).sum()), replace=False)
                            for b in range(len(SHARING_EDGES) + 1) for p in [pool[sharing[pool] == b]]])
    for others in (pool[sharing[pool] >= 0], pool):
        others = np.setdiff1d(others, taken)
        taken = np.concatenate([taken, rng.choice(others, min(len(others), len(wanted) - len(taken)), replace=False)])
    return taken.astype(int)


def switched_off_units(study: FormStudy, intact: dict, share: float = SWITCHED_OFF_SHARE) -> tuple[dict, pd.DataFrame]:
    """The removable written-form units of the expert sets, or a random share of them, and random sets of as many units
    without any written form, matched on layer and sharing. What a layer cannot offer comes from the nearest layers of
    the same type. Also one row per set that describes the match."""
    unit_layer, n_types = study.unit_layer, len(LAYER_ARCHITECTURES[study.architecture]["sublayers"])
    held = np.bincount(np.concatenate(list(intact.values())), minlength=len(unit_layer))
    any_form = study.units_of()
    own = np.intersect1d(study.units_of(study.form_units["removed"]), np.flatnonzero(held))
    own = np.sort(np.random.default_rng(99).choice(own, round(share * len(own)), replace=False))
    sharing = np.where(held > 0, sharing_bin(held), -1)
    sets, moved = {"written_form": own}, {"written_form": 0}
    for seed in range(MODEL_DRAWS):
        rng, free, short, picks = np.random.default_rng(seed), np.ones(len(unit_layer), bool), {}, []
        free[any_form] = False
        for layer in np.unique(unit_layer[own]):
            wanted = own[unit_layer[own] == layer]
            taken = _draw_by_sharing(rng, wanted, np.flatnonzero(free & (unit_layer == layer)), sharing)
            free[taken] = False
            picks.append(taken)
            short[layer] = len(wanted) - len(taken)
        for layer, missing in short.items():
            same_type = range(layer % n_types, unit_layer[-1] + 1, n_types)
            for other in sorted(same_type, key=lambda k: abs(k - layer)):
                pool = np.flatnonzero(free & (unit_layer == other) & (sharing >= 0)) if missing else np.empty(0, int)
                taken = rng.permutation(pool)[:missing]
                free[taken] = False
                picks.append(taken)
                missing -= len(taken)
            assert missing == 0, f"not enough random units near layer {layer + 1}"
        sets[f"random_{seed}"], moved[f"random_{seed}"] = np.sort(np.concatenate(picks)), sum(short.values())
    rows = [{"condition": name, "units_off": len(units), "share_of_model": len(units) / len(unit_layer),
             "in_expert_sets": (held[units] > 0).mean(), "mean_sets_per_unit": held[units].mean(),
             "written_form": np.isin(units, any_form).mean(), "from_another_layer": moved[name] / len(units)}
            for name, units in sets.items()]
    return sets, pd.DataFrame(rows)


def _find_expert_sets(study: FormStudy, reader, folder: pathlib.Path, words: list, off=None, values=None) -> None:
    """The expert units of every word with the units off held at values on every token but the first, one file per word,
    so that a stopped run continues. The intact model also gives the average of every unit on every tenth word."""
    folder.mkdir(parents=True, exist_ok=True)
    left = [w for w in words if not (folder / f"{w}.npz").exists()]
    begin, sampled = time.time(), set(words[::AVERAGE_EVERY])
    for done, word in enumerate(left):
        means = word in sampled if off is None else done == 0
        found = study.read(reader, word, off=off, values=values, keep_first=True, means=means)
        units = np.flatnonzero(found["ap"] >= study.tau)
        if off is not None:
            units = np.setdiff1d(units, off)
            assert not means or np.allclose(found["mean"][off], values[off], rtol=1e-3, atol=1e-4), "units not off"
        extra = {"mean": found["mean"]} if off is None and means else {}
        np.savez_compressed(folder / "partial.tmp.npz", units=units.astype(np.int32), ap=found["ap"][units],
                            loss=found["loss"], **extra)
        os.replace(folder / "partial.tmp.npz", folder / f"{word}.npz")
        if done in (0, 4) or (done + 1) % 25 == 0:
            pace = (time.time() - begin) / (done + 1)
            log.info(f"      {folder.name}: {done + 1} of {len(left)} words, {pace * (len(left) - done - 1) / 60:.0f} "
                     f"min left here")


def _load_expert_sets(folder: pathlib.Path, words: list) -> tuple[dict, pd.Series]:
    """The expert units of every word under one condition, and the loss on its negative sentences."""
    files = {word: np.load(folder / f"{word}.npz") for word in words}
    return {w: f["units"] for w, f in files.items()}, pd.Series({w: float(f["loss"]) for w, f in files.items()})


def _average_units(folder: pathlib.Path, words: list) -> np.ndarray:
    """The average of every unit over the sampled words of the intact model, one value for the whole run."""
    return np.mean([np.load(folder / f"{word}.npz")["mean"] for word in words[::AVERAGE_EVERY]], axis=0)


def _jaccard_of(sets: dict, words: list, n_units: int) -> np.ndarray:
    """The Jaccard index of every two words."""
    rows = np.repeat(np.arange(len(words)), [len(sets[w]) for w in words])
    presence = sparse.csr_matrix((np.ones(len(rows)), (rows, np.concatenate([sets[w] for w in words]))),
                                 (len(words), n_units))
    shared = (presence @ presence.T).toarray()
    sizes = np.diag(shared)
    return shared / np.maximum(sizes[:, None] + sizes[None, :] - shared, 1)


class WordBootstrap:
    """The main measures that rest on the Jaccard index, observed and for members drawn again within categories. The
    matrices they read hold the members first, then the category names (self.items)."""

    def __init__(self, members: pd.DataFrame, text: pd.DataFrame, draws: int = WORD_DRAWS, seed: int = 0):
        self.words = sorted(members.index)
        category = members.loc[self.words, "category"].to_numpy()
        names, self.category = np.unique(category, return_inverse=True)
        self.items, self.name = [*self.words, *names], len(self.words) + self.category
        self.typicality = members.loc[self.words, "human_typicality"].to_numpy(dtype=float)
        self.a, self.b = np.triu_indices(len(self.words), 1)
        self.same = category[self.a] == category[self.b]
        index, rated = pd.Index(self.words), load_human_similarity()
        a, b = index.get_indexer(rated["concept_a"]), index.get_indexer(rated["concept_b"])
        both = (a >= 0) & (b >= 0)
        self.rated, self.rating = (a[both], b[both]), rated["mean_rating"].to_numpy()[both]
        self.rated_category = rated["category"].to_numpy()[both]
        self.text = text.to_numpy()[tuple(text.index.get_indexer(rated[c][both]) for c in RATED)]
        rng, self.counts = np.random.default_rng(seed), np.ones((draws + 1, len(self.words)))
        for name in np.unique(category):
            rows = np.flatnonzero(category == name)
            self.counts[1:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), draws)

    def category_auc(self, jaccard: np.ndarray) -> np.ndarray:
        """Probability that a same-category pair overlaps more than another pair, observed first, then every draw."""
        value = jaccard[self.a, self.b]
        order = np.argsort(value, kind="stable")
        a, b, same = self.a[order], self.b[order], self.same[order]
        first, result = np.flatnonzero(np.r_[True, np.diff(value[order]) > 0]), np.empty(len(self.counts))
        for k, count in enumerate(self.counts):
            weight = count[a] * count[b]
            within, between = (np.add.reduceat(weight * side, first) for side in (same, ~same))
            result[k] = (within * (np.cumsum(between) - between / 2)).sum() / (within.sum() * between.sum())
        return result

    def human_rho(self, jaccard: np.ndarray, given_text: bool = False) -> np.ndarray:
        """Spearman's rho with the ratings within categories, weighted by their pairs, in the same order, partial on
        the text similarity if asked."""
        total, (a, b) = 0, self.rated
        for name in np.unique(self.rated_category):
            rows = np.flatnonzero(self.rated_category == name)
            weights = self.counts[:, a[rows]] * self.counts[:, b[rows]]
            value, rating, text = jaccard[a[rows], b[rows]], self.rating[rows], self.text[rows]
            rho = weighted_spearman(value, rating, weights)
            if given_text:
                x, y = weighted_spearman(value, text, weights), weighted_spearman(rating, text, weights)
                rho = (rho - x * y) / np.sqrt((1 - x ** 2) * (1 - y ** 2))
            total = total + len(rows) * rho
        return total / len(self.rating)

    def typicality_rho(self, jaccard: np.ndarray) -> np.ndarray:
        """Spearman's rho of typicality with the overlap of member and category name, weighted by the members."""
        value, total = jaccard[np.arange(len(self.words)), self.name], 0
        for code in np.unique(self.category):
            rows = np.flatnonzero(self.category == code)
            total = total + len(rows) * weighted_spearman(value[rows], self.typicality[rows], self.counts[:, rows])
        return total / len(self.words)

    def measures(self, jaccard: np.ndarray) -> dict:
        """All of them by name."""
        return {"category_auc": self.category_auc(jaccard), "human_rho": self.human_rho(jaccard),
                "human_rho_given_text": self.human_rho(jaccard, given_text=True),
                "typicality_rho": self.typicality_rho(jaccard)}


def bootstrap_row(draws: np.ndarray) -> dict:
    """A difference, observed first and then per draw, with its 95% interval and its two-sided p."""
    low, high = np.nanpercentile(draws[1:], [2.5, 97.5])
    tail = min((draws[1:] <= 0).sum(), (draws[1:] >= 0).sum())
    return {"difference": draws[0], "low": low, "high": high, "p": min(1.0, 2 * (1 + tail) / len(draws))}


def fold_row(differences: np.ndarray) -> dict:
    """A mean difference of accuracies over the test folds of the repeated splits, with the 95% interval and the p of
    Nadeau and Bengio's corrected t, which Study E uses."""
    values, ratio = np.ravel(differences), 1 / (DECODING_FOLDS - 1)
    half = stats.t.ppf(0.975, len(values) - 1) * np.sqrt(values.var(ddof=1) * (1 / len(values) + ratio))
    p = corrected_resampled_t(values, ratio)[1]
    return {"difference": values.mean(), "low": values.mean() - half, "high": values.mean() + half,
            "p": p if np.isfinite(p) else 1.0}


def decode_conditions(study: FormStudy, found: dict) -> tuple[dict, int]:
    """Study E's decoder on the depth profiles of every condition, on the members that keep enough units in all of
    them and on the same folds, and the number of these members."""
    n_types, n_blocks = (len(LAYER_ARCHITECTURES[study.architecture]["sublayers"]),
                         LAYER_ARCHITECTURES[study.architecture]["n_blocks"])
    block, members = study.unit_layer // n_types, study.members.reset_index()
    confounds, _ = concept_confounds(members, study.tokens, study.frequency_column)
    counts = {name: np.array([np.bincount(block[experts[w]], minlength=n_blocks) for w in members["concept"]], float)
              for name, experts in found.items()}
    kept = np.all([table.sum(axis=1) >= MIN_PROFILE_EXPERTS for table in counts.values()], axis=0)
    rows = np.flatnonzero(kept & np.isfinite(confounds).all(axis=1))
    labels = pd.Categorical(members["category"]).codes.astype(int)[rows]
    results = Parallel(REMOVAL_JOBS)(delayed(decode)(_decoder_input(table, confounds, rows), labels,
                                                     range(DECODING_REPEATS)) for table in counts.values())
    return dict(zip(counts, results)), len(rows)


def switched_off_tables(study: FormStudy, folder: pathlib.Path, words: list, sets: dict, conditions: dict
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The measures of the expert sets found with the units switched off, and of the intact ones without the same units
    (deleted), and the tests. The main test compares the change inside the network, switched off minus deleted, of the
    written-form units with the mean of the random sets."""
    pairs, found, loss = WordBootstrap(study.members, study.text), {}, {}
    found["intact"], loss["intact"] = _load_expert_sets(folder / "intact", words)
    for name, units in sets.items():
        found[name], loss[name] = _load_expert_sets(folder / conditions[name], words)
        assert not any(np.isin(experts, units).any() for experts in found[name].values()), f"stale files, {name}"
        found[f"deleted_{name}"] = {w: np.setdiff1d(experts, units) for w, experts in found["intact"].items()}
    rows, draws, (decoded, n_decoded) = [], {}, decode_conditions(study, found)
    for name, experts in found.items():
        jaccard = _jaccard_of(experts, pairs.items, len(study.unit_layer))
        draws[name] = pairs.measures(jaccard)
        value = 100 * jaccard[pairs.a, pairs.b]
        kept = (np.mean([np.isin(found[f"deleted_{name}"][w], experts[w]).mean() for w in pairs.words])
                if name in sets else np.nan)
        rows.append({"sets": name, "experts_per_word": np.mean([len(experts[w]) for w in pairs.words]),
                     "jaccard_same_category": value[pairs.same].mean(),
                     "jaccard_other_category": value[~pairs.same].mean(),
                     **{measure: values[0] for measure, values in draws[name].items()},
                     "decoding_accuracy": decoded[name]["pooled"].mean(), "members_decoded": n_decoded,
                     "other_experts_kept": kept,
                     "loss_added": (loss[name] - loss["intact"]).mean() if name in loss else np.nan})
        draws[name]["decoding_accuracy"] = decoded[name]["per_fold"]
    tests, randoms = [], [name for name in sets if name.startswith("random")]
    for measure in MAIN_MEASURES:
        intact, form, listed = (draws[name][measure] for name in ("intact", "written_form", "deleted_written_form"))
        chance, chance_listed = (np.mean([draws[f"{prefix}{name}"][measure] for name in randoms], axis=0)
                                 for prefix in ("", "deleted_"))
        compared = {"inside the network, written-form minus random": (form - listed) - (chance - chance_listed),
                    "whole change, written-form minus random": form - chance,
                    "written-form minus intact": form - intact, "random minus intact": chance - intact}
        kept = (chance[0] - 0.5) / (intact[0] - 0.5) if measure == "category_auc" else np.nan
        test = fold_row if measure == "decoding_accuracy" else bootstrap_row
        tests += [{"measure": measure, "comparison": name, **test(d), "main_test": number == 0,
                   "random_keep_of_auc": kept} for number, (name, d) in enumerate(compared.items())]
    return pd.DataFrame(rows), pd.DataFrame(tests)


def switch_off_damage(study: FormStudy, reader, words: list, sets: dict, average: np.ndarray) -> pd.DataFrame:
    """The next-token loss that three ways of switching the units off add on 192 negative sentences, the measure on
    which the way was chosen before any result was seen."""
    sample = np.random.default_rng(0).choice(words, DAMAGE_WORDS, replace=False)
    sentences = [s for w in sample for s in load_labeled_sentences(study.sentences_dir, w)[0][:DAMAGE_SENTENCES]]
    labels, ways = np.zeros(len(sentences), int), {"zero": (np.zeros_like(average), False), "average": (average, False),
                                                   "average, first token left alone": (average, True)}
    intact = reader.read(sentences, labels)["loss"]
    return pd.DataFrame([{"held_at": way, "units": name, "loss_intact": intact, "loss_added": reader.read(
        sentences, labels, off=sets[name], values=values, keep_first=keep)["loss"] - intact}
        for way, (values, keep) in ways.items() for name in ("written_form", "random_0")])


def run_switched_off(study: FormStudy, folder: pathlib.Path, deleted: pd.DataFrame, share: float = SWITCHED_OFF_SHARE
                     ) -> None:
    """Section 6.2: every expert set found again with the written-form units, or random ones, switched off."""
    stored, words = folder / "expert_sets", sorted(p.stem for p in (study.sentences_dir / "custom").glob("*.json"))
    conditions = {name: name if share == 1 else f"{name}_share_{share:g}" for name in OFF_CONDITIONS}
    complete = all((stored / part / f"{w}.npz").exists() for part in ("intact", *conditions.values()) for w in words)
    reader = None if complete and (folder / "damage.csv").exists() else study.open_model()
    if reader:
        _find_expert_sets(study, reader, stored / "intact", words)
    sets, chosen = switched_off_units(study, _load_expert_sets(stored / "intact", words)[0], share)
    if reader:
        average = _average_units(stored / "intact", words)
        save_dataframe(switch_off_damage(study, reader, words, sets, average), folder / "damage.csv")
        for name, units in sets.items():
            _find_expert_sets(study, reader, stored / conditions[name], words, units, average)
    measures, tests = switched_off_tables(study, stored, words, sets, conditions)
    expected = deleted.set_index("measure")
    for row, column in (("intact", "intact"), *([("deleted_written_form", "removed")] if share == 1 else [])):
        for measure in MAIN_MEASURES:
            gap = measures.set_index("sets").loc[row, measure] - expected.loc[measure, column]
            assert abs(gap) < 0.01, f"{measure} {row} differs from section 6.1 by {gap:.4f}"
    for name, table in (("units_off", chosen), ("measures", measures), ("tests", tests)):
        save_dataframe(table, folder / f"{name}.csv")
    kept = tests["random_keep_of_auc"].iloc[0]
    log.info("    6.2 switched off: " + ", ".join(
        f"{t.measure} {t.difference:+.3f} [{t.low:.3f}, {t.high:.3f}] p {t.p:.3f}"
        for t in tests[tests["main_test"]].itertuples()))
    if kept < 0.5:
        log.warning(f"    The random units leave {kept:.0%} of the AUC above chance. The rule fixed before the run "
                    f"asks for half of the units, SWITCHED_OFF_SHARE = 0.5")


# --- 6.3 Check 1: does the model use the units of a form to read that form ------------------------------------------


def held_out_text(study: FormStudy, tokenizer) -> pd.DataFrame:
    """Sentences of the main dataset with a word that opens with a group's token and is no probe word, a row per
    sentence and group, with the tokens first to stop of the rest of the word. A few sentences per word, spread over as
    many words as possible, groups with too few words left out."""
    used = set(pd.read_csv(ASSETS_DIR / f"form_probe_{study.architecture}" / "probe_words.csv")["word"].str.lower())
    openings = {}
    for group in _tested_forms(study.stability):
        ids = tokenizer.encode(" " + group.split("_")[1])
        assert len(ids) == 1, f"{group} is not one token"
        openings[ids[0]] = group
    files = sorted((study.sentences_dir / "custom").glob("*.json"))
    pool = sorted({s for path in files for s in load_labeled_sentences(study.sentences_dir, path.stem)[0]})
    random.Random(0).shuffle(pool)
    encoded, counts, rows = tokenizer(pool, return_offsets_mapping=True), collections.Counter(), []
    for text, ids, spans in zip(pool, encoded["input_ids"], encoded["offset_mapping"]):
        for k, token in enumerate(ids):
            if token not in openings or k == 0:
                continue
            start = spans[k][0] + (text[spans[k][0]] == " ")
            word = re.match(r"[a-z]+", text[start:])
            if not word or word.group() in used or text[start + word.end():start + word.end() + 1] in ("-", "'"):
                continue
            stop = next((j for j in range(k + 1, len(ids)) if spans[j][0] >= start + word.end()), len(ids))
            seen = openings[token], word.group()
            if stop == k + 1 or counts[seen] >= SENTENCES_PER_WORD:
                continue
            counts[seen] += 1
            rows.append({"group": seen[0], "word": seen[1], "text": text, "first": k + 1, "stop": stop})
    table = pd.DataFrame(rows)
    table["turn"] = table.groupby(["group", "word"]).cumcount()
    table = table.sort_values(["group", "turn"], kind="stable").groupby("group").head(SENTENCES_PER_GROUP)
    enough = table.groupby("group")["word"].transform("nunique") >= MIN_HELD_OUT_WORDS
    return table[enough].drop(columns="turn").reset_index(drop=True)


def _random_like(study: FormStudy, group: str, seed: int) -> np.ndarray:
    """Random units outside a group's own, as many per layer."""
    own = study.units_of(study.form_units["group"] == group)
    outside = np.setdiff1d(np.arange(study.start[-1]), own)
    rng = np.random.default_rng([seed, _tested_forms(study.stability).index(group)])
    return np.concatenate([rng.choice(outside[study.unit_layer[outside] == layer], n, replace=False)
                           for layer, n in zip(*np.unique(study.unit_layer[own], return_counts=True))])


def _by_group(table: pd.DataFrame, loss: np.ndarray) -> pd.Series:
    """The loss on the text of every group, each word weighing the same."""
    return table.assign(loss=loss).groupby(["group", "word"])["loss"].mean().groupby("group").mean()


def reading_matrix(study: FormStudy, reader, text: pd.DataFrame) -> pd.DataFrame:
    """The loss added on the text of every group when the units of each group are held at zero or at their average, and
    on its own text when random units are."""
    intact, rows = reader.word_loss(text, means=True), []
    held_at = {"zero": np.zeros_like(intact["mean"]), "average": intact["mean"]}
    for group in [g for g in _tested_forms(study.stability) if g in set(text["group"])]:
        here = (text["group"] == group).to_numpy()
        runs = {"own": (np.ones(len(text), bool), study.units_of(study.form_units["group"] == group)),
                **{f"random_{seed}": (here, _random_like(study, group, seed)) for seed in range(MODEL_DRAWS)}}
        for way, values in held_at.items():
            for name, (part, off) in runs.items():
                table = text[part].reset_index(drop=True)
                read = reader.word_loss(table, off, values)
                rows += [{"units_of": group, "set": name, "held_at": way, "measure": measure, "text_of": t,
                          "n_off": len(off), "loss_added": added} for measure in ("rest", "whole")
                         for t, added in _by_group(table, read[measure] - intact[measure][part]).items()]
        log.info(f"      {group}: {len(runs['own'][1])} units")
    return pd.DataFrame(rows)


def reading_words(study: FormStudy, reader) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The members that open with a group's token, read with their own token's units at zero, those of another group of
    the kind, or random ones: the share of the experts that no condition touches and that stay experts, and the Jaccard
    index of every two of these words, also with the units only deleted."""
    names, rows, experts = _tested_forms(study.stability), [], {}
    words, zero = _opening_groups(study.tokens, study.members.index, names), np.zeros(study.start[-1], np.float32)
    for number, (word, group) in enumerate(words.items()):
        intact = study.read(reader, word)
        base = np.flatnonzero(intact["ap"] >= study.tau)
        same_kind = [g for g in names if g != group and group_kind(g) == group_kind(group)]
        other = str(np.random.default_rng(number).choice(same_kind))
        conditions = {"own": study.units_of(study.form_units["group"] == group),
                      "other": study.units_of(study.form_units["group"] == other),
                      **{f"random_{seed}": _random_like(study, group, seed) for seed in range(MODEL_DRAWS)}}
        touched = np.unique(np.concatenate(list(conditions.values())))
        left, experts[word, "intact"] = np.setdiff1d(base, touched), base
        for name, off in conditions.items():
            read = study.read(reader, word, off=off, values=zero)
            now = np.flatnonzero(read["ap"] >= study.tau)
            experts[word, name], experts[word, f"deleted_{name}"] = np.setdiff1d(now, off), np.setdiff1d(base, off)
            rows.append({"word": word, "group": group, "other_group": other, "condition": name, "n_off": len(off),
                         "experts_left": len(left), "kept": np.isin(left, now).mean(),
                         "loss_added": read["loss"] - intact["loss"]})
    pairs = []
    for a, b in itertools.combinations(words, 2):
        for name in [n for w, n in experts if w == a]:
            shared = len(np.intersect1d(experts[a, name], experts[b, name]))
            union = len(experts[a, name]) + len(experts[b, name]) - shared
            pairs.append({"a": a, "b": b, "same_token": words[a] == words[b], "sets": name, "shared": shared,
                          "jaccard_pct": 100 * shared / max(union, 1)})
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def _without_draw(names: pd.Series) -> pd.Series:
    """Condition names without the number of the random draw."""
    return names.str.replace(r"_\d$", "", regex=True)


def reading_tests(matrix: pd.DataFrame, words: pd.DataFrame) -> pd.DataFrame:
    """The loss a group's own units add on its text against those of the other groups and against random units, over the
    groups, and the experts that stay experts, over the words. The main test is the rest of the word at zero against
    the other groups."""
    rows = []
    for way, measure in itertools.product(("zero", "average"), ("rest", "whole")):
        part = matrix[(matrix["held_at"] == way) & (matrix["measure"] == measure)]
        square = part[part["set"] == "own"].pivot(index="units_of", columns="text_of", values="loss_added")
        own = pd.Series(np.diag(square.loc[square.index, square.index]), square.index)
        others = (square[square.index].sum() - own) / (len(own) - 1)
        chance = part[part["set"] != "own"].groupby("units_of")["loss_added"].mean()[square.index]
        for name, control in (("other groups", others), ("random units", chance)):
            rows.append({"outcome": f"loss added, {'rest of the word' if measure == 'rest' else 'whole sentence'}",
                         "held_at": way, "control": name, "n": len(own), "own": own.mean(),
                         "control_mean": control.mean(), "own_higher_in": int((own > control).sum()),
                         "p": sign_flip_p(own - control),
                         "main_test": (way, measure, name) == ("zero", "rest", "other groups")})
    kept = words.assign(condition=_without_draw(words["condition"])).groupby(["word", "condition"])["kept"].mean()
    kept = kept.unstack()
    rows += [{"outcome": "other experts kept", "held_at": "zero", "control": name, "n": len(kept),
              "own": kept["own"].mean(), "control_mean": kept[column].mean(),
              "own_higher_in": int((kept["own"] > kept[column]).sum()), "p": sign_flip_p(kept["own"] - kept[column]),
              "main_test": False} for name, column in (("other groups", "other"), ("random units", "random"))]
    return pd.DataFrame(rows)


def run_reading_check(study: FormStudy, folder: pathlib.Path) -> None:
    """Section 6.3: the loss on the rest of a word without the units of its opening token."""
    files = {name: folder / f"{name}.csv" for name in ("held_out_text", "matrix", "words", "word_pairs")}
    if not all(path.exists() for path in files.values()):
        reader = study.open_model()
        text = held_out_text(study, reader.tokenizer)
        words, pairs = reading_words(study, reader)
        tables = {"held_out_text": text, "matrix": reading_matrix(study, reader, text), "words": words,
                  "word_pairs": pairs}
        for name, table in tables.items():
            save_dataframe(table, files[name])
    pairs = pd.read_csv(files["word_pairs"])
    overlap = pairs.assign(sets=_without_draw(pairs["sets"])).groupby(["sets", "same_token"])["jaccard_pct"]
    save_dataframe(overlap.agg(["mean", "size"]).reset_index(), folder / "word_pair_overlap.csv")
    tests = reading_tests(pd.read_csv(files["matrix"]), pd.read_csv(files["words"]))
    save_dataframe(tests, folder / "tests.csv")
    main = tests[tests["main_test"]].iloc[0]
    log.info(f"    6.3 reading: own units add {main.own:.2f} to the loss, other groups {main.control_mean:.2f}, "
             f"higher in {main.own_higher_in} of {main.n}, p {main.p:.5f}")


# --- 6.4 Check 2: do the units carry the topic of a word -------------------------------------------------------------


def steering_concepts(study: FormStudy) -> list:
    """Five members per category, up to two of them split into tokens, without homonyms and the trial word."""
    rng, chosen, n_tokens = np.random.default_rng(0), [], study.tokens["n_tokens"]
    members = study.members[~study.members.index.str.contains("__") & (study.members.index != TRIAL_CONCEPT)]
    for _, rows in members.groupby("category"):
        split = rng.permutation([c for c in rows.index if n_tokens[c] > 1])[:2].tolist()
        whole = rng.permutation([c for c in rows.index if n_tokens[c] == 1])
        chosen += split + whole[:CONCEPTS_PER_CATEGORY - len(split)].tolist()
    return chosen


def steering_rankings(study: FormStudy, concept: str, seed: int) -> dict:
    """The units of a concept, best AP first, with the value they are forced to: all of them, without the written-form
    units, without as many others of similar rank, and the written-form units alone. Where a window of ranks has too few
    others to skip, the rest is skipped in the next one."""
    table = study.scores(concept).sort_values("ap", ascending=False, kind="stable")
    table = table.head(8 * max(FORCED_UNITS[study.architecture])).reset_index(drop=True)
    table = table[["position", "ap", "on_p50"]].rename(columns={"on_p50": "value"})
    form = np.isin(table["position"], study.units_of(study.form_units["removed"]))
    rankings = {"full": table, "without_written_form": table[~form],
                "only_written_form": table[form & (table["ap"] >= study.tau)]}
    rng = np.random.default_rng(seed)
    for draw in range(SKIPPED_DRAWS):
        skipped, owed = np.zeros(len(table), bool), 0
        for begin in range(0, len(table), RANK_WINDOW):
            window = np.arange(begin, min(begin + RANK_WINDOW, len(table)))
            others = window[~form[window]]
            owed += int(form[window].sum())
            take = min(owed, len(others))
            skipped[rng.choice(others, take, replace=False)] = True
            owed -= take
        rankings[f"without_random_{draw + 1}"] = table[~skipped]
    return rankings


def _stem(word: str) -> str:
    """The word in lower case without a final s."""
    return re.sub(r"s$", "", word.lower())


def _drop_own_form(words, stem: str) -> list:
    """The first related words that are no form of the concept word."""
    return [w for w in words if stem[:5] not in w and w not in stem][:RELATED_WORDS]


def typical_words(study: FormStudy, concepts: list) -> dict:
    """The words most typical of each concept's own positive sentences by TF-IDF over the members, without its stem."""
    texts = load_positive_documents(str(study.sentences_dir), tuple(study.members.index))
    model = TfidfVectorizer(stop_words="english", sublinear_tf=True, token_pattern=r"[a-z]{3,}")
    weights, names, result = model.fit_transform(texts), None, {}
    names = model.get_feature_names_out()
    for concept in concepts:
        row = weights[study.members.index.get_loc(concept)].toarray().ravel()
        result[concept] = _drop_own_form(names[np.argsort(-row)], _stem(study.members["word"][concept]))
    return result


def listed_words(study: FormStudy, concepts: list) -> dict:
    """The words that people list for each concept, the most mentioned and least shared with other members first, for
    the concepts with at least five."""
    norms = load_feature_norms(study.members["word"].to_dict())
    n_concepts = norms["concept"].nunique()
    norms = norms[norms["feature"].str.fullmatch(r"[a-z]{3,}") & ~norms["feature"].isin(ENGLISH_STOP_WORDS)]
    rarity = np.log(n_concepts / norms.groupby("feature")["concept"].transform("nunique"))
    norms = norms.assign(score=norms["weight"] * rarity).sort_values("score", ascending=False)
    result = {c: _drop_own_form(norms.loc[norms["concept"] == c, "feature"], _stem(study.members["word"][c]))
              for c in concepts}
    return {c: words for c, words in result.items() if len(words) >= MIN_LISTED_WORDS}


def score_texts(study: FormStudy, texts: pd.DataFrame) -> pd.DataFrame:
    """Every text with whether it holds the word itself, a typical word, a listed word (NaN without a list), the share
    of repeated word pairs, and whether it is readable next to the unsteered texts of the same concept."""
    concepts = texts["concept"].unique().tolist()
    typical, listed = typical_words(study, concepts), listed_words(study, concepts)
    own = {c: re.compile(rf"\b{re.escape(_stem(study.members['word'][c]))}(s|es)?\b") for c in concepts}
    any_listed = {c: re.compile(r"\b(" + "|".join(words) + r")(s|es|d|ed|ing)?\b") for c, words in listed.items()}
    rows = []
    for concept, text in zip(texts["concept"], texts["text"].fillna("").str.lower()):
        tokens = text.split()
        rows.append({
            "word": float(bool(own[concept].search(text))),
            "related": float(any(w in typical[concept] for w in re.findall(r"[a-z]{3,}", text))),
            "listed": float(bool(any_listed[concept].search(text))) if concept in listed else np.nan,
            "repetition": 1 - len(set(zip(tokens, tokens[1:]))) / (len(tokens) - 1) if len(tokens) > 1 else np.nan})
    scored = texts[["concept", "set", "k", "opening", "text", "loss"]].reset_index(drop=True).join(pd.DataFrame(rows))
    limit = scored[scored["set"] == "none"].groupby("concept")["loss"].mean() + np.log(MAX_PERPLEXITY_RATIO)
    readable = (scored["loss"] < scored["concept"].map(limit)) & (scored["repetition"] <= MAX_REPETITION)
    return scored.assign(readable=readable.astype(float), related_and_readable=scored["related"] * readable)


def skipped_units(study: FormStudy, concepts: list) -> pd.DataFrame:
    """The units that each "without" set passes over before its k-th unit, the control as the mean of its draws."""
    rows = []
    for number, concept in enumerate(concepts):
        sets = steering_rankings(study, concept, number)
        rank = pd.Series(np.arange(1, len(sets["full"]) + 1), sets["full"]["position"])
        for k in FORCED_UNITS[study.architecture][:-1]:
            passed = {name: rank[table["position"].iloc[k - 1]] - k for name, table in sets.items()
                      if name.startswith("without")}
            rows.append({"concept": concept, "k": k, "written_form": passed.pop("without_written_form"),
                         "control": np.mean(list(passed.values()))})
    return pd.DataFrame(rows)


def steering_tests(scored: pd.DataFrame, skipped: pd.DataFrame) -> pd.DataFrame:
    """The texts without written-form units against those without as many others, averaged per concept over the numbers
    of units but the last, with the 95% interval of the difference and its p. Main tests are the word itself and the
    related words. The further checks take other related words, only readable texts, and the cells where the control
    passes over at least 80% as many units."""
    texts = scored.assign(set=_without_draw(scored["set"]))
    enough = skipped[skipped["control"] >= MATCHED_SKIPS * skipped["written_form"].clip(lower=1)]
    matched = pd.MultiIndex.from_frame(texts[["concept", "k"]]).isin(enough.set_index(["concept", "k"]).index)
    first, unsteered = texts["k"].isin(skipped["k"].unique()), texts[texts["set"] == "none"]
    outcomes = [("related", "related word", first, True), ("word", "the word itself", first, True),
                ("listed", "related word listed by people", first, False),
                ("related_and_readable", "related word in a readable text", first, False),
                ("related", "related word, matched skips", matched, False),
                ("word", "the word itself, matched skips", matched, False),
                ("loss", "loss", first, False), ("repetition", "repeated word pairs", first, False)]
    rows = []
    for column, outcome, part, main in outcomes:
        cells = texts[part].groupby(["set", "concept", "k"])[column].mean()
        mean = cells.groupby(["set", "concept"]).mean().unstack("set").dropna(subset=["without_random"])
        difference = mean["without_written_form"] - mean["without_random"]
        half = 1.96 * difference.std() / len(difference) ** 0.5
        rows.append({"outcome": outcome, "n_concepts": len(difference), "no_steering": unsteered[column].mean(),
                     **{name: mean[name].mean() for name in ("full", "without_written_form", "without_random")},
                     "difference": difference.mean(), "low": difference.mean() - half,
                     "high": difference.mean() + half, "higher_in": int((difference > 0).sum()),
                     "lower_in": int((difference < 0).sum()), "p": sign_flip_p(difference), "main_test": main})
    return pd.DataFrame(rows)


def steering_rates(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The outcomes of every set and number of forced units, over the concepts, and the median number at which the text
    of a concept breaks, its perplexity doubled or its repetition above the limit."""
    texts = scored.assign(set=_without_draw(scored["set"]))
    columns = ["word", "related", "listed", "related_and_readable", "loss", "repetition"]
    cells = texts.groupby(["set", "k", "concept"])[columns].mean()
    limit, rows = cells.loc[("none", 0), "loss"] + np.log(MAX_PERPLEXITY_RATIO), []
    for name in ("full", "without_written_form", "without_random"):
        wide = cells.loc[name].unstack("k")
        broken = wide["loss"].gt(limit, axis=0) | wide["repetition"].gt(MAX_REPETITION)
        first = broken.idxmax(axis=1).where(broken.any(axis=1), np.inf)
        rows.append({"set": name, "median_k": first.median(), "never_in": int((~broken.any(axis=1)).sum())})
    return cells.groupby(["set", "k"]).mean().reset_index(), pd.DataFrame(rows)


def write_steered_texts(study: FormStudy, concepts: list) -> pd.DataFrame:
    """The continuations of the openings for every concept, set and number of forced units, and without steering."""
    keys, tables = [], []
    for number, concept in enumerate(concepts):
        rankings = steering_rankings(study, concept, number)
        keys.append((concept, "none", 0))
        tables.append(rankings["full"].head(0))
        for name in ("full", "without_written_form", "only_written_form",
                     *(f"without_random_{draw + 1}" for draw in range(SKIPPED_DRAWS))):
            for k in [k for k in FORCED_UNITS[study.architecture] if k <= len(rankings[name])]:
                keys.append((concept, name, k))
                tables.append(rankings[name].head(k))
    log.info(f"      {len(concepts)} concepts, {len(tables) * len(OPENINGS) * TEXTS_PER_OPENING} texts to write")
    texts = study.open_model().write(tables, OPENINGS, TEXTS_PER_OPENING, TEXT_TOKENS)
    return pd.DataFrame([(*key, opening, text) for key, own in zip(keys, texts) for opening, text in own],
                        columns=["concept", "set", "k", "opening", "text"])


def run_steering_check(study: FormStudy, folder: pathlib.Path) -> None:
    """Section 6.4: the texts written with the best units of a concept forced on, scored by the other model."""
    path, unscored = folder / "texts.csv.gz", folder / "texts_without_loss.csv.gz"
    if not path.exists():
        from core.model_interventions import ModelReader, free_memory
        if not unscored.exists():
            save_dataframe(write_steered_texts(study, steering_concepts(study)), unscored)
            free_memory()
        texts = pd.read_csv(unscored, keep_default_na=False)
        judge = ModelReader(next(name for key, name in TOKENIZERS.items() if key != study.architecture))
        texts["loss"] = judge.continuation_loss(texts["opening"].tolist(), texts["text"].tolist())
        save_dataframe(texts, path)
        unscored.unlink()
    texts = pd.read_csv(path, keep_default_na=False, na_values={"loss": [""]})
    scored, skipped = score_texts(study, texts), skipped_units(study, texts["concept"].unique().tolist())
    rates, breaks = steering_rates(scored)
    tests = steering_tests(scored, skipped)
    for name, table in (("rates", rates), ("breaks", breaks), ("skipped_units", skipped), ("tests", tests)):
        save_dataframe(table, folder / f"{name}.csv")
    log.info("    6.4 steering: " + ", ".join(
        f"{t.outcome} {t.without_written_form:.1%} against {t.without_random:.1%} (p {t.p:.5f})"
        for t in tests[tests["main_test"]].itertuples()))


def corrected_tests(tests: dict) -> pd.DataFrame:
    """The main tests of sections 6.2 to 6.4 with Holm's correction over both models, one family for the main study
    (6.2) and one for the two checks (6.3 and 6.4). tests maps (section, model) to the section's table, and a family
    that misses a model is left out."""
    models, frames = {model for _, model in tests}, []
    for family, sections in (("main study", ("6.2",)), ("checks", ("6.3", "6.4"))):
        wanted = [(section, model) for section in sections for model in sorted(models)]
        if len(models) < 2 or not all(key in tests for key in wanted):
            continue
        rows = pd.concat([tests[key].query("main_test").assign(section=key[0], model=key[1]) for key in wanted])
        label = rows["measure"] if family == "main study" else rows["outcome"]
        frames.append(pd.DataFrame({"family": family, "section": rows["section"], "model": rows["model"],
                                    "test": label, "p": rows["p"], "p_holm": holm(rows["p"])}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --- Entry point -----------------------------------------------------------------------------------------------------


def form_study(concept_metadata: pd.DataFrame, out_dir, responses_dir, model: str, ap: float,
               layer_mapping: pd.DataFrame, architecture: str, sentences_dir, frequency_corpus: str) -> FormStudy:
    """The state that sections 6.2 to 6.4 share, with the units that section 6.1 stored."""
    layers = layer_mapping.sort_values("layer_idx")["layer"].tolist()
    members = concept_metadata[(concept_metadata["abstraction_level"] == 2) & concept_metadata["category"].notna()]
    members = members.set_index("concept")
    one = load_unit_scores(responses_dir, model, members.index[0])
    return FormStudy(architecture, [layer.replace(":0", "") for layer in layers],
                     one["layer"].value_counts().reindex(layers).to_numpy(), (responses_dir, model),
                     pathlib.Path(sentences_dir), members, load_concept_tokens(architecture),
                     pd.read_csv(out_dir / "form_unit_stability.csv"), pd.read_csv(out_dir / "stable_form_units.csv"),
                     ap, text_similarity_frame(sentences_dir, concept_metadata["concept"]),
                     FREQUENCY_CORPORA[frequency_corpus][0])


def execute_module_6_written_form_units(expert_df: pd.DataFrame, concept_metadata: pd.DataFrame, out_dir, probe_dir,
                                        model: str, ap: float, layer_mapping: pd.DataFrame, architecture: str,
                                        frequency_corpus: str, responses_dir=None, sentences_dir=None,
                                        sections=None) -> None:
    """Run the sections named, section 6.1 alone by default."""
    sections = sorted((sections or DEFAULT_SECTIONS) & set(SECTION_DIRS))
    log.info(f"  Module 6: written-form units, sections {', '.join(sections)}...")
    if "6.1" in sections:
        run_units_and_removal(expert_df, concept_metadata, out_dir, probe_dir, model, ap, layer_mapping, architecture,
                              frequency_corpus, sentences_dir)
    inside = [section for section in sections if section != "6.1"]
    if not inside:
        return
    if ap != MODEL_SECTIONS_AP or not (out_dir / "removal_test.csv").exists():
        log.warning(f"  Skipping sections {', '.join(inside)}: they run at AP {MODEL_SECTIONS_AP} alone, after 6.1.")
        return
    study = form_study(concept_metadata, out_dir, responses_dir, model, ap, layer_mapping, architecture, sentences_dir,
                       frequency_corpus)
    folders = {section: out_dir / SECTION_DIRS[section] for section in inside}
    if "6.2" in folders:
        run_switched_off(study, folders["6.2"], pd.read_csv(out_dir / "removal_test.csv"))
    if "6.3" in folders:
        run_reading_check(study, folders["6.3"])
    if "6.4" in folders:
        run_steering_check(study, folders["6.4"])
