"""Module 5: does the depth allocation of a word's experts predict how humans judge it?

One study of human judgments over ONE generated feature grid and three references, the pairs,
the other members and the category name, every model fitted on within-category rank scores with
whole categories held out. Its two halves keep the folders and letters of Studies A and B. The
members reference is the member part of the pairs reference, typicality being the row mean of
the pair ratings, so the pairs are the main test and the category name the typicality test.

Study A, folder 5.1, is the within-category pairwise typicality ranking, "of these two
same-category concepts, which is the more typical". It is the formulation the ratings were
actually collected in, the source column is typicality_HSJ_pairwise, it turns a couple of
hundred concepts into thousands of ordered pairs, and it cancels every category-level term
algebraically, since differencing two members of one category removes anything they share.
The REFERENCE a concept is measured against is a factor of the study rather than a separate
section, so each cell is fitted twice, once against the category LABEL WORD and once
against the leave-one-out MEMBER CENTROID, and each arm carries its own Jaccard baseline so
no gain from a profile feature is ever credited to a change of reference. The per-concept
regression that used to be its own section survives only as the regression_accuracy column
beside every ranking accuracy, ranking the same held-out pairs by two predicted ratings, so
the two formulations are compared on one scale rather than accuracy against R^2.

Study B, folder 5.2, regresses the MEASURED human similarity of a pair, Richie and Bhatia's
1 to 7 ratings, on the expert similarity of that same pair. This is external validation
rather than a proxy: the target is a number humans produced for that pair, and the category
is constant within every pair, so category identity alone scores at chance and the shortcut
that haunts a per-concept target is closed by construction.

Both studies also refit four cells inside every category and test them on its unseen pairs,
words or members, the whole model only, since a feature may help everywhere with weights that
differ between categories.

One feature grid serves both. J is the set feature, S the profile agreement of a registered
metric, z its count-matched null score, and GRID_CELLS names the six subsets of those roles
worth fitting. The grid is GENERATED per metric rather than written out, so registering a
second metric in PROFILE_METRICS and appending it to ACTIVE_METRICS instantiates every cell
of both studies on it and touches nothing else.

Profile features live on the BLOCK axis, sublayers summed within each transformer block, so
a profile is a genuine depth signature rather than a sublayer-alternation pattern. The flat
layer axis is kept for one robustness line only, written once at the whole-model scope.

Study E, folder 5.5, asks the converse of A and B. The profile that adds nothing to the
Jaccard index within a category may still tell the categories apart, so a multinomial
decoder predicts each member's category from its block profile, confounds regressed out
inside the training folds, the whole model first and then every sub-layer type alone.

The module computes every feature itself from the expert frame, so module 2 need not be
enabled and a new metric needs no section 2.1 schema change. The same helpers over the same
item list make the default metric's label-word columns identical to section 2.1's CSV by
construction.

Two things this module is careful about, both of which would otherwise make a comparison
meaningless.

First, in-sample fit cannot answer the question. Adding any predictor, including pure
noise, never decreases it, so the richer cell always "wins". Every headline number here is
out of sample, with whole categories held out.

Second, all cells are fitted on exactly the same rows WITHIN A STUDY. A z column is
undefined for words below MIN_PROFILE_EXPERTS, so a per-cell dropna would train the Jaccard
cell on more rows than the others and the scores would not be comparable. Each study drops
rows missing any of ITS OWN candidate features, once, before any model is fit. The scope of
that rule is the study, not the module: Study B never reads the label word and never reads
a centroid, so gating its rows on centroid columns would starve it of data for no reason,
and the two studies are never compared numerically against each other.
"""
import functools
import itertools
import logging
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.lines import Line2D
from scipy import sparse, stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform, pdist
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.manifold import MDS
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from utils.logging_and_io import save_dataframe
from core.analysis_scopes import scope_out_dir, scope_summary_row, to_block_axis
from modules.shared_layer_distribution_measures import (gearys_c, build_layer_probability_matrix,
                                                        PEAK_GAP_RELIABLE_PP)
from modules.shared_expert_set_measures import (expert_presence_matrix, expert_set_overlap_matrices,
                                                pair_similarity_vector)
from modules.shared_layer_profile_measures import (pair_layer_profile_vectors,
                                                   layer_profile_matrices, count_matched_z,
                                                   PROFILE_METRICS, DEFAULT_PROFILE_METRIC,
                                                   ACTIVE_PROFILE_METRICS, MIN_PROFILE_EXPERTS,
                                                   layer_profile_metric_matrices,
                                                   profile_metric_label, PROFILE_METRIC_GROUPS,
                                                   REPRESENTATIVE_PROFILE_METRICS)
from core.human_similarity_ratings import (CATEGORY_FILES, human_half_ratings, human_noise_ceiling, human_pair_lookup,
                                           mean_typicality_ceiling)
from core.concept_tokens import load_concept_tokens
from core.expert_data_loading import LAYER_ARCHITECTURES, SUBLAYER_NAMES
from modules.module_2_similarities import FREQUENCY_CORPORA
from modules.shared_text_measures import text_similarity_frame
from utils.statistics import (
    PERMUTATIONS,
    correlation,
    corrected_resampled_t,
    holm,
    mean_difference_interval,
    permutation_p,
    rank_scores,
    reassignments,
    spearman_brown,
    spearman_test,
    upper_permutation_p,
    weighted_spearman,
)
from utils.plotting import (COMPARISON_STYLE, COMPARISON_COLORS, comparison_legend,
                            build_category_color_map, annotate_barh_values, style_comparison_axis,
                            comparison_panel_height, set_title, set_suptitle, SERIES_COLORS, DETAIL_COLOR,
                            NOTE_SIZE, PRINT_WIDTH, print_style, legend_below, DIVERGING_CMAP, DENSITY_CMAP)

log = logging.getLogger(__name__)

# Headline metrics for the cross-scope sublayer_comparison table, one per study plus the
# deltas the module exists to measure.
# The summary row reports exactly one profile metric even when several are registered in
# PROFILE_METRICS and active in ACTIVE_METRICS, since a summary row carries one number per
# column. This constant, not "whichever metric happened to be fitted first", decides which
# one, and its name is folded into the affected labels below so a reader of
# sublayer_comparison.csv or its plot can tell which metric the numbers describe without
# opening the per-study CSV.
SUMMARY_METRIC = "js_divergence"

SUMMARY_LABELS = {
    "rank_acc_jaccard": "Ranking accuracy, {J}",
    "rank_acc_jaccard_profile": f"Ranking accuracy, {{J, S}}, {SUMMARY_METRIC}",
    "rank_acc_delta_profile": f"Ranking accuracy gained by {{J, S}} over {{J}}, {SUMMARY_METRIC}",
    "rank_acc_delta_bands": "Ranking accuracy gained by {J, $J_1$..$J_4$} over {J}",
    "rank_acc_centroid_jaccard_profile": f"Ranking accuracy, other members, {{J, S}}, {SUMMARY_METRIC}",
    "pair_sim_rho_jaccard": "Pair similarity against the ratings, {J}",
    "pair_sim_rho_jaccard_profile": f"Pair similarity against the ratings, {{J, S}}, {SUMMARY_METRIC}",
    "pair_sim_delta_profile": f"Pair similarity gained by {{J, S}} over {{J}}, {SUMMARY_METRIC}",
    "pair_sim_delta_bands": "Pair similarity gained by {J, $J_1$..$J_4$} over {J}",
    "cluster_ari_category":
        "Study C, layer-profile dendrogram agreement with the categories (ARI at k=8)",
    "cluster_ari_category_expert_set":
        "Study C, expert-set dendrogram agreement with the categories (ARI at k=8)",
    "cluster_eta2_depth":
        "Study C, dendrogram variance explained on depth centre of mass (k=8 cut)",
    "graph_within_category_pct":
        "Study C, share of expert-set Jaccard edges joining one category",
}

TARGET = "human_typicality"

# The studies. A predicts which of two same-category concepts is more typical,
# B predicts the measured human similarity of a pair, and C drops the target entirely and
# asks what structure the representations carry on their own, in exactly two views, a
# dendrogram of the layer profiles and the node-link concept graph of Fedzechkina's
# ExpertLens Figure 4. D resolves the Jaccard index block by block, and E decodes each
# member's category from its block profile. Folder names follow the "<number>_<name>" convention of the module
# folders themselves, and Study C's two views get one subfolder each.
STUDY_DIRS = {"A": "5.1_typicality_ranking", "B": "5.2_pair_similarity",
              "C": "5.3_concept_structure", "D": "5.4_depth_resolved_overlap", "E": "5.5_category_decoding"}


def study_dir(out_dir, study: str):
    """Folder for one study's outputs inside ``out_dir``, created on demand."""
    path = out_dir / STUDY_DIRS[study]
    path.mkdir(parents=True, exist_ok=True)
    return path


# Below this many usable concepts Study A's leave-one-category-out ranking is not worth
# reporting, since the held-out categories become too thin to carry a paired comparison.
MIN_TRAIN_CONCEPTS = 40

# Study B builds its pairs from at least this many concepts. Below three there is no
# within-category pair to rate, and run_pair_similarity applies the real gate, MIN_PAIR_ROWS
# over the pairs humans actually rated, once its own table is built.
MIN_PAIR_CONCEPTS = 3

# Profile metrics the grid is instantiated on, shared with sections 2.1 and 2.2 so one edit
# changes what the whole pipeline computes. All seven registered metrics today: the grid
# generates five cells per metric plus the single metric-free Jaccard cell, so Study A
# fits 36 cells per reference and Study B fits 36, against 6 and 6 with one metric.
# Narrow ACTIVE_PROFILE_METRICS in utils/helpers.py to make a verification run cheap.
ACTIVE_METRICS = list(ACTIVE_PROFILE_METRICS)

# The six grid cells, as the roles each uses. J is the set feature, S the profile
# agreement, z its count-matched null score. The grid is GENERATED per metric rather
# than written out, so both studies and any number of metrics share one vocabulary.
GRID_CELLS = {
    "jaccard": ("J",),
    "profile": ("S",),
    "profile_z": ("z",),
    "jaccard_profile": ("J", "S"),
    "jaccard_profile_z": ("J", "z"),
    "jaccard_profile_both": ("J", "S", "z"),
    "jaccard_bands": ("J", "B"),
    "text": ("s",),
    "jaccard_text": ("J", "s"),
}

# Quarters are the finest split dividing both architectures (28 and 12 blocks) into equal bands.
DEPTH_BANDS = 4
BAND_COLUMNS = [f"jaccard_band_{band}_pct" for band in range(1, DEPTH_BANDS + 1)]
MEMBER_BAND_COLUMNS = [f"mean_jaccard_band_{band}_to_members" for band in range(1, DEPTH_BANDS + 1)]

# How each role resolves to a design-frame column, per reference. The jaccard columns
# are fixed names, the profile columns are produced per metric by profile_columns.
REFERENCES = {
    "label_word": {"J": "jaccard_pct", "S": "S", "z": "z", "B": BAND_COLUMNS, "s": "text_to_label"},
    "member_centroid": {"J": "mean_jaccard_to_members", "S": "S_cen", "z": "z_cen",
                        "B": MEMBER_BAND_COLUMNS, "s": "mean_text_to_members"},
}

# Study B's pair columns per role, the metric roles resolved through profile_columns.
PAIR_COLUMNS = {"J": "jaccard_pct", "B": BAND_COLUMNS, "s": "text_similarity"}
METRIC_ROLES = {"S", "z"}


def profile_columns(metric: str) -> dict:
    """Design-frame column names for one metric, keyed by role."""
    return {"S": f"profile_{metric}", "z": f"profile_{metric}_z",
            "S_cen": f"centroid_profile_{metric}", "z_cen": f"centroid_profile_{metric}_z"}


def build_feature_grid(metrics: list, with_text: bool = True) -> list:
    """One dict per (cell, metric): {"model", "metric", "roles"}. A cell without a profile
    role appears once, first, with metric "none", and text cells only with_text."""
    cells = {model: roles for model, roles in GRID_CELLS.items() if with_text or "s" not in roles}
    grid = [{"model": model, "metric": "none", "roles": roles}
            for model, roles in cells.items() if not METRIC_ROLES & set(roles)]
    for metric in metrics:
        grid += [{"model": model, "metric": metric, "roles": roles}
                 for model, roles in cells.items() if METRIC_ROLES & set(roles)]
    return grid


def nested_pairs(grid: list) -> list:
    """(reduced, full) cell pairs where full extends reduced by exactly one role,
    within one metric, the jaccard cell serving as the reduced model for both
    two-feature cells. Study B compares each pair by a paired t over the held-out categories."""
    pairs = []
    for full in grid:
        for reduced in grid:
            same_metric = reduced["metric"] in ("none", full["metric"])
            if (same_metric and set(reduced["roles"]) < set(full["roles"])
                    and len(full["roles"]) - len(reduced["roles"]) == 1):
                pairs.append((reduced, full))
    return pairs


def resolve_features(cell: dict, reference: str, metric_cols: dict) -> list:
    """Concrete design-frame columns for one grid cell under one reference."""
    mapping = REFERENCES[reference]
    return _flatten([metric_cols[mapping[role]] if role in METRIC_ROLES else mapping[role]
                     for role in cell["roles"]])


def resolve_pair_features(cell: dict, metric_cols: dict) -> list:
    """Concrete Study B pair-table columns for one grid cell."""
    return _flatten([metric_cols[role] if role in METRIC_ROLES else PAIR_COLUMNS[role]
                     for role in cell["roles"]])


def _flatten(columns: list) -> list:
    """Columns with the list-valued band role expanded in place."""
    return [name for column in columns for name in (column if isinstance(column, list) else [column])]


# The two cells every figure marks out, the set feature alone and {J, S}, the comparison the
# module exists to make.
HEADLINE_CELLS = ("jaccard", "jaccard_profile")


def study_a_columns(metrics: list, with_text: bool = True) -> list:
    """
    Every candidate feature Study A can fit, over BOTH references, plus its target.

    Dropping the design frame over exactly this list, once, is what makes Study A's twelve
    cells comparable, since each is then fitted on identical rows. The list spans both
    references on purpose: the label-word arm and the member-centroid arm are compared
    against each other inside one figure, so a row usable by one and not the other would
    make that comparison rest on different concepts.
    """
    columns = ["jaccard_pct", "mean_jaccard_to_members", TARGET, *BAND_COLUMNS, *MEMBER_BAND_COLUMNS]
    if with_text:
        columns += ["text_to_label", "mean_text_to_members"]
    for metric in metrics:
        columns += list(profile_columns(metric).values())
    return columns


def study_b_columns(metrics: list) -> list:
    """
    What a design-frame row must carry to enter Study B, which is far less than Study A needs.

    Study B reads only two things from this frame, the concept and its category (see
    build_pair_similarity_design, which pulls design["concept"] and design["category"] and
    nothing else, then recomputes every feature it fits as a symmetric PAIR quantity straight
    from expert_allocation_df). Its target, the measured human similarity of a pair, is not a
    column here either, it is joined onto the pair table. So this dropna on jaccard_pct is a
    DEFENSIVE NO-OP rather than a feature gate, not something Study B's features depend on:
    build_design_frame's own presence gate already guarantees a concept row here has a defined
    jaccard_pct, so it is never NaN by the time this list is applied, and the dropna can only
    ever remove zero rows in practice.

    Its identical-rows guarantee is NOT weakened by that. run_pair_similarity applies its own
    single shared dropna over the union of every pair column any of its six cells uses, on the
    pair table, before any cell is fit, which is the row set that actually matters and which
    check_pair_similarity_identical_rows.py verifies by counting the rows each cell sees.

    Why this list holds no profile column, which is a deliberate departure from the obvious
    reading. profile_<metric> on this frame is the CONCEPT-AGAINST-CATEGORY-LABEL-WORD
    agreement, and it is NaN whenever either word falls below MIN_PROFILE_EXPERTS, the label
    word included. Study B never looks at the label word, so gating on that column deletes
    concepts for a property of a word the study ignores, and it deletes them a whole category
    at a time. Measured on Qwen3 at AP 0.9, the label word "vehicles" holds one expert while
    all 22 of its concepts are perfectly usable, so gating on the label-word profile would
    drop the entire vehicles category, take the study from three categories to two, and
    run_pair_similarity, which needs at least three held-out categories, would return empty.
    Without that gate the same run keeps 71 concepts over three categories and 772 rated
    pairs, and the study reports normally. The metrics argument is accepted so the signature
    matches study_a_columns and so a future pair feature read from this frame, rather than
    recomputed, has an obvious place to be declared.
    """
    return ["jaccard_pct"]


# --- study A, typicality ranking -------------------------------------------------------
# Pairs whose two ratings differ by less than this many rating points are near-ties, where the human data is
# least reliable. They stay in the training set but accuracy is also reported on the
# clearer subset, since a model cannot be blamed for missing a distinction the ratings
# barely make.
RANK_MARGIN = 0.10

# Below this many usable within-category pairs the grouped accuracy is not worth reporting.
MIN_RANK_PAIRS = 200

# A forced binary choice, so an uninformative model lands here. Every accuracy in study A is
# read against it rather than against 0, which is unreachable.
CHANCE_ACCURACY = 0.5


def _model():
    """Standardised linear regression, Study B's estimator and nothing else.

    Its only consumer is within_category_predictions over the pair table of run_pair_similarity,
    so the units it ever sees are the 2,391 within-category PAIRS and never the concepts of Study A.
    It is not the regression baseline of Study A, which is a separate cross-validated ridge
    built inline in run_typicality_ranking.

    Unpenalised least squares because a Study B cell carries at most three predictors on
    those pairs, where there is nothing to regularise, and because an unpenalised fit keeps
    the coefficients readable as the change in rated similarity per standard deviation of a
    feature.
    """
    return make_pipeline(StandardScaler(), LinearRegression())


def within_category_predictions(features: np.ndarray, target: np.ndarray, groups: np.ndarray,
                                names: list) -> tuple[np.ndarray, pd.DataFrame]:
    """Leave-one-category-out predictions and fold weights of _model fitted on within-category rank scores."""
    scored = np.column_stack([rank_scores(column, groups) for column in np.asarray(features, dtype=float).T])
    target_scores = rank_scores(target, groups)
    predicted, weights = np.zeros(len(target_scores)), []
    for train, test in GroupKFold(n_splits=len(np.unique(groups))).split(scored, target_scores, groups):
        model = _model().fit(scored[train], target_scores[train])
        predicted[test] = model.predict(scored[test])
        weights += [{"held_out_category": groups[test][0], "feature": name, "weight": float(weight)}
                    for name, weight in zip(names, model[-1].coef_)]
    return predicted, pd.DataFrame(weights)


# The two axes any profile feature can be computed on. "block" sums the sublayers of a
# transformer block into one depth bin and is the analysis default, "layer" keeps the raw
# flat layer axis and is used only by the sensitivity refit.
PROFILE_AXES = ("block", "layer")


def axis_frame(expert_allocation_df, axis: str):
    """
    The expert frame re-keyed onto ``axis``, rejecting anything that is neither axis name.

    Every profile feature of this module reads depth off this frame, so a typo in an axis
    argument used to fall through to the flat axis silently and produce a full set of
    plausible numbers computed on the wrong axis. The two axes are not interchangeable, a
    single mistaken fallback moved a headline accuracy by 24 points during development, so an
    unrecognised name is an error rather than a default.
    """
    if axis not in PROFILE_AXES:
        raise ValueError(f"unknown profile axis {axis!r}, expected one of {PROFILE_AXES}")
    return to_block_axis(expert_allocation_df) if axis == "block" else expert_allocation_df


def block_coordinates(expert_df: pd.DataFrame) -> tuple[np.ndarray, int]:
    """The block of every expert row and the block count, the architecture's when its sublayers name one, at least the highest block plus one."""
    block_axis = to_block_axis(expert_df)
    sublayers = set(pd.Series(expert_df["layer_name"].cat.categories.astype(str))
                    .str.extract(r"^\d+\.L\.\d+\.(.+)$")[0].dropna())
    known = [spec["n_blocks"] for spec in LAYER_ARCHITECTURES.values() if sublayers and sublayers <= set(spec["sublayers"])]
    n_blocks = max(1 + max(int(name.rsplit(".", 1)[1]) for name in block_axis["layer_name"].cat.categories), *known)
    return block_axis["layer_idx"].to_numpy(dtype=int) - 1, n_blocks


def depth_bands(blocks: np.ndarray, n_blocks: int, n_bands: int = DEPTH_BANDS) -> np.ndarray:
    """The depth band of each block, n_bands equal bands counted from 0."""
    return np.asarray(blocks) * n_bands // n_blocks


def depth_band_overlap(expert_df: pd.DataFrame, items: list, n_bands: int = DEPTH_BANDS
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Intersection and union counts of every two items' expert sets inside each depth band, each (n_bands, n, n)."""
    blocks, n_blocks = block_coordinates(expert_df)
    bands = depth_bands(blocks, n_blocks, n_bands)
    intersection = np.zeros((n_bands, len(items), len(items)))
    union = np.zeros_like(intersection)
    for band in range(n_bands):
        presence = expert_presence_matrix(expert_df[bands == band], items)
        intersection[band] = (presence @ presence.T).toarray()
        sizes = np.asarray(presence.sum(axis=1)).ravel()
        union[band] = sizes[:, None] + sizes[None, :] - intersection[band]
    return intersection, union


def band_jaccard(intersection: np.ndarray, union: np.ndarray) -> np.ndarray:
    """The Jaccard index inside each band, 0 where neither word holds a unit in it."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, intersection / np.where(union > 0, union, 1), 0.0)


def build_design_frame(expert_allocation_df: pd.DataFrame, concept_metadata: pd.DataFrame,
                       metrics: list, axis: str = "block", text: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per categorized concept with every candidate feature, computed here from
    the expert rows rather than read from section 2.1, so the module needs no other
    module enabled and future metrics need no section 2.1 schema change. The same
    helpers over the same item list (every word, labels included) make the default
    metric's values identical to section 2.1's CSV by construction.

    Columns. concept and category name the pair, human_typicality is the rating being
    predicted, jaccard_pct is the share of the two words' combined expert sets that both
    hold, and per metric profile_<metric> is how closely their depth allocations agree
    while profile_<metric>_z restates that against real pairs of comparable expert
    counts, so 0 means "no more agreement than two arbitrary words of these sizes show"
    and the raw value's dependence on expert-set size is conditioned out. Read the z
    column when asking whether a pair carries signal.

    Rows are gated exactly as section 2.1 gates them, on both the concept and its category
    label word holding at least one expert. A word absent from the expert frame has an
    empty set, so its Jaccard is a 0/0 that the helper reports as 0.0 rather than as
    missing, and an ungated row would enter the frame as a silent zero. Keeping module
    3's condition is what makes this frame the same row set as its CSV.

    axis="block" is the analysis default. axis="layer" keeps the flat axis and
    exists only for the sensitivity line of the whole-model scope.

    Label-word features only. Centroid features are added by add_centroid_features,
    and the caller applies the single shared dropna over every candidate feature so
    all cells are fitted on identical rows.
    """
    if TARGET not in concept_metadata.columns:
        log.warning(f"  Module 5 skipped: no {TARGET} column in the metadata.")
        return pd.DataFrame()

    frame = axis_frame(expert_allocation_df, axis)
    # Jaccard reads neuron identity, which no axis change touches, so it takes the raw
    # frame. Only the profile matrices, which read depth, see the aggregated one.
    items = list(concept_metadata["concept"].unique())
    item_row = {item: i for i, item in enumerate(items)}
    _, jaccard, _ = expert_set_overlap_matrices(expert_allocation_df, items)
    with_experts = set(expert_allocation_df["concept"].unique())

    rows = []
    for _, meta in concept_metadata.dropna(subset=["category"]).iterrows():
        concept, category = meta["concept"], meta["category"]
        i, j = item_row.get(concept), item_row.get(category)
        if i is None or j is None:
            continue
        # Section 2.1's "if u_concept and u_category", see the docstring.
        if concept not in with_experts or category not in with_experts:
            continue
        rows.append({"concept": concept, "category": category,
                     "human_typicality": meta[TARGET],
                     "jaccard_pct": 100.0 * float(jaccard[i, j])})
    design = pd.DataFrame(rows)
    if design.empty:
        return design

    # The full item list, label words included, because the null's reference set is drawn
    # from the pairs of that list, so a shorter one would change the z of every pair.
    for metric in metrics:
        cols = profile_columns(metric)
        _, similarity, z = layer_profile_matrices(frame, items, metric=metric)
        design[cols["S"]] = [similarity[item_row[c], item_row[k]]
                             for c, k in zip(design["concept"], design["category"])]
        design[cols["z"]] = [z[item_row[c], item_row[k]]
                             for c, k in zip(design["concept"], design["category"])]
    # Band Jaccard reads unit identity like jaccard_pct, so it takes the raw frame too.
    band = band_jaccard(*depth_band_overlap(expert_allocation_df, items))
    rows_of = [item_row[c] for c in design["concept"]]
    labels_of = [item_row[k] for k in design["category"]]
    for index, column in enumerate(BAND_COLUMNS):
        design[column] = 100.0 * band[index, rows_of, labels_of]
    if text is not None:
        design["text_to_label"] = [text.loc[c, k] for c, k in zip(design["concept"], design["category"])]
    return design.dropna(subset=[TARGET, "jaccard_pct"]).reset_index(drop=True)


def _ranker():
    """
    Logistic preference model, fitted WITHOUT an intercept.

    No intercept, and scaling without centring, because both would break the antisymmetry
    the task requires. Features are differences phi(a) - phi(b), so a constant term or a
    subtracted feature mean would let the model express a preference that does not flip
    when the pair is presented in the other order, which is meaningless for "which of these
    two is more typical".
    """
    return make_pipeline(StandardScaler(with_mean=False),
                         LogisticRegression(fit_intercept=False, C=1.0, max_iter=5000))


def add_centroid_features(design: pd.DataFrame, expert_allocation_df: pd.DataFrame,
                          metrics: list, axis: str = "block", text: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Features measured against the OTHER MEMBERS of a concept's category rather than against
    the category label word: is a typical bird the one most like the word "bird", or the one
    most like the other birds? The second reading is the family-resemblance operationalization
    of typicality, and it is the reason this block exists.

    Every reference is LEAVE-ONE-OUT. Without it a concept in a twenty-member category
    supplies five percent of the object it is scored against, the inflation grows as the
    category shrinks, and part of the feature is self-similarity rather than resemblance.

    Columns. mean_jaccard_to_members is the average expert-set Jaccard to the other members,
    on the 0 to 100 scale of jaccard_pct, and it is this reference's counterpart of the
    label-word Jaccard, so the member-centroid arm carries its own baseline. Per metric,
    centroid_profile_<metric> is the registry agreement between the concept's layer profile
    and the average profile of the other members, and centroid_profile_<metric>_z restates
    that against count-matched entries of the same concept-by-category agreement matrix, so 0
    means "no closer to its own category than an arbitrary concept of this size gets to a
    centroid of this size" and the raw value's dependence on expert-set size is conditioned
    out. Read the z column when asking whether the resemblance carries signal.

    The z is the same construction as the pair z. Every (concept, category) agreement enters
    one flat population, leave-one-out applying to the own-category entry only, each entry is
    placed at (log concept expert count, log centroid pooled expert count), and
    count_matched_z standardizes it against its nearest neighbours in that space. It replaces
    the deleted foreign-centroid margin, a mean subtraction with neither count matching nor
    variance scaling. The earlier claim that a count-matched z cannot transfer to a centroid,
    because a centroid is an average of many profiles and has no expert count of its own, was
    a misreading of what the null controls. The binding sample size in a concept-to-centroid
    comparison is the CONCEPT's count, since the centroid pools every other member's experts
    and is never the noisier side, and the pooled count is what the second coordinate reports.

    The coordinate is NOT symmetrised. The pair null places a pair at (log min, log max)
    because a pair's two words are exchangeable. A concept and a centroid are different kinds
    of object and are never exchanged, so the two counts enter in a fixed order.

    A concept holding fewer than MIN_PROFILE_EXPERTS experts is left out of the member lists
    and gets NaN for both profile columns, matching how layer_profile_matrices gates the
    label-word features: a one-expert word has a spike, not a depth distribution, so it can
    neither be scored on depth nor be averaged into a centroid. One member list serves both
    roles of this reference, so mean_jaccard_to_members and the centroid columns always speak
    about the same set of other members.

    axis="block" is the analysis default, matching module 3's centroid and the label-word
    profile features, because a per-block profile is the interpretable depth signature.
    """
    frame = axis_frame(expert_allocation_df, axis)
    counts_matrix, profiles = build_layer_probability_matrix(frame)
    design = design.copy()
    columns = ["mean_jaccard_to_members", *MEMBER_BAND_COLUMNS] + [
        column for metric in metrics
        for column in (profile_columns(metric)["S_cen"], profile_columns(metric)["z_cen"])]
    if text is not None:
        columns.append("mean_text_to_members")

    present = [concept for concept in design["concept"] if concept in profiles.index]
    if len(present) < 2:
        for column in columns:
            design[column] = np.nan
        return design

    # Jaccard reads neuron identity, which no axis change touches, so it takes the raw frame,
    # exactly as build_design_frame does for the label-word Jaccard.
    _, jaccard, _ = expert_set_overlap_matrices(expert_allocation_df, present)
    position = {concept: index for index, concept in enumerate(present)}
    concept_counts = counts_matrix.sum(axis=1)

    usable = {concept for concept in position
              if float(concept_counts.loc[concept]) >= MIN_PROFILE_EXPERTS}
    members = (design[design["concept"].isin(usable)]
               .groupby("category")["concept"].apply(list).to_dict())
    categories = sorted(members)

    # Whole-category centroids, computed once. Only the own-category entry needs the concept
    # removed, so every other entry reuses these.
    centroid_of = {category: (profiles.loc[names].to_numpy(dtype=float).mean(axis=0)[None, :],
                              float(concept_counts.loc[names].sum()))
                   for category, names in members.items()}

    # Mean Jaccard to the other members, the model counterpart of how the human typicality
    # proxy was built, each word's row of the similarity matrix averaged over its category.
    # The band Jaccard and the text are averaged over the same member list.
    band = band_jaccard(*depth_band_overlap(expert_allocation_df, present))
    mean_jaccard, mean_band, mean_text = [], [], []
    for concept, category in zip(design["concept"], design["category"]):
        siblings = ([other for other in members.get(category, []) if other != concept]
                    if concept in position else [])
        mean_jaccard.append(100.0 * float(np.mean(
            [jaccard[position[concept], position[other]] for other in siblings]))
            if siblings else np.nan)
        others = [position[other] for other in siblings]
        mean_band.append(100.0 * band[:, position[concept], others].mean(axis=1)
                         if siblings else np.full(DEPTH_BANDS, np.nan))
        if text is not None:
            mean_text.append(float(np.mean([text.loc[concept, other] for other in siblings]))
                             if siblings else np.nan)
    design["mean_jaccard_to_members"] = mean_jaccard
    for index, column in enumerate(MEMBER_BAND_COLUMNS):
        design[column] = [values[index] for values in mean_band]
    if text is not None:
        design["mean_text_to_members"] = mean_text

    for metric in metrics:
        cols = profile_columns(metric)
        agreement_of = PROFILE_METRICS[metric]

        # The concept-by-category agreement matrix, flattened into one null population.
        # own holds each design row's own-category agreement and own_coord_rows holds where
        # that agreement sits inside all_values, or None when the row has no usable
        # own-category entry. Both lists are appended to exactly once per design row, at the
        # very end of the row body and never inside a branch, which is what keeps
        # len(own) == len(own_coord_rows) == len(design) true by construction.
        own, own_coord_rows, all_values, all_coords = [], [], [], []
        for concept, category in zip(design["concept"], design["category"]):
            own_value, own_row = np.nan, None
            if concept in usable:
                profile = profiles.loc[concept].to_numpy(dtype=float)[None, :]
                log_concept = np.log(float(concept_counts.loc[concept]))
                for other in categories:
                    if other == category:
                        names = [name for name in members[other] if name != concept]
                        if not names:
                            continue
                        centroid = profiles.loc[names].to_numpy(dtype=float).mean(axis=0)[None, :]
                        pooled = float(concept_counts.loc[names].sum())
                    else:
                        centroid, pooled = centroid_of[other]
                    all_values.append(float(agreement_of(profile, centroid)[0, 0]))
                    all_coords.append((log_concept, np.log(pooled)))
                    if other == category:
                        own_value, own_row = all_values[-1], len(all_values) - 1
            own.append(own_value)
            own_coord_rows.append(own_row)

        z_flat = count_matched_z(np.asarray(all_values, dtype=float),
                                 np.asarray(all_coords, dtype=float).reshape(-1, 2))
        design[cols["S_cen"]] = own
        design[cols["z_cen"]] = [z_flat[row] if row is not None else np.nan
                                 for row in own_coord_rows]
    return design


def within_category_pairs(design: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Every unordered pair of concepts sharing a category, as (pairs, gap).

    pairs is an (m, 2) array of row indices into ``design`` and gap is the typicality
    difference of the first minus the second. Pairs across categories are excluded because
    typicality is only defined relative to a category, and exact ties are excluded because
    they carry no direction to predict.
    """
    categories = design["category"].to_numpy()
    ratings = design[TARGET].to_numpy(dtype=float)
    pairs = [pair for category in np.unique(categories)
             for pair in itertools.combinations(np.flatnonzero(categories == category), 2)]
    if not pairs:
        return np.empty((0, 2), dtype=int), np.empty(0)
    pairs = np.asarray(pairs, dtype=int)
    gap = ratings[pairs[:, 0]] - ratings[pairs[:, 1]]
    keep = gap != 0
    return pairs[keep], gap[keep]


def evaluate_ranker(features: np.ndarray, design: pd.DataFrame, pairs: np.ndarray, gap: np.ndarray,
                    names: list) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Grouped accuracy of the pairwise ranker on one feature set, its per-category detail, the
    per-pair outcomes behind both, and the ranker's weight per feature in every fold.

    The third return value is what the diagnostic displays consume: one row per held-out pair
    with the two concepts, the human rating gap and whether the model ordered them correctly.
    Aggregate accuracy cannot show whether errors are scattered near-ties or a systematic
    inversion, and those call for different responses.

    Categories are held out whole. Because every pair lies inside one category, holding out
    a category removes every pair containing any of its concepts, so no concept is ever in
    both the training and the test half and the model must generalise to an unseen category.

    Each training pair enters twice, as (a, b) labelled 1 and (b, a) labelled 0, which
    together with the intercept-free model makes the learned preference exactly antisymmetric.

    Three accuracies are reported. accuracy is over all held-out pairs. accuracy_clear is
    over the subset whose ratings differ by at least RANK_MARGIN, where the human data
    actually distinguishes the two concepts. regression_accuracy applies the per-concept
    ridge of the per-concept regression baseline to exactly the same held-out pairs, ranking each pair by its two
    predicted ratings, so the ranking formulation and the regression formulation are
    compared on one scale rather than accuracy against R^2. The ranker reads differences of
    the within-category rank scores of the features, and the ridge is fitted on those scores
    and the ratings', as Study B's cells are, so neither leans on category means or on how a
    feature's scale differs between categories.
    """
    ratings = design[TARGET].to_numpy(dtype=float)
    categories = design["category"].to_numpy()
    n_groups = len(np.unique(categories))
    scored_features = np.column_stack([rank_scores(column, categories) for column in features.T])
    scored_ratings = rank_scores(ratings, categories)

    concept_names = design["concept"].to_numpy()
    hits, hits_clear, regression_hits, per_category, per_pair, weights = [], [], [], [], [], []
    for train_rows, test_rows in GroupKFold(n_splits=n_groups).split(features, ratings, groups=categories):
        train_mask = np.isin(pairs[:, 0], train_rows) & np.isin(pairs[:, 1], train_rows)
        test_mask = np.isin(pairs[:, 0], test_rows) & np.isin(pairs[:, 1], test_rows)
        if not train_mask.any() or not test_mask.any():
            continue

        difference = scored_features[pairs[train_mask, 0]] - scored_features[pairs[train_mask, 1]]
        design_matrix = np.vstack([difference, -difference])
        labels = np.concatenate([(gap[train_mask] > 0).astype(int), (gap[train_mask] < 0).astype(int)])
        if len(np.unique(labels)) < 2:
            continue

        test_difference = scored_features[pairs[test_mask, 0]] - scored_features[pairs[test_mask, 1]]
        truth = (gap[test_mask] > 0).astype(int)
        ranker = _ranker().fit(design_matrix, labels)
        correct = ranker.predict(test_difference) == truth
        hits.append(correct)
        weights += [{"held_out_category": categories[test_rows][0], "feature": name, "weight": float(weight)}
                    for name, weight in zip(names, ranker[-1].coef_[0])]

        clear = np.abs(gap[test_mask]) >= RANK_MARGIN
        if clear.any():
            hits_clear.append(correct[clear])

        regression = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30)))
        regression.fit(scored_features[train_rows], scored_ratings[train_rows])
        predicted = regression.predict(scored_features)
        regression_correct = ((predicted[pairs[test_mask, 0]] - predicted[pairs[test_mask, 1]]) > 0) == truth
        regression_hits.append(regression_correct)

        per_category.append({"category": categories[test_rows][0],
                             "n_pairs": int(test_mask.sum()),
                             "accuracy": float(correct.mean()),
                             "regression_accuracy": float(regression_correct.mean())})

        per_pair.append(pd.DataFrame({
            "category": categories[test_rows][0],
            "concept_a": concept_names[pairs[test_mask, 0]],
            "concept_b": concept_names[pairs[test_mask, 1]],
            "gap": gap[test_mask],
            "correct": correct}))

    if not hits:
        return ({"accuracy": np.nan, "accuracy_clear": np.nan, "regression_accuracy": np.nan,
                 "accuracy_sd_across_categories": np.nan, "n_pairs": 0},
                pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

    detail = pd.DataFrame(per_category)
    return ({"accuracy": float(np.concatenate(hits).mean()),
             "accuracy_clear": float(np.concatenate(hits_clear).mean()) if hits_clear else np.nan,
             "regression_accuracy": float(np.concatenate(regression_hits).mean()),
             "accuracy_sd_across_categories": float(detail["accuracy"].std(ddof=1)),
             "n_pairs": int(sum(len(h) for h in hits))},
            detail, pd.concat(per_pair, ignore_index=True), pd.DataFrame(weights))


def run_typicality_ranking(design: pd.DataFrame, metrics: list,
                           with_text: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    """
    Study A: every grid cell run under both references through the grouped pairwise
    evaluation, "of these two same-category concepts, which is the more typical".

    Returns (results, per_category, per_pair, fold_weights). results carries one row per (reference, grid
    cell) with the accuracies, the columns actually fitted, and the comparison against that
    reference's own Jaccard cell. per_category carries the held-out accuracy per category with
    a reference column, and per_pair maps (reference, metric, model) to the per-pair outcomes
    the diagnostic displays consume. The metric belongs in that key for the same reason it
    belongs in the paired t below, a cell name alone is not unique once a second metric is
    registered, and keying on the name would silently overwrite one metric with the other so
    the diagnostics would quietly show only one of them. The jaccard cell carries no profile
    metric and keys on "none", which is what _pair_key resolves. fold_weights carries the
    ranker's weight per feature and held-out category with reference, model and metric columns.

    Each reference is a self-contained arm. The jaccard cell is fitted twice, on jaccard_pct
    under label_word and on mean_jaccard_to_members under member_centroid, so a profile cell is
    always compared against the set feature of ITS OWN reference and no gain is credited to the
    profile that really belongs to the change of reference.

    The paired t against that baseline is taken over per-category accuracies, which is the
    honest unit here. Thousands of pairs built from a couple of hundred concepts are not
    independent observations, while the eight held-out categories are close to independent
    replicates of the same comparison.
    """
    pairs, gap = within_category_pairs(design)
    if len(pairs) < MIN_RANK_PAIRS:
        log.warning(f"  Skipping Study A: {len(pairs)} within-category pairs, "
                    f"need >= {MIN_RANK_PAIRS}.")
        return pd.DataFrame(), pd.DataFrame(), {}, pd.DataFrame()

    grid = build_feature_grid(metrics, with_text=with_text)
    rows, details, per_pair, fold_weights = [], [], {}, []
    for reference in REFERENCES:
        for cell in grid:
            metric_cols = profile_columns(cell["metric"]) if cell["metric"] != "none" else {}
            feature_names = resolve_features(cell, reference, metric_cols)
            features = design[feature_names].to_numpy(dtype=float)
            scores, detail, pair_outcomes, weights = evaluate_ranker(features, design, pairs, gap,
                                                                     feature_names)
            if not weights.empty:
                fold_weights.append(weights.assign(reference=reference, model=cell["model"],
                                                   metric=cell["metric"]))
            rows.append({"model": cell["model"], "metric": cell["metric"],
                         "reference": reference, "features": " + ".join(feature_names),
                         "n_concepts": len(design), **scores})
            if not detail.empty:
                details.append(detail.assign(model=cell["model"], metric=cell["metric"],
                                             reference=reference))
            if not pair_outcomes.empty:
                per_pair[(reference, cell["metric"], cell["model"])] = pair_outcomes

    results = pd.DataFrame(rows)
    per_category = pd.concat(details, ignore_index=True) if details else pd.DataFrame()

    # Every cell is compared against the Jaccard cell of its own reference on the same
    # held-out categories, keyed on (reference, metric, model) rather than on the model name
    # alone, so a second registered metric cannot silently pool two cells that share a name.
    if not per_category.empty:
        for reference in REFERENCES:
            arm = per_category[per_category.reference == reference]
            if "jaccard" not in set(arm.model):
                continue
            baseline = arm[arm.model == "jaccard"].set_index("category")["accuracy"]
            cells = arm.loc[arm.model != "jaccard", ["model", "metric"]].drop_duplicates()
            for model, metric in zip(cells["model"], cells["metric"]):
                richer = (arm[(arm.model == model) & (arm.metric == metric)]
                          .set_index("category")["accuracy"])
                shared = baseline.index.intersection(richer.index)
                if len(shared) < 3:
                    continue
                where = ((results.model == model) & (results.metric == metric)
                         & (results.reference == reference))
                delta = richer[shared] - baseline[shared]
                (results.loc[where, "delta_accuracy_vs_jaccard"], results.loc[where, "delta_ci_low"],
                 results.loc[where, "delta_ci_high"]) = mean_difference_interval(delta)
                results.loc[where, "categories_improved"] = int((delta > 0).sum())
                results.loc[where, "categories_tested"] = len(shared)
                results.loc[where, "paired_t_p"] = float(
                    stats.ttest_rel(richer[shared], baseline[shared]).pvalue)
    return (results, per_category, per_pair,
            pd.concat(fold_weights, ignore_index=True) if fold_weights else pd.DataFrame())


def _grid_order(frame: pd.DataFrame) -> list:
    """
    The (model, metric) cells present in ``frame``, in the fixed GRID_CELLS order.

    Every figure of both studies reads its row order from here, so the bars sit in the same
    sequence whatever metrics are registered and two figures can be laid side by side. The
    order is over PAIRS rather than over model names because a cell name alone stops being a
    unique row as soon as a second metric is active, and indexing a results table on the name
    would then silently keep whichever of the two rows pandas met first.
    """
    present = list(dict.fromkeys(zip(frame["model"], frame["metric"])))
    return [key for model in GRID_CELLS for key in present if key[0] == model]


def _grid_labels(order: list) -> list:
    """
    Tick labels for the cells of _grid_order.

    The metric is named only when more than one is active, so the single-metric figure stays
    readable while a multi-metric one stays unambiguous.
    """
    if len(ACTIVE_METRICS) < 2:
        return [model for model, _ in order]
    return [model if metric == "none" else f"{model} [{metric}]" for model, metric in order]


def _pair_key(reference: str, model: str, metric: str) -> tuple:
    """
    Key into run_typicality_ranking's per_pair map, which is (reference, metric, model).

    The jaccard cell carries no profile metric and is stored under "none", whatever metric
    the figure happens to be displaying, so every selector goes through this helper rather
    than assembling the tuple by hand.
    """
    return (reference, "none" if model == "jaccard" else metric, model)


def _display_metric() -> str:
    """The profile metric the diagnostic figures show when several are registered.

    The figures that compare exactly two cells, the dumbbell, the gap curve and the pair
    error grid, can only draw one metric at a time, and the rest are read from the CSVs.
    They draw SUMMARY_METRIC, the same metric the cross-scope summary row reports, so a
    figure and the summary row can never describe different metrics. Returning
    ACTIVE_METRICS[0] instead would have made the two agree only while the summary metric
    happened to sit first in the list, and prepending a metric would have split them
    silently. The fallback covers the case where SUMMARY_METRIC is not active at all, which
    leaves the figures on the first active metric rather than on nothing.

    The bar figures show every cell of every metric and do not use this.
    """
    if SUMMARY_METRIC in ACTIVE_METRICS:
        return SUMMARY_METRIC
    return ACTIVE_METRICS[0] if ACTIVE_METRICS else "none"


def _metric_suffix() -> str:
    """", <metric>" for a figure title when more than one metric is active, else "".

    A single-metric run has nothing to disambiguate, so the titles stay as they read today.
    As soon as a second metric is registered the drawn metric has to be visible in the
    figure itself, since the figure shows one of several and the file name does not say
    which.
    """
    return f", {_display_metric()}" if len(ACTIVE_METRICS) > 1 else ""


def plot_ranker_comparison(results: pd.DataFrame, per_category: pd.DataFrame, out_dir) -> None:
    """
    Ranking accuracy of every grid cell, one stacked panel per reference.

    Drawn in the shared comparison grammar of utils.plotting, the same one Study B uses,
    so the two figures can be read against each other without re-learning the encoding.
    Colour marks the SERIES here rather than the cell, since each row carries two scores, so
    the headline cells are marked by bold tick labels instead.

    Two series per row. The pairwise ranker is the study's own model, and the regression on
    the same held-out pairs is the per-concept formulation applied to exactly those pairs, so
    the two formulations are compared on one scale rather than accuracy against R^2.

    Accuracy is printed beside each ranker bar together with its distance from chance in
    percentage points, because 0.54 and 0.67 look far more alike on a 0.4 to 0.8 axis than 4
    points above chance and 17 points above chance actually are. The per-category accuracies
    behind each mean are overlaid as light dots on the same row, since a mean over eight
    held-out categories can rest on one of them and a bar alone cannot show that.

    The two panels are the two references. Each is a self-contained arm carrying its own
    Jaccard baseline, so a profile cell is read against the set feature of ITS OWN reference
    and no gain is credited to the profile that really belongs to the change of reference.
    """
    if results.empty:
        return
    style, colors = COMPARISON_STYLE, COMPARISON_COLORS
    references = [reference for reference in REFERENCES if reference in set(results.reference)]
    if not references:
        return
    titles = {"label_word": "Label-word reference", "member_centroid": "Member-centroid reference"}

    # Height scales with the number of grid cells rather than sitting at a fixed 4.6 inches
    # per panel. Each reference draws one row per cell, and the grid is generated per
    # registered metric, so seven metrics turn six rows into thirty-six and a fixed height
    # overlaps every tick label with the bar above it.
    panel_rows = max(len(_grid_order(results[results.reference == reference]))
                     for reference in references)
    fig, axes = plt.subplots(
        len(references), 1, squeeze=False,
        figsize=(style["figsize"][0],
                 comparison_panel_height(panel_rows, grouped=True) * len(references)))
    width = style["grouped_bar_height"]
    has_reference_column = not per_category.empty and "reference" in per_category.columns

    for axis, reference in zip(axes.ravel(), references):
        arm = results[results.reference == reference]
        order = _grid_order(arm)
        labels = _grid_labels(order)
        frame = arm.set_index(["model", "metric"]).reindex(order)
        y_pos = np.arange(len(order))
        accuracy = frame["accuracy"].astype(float)

        axis.barh(y_pos + width / 2, accuracy, height=width,
                  color=colors["accent"], label="Pairwise ranker")
        axis.barh(y_pos - width / 2, frame["regression_accuracy"].astype(float), height=width,
                  color=colors["base"], label="Regression on the same pairs")
        axis.axvline(CHANCE_ACCURACY, color=colors["reference"], linewidth=1.8, linestyle="--",
                     label=f"Chance ({CHANCE_ACCURACY:.2f})")

        spread = per_category[per_category.reference == reference] if has_reference_column \
            else pd.DataFrame()
        for row, (model, metric) in enumerate(order):
            if spread.empty:
                break
            points = spread.loc[(spread.model == model) & (spread.metric == metric), "accuracy"]
            if points.empty:
                continue
            axis.scatter(points, np.full(len(points), row + width / 2), s=14, zorder=3,
                         color=colors["zero"], alpha=0.55, linewidth=0,
                         label="Per held-out category" if row == 0 else None)

        upper = float(np.nanmax(accuracy)) if accuracy.notna().any() else CHANCE_ACCURACY
        axis.set_xlim(0.3, max(0.8, upper) + 0.18)
        # Left at the row CENTRE, in the gap between the row's two bars, rather than beside
        # the ranker bar it describes. The per-category dots share the ranker bar's half of
        # the row, so aligning the text with that bar prints it straight through them.
        annotate_barh_values(
            axis, accuracy,
            lambda value: f"{value:.3f}  ({100 * (value - CHANCE_ACCURACY):+.1f} pp vs chance)")
        bold = [label for label, (model, _) in zip(labels, order) if model in HEADLINE_CELLS]
        style_comparison_axis(axis, labels, titles.get(reference, reference),
                              "Accuracy on held-out categories", bold=bold)
        comparison_legend(axis, ncol=4)

    set_suptitle(fig, "Which of two same-category concepts is more typical")
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    plt.savefig(out_dir / "typicality_ranker_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pair_similarity(results: pd.DataFrame, per_category: pd.DataFrame, out_dir) -> None:
    """
    Study B: agreement with the human pair ratings, and where it comes from.

    Left, every cell of the generated grid against the pair-weighted mean per-category
    Spearman, with the human noise ceiling drawn as a reference line. The ceiling, the square
    root of the split-half reliability, is the agreement a model free of rater noise would reach,
    so an agreement of 0.58 is 62 percent of the way to it, and no model can pass that line.

    Right, the same comparison resolved per held-out category, the Jaccard cell against the
    {J, S} cell. This panel exists because gains from the layer profile elsewhere in this
    module turned out to rest on one or two categories, so a mean is not trustworthy here
    until the spread behind it is shown. Each category is drawn against its OWN ceiling,
    since those differ (0.914 for birds against 0.967 for vehicles) and a category cannot be
    blamed for a ceiling its raters set.

    Both panels index rows on (model, metric) rather than on the model name, because the same
    six cell names recur once per registered metric and a name-keyed index or pivot would
    collapse them onto each other.
    """
    if results.empty:
        return
    style, colors = COMPARISON_STYLE, COMPARISON_COLORS
    order = _grid_order(results)
    labels = _grid_labels(order)
    frame = results.set_index(["model", "metric"]).reindex(order)
    ceiling = float(frame["noise_ceiling_mean"].iloc[0])

    # Selected on the (model, metric) PAIR rather than on the first row of the grid order
    # carrying the model name. With a second metric registered there is one such row per
    # metric, and taking the first would draw whichever metric the grid happened to emit
    # first while the summary row reported _display_metric's choice.
    #
    # Resolved BEFORE the figure is built, because the right panel's row count decides how
    # much of its column it is given.
    base_key = next((key for key in order if key[0] == "jaccard"), None)
    rich_key = next((key for key in order
                     if key == (HEADLINE_CELLS[1], _display_metric())), None)
    detail = pd.DataFrame()
    if base_key is not None and rich_key is not None and not per_category.empty:
        wanted = {base_key, rich_key}
        detail = per_category[[key in wanted for key
                               in zip(per_category.model, per_category.metric)]]
    pivot = pd.DataFrame()
    if not detail.empty:
        # Pivoted on the (model, metric) pair joined into one label rather than on the model
        # name, which stops being unique the moment a second metric is registered.
        cell_of = {base_key: "base", rich_key: "rich"}
        pivot = (detail.assign(cell=[cell_of[key] for key
                                     in zip(detail.model, detail.metric)])
                 .pivot(index="category", columns="cell", values="rho")
                 .reindex(columns=["base", "rich"]).dropna().sort_values("rich"))

    # The figure is sized on the LEFT panel, which carries one row per grid cell and so grows
    # with the number of registered metrics. The right panel carries one row per held-out
    # category, eight of them however many metrics are active, so it is given only the top
    # share of its column. Stretching eight bars over a figure sized for thirty-six would draw
    # them as slabs an inch and a half thick.
    # min_height is the historical fixed height, so a run with one registered metric, six
    # rows, reproduces the figure this replaced rather than shrinking it.
    height = comparison_panel_height(len(order), min_height=style["figsize"][1])
    fig = plt.figure(figsize=(style["figsize"][0], height))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])
    left_axis = fig.add_subplot(outer[0, 0])

    y_pos = np.arange(len(order))
    highlight = {"jaccard": colors["base"], HEADLINE_CELLS[1]: colors["accent"]}
    values = frame["mean_category_spearman"].astype(float)
    left_axis.barh(y_pos, values, height=style["bar_height"],
                   color=[highlight.get(model, colors["muted"]) for model, _ in order])
    left_axis.axvline(ceiling, color=colors["reference"], linewidth=1.8, linestyle="--",
                      label=f"Human noise ceiling ({ceiling:.3f})")
    left_axis.axvline(0.0, color=colors["zero"], linewidth=1.0, linestyle=":")
    left_axis.set_xlim(min(0.0, float(values.min()) - 0.05), ceiling + 0.10)
    annotate_barh_values(left_axis, values,
                         lambda value: f"{value:.3f}  ({value / ceiling:.0%} of ceiling)")
    bold = [label for label, (model, _) in zip(labels, order) if model in HEADLINE_CELLS]
    style_comparison_axis(left_axis, labels, "Agreement with human pair similarity",
                          "Spearman ρ with human ratings, weighted mean over categories", bold=bold)
    comparison_legend(left_axis, ncol=2)

    if not pivot.empty:
        share = min(1.0, comparison_panel_height(len(pivot)) / height)
        inner = outer[0, 1].subgridspec(2, 1, height_ratios=[share, max(1e-3, 1.0 - share)])
        right_axis = fig.add_subplot(inner[0, 0])

        base_label, rich_label = _grid_labels([base_key, rich_key])
        y = np.arange(len(pivot))
        width = style["grouped_bar_height"]
        right_axis.barh(y + width / 2, pivot["rich"], height=width, color=colors["accent"],
                        label=rich_label.replace("_", " "))
        right_axis.barh(y - width / 2, pivot["base"], height=width, color=colors["base"],
                        label=base_label.replace("_", " "))
        # Each category's own ceiling, as a tick, since they differ enough to matter.
        ceilings = detail.drop_duplicates("category").set_index("category")["noise_ceiling"]
        for index, category in enumerate(pivot.index):
            right_axis.plot([ceilings[category]], [index], marker="|", markersize=16,
                            color=colors["reference"], markeredgewidth=2.2,
                            label="Category noise ceiling" if index == 0 else None)
        right_axis.set_xlim(0.0, 1.0)
        style_comparison_axis(right_axis, list(pivot.index), "Per held-out category",
                              "Spearman ρ with human ratings, held-out category")
        comparison_legend(right_axis, ncol=3)

    fig.tight_layout()
    plt.savefig(out_dir / "pair_similarity_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _cell(frame: pd.DataFrame, model: str, column: str, **keys) -> float:
    """One cell of a results table filtered on model plus any extra key columns."""
    if frame.empty or column not in frame.columns:
        return np.nan
    mask = frame.model == model
    for key, value in keys.items():
        mask &= frame[key] == value
    row = frame.loc[mask]
    return float(row[column].iloc[0]) if not row.empty and pd.notna(row[column].iloc[0]) else np.nan


def _summary(rank_results: pd.DataFrame, pair_results: pd.DataFrame) -> dict:
    """This module's row of the cross-scope comparison table, one headline per study
    plus the deltas the module exists to measure.

    A summary row carries one number per column, so with several profile metrics active the
    "jaccard_profile" model name alone is ambiguous, one row exists per (model, metric)
    pair. Every profile-cell lookup below therefore pins metric=SUMMARY_METRIC explicitly
    rather than taking whichever row happens to come first, which used to be a silent,
    unnamed choice of the first registered metric once a second one was added. The jaccard
    cell needs no such key, its rows carry metric="none" by construction (build_feature_grid)
    and there is exactly one of them. SUMMARY_LABELS folds SUMMARY_METRIC into the text of the
    affected labels so the reported metric is visible on the plot and not just in this
    function. With today's single active metric SUMMARY_METRIC is the only metric that could
    ever be selected, so this is a correctness fix with no numeric effect on the current run.
    The per-metric detail for every registered metric still lives in each study's own
    comparison CSV. The comparison columns of Study A (delta_accuracy_vs_jaccard and its
    companions) are created only when at least one category survived the paired test, so
    _cell checks the column exists before reading it and an all-empty run yields NaN rather
    than a KeyError.
    """
    label, member = {"reference": "label_word"}, {"reference": "member_centroid"}
    return {
        "rank_acc_jaccard": _cell(rank_results, "jaccard", "accuracy", **label, metric="none"),
        "rank_acc_jaccard_profile": _cell(rank_results, "jaccard_profile", "accuracy", **label,
                                          metric=SUMMARY_METRIC),
        "rank_acc_delta_profile": _cell(rank_results, "jaccard_profile", "delta_accuracy_vs_jaccard", **label,
                                        metric=SUMMARY_METRIC),
        "rank_acc_delta_bands": _cell(rank_results, "jaccard_bands", "delta_accuracy_vs_jaccard", **label,
                                      metric="none"),
        "rank_acc_centroid_jaccard_profile": _cell(rank_results, "jaccard_profile", "accuracy", **member,
                                                   metric=SUMMARY_METRIC),
        "pair_sim_rho_jaccard": _cell(pair_results, "jaccard", "mean_category_spearman", metric="none"),
        "pair_sim_rho_jaccard_profile": _cell(pair_results, "jaccard_profile", "mean_category_spearman",
                                              metric=SUMMARY_METRIC),
        "pair_sim_delta_profile": _cell(pair_results, "jaccard_profile", "delta_vs_jaccard",
                                        metric=SUMMARY_METRIC),
        "pair_sim_delta_bands": _cell(pair_results, "jaccard_bands", "delta_vs_jaccard", metric="none"),
    }


# Bin edges for the accuracy-against-gap curve. The last edge exceeds the 0 to 1 rating
# range so the top bin is closed.
GAP_BINS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.50]


def plot_category_dumbbell(per_category: pd.DataFrame, out_dir) -> None:
    """
    Per held-out category, the Jaccard cell's accuracy joined to the {J, S} cell's, one
    panel per reference.

    The pooled mean hides that the profile features help enormously in one category and hurt
    badly in another. A dumbbell shows direction and size per category at a glance, which is
    the honest way to present a mean that can rest on one or two categories.

    Each panel is one reference and joins that reference's OWN two cells, so the arrow length
    reads as the gain from the profile features within that arm and never mixes in the
    difference between the label word and the member centroid.

    Rows are selected on the (model, metric) pair. With several metrics registered only
    _display_metric's choice is drawn, since a dumbbell compares exactly two cells, and the
    rest are read from ranker_per_category.csv. That metric is named in the legend and the
    title whenever more than one is active.
    """
    if per_category.empty or "reference" not in per_category.columns:
        return
    metric = _display_metric()
    references = [reference for reference in REFERENCES
                  if reference in set(per_category.reference)]
    if not references:
        return
    titles = {"label_word": "Label-word reference", "member_centroid": "Member-centroid reference"}

    panels = []
    for reference in references:
        arm = per_category[per_category.reference == reference]
        base = arm[(arm.model == "jaccard")].set_index("category")["accuracy"]
        rich = arm[(arm.model == HEADLINE_CELLS[1])
                   & (arm.metric == metric)].set_index("category")["accuracy"]
        shared = sorted(set(base.index) & set(rich.index), key=lambda c: rich[c] - base[c])
        if shared:
            panels.append((reference, base, rich, shared))
    if not panels:
        return

    height = max(len(shared) for _, _, _, shared in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.0 * len(panels), 0.5 * height + 2.8),
                             squeeze=False)
    for axis, (reference, base, rich, shared) in zip(axes.ravel(), panels):
        for row, category in enumerate(shared):
            improved = rich[category] >= base[category]
            axis.plot([base[category], rich[category]], [row, row],
                      color="tab:green" if improved else "tab:red", linewidth=2, zorder=1)
            axis.scatter([base[category]], [row], color="grey", s=55, zorder=2,
                         label="jaccard" if row == 0 else "")
            axis.scatter([rich[category]], [row], color="black", s=55, zorder=3,
                         label=f"jaccard + profile{_metric_suffix()}" if row == 0 else "")
            axis.annotate(f"{100 * (rich[category] - base[category]):+.1f}",
                          (max(base[category], rich[category]) + 0.005, row),
                          va="center", fontsize=9)
        axis.axvline(CHANCE_ACCURACY, color="black", linestyle=":", linewidth=1)
        axis.set_yticks(range(len(shared)))
        axis.set_yticklabels(shared)
        axis.set_xlabel("Pairwise ranking accuracy (held-out category)")
        set_title(axis, titles.get(reference, reference))
        axis.margins(x=0.12)
        # Below the axes rather than inside them, in the grammar comparison_legend uses, since
        # a legend box in any corner sits on top of one of the category rows.
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False,
                    fontsize=9)
    set_suptitle(fig, f"Where the profile features help and where they hurt{_metric_suffix()}")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_dir / "ranker_category_dumbbell.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_by_gap(per_pair: dict, out_dir) -> None:
    """
    Accuracy against how decisively the humans separated the two concepts of a pair.

    Generalises the single RANK_MARGIN cutoff into a curve. A model that has learned the
    construct is right where the humans were decisive and near chance where they were not, so
    a flat line here would mean the accuracy is not tracking the rating at all.

    Why bin at all. Accuracy is a property of a SET of pairs, since a single pair is either
    right or wrong, so the curve needs groups of pairs wide enough to estimate a proportion
    from. The edges are unequal on purpose, narrow where the pairs crowd together near zero
    and wide out in the sparse tail, which keeps each point resting on a few hundred pairs
    instead of letting the tail points swing on a handful. The count is therefore part of
    reading the curve rather than decoration, so it is drawn against the bin's own boundary,
    with the shaded bands and the boundary rules making the grouping explicit.

    Two curves, the Jaccard cell and the {J, S} cell, both on the label-word reference,
    selected through _pair_key because per_pair is keyed on (reference, metric, model), with
    the profile curve's legend entry naming its metric when more than one is active. Every
    cell of every reference would be twenty-two overlapping lines, which shows nothing, and
    the centroid arm's own curves are read from its accuracy column instead.
    """
    reference = "label_word"
    metric = _display_metric()
    shown = {}
    for model in HEADLINE_CELLS:
        frame = per_pair.get(_pair_key(reference, model, metric))
        if frame is not None and not frame.empty:
            suffix = "" if model == "jaccard" else _metric_suffix()
            shown[f'{model.replace("_", " ")}{suffix}'] = frame
    if not shown:
        return

    fig, axis = plt.subplots(figsize=(10.5, 5.6))

    # Alternating bands so the reader sees which pairs were pooled into each marker. The
    # legend entry hangs off a shaded band rather than a faint one so its swatch is visible.
    for index, (left, right) in enumerate(zip(GAP_BINS[:-1], GAP_BINS[1:])):
        axis.axvspan(left, right, color="0.5",
                     alpha=0.10 if index % 2 else 0.03, linewidth=0, zorder=0,
                     label="Gap bin, marker at its midpoint, n at its upper edge"
                           if index == 1 else "")
    for edge in GAP_BINS:
        axis.axvline(edge, color="0.65", linewidth=0.7, zorder=1)

    for name, frame in shown.items():
        binned = pd.cut(frame["gap"].abs(), GAP_BINS, right=False)
        grouped = frame.groupby(binned, observed=True)["correct"].agg(["mean", "size"])
        centres = [interval.mid for interval in grouped.index]
        axis.plot(centres, grouped["mean"], marker="o", label=name, zorder=3)

    # Pair counts sit on the bin's UPPER boundary, so "n" reads as "this many pairs fall in
    # the band that closes here", rather than floating at an arbitrary height mid-band.
    counts = next(iter(shown.values()))
    binned = pd.cut(counts["gap"].abs(), GAP_BINS, right=False)
    for interval, size in binned.value_counts().sort_index().items():
        axis.annotate(f"n={int(size)}", (interval.right, 0.985), fontsize=8, rotation=90,
                      ha="right", va="top", color="0.35", zorder=4)

    axis.axhline(0.5, color="black", linestyle=":", linewidth=1, zorder=2,
                 label="Chance (0.5)")
    axis.axvline(RANK_MARGIN, color="tab:red", linestyle="--", linewidth=1.2, zorder=2,
                 label=f"RANK_MARGIN = {RANK_MARGIN}, the accuracy_clear cutoff")

    axis.set_xlabel(
        "Gap in human typicality between the two concepts of a pair,  | τ(a) − τ(b) |\n"
        "τ compacts a concept's pairwise similarity judgments into a single typicality "
        "score:\naveraged over raters, then over its category co-members, on the 1 to 7 "
        "rating scale",
        fontsize=9)
    axis.set_ylabel("Pairwise ranking accuracy")
    axis.set_xlim(GAP_BINS[0], GAP_BINS[-1])
    axis.set_ylim(0.4, 1.0)
    axis.set_xticks(GAP_BINS)
    axis.tick_params(labelsize=9)
    set_title(axis, "Accuracy rises with how decisively humans separated the pair")
    axis.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(out_dir / "ranker_accuracy_by_gap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pair_errors(per_pair: dict, design: pd.DataFrame, out_dir,
                     model: str = HEADLINE_CELLS[1], reference: str = "label_word") -> None:
    """
    Per category, a concept-by-concept grid of which pairs were ranked wrongly.

    Concepts are ordered by human typicality, so a model that gets the ordering roughly right
    shows scattered errors near the diagonal, where neighbouring concepts are hardest to
    separate. Contiguous blocks away from the diagonal mean something is systematically
    inverted, which is the shape to look for in a category scoring below chance.

    Drawn for the {J, S} cell on the label-word reference by default, which is the model the
    module's headline claim rests on, so the errors shown are the errors of the claim. The
    selection goes through _pair_key since per_pair is keyed on (reference, metric, model),
    and the drawn metric is named in the title when more than one is active.
    """
    frame = per_pair.get(_pair_key(reference, model, _display_metric()))
    if frame is None or frame.empty:
        return
    categories = sorted(frame["category"].unique())
    columns = min(4, len(categories))
    rows = int(np.ceil(len(categories) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 4.6 * rows), squeeze=False)

    for axis, category in zip(axes.ravel(), categories):
        members = (design[design["category"] == category]
                   .sort_values(TARGET, ascending=False)["concept"].tolist())
        position = {concept: index for index, concept in enumerate(members)}
        grid = np.full((len(members), len(members)), np.nan)
        subset = frame[frame["category"] == category]
        for concept_a, concept_b, correct in zip(subset.concept_a, subset.concept_b, subset.correct):
            if concept_a in position and concept_b in position:
                first, second = sorted((position[concept_a], position[concept_b]))
                grid[second, first] = 1.0 if correct else 0.0
        axis.imshow(grid, cmap=ListedColormap(["#C0504D", "#5B8C5A"]), vmin=0, vmax=1, interpolation="nearest")
        set_title(axis, category.capitalize(), f"{100 * subset.correct.mean():.0f}% correct")
        axis.grid(False)
        axis.set_xticks(range(len(members)))
        axis.set_xticklabels(members, rotation=90, fontsize=5)
        axis.set_yticks(range(len(members)))
        axis.set_yticklabels(members, fontsize=5)
    for axis in axes.ravel()[len(categories):]:
        axis.set_visible(False)
    suffix = "" if model == "jaccard" else _metric_suffix()
    set_suptitle(fig, f"Misranked pairs, {model.replace('_', ' ')}{suffix} on the "
                      f"{reference.replace('_', ' ')} reference, concepts ordered by human "
                      f"typicality (green correct, red wrong)")
    fig.tight_layout()
    fig.savefig(out_dir / "ranker_pair_errors.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# --- study B, human pair similarity as the target -------------------------------------
# Study B is fit on the same generated feature grid as Study A (build_feature_grid), rather
# than on a hand-written feature-set dictionary. These are PAIR quantities (a against b), not
# the concept-to-parent quantities the ranker differences, because the target is a value
# attached to the pair and is symmetric in its two members. Predicting a symmetric target
# from antisymmetric features would be incoherent.

# Below this many rated pairs a grouped correlation is not worth reporting.
MIN_PAIR_ROWS = 200


def build_pair_similarity_design(design: pd.DataFrame, expert_allocation_df: pd.DataFrame,
                                 metrics: list, axis: str = "block",
                                 text: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per within-category pair that humans actually rated.

    Columns: category, word_a, word_b (canonical order), human_similarity (1 to 7),
    jaccard_pct, the four band Jaccard columns, text_similarity when a text frame is given,
    and per metric profile_<metric> and profile_<metric>_z, the pair features of every
    active metric.

    Unlike Study A, which predicts a DIRECTION from an antisymmetric difference of
    per-concept features, this predicts a VALUE from symmetric pair features, so the
    quantities are section 2.2's pairwise matrices rather than section 2.1's concept-to-parent
    table. Predicting a symmetric target from antisymmetric features would be incoherent.

    axis="block" is the analysis default and only affects the profile columns, matching
    Study A, since Jaccard reads neuron identity and no axis change touches it.
    """
    lookup = human_pair_lookup()
    available = set(expert_allocation_df["concept"])
    concepts = [c for c in design["concept"] if c in available]
    if len(concepts) < 3:
        return pd.DataFrame()

    jaccard_vector = pair_similarity_vector(expert_allocation_df, concepts)
    band = 100.0 * band_jaccard(*depth_band_overlap(expert_allocation_df, concepts))
    frame = axis_frame(expert_allocation_df, axis)
    vectors = {}
    for metric in metrics:
        cols = profile_columns(metric)
        similarity_vector, z_vector = pair_layer_profile_vectors(frame, concepts, metric=metric)
        vectors[cols["S"]] = similarity_vector
        vectors[cols["z"]] = z_vector
    category_of = dict(zip(design["concept"], design["category"]))

    rows, cursor = [], 0
    for first in range(len(concepts)):
        for second in range(first + 1, len(concepts)):
            word_a, word_b = concepts[first], concepts[second]
            key = (word_a, word_b) if word_a < word_b else (word_b, word_a)
            if category_of.get(word_a) == category_of.get(word_b) and key in lookup:
                row = {"category": category_of[word_a], "word_a": key[0], "word_b": key[1],
                       "human_similarity": lookup[key],
                       "jaccard_pct": 100.0 * jaccard_vector[cursor]}
                row.update({column: band[index, first, second] for index, column in enumerate(BAND_COLUMNS)})
                if text is not None:
                    row["text_similarity"] = text.loc[word_a, word_b]
                row.update({name: vec[cursor] for name, vec in vectors.items()})
                rows.append(row)
            cursor += 1
    return pd.DataFrame(rows)


def run_pair_similarity(design: pd.DataFrame, expert_allocation_df: pd.DataFrame,
                        metrics: list, axis: str = "block",
                        text: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Predict the human-rated similarity of a pair from the expert similarity of that pair,
    over every cell of the generated feature grid (build_feature_grid).

    This is the question the supervisor asked directly, and it replaces predicting the
    per-item typicality proxy, which was itself derived by averaging each word's row of this
    same human similarity matrix.

    Categories are held out whole, so the model must generalise to a category it never saw.
    The target admits NO category-identity shortcut: the category is constant within every
    pair, so a model given only category identity scores at chance. That is the trap
    a per-concept typicality target had to guard against, and here it is closed by construction.

    Every grid cell is fit on the SAME rows. fitted_columns is built in a first pass over
    the whole grid before any row is dropped, then the pair table is dropped once over the
    union of every column any cell uses plus the target, and MIN_PAIR_ROWS is checked on
    that post-dropna table before any model is fit. profile_<metric>_z is NaN below
    MIN_PROFILE_EXPERTS, so a per-cell dropna would silently give the jaccard cell more
    training rows than the profile cells and the resulting scores would not be comparable,
    the same identical-rows requirement study_a_columns and study_b_columns document.

    Every cell is fitted by within_category_predictions on within-category rank scores of its
    features and of the rated similarity, so a weight answers which pair is more similar inside
    a category and cannot be bent by the category means, and group_cv_r2 is read on those
    rank scores of the target.

    Returns (results, per_category, fold_weights, table), all four empty when too few pairs
    survive. fold_weights carries the weight per feature and held-out category with model and
    metric columns, and table is the pair table after the shared dropna. results carries
    one row per grid cell keyed by (model, metric), with mean_category_spearman the
    pair-weighted mean of the per-category out-of-fold Spearman coefficients, the noise
    ceiling weighted alike, and per nested comparison the paired t over the held-out
    categories. per_category carries the per-category rho, its noise ceiling, and
    rho_over_ceiling for every (model, metric, category) triple with at least 10 pairs.
    """
    empty = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    table = build_pair_similarity_design(design, expert_allocation_df, metrics, axis=axis, text=text)
    if table.empty:
        return empty

    grid = build_feature_grid(metrics, with_text=text is not None)
    fitted_columns = {}
    for cell in grid:
        cols = profile_columns(cell["metric"]) if cell["metric"] != "none" else {}
        fitted_columns[(cell["model"], cell["metric"])] = resolve_pair_features(cell, cols)

    # The single shared dropna, over every column any cell uses plus the target, applied once
    # before any cell is fit so all six cells train on exactly the same rows. A per-cell
    # dropna would give the jaccard-only cell more rows than the profile cells, since
    # profile_<metric>_z is undefined below MIN_PROFILE_EXPERTS, and the scores would then be
    # incomparable.
    all_columns = sorted({c for cols in fitted_columns.values() for c in cols}
                         | {"human_similarity"})
    table = table.dropna(subset=all_columns).reset_index(drop=True)
    if len(table) < MIN_PAIR_ROWS or table["category"].nunique() < 3:
        return empty

    ceilings = human_noise_ceiling()
    target = table["human_similarity"].to_numpy(dtype=float)
    groups = table["category"].to_numpy()
    n_groups = table["category"].nunique()
    counts = table["category"].value_counts()
    rated = counts[counts >= 10]
    keep = np.isin(groups, rated.index)
    mean_ceiling = float(sum(rated[c] * ceilings[c] for c in rated.index) / rated.sum())
    target_scores = rank_scores(target, groups)
    results, per_category, fold_weights = [], [], []

    for cell in grid:
        columns = fitted_columns[(cell["model"], cell["metric"])]
        features = table[columns].to_numpy(dtype=float)
        predicted, weights = within_category_predictions(features, target, groups, columns)
        fold_weights.append(weights.assign(model=cell["model"], metric=cell["metric"]))
        test = spearman_test(predicted[keep], target[keep], groups=groups[keep], n_draws=0)
        for category, n_pairs, rho in zip(test["groups"], test["n_k"], test["rho_k"]):
            per_category.append({"model": cell["model"], "metric": cell["metric"],
                                 "category": category, "n_pairs": int(n_pairs), "rho": round(rho, 4),
                                 "noise_ceiling": round(ceilings[category], 4),
                                 "rho_over_ceiling": round(rho / ceilings[category], 4)})
        results.append({"model": cell["model"], "metric": cell["metric"],
                        "features": " + ".join(columns), "n_pairs": len(table),
                        "n_categories": n_groups,
                        "mean_category_spearman": round(test["rho"], 4),
                        "noise_ceiling_mean": round(mean_ceiling, 4),
                        "rho_over_ceiling": round(test["rho"] / mean_ceiling, 4),
                        "group_cv_r2": round(float(r2_score(target_scores, predicted)), 4)})

    results_df, per_category = pd.DataFrame(results), pd.DataFrame(per_category)

    # Delta against jaccard, on the mean-over-categories reading, for every non-jaccard cell.
    jaccard_mean_rho = float(
        results_df.loc[results_df.model == "jaccard", "mean_category_spearman"].iloc[0])
    non_jaccard = results_df.model != "jaccard"
    results_df.loc[non_jaccard, "delta_mean_rho_vs_jaccard"] = (
        results_df.loc[non_jaccard, "mean_category_spearman"] - jaccard_mean_rho)

    # Paired t over the held-out categories for every nested_pairs comparison, on the row of
    # the FULLER cell, one column pair per reduced model since jaccard_profile_both has two
    # reduced models. Keyed on (model, metric), since a second registered metric would
    # otherwise collide on a shared cell name.
    rho_k = per_category.pivot_table(index="category", columns=["model", "metric"], values="rho")
    for reduced, full in nested_pairs(grid):
        both = rho_k.reindex(columns=[(full["model"], full["metric"]),
                                      (reduced["model"], reduced["metric"])]).dropna()
        t, p = stats.ttest_rel(both.iloc[:, 0], both.iloc[:, 1]) if len(both) >= 3 else (np.nan, np.nan)
        where = (results_df.model == full["model"]) & (results_df.metric == full["metric"])
        name = reduced["model"]
        results_df.loc[where, f"paired_t_vs_{name}"] = t
        results_df.loc[where, f"paired_t_p_vs_{name}"] = p
        (results_df.loc[where, f"delta_vs_{name}"], results_df.loc[where, f"delta_ci_low_vs_{name}"],
         results_df.loc[where, f"delta_ci_high_vs_{name}"]) = mean_difference_interval(
            both.iloc[:, 0] - both.iloc[:, 1])

    return results_df, per_category, pd.concat(fold_weights, ignore_index=True), table


# --- within-category fits, both studies --------------------------------------------------
# Holding out whole categories asks for one rule that fits every category. Here every category has its own weights,
# tested on its unseen pairs, words or members.
WITHIN_FIT_CELLS = {"jaccard": ("J",), "jaccard_bands": ("J", "B"), "jaccard_text": ("J", "s"),
                    "jaccard_text_bands": ("J", "s", "B")}
WITHIN_FIT_BASES = {"jaccard_bands": "jaccard", "jaccard_text_bands": "jaccard_text"}

# A training or test fold with fewer pairs than this gives no score.
MIN_FOLD_PAIRS = 10


def _finite_mean(values: list) -> float:
    """Mean of the finite values, NaN without one."""
    values = np.asarray(values, dtype=float)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else np.nan


def _category_rows(groups: np.ndarray) -> dict:
    """Row indices of every category."""
    return {category: np.flatnonzero(groups == category) for category in np.unique(groups)}


def _rank_columns(features: np.ndarray) -> np.ndarray:
    """Every feature column as rank scores."""
    return np.column_stack([rank_scores(column) for column in features.T])


def _fold_rho(features: np.ndarray, scores: np.ndarray, target: np.ndarray, train: np.ndarray,
              test: np.ndarray) -> float:
    """Spearman's rho of the test targets and the predictions of _model fitted on the training scores."""
    if min(len(train), len(test)) < MIN_FOLD_PAIRS:
        return np.nan
    return correlation(_model().fit(features[train], scores).predict(features[test]), target[test])


def within_pair_fold_rho(features: np.ndarray, target: np.ndarray, groups: np.ndarray, n_folds: int = 5,
                         seeds=range(10)) -> pd.Series:
    """Per category, the mean rho on its held-out pairs, which may share a word with the training pairs."""
    rho = {}
    for category, rows in _category_rows(groups).items():
        ranked, scores = _rank_columns(features[rows]), rank_scores(target[rows])
        folds = [fold for seed in seeds for fold in KFold(n_folds, shuffle=True, random_state=seed).split(rows)
                 ] if len(rows) >= n_folds else []
        rho[category] = _finite_mean([_fold_rho(ranked, scores[train], target[rows], train, test)
                                      for train, test in folds])
    return pd.Series(rho)


def word_fold_pairs(word_a: np.ndarray, word_b: np.ndarray, n_folds: int, seed: int) -> list:
    """(train, test) pair indices of a split of the words, a pair counting only when both its words fall on one side."""
    words = np.unique(np.concatenate([word_a, word_b]))
    if len(words) < n_folds:
        return []
    return [tuple(np.flatnonzero(np.isin(word_a, words[side]) & np.isin(word_b, words[side])) for side in split)
            for split in KFold(n_folds, shuffle=True, random_state=seed).split(words)]


def within_word_fold_rho(features: np.ndarray, target: np.ndarray, groups: np.ndarray, word_a: np.ndarray,
                         word_b: np.ndarray, n_folds: int = 3, seeds=range(20)) -> pd.Series:
    """Per category, the mean rho on the pairs of held-out words, none of which the model saw in training."""
    rho = {}
    for category, rows in _category_rows(groups).items():
        ranked, rated = _rank_columns(features[rows]), target[rows]
        rho[category] = _finite_mean([_fold_rho(ranked, rank_scores(rated[train]), rated, train, test)
                                      for seed in seeds
                                      for train, test in word_fold_pairs(word_a[rows], word_b[rows], n_folds, seed)])
    return pd.Series(rho)


def _ordered_member_pairs(typicality: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Every pair of the members whose typicality differs, as rows of two indices."""
    first, second = (members[side] for side in np.triu_indices(len(members), 1))
    return np.column_stack([first, second])[typicality[first] != typicality[second]]


def within_member_fold_accuracy(features: np.ndarray, typicality: np.ndarray, groups: np.ndarray, n_folds: int = 5,
                                seeds=range(10)) -> pd.DataFrame:
    """Per category, the accuracy of the ranker on the pairs of held-out members, and the number of tested pairs."""
    rows_out = {}
    for category, rows in _category_rows(groups).items():
        ranked, rated, hits = _rank_columns(features[rows]), typicality[rows], []
        for seed in seeds if len(rows) >= n_folds and np.ptp(ranked, axis=0).any() else ():
            for train, test in KFold(n_folds, shuffle=True, random_state=seed).split(rows):
                fit, held = _ordered_member_pairs(rated, train), _ordered_member_pairs(rated, test)
                if len(fit) < MIN_FOLD_PAIRS or not len(held):
                    continue
                difference, label = ranked[fit[:, 0]] - ranked[fit[:, 1]], rated[fit[:, 0]] > rated[fit[:, 1]]
                ranker = _ranker().fit(np.vstack([difference, -difference]), np.concatenate([label, ~label]))
                hits.append(ranker.predict(ranked[held[:, 0]] - ranked[held[:, 1]])
                            == (rated[held[:, 0]] > rated[held[:, 1]]))
        rows_out[category] = {"accuracy": float(np.concatenate(hits).mean()) if hits else np.nan,
                              "n_pairs": int(sum(map(len, hits)))}
    return pd.DataFrame.from_dict(rows_out, orient="index")


def within_fit_summary(scores: pd.DataFrame, sizes: pd.Series) -> pd.DataFrame:
    """Per cell, the size-weighted mean of its per-category scores and its gain over its base cell across categories."""
    rows = []
    for model in scores.columns:
        finite = scores[model].dropna()
        row = {
            "model": model,
            "score": float(np.average(finite, weights=sizes[finite.index])) if len(finite) else np.nan,
        }
        base = WITHIN_FIT_BASES.get(model)
        if base in scores.columns:
            gain = (scores[model] - scores[base]).dropna()
            mean, low, high = mean_difference_interval(gain)
            row |= {"compared_with": base, "delta_mean": mean, "delta_ci_low": low, "delta_ci_high": high,
                    "categories_improved": int((gain > 0).sum()), "categories_tested": len(gain),
                    "paired_t_p": float(stats.ttest_1samp(gain, 0).pvalue) if len(gain) >= 3 else np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def _within_fit_cells(with_text: bool) -> dict:
    """The within-category cells, those reading the text only with_text."""
    return {model: roles for model, roles in WITHIN_FIT_CELLS.items() if with_text or "s" not in roles}


def _long_scores(scores: pd.DataFrame, sizes: pd.Series, name: str) -> pd.DataFrame:
    """A category by cell table of scores as one row per cell and category, with the category's pair count."""
    return (scores.rename_axis("category").reset_index().melt("category", var_name="model", value_name=name)
            .assign(n_pairs=lambda frame: frame.category.map(sizes)))


def run_pair_within_fits(table: pd.DataFrame, with_text: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Study B's cells fitted inside every category and tested on new pairs and on new words, summary and categories."""
    target, groups = table["human_similarity"].to_numpy(dtype=float), table["category"].to_numpy()
    words, sizes = [table[side].to_numpy() for side in ("word_a", "word_b")], table["category"].value_counts()
    fits = {"pairs": lambda features: within_pair_fold_rho(features, target, groups),
            "words": lambda features: within_word_fold_rho(features, target, groups, *words)}
    columns = {
        model: resolve_pair_features({"roles": roles}, {}) for model, roles in _within_fit_cells(with_text).items()
    }
    summaries, details = [], []
    for split, fit in fits.items():
        rho = pd.DataFrame({model: fit(table[names].to_numpy(dtype=float)) for model, names in columns.items()})
        summaries.append(within_fit_summary(rho, sizes).assign(split=split))
        details.append(_long_scores(rho, sizes, "rho").assign(split=split))
    summary = pd.concat(summaries, ignore_index=True).rename(columns={"score": "mean_category_spearman"})
    return (summary.assign(features=summary.model.map(lambda model: " + ".join(columns[model]))),
            pd.concat(details, ignore_index=True))


def run_ranking_within_fits(design: pd.DataFrame, with_text: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Study A's cells fitted inside every category and tested on new members, summary and categories per reference."""
    typicality, groups = design[TARGET].to_numpy(dtype=float), design["category"].to_numpy()
    summaries, details = [], []
    for reference in REFERENCES:
        columns = {model: resolve_features({"roles": roles}, reference, {})
                   for model, roles in _within_fit_cells(with_text).items()}
        tested = {model: within_member_fold_accuracy(design[names].to_numpy(dtype=float), typicality, groups)
                  for model, names in columns.items()}
        accuracy = pd.DataFrame({model: frame["accuracy"] for model, frame in tested.items()})
        sizes = pd.DataFrame({model: frame["n_pairs"] for model, frame in tested.items()}).max(axis=1)
        summary = within_fit_summary(accuracy, sizes).rename(columns={"score": "accuracy"})
        summaries.append(summary.assign(features=summary.model.map(lambda model: " + ".join(columns[model])),
                                        reference=reference))
        details.append(_long_scores(accuracy, sizes, "accuracy").assign(reference=reference))
    return pd.concat(summaries, ignore_index=True), pd.concat(details, ignore_index=True)


# --- triplets and word-level bootstrap of the held-out predictions, Study B --------------
def held_out_cell_predictions(table: pd.DataFrame, cells: dict, metric: str = SUMMARY_METRIC) -> dict:
    """Leave-one-category-out predictions of the rated pairs for every cell, given as its roles, under one metric."""
    target, groups, predictions = table["human_similarity"].to_numpy(dtype=float), table["category"].to_numpy(), {}
    for model, roles in cells.items():
        columns = resolve_pair_features({"roles": roles}, profile_columns(metric))
        features = table[columns].to_numpy(dtype=float)
        predictions[model] = within_category_predictions(features, target, groups, columns)[0]
    return predictions


# Two pairs of a triplet whose ratings differ by at least this many points are clearly ordered by the raters.
CLEAR_TRIPLET_MARGIN = 1.0


def _triplet_differences(words: np.ndarray, word_a: np.ndarray, word_b: np.ndarray, values: np.ndarray) -> np.ndarray:
    """value(a, b) - value(a, c) for every anchor a and every two other words b and c, NaN where a pair is missing."""
    matrix = np.full((len(words), len(words)), np.nan)
    rows, columns = np.searchsorted(words, word_a), np.searchsorted(words, word_b)
    matrix[rows, columns] = matrix[columns, rows] = values
    first, second = np.triu_indices(len(words), 1)
    return (matrix[:, first] - matrix[:, second]).ravel()


def _order_agreement(human: np.ndarray, predicted: np.ndarray, margin: float = 0.0) -> tuple[float, int]:
    """Share of the triplets the raters order by more than a tie and at least margin that the prediction orders alike,
    a tie of the prediction counting one half, and their number."""
    keep = np.isfinite(human) & np.isfinite(predicted) & (human != 0) & (np.abs(human) >= margin)
    alike = np.where(predicted[keep] == 0, 0.5, np.sign(predicted[keep]) == np.sign(human[keep]))
    return (float(alike.mean()) if keep.any() else np.nan), int(keep.sum())


def triplet_agreement(prediction: np.ndarray, pair_table: pd.DataFrame,
                      clear_margin: float = CLEAR_TRIPLET_MARGIN) -> pd.DataFrame:
    """Per category, how often the prediction picks the word the raters judge more similar to the anchor, over all
    triplets and over the clearly ordered ones."""
    rows_out = {}
    for category, rows in _category_rows(pair_table["category"].to_numpy()).items():
        sides = [pair_table[side].to_numpy(dtype=str)[rows] for side in ("word_a", "word_b")]
        words = np.unique(np.concatenate(sides))
        human, predicted = (_triplet_differences(words, *sides, np.asarray(values, dtype=float)[rows])
                            for values in (pair_table["human_similarity"], prediction))
        share, n = _order_agreement(human, predicted)
        clear, n_clear = _order_agreement(human, predicted, clear_margin)
        rows_out[category] = {"agreement": share, "triplets": n, "agreement_clear": clear, "clear_triplets": n_clear}
    return pd.DataFrame.from_dict(rows_out, orient="index")


def rater_split_triplets(splits: int = 20, seed: int = 0) -> pd.Series:
    """Per category, how often one random half of the raters orders the triplets as the other half does, over splits."""
    rng, shares = np.random.default_rng(seed), {}
    for category in sorted(CATEGORY_FILES):
        values = []
        for _ in range(splits):
            first, second = human_half_ratings(category, rng)
            sides = [np.array(side) for side in zip(*first)]
            words = np.unique(np.concatenate(sides))
            predicted, human = (_triplet_differences(words, *sides, np.array(list(half.values())))
                                for half in (first, second))
            values.append(_order_agreement(human, predicted)[0])
        shares[category] = float(np.mean(values))
    return pd.Series(shares)


def run_pair_triplets(table: pd.DataFrame, with_text: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Triplet agreement of the held-out cells, of every quarter and of the text, summary and categories."""
    predictions = held_out_cell_predictions(table, _within_fit_cells(with_text))
    predictions |= {f"band_{band}": table[column].to_numpy(dtype=float) for band, column in enumerate(BAND_COLUMNS, 1)}
    if with_text:
        predictions["text"] = table["text_similarity"].to_numpy(dtype=float)
    detail = pd.concat([triplet_agreement(prediction, table).assign(model=model).rename_axis("category").reset_index()
                        for model, prediction in predictions.items()], ignore_index=True)
    scores, clear = (detail.pivot(index="category", columns="model", values=name)[list(predictions)]
                     for name in ("agreement", "agreement_clear"))
    sizes = detail.drop_duplicates("category").set_index("category")
    summary = within_fit_summary(scores, sizes.triplets).rename(columns={"score": "agreement"})
    summary["agreement_clear"] = within_fit_summary(clear, sizes.clear_triplets)["score"]
    return summary.assign(triplets=int(sizes.triplets.sum()), clear_triplets=int(sizes.clear_triplets.sum())), detail


WEIGHTED_MEAN_ROW = "weighted mean"
BOOTSTRAP_DRAWS = 1000


def _percentile_interval(draws: np.ndarray) -> tuple[float, float]:
    """2.5th and 97.5th percentile of the finite draws, NaN without one."""
    finite = draws[np.isfinite(draws)]
    return tuple(np.percentile(finite, [2.5, 97.5])) if len(finite) else (np.nan, np.nan)


def word_bootstrap_gain(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, groups: np.ndarray, word_a: np.ndarray,
                        word_b: np.ndarray, draws: int = BOOTSTRAP_DRAWS, seed: int = 0,
                        resample_categories: bool = False) -> pd.DataFrame:
    """Gain in Spearman's rho of pred_b over pred_a per category and in the pair-weighted mean, with its 95% interval
    over the words drawn with replacement, and over the categories too with resample_categories. The predictions stay
    fixed, and a draw that leaves a category constant is dropped there."""
    rng, observed, drawn = np.random.default_rng(seed), {}, []
    for category, rows in _category_rows(groups).items():
        words, position = np.unique(np.concatenate([word_a[rows], word_b[rows]]), return_inverse=True)
        counts = rng.multinomial(len(words), np.full(len(words), 1 / len(words)), size=draws)
        weights = np.vstack([np.ones(len(rows)), counts[:, position[:len(rows)]] * counts[:, position[len(rows):]]])
        rho_a, rho_b = (weighted_spearman(prediction[rows], y[rows], weights) for prediction in (pred_a, pred_b))
        observed[category] = (rho_b - rho_a)[0]
        drawn.append((rho_b - rho_a)[1:])
    observed, drawn = pd.Series(observed), np.column_stack(drawn)
    sizes = np.array([len(rows) for rows in _category_rows(groups).values()], dtype=float)

    def weighted(gains, size):
        finite = np.isfinite(gains)
        total = (size * finite).sum(axis=-1)
        return np.divide(np.where(finite, gains * size, 0).sum(axis=-1), total, out=np.full(np.shape(total), np.nan),
                         where=total > 0)

    chosen = rng.integers(0, len(sizes), size=drawn.shape) if resample_categories else np.arange(len(sizes))[None, :]
    mean_draws = weighted(np.take_along_axis(drawn, np.broadcast_to(chosen, drawn.shape), axis=1), sizes[chosen])
    table = pd.DataFrame(
        {
            category: (observed[category], *_percentile_interval(drawn[:, column]))
            for column, category in enumerate(observed.index)
        }
        | {WEIGHTED_MEAN_ROW: (float(weighted(observed.to_numpy(), sizes)), *_percentile_interval(mean_draws))}
    ).T
    return table.set_axis(["observed", "low", "high"], axis=1)


def run_pair_bootstrap(table: pd.DataFrame, with_text: bool = True) -> pd.DataFrame:
    """Every gain over the Jaccard cell, and of the quarters beside the text, with its word-level interval per category
    and its weighted mean under both resampling schemes."""
    comparisons = {model: "jaccard" for model in ADDED_VALUE_CELLS} | WITHIN_FIT_BASES
    cells = {model: roles for model, roles in (GRID_CELLS | WITHIN_FIT_CELLS).items()
             if model in {*comparisons, *comparisons.values()} and (with_text or "s" not in roles)}
    predictions = held_out_cell_predictions(table, cells)
    target, *labels = (table[column].to_numpy() for column in ("human_similarity", "category", "word_a", "word_b"))
    frames = []
    for model, base in comparisons.items():
        if model not in cells:
            continue
        fixed, drawn = (word_bootstrap_gain(predictions[base], predictions[model], target, *labels,
                                            resample_categories=resample) for resample in (False, True))
        for resampled, frame in (("words", fixed), ("words and categories", drawn.loc[[WEIGHTED_MEAN_ROW]])):
            frames.append(frame.rename_axis("category").reset_index().assign(model=model, compared_with=base,
                                                                             resampled=resampled))
    return pd.concat(frames, ignore_index=True)


# --- pooled agreement, and intact against masked sentences on identical pairs, Study B ------
def pooled_agreement(x: np.ndarray, y: np.ndarray, groups: np.ndarray, centred: bool) -> float:
    """Spearman's rho over all pairs together, with centred each category's mean rank removed from both variables."""
    x, y = rank_scores(np.asarray(x, dtype=float)), rank_scores(np.asarray(y, dtype=float))
    if centred:
        x, y = (
            values - pd.Series(values).groupby(np.asarray(groups)).transform("mean").to_numpy() for values in (x, y)
        )
    return correlation(x, y, ranks=False)


def run_pooled_agreement(table: pd.DataFrame, with_text: bool = True) -> pd.DataFrame:
    """Agreement of J, every J_b, S and s with the ratings within categories (rho_W), pooled, and pooled after removing
    each category's mean rank."""
    columns = {"jaccard": "jaccard_pct", **{f"band_{band}": column for band, column in enumerate(BAND_COLUMNS, 1)},
               "profile": profile_columns(SUMMARY_METRIC)["S"], **({"text": "text_similarity"} if with_text else {})}
    target, groups = table["human_similarity"].to_numpy(dtype=float), table["category"].to_numpy()
    return pd.DataFrame(
        [
            {
                "feature": name,
                "within_categories": spearman_test(table[column], target, groups=groups, n_draws=0)["rho"],
                "pooled": pooled_agreement(table[column], target, groups, centred=False),
                "pooled_centred": pooled_agreement(table[column], target, groups, centred=True),
                "n_pairs": len(table),
            }
            for name, column in columns.items()
        ]
    )


MIN_COMMON_PAIRS = 10


def pooled_cell_scores(table: pd.DataFrame, roles: tuple, metric: str = SUMMARY_METRIC) -> np.ndarray:
    """A cell's score of every pair on one scale for all categories: its features ranked over all pairs, weighted with
    the weights that the within-category model learned without the pair's category, scaled to an absolute sum of 1."""
    columns = resolve_pair_features({"roles": roles}, profile_columns(metric))
    features, groups = table[columns].to_numpy(dtype=float), table["category"].to_numpy()
    weights = within_category_predictions(features, table["human_similarity"].to_numpy(dtype=float), groups, columns)[1]
    weights = weights.pivot(index="held_out_category", columns="feature", values="weight").loc[groups, columns].to_numpy()
    scored = np.column_stack([rank_scores(column) for column in features.T])
    return (scored * weights).sum(axis=1) / np.abs(weights).sum(axis=1)


def common_pair_cells(intact_table: pd.DataFrame, masked_table: pd.DataFrame, cells: dict = GRID_CELLS,
                      metrics: tuple = REPRESENTATIVE_PROFILE_METRICS) -> pd.DataFrame:
    """Agreement of every cell with the ratings on the pairs that are in both tables, without the categories that keep
    fewer than ten of them: rho_W on the intact and on the masked sentences, and on the intact ones also pooled and
    pooled after removing each category's mean rank."""
    keys = ["category", "word_a", "word_b"]
    common = intact_table[keys].merge(masked_table[keys])
    common = common[common.groupby("category")["word_a"].transform("size") >= MIN_COMMON_PAIRS]
    tables = {name: common.merge(source, on=keys, how="left")
              for name, source in (("intact", intact_table), ("masked", masked_table))}
    target, groups = tables["intact"]["human_similarity"], tables["intact"]["category"]
    rows = []
    for metric in ("none", *metrics):
        chosen = {model: roles for model, roles in cells.items() if bool(METRIC_ROLES & set(roles)) == (metric != "none")}
        used = SUMMARY_METRIC if metric == "none" else metric
        for condition, table in tables.items():
            for model, prediction in held_out_cell_predictions(table, chosen, used).items():
                rows.append((condition, model, metric, spearman_test(prediction, table["human_similarity"],
                                                                     groups=table["category"], n_draws=0)["rho"]))
        for model, roles in chosen.items():
            score = pooled_cell_scores(tables["intact"], roles, used)
            rows += [(condition, model, metric, pooled_agreement(score, target, groups, centred=centred))
                     for condition, centred in (("pooled", False), ("pooled_centred", True))]
    return pd.DataFrame(rows, columns=["condition", "model", "metric", "value"]).assign(
        n_pairs=len(common), n_categories=common["category"].nunique())


# --- reliability of the profile similarity and agreement per category, Study B -------------
PROFILE_RELIABILITY_SPLITS = 50


def count_profile_similarity(counts_a: np.ndarray, counts_b: np.ndarray) -> np.ndarray:
    """S of every row of two count tables, 100 times one minus their Jensen-Shannon divergence in bits."""
    a, b = (
        counts / counts.sum(axis=-1, keepdims=True)
        for counts in (np.asarray(counts_a, float), np.asarray(counts_b, float))
    )
    middle = (a + b) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        divergence = sum(np.where(p > 0, p * np.log2(p / middle), 0).sum(axis=-1) for p in (a, b)) / 2
    return 100 * (1 - divergence)


def profile_split_half_reliability(block_counts: pd.DataFrame, pair_table: pd.DataFrame,
                                   splits: int = PROFILE_RELIABILITY_SPLITS, seed: int = 0,
                                   units: int | None = None) -> pd.DataFrame:
    """Per category, how alike the pairs are ordered by S in two random halves of every word's expert units
    (Spearman-Brown corrected), with the mean S of the two halves of one word and of halves of two words. With units,
    larger sets are first cut at random to that size, in every split anew."""
    rng, counts = np.random.default_rng(seed), block_counts.to_numpy(dtype=int)
    rows_of = {word: row for row, word in enumerate(block_counts.index)}
    first, second = (pair_table[side].map(rows_of).to_numpy() for side in ("word_a", "word_b"))
    categories = _category_rows(pair_table["category"].to_numpy())
    collected = {category: [] for category in categories}
    for _ in range(splits):
        drawn = counts if units is None else np.array([rng.multivariate_hypergeometric(row, min(units, row.sum()))
                                                       for row in counts])
        half = np.array([rng.multivariate_hypergeometric(row, row.sum() // 2) for row in drawn])
        within = count_profile_similarity(half, drawn - half)
        between = [count_profile_similarity(part[first], part[second]) for part in (half, drawn - half)]
        for category, rows in categories.items():
            members = np.unique(np.concatenate([first[rows], second[rows]]))
            rho = correlation(between[0][rows], between[1][rows])
            collected[category].append(
                (within[members].mean(), np.mean([s[rows] for s in between]), spearman_brown(rho))
            )
    table = pd.DataFrame({category: np.nanmean(values, axis=0) for category, values in collected.items()},
                         index=["same_word", "different_words", "reliability"]).T
    return table.assign(n_pairs=[len(rows) for rows in categories.values()])


def run_profile_reliability(expert_df: pd.DataFrame, pair_table: pd.DataFrame) -> pd.DataFrame:
    """The reliability of S with every expert set whole and cut to the lower quartile of the set sizes."""
    words = sorted({*pair_table["word_a"], *pair_table["word_b"]})
    counts = pd.DataFrame(decoding_counts(expert_df, words)[0][WHOLE_MODEL].astype(int), index=words)
    quartile = int(np.percentile(counts.sum(axis=1), 25))
    frames = []
    for name, units in (("all units", None), ("equal size", quartile)):
        table = profile_split_half_reliability(counts, pair_table, units=units)
        table.loc[WEIGHTED_MEAN_ROW] = [
            *np.average(table.iloc[:, :3], axis=0, weights=table.n_pairs),
            table.n_pairs.sum(),
        ]
        frames.append(table.rename_axis("category").reset_index().assign(expert_sets=name, units=units))
    return pd.concat(frames, ignore_index=True)


# Series of the per-category figure, with the vertical offset of its marker inside a category's row.
AGREEMENT_SERIES = {
    "jaccard": {"label": "{J}", "color": "primary", "marker": "D", "area": 0.8, "filled": True, "offset": -0.27},
    "jaccard_bands": {
        "label": "{J, $J_1$..$J_4$}",
        "color": "primary",
        "marker": "^",
        "area": 1.6,
        "filled": True,
        "offset": -0.09,
    },
    "profile": {"label": "{S}", "color": "secondary", "marker": "o", "area": 1, "filled": True, "offset": 0.09},
    "profile_given_jaccard": {
        "label": "$S$ given $J$",
        "color": "secondary",
        "marker": "o",
        "area": 1,
        "filled": False,
        "offset": 0.27,
    },
}


def per_category_agreement(pair_per_category: pd.DataFrame, pair_table: pd.DataFrame,
                           metric: str = SUMMARY_METRIC) -> pd.DataFrame:
    """rho_k with the ratings of the held-out {J}, {J, J_1..J_4} and {S} and of S with J partialled out, every category
    and the pair-weighted mean, with the noise ceiling."""
    pick = lambda model, name: (
        pair_per_category[(pair_per_category.model == model) & (pair_per_category.metric == name)].set_index("category")
    )
    base = pick("jaccard", "none").sort_index()
    table = pd.DataFrame({"jaccard": base.rho, "jaccard_bands": pick("jaccard_bands", "none").rho,
                          "profile": pick("profile", metric).rho})
    given = spearman_test(pair_table[profile_columns(metric)["S"]], pair_table["human_similarity"],
                          controls=(pair_table["jaccard_pct"],), groups=pair_table["category"], n_draws=0)
    table["profile_given_jaccard"] = pd.Series(dict(zip(given["groups"], given["rho_k"])))
    table = table.assign(noise_ceiling=base.noise_ceiling, n_pairs=base.n_pairs)
    table.loc[WEIGHTED_MEAN_ROW] = [*np.average(table.iloc[:, :-1], axis=0, weights=table.n_pairs), table.n_pairs.sum()]
    return table.astype({"n_pairs": int})


def plot_per_category_agreement(
    table: pd.DataFrame, path, print_width: float = None, xlim: tuple = (-0.4, 1.0)
) -> None:
    """One row per category, alphabetical from the top, one marker per series, the weighted mean below a rule."""
    printing = print_width is not None
    body = table.drop(WEIGHTED_MEAN_ROW)
    rows = pd.concat([body.sort_index(), table.loc[[WEIGHTED_MEAN_ROW]]])
    heights = np.append(np.arange(len(body)), len(body) + 0.4)
    size = 16 if printing else 42
    with print_style(printing):
        fig, axis = plt.subplots(figsize=(print_width, 2.6) if printing else (6.5, 5.2))
        axis.axvline(0, color=DETAIL_COLOR, linewidth=0.8, zorder=1)
        axis.axhline(len(body) - 0.3, color=DETAIL_COLOR, linewidth=0.5, zorder=1)
        axis.scatter(rows.noise_ceiling, heights, marker="|", s=4 * size, color=DETAIL_COLOR, linewidth=1.0, zorder=2,
                     label="noise_ceiling")
        handles = []
        for name, style in AGREEMENT_SERIES.items():
            color, filled = SERIES_COLORS[style["color"]], style["filled"]
            look = {"color": color if filled else "white", "edgecolor": "white" if filled else color,
                    "linewidth": 0.4 if filled else 0.9}
            axis.scatter(
                rows[name],
                heights + style["offset"],
                s=size * style["area"],
                marker=style["marker"],
                zorder=3,
                label=name,
                **look,
            )
            handles.append(Line2D([], [], ls="", marker=style["marker"], markersize=np.sqrt(size * style["area"]),
                                  markerfacecolor=look["color"], markeredgecolor=look["edgecolor"],
                                  markeredgewidth=look["linewidth"], label=style["label"]))
        handles.append(Line2D([], [], ls="", marker="|", markersize=7, color=DETAIL_COLOR, label="Noise ceiling"))
        axis.set_yticks(heights, [*body.sort_index().index, "Weighted mean"])
        axis.set_ylim(heights[-1] + 0.6, -0.6)
        axis.set_xlim(*xlim)
        axis.set_xlabel(r"Agreement with the ratings, $\rho_k$")
        axis.tick_params(axis="y", length=0)
        if not printing:
            axis.set_title("Agreement with the similarity ratings per category")
        fig.tight_layout()
        legend_below([axis], handles, [handle.get_label() for handle in handles], ncol=3)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


# --- added value over the Jaccard index, both studies ------------------------------------

ADDED_VALUE_CELLS = ("jaccard_profile", "jaccard_profile_z", "jaccard_bands", "jaccard_text")
ADDED_VALUE_LABELS = {"jaccard_profile": "{J, S}", "jaccard_profile_z": "{J, z}",
                      "jaccard_bands": "{J, $J_1$..$J_4$}", "jaccard_text": "{J, s}\npositive control"}
ADDED_VALUE_PANELS = [("A", "label_word", "Typicality, category name", "Accuracy difference from {J}"),
                      ("A", "member_centroid", "Typicality, other members", "Accuracy difference from {J}"),
                      ("B", "pairs", "Pair similarity", r"Spearman $\rho_k$ difference from {J}")]
ADDED_VALUE_COLUMNS = ["study", "reference", "model", "metric", "delta_mean", "ci_low", "ci_high",
                       "categories_improved", "categories_tested", "paired_t_p"]


def added_value_deltas(rank_per_category: pd.DataFrame, pair_per_category: pd.DataFrame,
                       metric: str = SUMMARY_METRIC) -> pd.DataFrame:
    """Per category, each added-value cell minus the Jaccard cell of its own arm, Study A per reference and Study B."""
    arms = []
    if not rank_per_category.empty:
        arms += [("A", reference, frame, "accuracy") for reference, frame in rank_per_category.groupby("reference")]
    if not pair_per_category.empty:
        arms.append(("B", "pairs", pair_per_category, "rho"))
    rows = []
    for study, reference, frame, value in arms:
        base = frame[frame.model == "jaccard"].set_index("category")[value]
        for model in ADDED_VALUE_CELLS:
            cell_metric = metric if METRIC_ROLES & set(GRID_CELLS[model]) else "none"
            rich = frame[(frame.model == model) & (frame.metric == cell_metric)].set_index("category")[value]
            rows += [{"study": study, "reference": reference, "model": model, "metric": cell_metric,
                      "category": category, "delta": float(rich[category] - base[category])}
                     for category in sorted(rich.index.intersection(base.index))]
    return pd.DataFrame(rows, columns=["study", "reference", "model", "metric", "category", "delta"])


def added_value_summary(deltas: pd.DataFrame) -> pd.DataFrame:
    """Mean per-category difference with its t interval, categories improved and the paired p, per study, arm and cell."""
    rows = []
    for (study, reference, model, metric), group in deltas.groupby(["study", "reference", "model", "metric"],
                                                                   sort=False):
        mean, low, high = mean_difference_interval(group.delta)
        rows.append({"study": study, "reference": reference, "model": model, "metric": metric,
                     "delta_mean": mean, "ci_low": low, "ci_high": high,
                     "categories_improved": int((group.delta > 0).sum()), "categories_tested": len(group),
                     "paired_t_p": float(stats.ttest_1samp(group.delta, 0).pvalue) if len(group) >= 3 else np.nan})
    return pd.DataFrame(rows, columns=ADDED_VALUE_COLUMNS)


def plot_added_value(summary: pd.DataFrame, deltas: pd.DataFrame, path, print_width: float = None,
                     xlims: dict = None) -> None:
    """Mean gain of each cell over {J} with its 95% interval and per-category gains, one panel per arm, stacked in print."""
    panels = [panel for panel in ADDED_VALUE_PANELS
              if ((summary.study == panel[0]) & (summary.reference == panel[1])).any()]
    if not panels:
        return
    printing = print_width is not None
    cells = {panel: [m for m in ADDED_VALUE_CELLS
                     if ((summary.study == panel[0]) & (summary.reference == panel[1]) & (summary.model == m)).any()]
             for panel in panels}
    n_rows = max(len(rows) for rows in cells.values())
    dot, mean_size, line_width = (9, 22, 1.4) if printing else (22, 55, 2.2)
    shape, size = (((len(panels), 1), (print_width, len(panels) * (0.3 * n_rows + 0.8))) if printing
                   else ((1, len(panels)), (4.4 * len(panels), 0.7 * n_rows + 1.1)))
    with print_style(printing):
        fig, axes = plt.subplots(*shape, squeeze=False, figsize=size)
        for index, (axis, panel) in enumerate(zip(axes.ravel(), panels)):
            study, reference, title, xlabel = panel
            for y, model in enumerate(cells[panel]):
                row = summary[(summary.study == study) & (summary.reference == reference) & (summary.model == model)].iloc[0]
                values = deltas[(deltas.study == study) & (deltas.reference == reference)
                                & (deltas.model == model)].delta.to_numpy()
                color = SERIES_COLORS["muted"] if model == "jaccard_text" else SERIES_COLORS["primary"]
                axis.scatter(values, y + np.linspace(-0.2, 0.2, len(values)), s=dot, color=color, alpha=0.35,
                             linewidth=0, zorder=2)
                axis.plot([row.ci_low, row.ci_high], [y, y], color=color, linewidth=line_width, zorder=3)
                axis.scatter([row.delta_mean], [y], s=mean_size, color=color, edgecolor="white", linewidth=0.6,
                             zorder=4)
            axis.axvline(0, color=DETAIL_COLOR, linewidth=0.8, zorder=1)
            axis.set_yticks(range(len(cells[panel])))
            axis.set_yticklabels([ADDED_VALUE_LABELS[m] for m in cells[panel]])
            axis.tick_params(labelleft=printing or index == 0 or cells[panel] != cells[panels[index - 1]])
            axis.set_ylim(n_rows - 0.5, -0.5)
            if xlims and study in xlims:
                axis.set_xlim(*xlims[study])
            axis.set_xlabel(xlabel)
            axis.set_title(title)
        if not printing:
            set_suptitle(fig, f"What each feature adds to the Jaccard index ({SUMMARY_METRIC}), "
                              "mean over held-out categories with its 95% t interval, dots the categories")
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


# --- every cell of both studies, one profile metric per group ------------------------------

GRID_NOTATION = {"jaccard": "{J}", "profile": "{S}", "profile_z": "{z}", "jaccard_profile": "{J, S}",
                 "jaccard_profile_z": "{J, z}", "jaccard_profile_both": "{J, S, z}",
                 "jaccard_bands": "{J, $J_1$..$J_4$}", "text": "{s}", "jaccard_text": "{J, s}"}
SELECTED_METRIC_PANELS = {"A": ("Typicality", "Ranking accuracy"),
                          "B": ("Pair similarity", r"Agreement with the ratings, $\rho_W$")}
TYPICALITY_CONDITIONS = {"label_word": "Category name", "member_centroid": "Other members"}
PAIR_CONDITIONS = {"intact": "Within categories", "masked": "Masked sentences",
                   "pooled": "Pooled", "pooled_centred": "Pooled, means removed"}
# Colour and marker of the metric-free cells, then of the selected metrics in their order.
SELECTED_METRIC_STYLES = [("primary", "D"), ("secondary", "o"), ("highlight", "s"), ("accent", "^")]
MARKER_AREA = {"^": 1.6}
SELECTED_METRIC_COLUMNS = ["study", "reference", "model", "metric", "metric_group", "value"]


def selected_metric_table(rank_results: pd.DataFrame, pair_results: pd.DataFrame,
                          metrics: tuple = REPRESENTATIVE_PROFILE_METRICS) -> pd.DataFrame:
    """Every cell of Studies A and B without a profile metric or under one of the given metrics, accuracy for A, rho_W for B."""
    group_of = {metric: group for group, members in PROFILE_METRIC_GROUPS.items() for metric in members}
    arms = []
    if not rank_results.empty:
        arms += [("A", reference, rank_results[rank_results.reference == reference], "accuracy")
                 for reference in REFERENCES if reference in set(rank_results.reference)]
    if not pair_results.empty:
        arms.append(("B", "pairs", pair_results, "mean_category_spearman"))
    rows = []
    for study, reference, frame, column in arms:
        for model in GRID_CELLS:
            for metric in ("none", *metrics):
                match = frame.loc[(frame.model == model) & (frame.metric == metric), column]
                if not match.empty:
                    rows.append({"study": study, "reference": reference, "model": model, "metric": metric,
                                 "metric_group": group_of.get(metric, "none"), "value": float(match.iloc[0])})
    return pd.DataFrame(rows, columns=SELECTED_METRIC_COLUMNS)


CONDITION_FACES = {**dict.fromkeys(("label_word", "intact"), lambda color: color),
                   **dict.fromkeys(("member_centroid", "masked", "pooled_centred"), lambda color: "white"),
                   "pooled": lambda color: tuple(0.6 + 0.4 * c for c in to_rgb(color))}


def condition_marker(axis, x: float, y: float, condition: str, color: str, marker: str, size: float) -> None:
    """One value: filled for the category name and the intact sentences, hollow for the other members and the masked
    sentences, tinted for pooled, hollow with a dot for pooled and centred."""
    filled = condition in ("label_word", "intact")
    axis.scatter([x], [y], s=size if filled else 0.7 * size, marker=marker, color=[CONDITION_FACES[condition](color)],
                 edgecolor="white" if filled else color, linewidth=0.4 if filled else 0.8, zorder=4 if filled else 3)
    if condition == "pooled_centred":
        axis.scatter([x], [y], s=size * 0.1, marker="o", color=color, linewidth=0, zorder=3)


def _condition_handles(conditions: dict, color: str, size: float) -> list:
    """The legend markers of a panel's conditions."""
    line = lambda marker, area, face, edge: Line2D([], [], ls="", marker=marker, color=color, markersize=np.sqrt(area),
                                                   markerfacecolor=face, markeredgewidth=edge)
    handles = [line("D", 0.7 * size, CONDITION_FACES[condition](color), 0.8) for condition in conditions]
    return [(handle, line("o", 0.1 * size, color, 0)) if condition == "pooled_centred" else handle
            for condition, handle in zip(conditions, handles)]


def plot_selected_metric_comparison(table: pd.DataFrame, path, print_width: float = None, xlims: dict = None,
                                    ceilings: dict = None, common_pairs: pd.DataFrame = None,
                                    legend: bool = True) -> None:
    """Every cell of both studies, one marker per selected metric, the typicality ranking with its two references
    beside the pair similarity, the conditions of a panel told apart by the fill of the marker and named under it. With
    common_pairs, the table of common_pair_cells, the pair panel holds its four conditions, and ceilings gives the
    noise ceiling of each study. Without legend, the figure relies on the one of the figure under it."""
    ceilings = ceilings or {}
    table = table.assign(condition=table["reference"].replace("pairs", "intact"))
    if common_pairs is not None:
        table = pd.concat([table[table.study != "B"], common_pairs.assign(study="B")], ignore_index=True)
    panels = [study for study in SELECTED_METRIC_PANELS if (table.study == study).any()]
    if not panels:
        return
    printing = print_width is not None
    models = [model for model in GRID_CELLS if model in set(table.model)]
    metrics = list(dict.fromkeys(metric for metric in table.metric if metric != "none"))
    styles = {metric: (SERIES_COLORS[color], marker)
              for metric, (color, marker) in zip(["none", *metrics], SELECTED_METRIC_STYLES)}
    offsets = dict(zip(metrics, np.linspace(-0.27, 0.27, len(metrics)) if len(metrics) > 1 else [0.0]))
    size = 20 if printing else 42
    figsize = (print_width, 0.285 * len(models) + 0.8) if printing else (6.5 * len(panels), 0.8 * len(models) + 1.4)
    with print_style(printing):
        fig, axes = plt.subplots(1, len(panels), squeeze=False, figsize=figsize,
                                 gridspec_kw={"width_ratios": [1 if study == "A" else 1.4 for study in panels]})
        axes, conditions = axes.ravel(), {}
        for index, (axis, study) in enumerate(zip(axes, panels)):
            arm = table[table.study == study]
            order = TYPICALITY_CONDITIONS if study == "A" else PAIR_CONDITIONS
            conditions[study] = {key: label for key, label in order.items() if key in set(arm.condition)}
            spread = dict(zip(conditions[study], np.linspace(-0.3, 0.3, len(conditions[study]))
                              if len(conditions[study]) > 1 else [0.0]))
            base = arm[(arm.model == "jaccard") & (arm.condition == next(iter(conditions[study])))].value
            if not base.empty:
                axis.axvline(float(base.iloc[0]), color=DETAIL_COLOR, linewidth=0.8, linestyle="--", zorder=1)
            axis.axvline(CHANCE_ACCURACY if study == "A" else 0, color=DETAIL_COLOR, linewidth=0.8, linestyle=":",
                         zorder=1)
            if study in ceilings:
                axis.axvline(ceilings[study], color=DETAIL_COLOR, linewidth=0.8, zorder=1)
            if "text" in models:
                axis.axhline(models.index("text") - 0.5, color=DETAIL_COLOR, linewidth=0.5, zorder=1)
            for row in arm.itertuples():
                color, marker = styles[row.metric]
                nudge = 0.2 * spread[row.condition] if study == "A" else 0
                shift = 0.5 * spread[row.condition] if row.metric == "none" and study == "A" else (
                    spread[row.condition] if row.metric == "none" else offsets[row.metric] + nudge)
                condition_marker(axis, row.value, models.index(row.model) + shift, row.condition, color, marker,
                                 size * MARKER_AREA.get(marker, 1))
            axis.set_yticks(range(len(models)))
            axis.set_yticklabels([GRID_NOTATION[model] for model in models])
            axis.tick_params(labelleft=index == 0)
            axis.set_ylim(len(models) - 0.5, -0.5)
            if xlims and study in xlims:
                axis.set_xlim(*xlims[study])
            elif study in ceilings:
                axis.set_xlim(right=ceilings[study] + 0.04)
            title, xlabel = SELECTED_METRIC_PANELS[study]
            axis.set_xlabel(xlabel.replace("_W", "") if {"pooled"} & set(conditions[study]) else xlabel)
            axis.set_title(title)
        handles = [Line2D([], [], ls="", marker=styles[key][1], color=styles[key][0], markeredgecolor="white",
                          markersize=np.sqrt(size * MARKER_AREA.get(styles[key][1], 1)), label=label)
                   for key, label in [*[(metric, profile_metric_label(metric)) for metric in metrics],
                                      ("none", "Without S or z")]]
        handles += [Line2D([], [], color=DETAIL_COLOR, linewidth=0.8, linestyle="--", label="{J}"),
                    Line2D([], [], color=DETAIL_COLOR, linewidth=0.8, linestyle=":", label="Chance")]
        if ceilings:
            handles.append(Line2D([], [], color=DETAIL_COLOR, linewidth=0.8, label="Noise ceiling"))
        if not printing:
            set_suptitle(fig, "Every feature set of Studies A and B, one layer-profile metric per group, "
                              "mean over held-out categories")
        fig.tight_layout()
        for axis, study in zip(axes, panels) if legend else []:
            if len(conditions[study]) > 1:
                legend_below(list(axes), _condition_handles(conditions[study], styles["none"][0], size),
                             list(conditions[study].values()), ncol=1 if study == "A" else 2, under=axis,
                             columnspacing=1, handletextpad=0.2)
        if legend:
            legend_below(list(axes), handles, [handle.get_label() for handle in handles], ncol=4, pad=36)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


# Control sets of the partial tables, by role. A feature is never controlled for its own role.
PARTIAL_CONTROLS = {"none": (), "jaccard": ("J",), "text": ("s",), "jaccard_text": ("J", "s")}


def _partial_rows(frame: pd.DataFrame, target: str, mapping: dict, metrics: list, with_text: bool,
                  pairs, n_draws: int) -> pd.DataFrame:
    """Within-category partial Spearman of every J, band, text and profile column against the target, per control set."""
    features = [("J", mapping["J"], "none"), *[("B", column, "none") for column in mapping["B"]]]
    features += [("s", mapping["s"], "none")] if with_text else []
    for metric in metrics:
        columns = profile_columns(metric)
        features += [(role, columns[mapping[role]], metric) for role in ("S", "z")]
    available = {"J"} | ({"s"} if with_text else set())
    rows = []
    for role, feature, metric in features:
        for name, controls in PARTIAL_CONTROLS.items():
            if role in controls or not set(controls) <= available:
                continue
            test = spearman_test(frame[feature], frame[target], [frame[mapping[c]] for c in controls],
                                 groups=frame["category"], pairs=pairs, n_draws=n_draws)
            rows.append({"feature": feature, "role": role, "metric": metric, "controls": name,
                         "rho": test["rho"], "p": test["p"], "n": test["n"]})
    return pd.DataFrame(rows)


def typicality_partials(design: pd.DataFrame, metrics: list, with_text: bool = True,
                        n_draws: int = PERMUTATIONS) -> pd.DataFrame:
    """Study A partial table, every feature of each reference against the typicality ratings within categories."""
    frames = [_partial_rows(design, TARGET, mapping, metrics, with_text, None, n_draws).assign(reference=reference)
              for reference, mapping in REFERENCES.items()]
    table = pd.concat(frames, ignore_index=True)
    return table[["reference", *[c for c in table.columns if c != "reference"]]]


def pair_partials(table: pd.DataFrame, metrics: list, with_text: bool = True,
                  n_draws: int = PERMUTATIONS) -> pd.DataFrame:
    """Study B partial table over the rated pairs within categories, permuting words (Mantel)."""
    codes = {concept: i for i, concept in enumerate(sorted(set(table.word_a) | set(table.word_b)))}
    positions = (table.word_a.map(codes).to_numpy(), table.word_b.map(codes).to_numpy())
    mapping = {**PAIR_COLUMNS, "S": "S", "z": "z"}
    return _partial_rows(table, "human_similarity", mapping, metrics, with_text, positions, n_draws)


# --- study C, concept structure ---------------------------------------------------------
#
# Studies A and B ask SUPERVISED questions of the expert representations, predicting a human
# target from features. Study C drops the target and asks what structure the representations
# carry on their own. It has exactly two deliverables, each in its own folder under
# 5.3_concept_structure/:
#
#   dendrograms/  agglomerative hierarchical clustering of the LAYER PROFILES, which asks
#                 what nested grouping the depth distributions produce
#   linkgraphs/   the node-link concept graph of Figure 4 of Fedzechkina's ExpertLens paper
#                 (temp_docs/thesis/cited_papers/fedzechkina2025expertlens.pdf), one node per concept with
#                 edge thickness carrying a pairwise similarity, drawn once on the expert-SET
#                 Jaccard the paper uses and once on the layer-PROFILE agreement this
#                 pipeline uses elsewhere, so the two geometries can be read side by side
#
# An earlier version of this study also reported a cross-validated MDS. That pass is retired,
# see "what the retired MDS pass established" in the module 5 documentation for the numbers
# it produced. MDS survives here only as the link graph's LAYOUT ENGINE, which is why
# _layout_coordinates exists and why nothing about stress or dimensionality is written out.

# Cluster counts swept by the dendrogram quality curve. The upper bound is comfortably past
# the 8 categories of the dataset so a category-recovering cut has room to appear at its own
# k rather than being clipped by the sweep.
CLUSTER_K_RANGE = range(2, 21)

# Cluster count the composition table and the dendrogram branch colors use, 8 so the cut is
# directly comparable to the 8 categories of the Richie-HSJ set.
CLUSTER_CUT_K = 8
TREE_PAGE_HEIGHT, TREE_LEAF_SIZE, TREE_LINE_WIDTH, TREE_LINE_COLOR = 8.6, 3.0, 0.4, "#555555"

# Linkage methods compared. "average" (UPGMA) is the one that respects a precomputed metric
# distance, "complete" is its worst-case counterpart, and "ward" is run on the square-rooted
# profiles rather than on the distance matrix, because Ward's criterion is defined through
# Euclidean variance: the Euclidean distance between sqrt(p) and sqrt(q) is sqrt(2) times the
# Hellinger distance, so sqrt-profiles are the Euclidean space this problem legitimately has.
# Feeding a non-Euclidean distance to Ward is a common silent error and is not done here.
DISTANCE_LINKAGES = ("average", "complete")

# Edges kept per node in a link graph. Fedzechkina's Figure 4 draws 40 concepts in 10 domains
# and can afford every edge, while this dataset has 205 words and 20,910 pairs, which at any
# global threshold is either a hairball or an empty canvas. Keeping each node's strongest few
# neighbours is the standard thinning for that, and it preserves the property the figure is
# read for, which is who each concept's nearest associates are.
GRAPH_NEIGHBORS = 3

# Restrict Study C to the whole-model scope. False runs it for every scope module 5 runs,
# which is the honest default, since a sublayer scope answers the same question on a
# different slice and its tree is not predictable from the whole model's. It is a switch
# because Study C is the slowest part of module 5, measured at about 70 seconds per scope on
# GPT-2 at AP 0.5. Set True while iterating, restore before a real sweep.
CLUSTER_WHOLE_MODEL_SCOPE_ONLY = False

CLUSTER_SEED = 42

# Study C sweeps the PROFILE_METRICS registry exactly as sections 2.1 and 2.2 do, so every
# registered way of comparing two layer profiles gets its own tree and its own graph and the
# choice of metric becomes visible rather than assumed. One dendrogram and one link graph per
# metric, no auxiliary figures, since the two deliverables are what the study is read for.
CLUSTER_METRICS = list(ACTIVE_PROFILE_METRICS)

# The count-matched null space, kept for the DEFAULT metric only. It exists because raw
# profile agreement is very largely a readout of expert-set SIZE (see
# helpers.layer_profile_matrices, Spearman 0.965 with the smaller expert count on synthetic
# data carrying no true signal), so a tree built on the raw distance alone would recover
# "small-set words against large-set words" and look like a discovery. One metric carries the
# control because the null is metric-agnostic by construction, so running it seven times
# would repeat the same check on seven monotone rescalings of the same profiles.
COUNT_MATCHED_SPACE = f"{DEFAULT_PROFILE_METRIC}_z"

# The expert-SET space, clustered beside the per-metric profile spaces and drawn beside the
# per-metric profile graphs. Its dissimilarity is 1 - Jaccard, a true metric on sets, and it
# is the ONE space here that describes a word by WHICH neurons it recruits rather than by
# where along depth it puts them, so its tree is the direct comparison against all the others.
# It also keeps more words than the profile spaces at strict thresholds, since a Jaccard is
# defined for a word holding a single expert while a layer profile needs MIN_PROFILE_EXPERTS.
EXPERT_SET_SPACE = "expert_set_jaccard"

# The expert-SET graph, drawn beside the per-metric profile graphs. This is the quantity
# Fedzechkina's Figure 4 uses, it asks WHICH neurons two words share rather than WHERE along
# depth they sit, and it does not depend on the profile metric, so it is drawn once.
EXPERT_SET_GRAPH = EXPERT_SET_SPACE


def cluster_word_descriptors(prob_matrix: pd.DataFrame,
                             count_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Per-word summaries of the layer distribution, the vocabulary the clusters are read in.

    Columns:
      expert_count   total retained expert units, the size confound to watch
      peak_bin       index of the depth bin holding the most experts
      peak_gap_pp    percentage-point lead of the peak bin over the runner-up, section 1.1's
                     peak dominance gap. Below PEAK_GAP_RELIABLE_PP the peak is a tie and its
                     LOCATION is not a statistic worth reading, which matters here because
                     the depth split this study finds is stated in peak bins
      peak_reliable  peak_gap_pp at or above PEAK_GAP_RELIABLE_PP
      depth_band     peak bin in the first fifth of the depth axis (early), the last fifth
                     (late), or between them (middle)
      centre_bin     centre of mass along depth, sum_b b * p_b
      entropy_bits   Shannon entropy of the profile, how spread over depth it is
      gearys_c       spatial autocorrelation along depth, low means smooth
      occupied_bins  number of depth bins holding at least one expert
    """
    bins = np.asarray(prob_matrix.columns, dtype=float)
    prob = prob_matrix.to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(prob > 0, prob * np.log2(prob), 0.0).sum(axis=1)
    top_two = np.sort(prob, axis=1)[:, -2:]
    peak_gap = 100.0 * (top_two[:, 1] - top_two[:, 0])
    peak_bin = bins[np.argmax(prob, axis=1)]
    depth_fraction = (peak_bin - bins.min()) / max(bins.max() - bins.min(), 1.0)
    return pd.DataFrame({
        "concept": prob_matrix.index,
        "expert_count": count_matrix.sum(axis=1).to_numpy(),
        "peak_bin": peak_bin,
        "peak_depth_fraction": depth_fraction,
        "peak_gap_pp": peak_gap,
        "peak_reliable": peak_gap >= PEAK_GAP_RELIABLE_PP,
        "depth_band": np.where(depth_fraction <= 0.2, "early",
                               np.where(depth_fraction >= 0.8, "late", "middle")),
        "centre_bin": prob @ bins,
        "entropy_bits": entropy,
        "gearys_c": [gearys_c(row) for row in prob],
        "occupied_bins": (prob > 0).sum(axis=1),
    })


def depth_band_report(descriptors: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """
    Share of words peaking early, in the middle, and late, by abstraction level and by
    category, once over all words and once over reliable peaks only.

    The readable form of "which groups did the tree divide", since the tree splits the words
    by where their expert mass sits. The reliable-peak columns say whether the split survives
    section 1.1's peak ambiguity caveat.
    """
    frame = descriptors.merge(meta[["concept", "category", "abstraction_level"]],
                              on="concept", how="left")
    frame["group"] = np.where(frame["abstraction_level"] == 1, "LEVEL 1 label words",
                              frame["category"].fillna("uncategorized"))
    rows = []
    for name, group in list(frame.groupby("group")) + [("ALL WORDS", frame)]:
        reliable = group[group["peak_reliable"]]
        row = {"group": name, "n": len(group), "n_reliable_peak": len(reliable)}
        for band in ("early", "middle", "late"):
            row[f"{band}_pct"] = round(100.0 * (group["depth_band"] == band).mean(), 1)
            row[f"{band}_pct_reliable"] = (
                round(100.0 * (reliable["depth_band"] == band).mean(), 1)
                if len(reliable) else float("nan"))
        row["median_centre_bin"] = round(float(group["centre_bin"].median()), 2)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("late_pct", ascending=False)


def cluster_spaces(expert_axis_df: pd.DataFrame, items: list) -> tuple:
    """
    Every dissimilarity Study C clusters in, plus the agreement each link graph draws its
    edges from, as ({name: (distance, usable_mask)}, {name: agreement}).

    One entry per registered profile metric, built in a single pass by
    layer_profile_metric_matrices, which shares the profile build and the Jensen-Shannon
    tensor across metrics rather than recomputing them seven times. The default metric
    additionally contributes COUNT_MATCHED_SPACE, its count-matched null.

    Every registered metric reports an AGREEMENT on a 0 to 100 scale with 100 meaning
    identical profiles, so one conversion serves all of them:

        distance = (100 - agreement) / 100

    For js_distance that is exactly sqrt(JSD), the Jensen-Shannon distance and a true metric
    on the simplex, so the default metric's numbers are unchanged by the sweep. The two
    signed metrics, pearson and spearman, run to -100 rather than 0, so theirs lands in
    [0, 2] instead of [0, 1]. That is a scale difference and not a problem, since average
    linkage and every rank statistic reported here are invariant to it, but it is the reason
    raw distances must never be compared ACROSS metrics.
    """
    matrices = layer_profile_metric_matrices(expert_axis_df, items, CLUSTER_METRICS)
    spaces, agreements = {}, {}

    for metric in CLUSTER_METRICS:
        _, agreement, z = matrices[metric]
        distance = (100.0 - agreement) / 100.0
        # A word is usable when layer_profile_matrices could build a profile for it, which it
        # signals by filling that word's whole ROW AND COLUMN with NaN when it could not, for
        # a word holding fewer than MIN_PROFILE_EXPERTS experts. The DIAGONAL is therefore
        # the test, since a usable word agrees perfectly with itself and an unusable one is
        # NaN. Testing whether a whole row is finite would be wrong, and wrong in the worst
        # way: one unusable word puts a NaN in EVERY other word's row, so the mask collapses
        # to nothing and the caller is handed an empty distance matrix. That is exactly what
        # happened on the Qwen3 mlp.down_proj scope at AP 0.6, where the single word
        # "professions" held one expert and took all 203 usable words down with it.
        usable = np.isfinite(np.diag(distance))
        np.fill_diagonal(distance, 0.0)
        spaces[metric] = (distance, usable)
        agreements[metric] = agreement

        if metric == DEFAULT_PROFILE_METRIC:
            spaces[COUNT_MATCHED_SPACE] = _count_matched_space(z, usable, len(items))

    return spaces, agreements


def _count_matched_space(z: np.ndarray, base_usable: np.ndarray, n_items: int) -> tuple:
    """
    The count-matched null turned into a dissimilarity, as (distance, usable_mask).

    z standardizes a pair's agreement against other real pairs of comparable expert-set
    sizes, so a positive z means the two words agree more than two arbitrary words of those
    sizes do. Negating and shifting it to be non-negative makes a dissimilarity in which
    strongly agreeing pairs sit close together. The scale is ORDINAL, the shift gives its
    zero no meaning, so it is read by average linkage and rank statistics only.

    z carries NaNs beyond the unusable words: its diagonal is NaN by construction, since a
    word is not a pair with itself, and an individual pair is NaN wherever the local null had
    too few comparable pairs to standardize against. Linkage cannot take a NaN at all, so the
    mask keeps only words whose off-diagonal entries are ALL finite within the usable block.
    One pass suffices because z is symmetric, so a bad pair marks both of its endpoints and
    dropping every marked word removes every bad pair with them.
    """
    usable = np.zeros(n_items, dtype=bool)
    base = np.flatnonzero(base_usable)
    if len(base):
        sub = z[np.ix_(base, base)]
        off_diagonal = ~np.eye(len(base), dtype=bool)
        usable[base] = (np.isfinite(sub) | ~off_diagonal).all(axis=1)

    finite = z[np.isfinite(z)]
    if not finite.size:
        # No pair got a null score at all, so there is no space to cluster in. An all-NaN
        # matrix with an empty mask makes the caller skip it rather than crash.
        return np.full_like(z, np.nan), np.zeros(n_items, dtype=bool)

    distance = finite.max() - z
    np.fill_diagonal(distance, 0.0)
    return distance, usable


def linkage_set(distance: np.ndarray, prob: np.ndarray) -> dict:
    """
    Every candidate tree over the same words, as {method: (linkage, cophenetic_r)}.

    The cophenetic correlation is how faithfully a tree reproduces the distances it was built
    from, so it is the criterion for which tree to read rather than a result in itself. Near
    1 means the nesting the dendrogram displays is really in the data, low means the tree is
    an artefact of the linkage rule.
    """
    condensed = squareform(distance, checks=False)
    trees = {method: (hierarchy.linkage(condensed, method=method), None)
             for method in DISTANCE_LINKAGES}
    trees = {method: (link, float(hierarchy.cophenet(link, condensed)[0]))
             for method, (link, _) in trees.items()}
    sqrt_condensed = pdist(np.sqrt(prob), metric="euclidean")
    ward = hierarchy.linkage(sqrt_condensed, method="ward")
    trees["ward_hellinger"] = (ward, float(hierarchy.cophenet(ward, sqrt_condensed)[0]))
    return trees


def merge_height_table(link: np.ndarray, items: list) -> pd.DataFrame:
    """
    Every merge the tree makes, in the order it makes them, which is the table that answers
    "where does a division of the tree appear".

    A dendrogram is built bottom up. Each word starts as its own cluster, and at every step
    the two closest clusters are merged, so a tree over n words makes exactly n - 1 merges.
    The HEIGHT of a merge is the distance between the two clusters at the moment they joined,
    under the linkage rule in use, and it is the only quantity the horizontal axis of the
    figure shows.

    A division therefore appears exactly where a merge does, read backwards. Cutting the tree
    at height h severs every link drawn beyond h, and what remains are the clusters that
    existed just before the first merge above h. Cutting for k clusters is the same
    operation, since undoing the last k - 1 merges leaves k groups, so the cut height sits
    just below the (k-1)-th largest merge height.

    Columns:
      step            merge index, 1 to n - 1, in bottom-up order
      height          the distance at which the two clusters joined
      height_gap      this merge's height minus the previous merge's
      clusters_after  how many clusters remain once this merge is done, n - step
      size_a, size_b  the two merged clusters' sizes, 1 for a single word
      example_a, example_b  one member of each side, for reading the table without the figure

    height_gap is the column to sort on. Merges are made in non-decreasing height order, so
    a LARGE gap means the next thing the algorithm had to join was much further away than
    anything it had joined so far, which is the signature of a division that is really in the
    data rather than one imposed by having to keep merging. A tree whose gaps are all small
    is a tree with no natural number of clusters, and the honest reading of it is that the
    words form a gradient rather than groups.
    """
    n = len(items)
    members = {i: [items[i]] for i in range(n)}
    rows = []
    previous = 0.0
    for step, (left, right, height, size) in enumerate(link, start=1):
        left, right = int(left), int(right)
        joined = members[left] + members[right]
        members[n + step - 1] = joined
        rows.append({
            "step": step,
            "height": round(float(height), 6),
            "height_gap": round(float(height) - previous, 6),
            "clusters_after": n - step,
            "size_a": len(members[left]),
            "size_b": len(members[right]),
            "example_a": members[left][0],
            "example_b": members[right][0],
        })
        previous = float(height)
    return pd.DataFrame(rows)


def eta_squared(values: np.ndarray, labels: np.ndarray) -> float:
    """
    Share of a descriptor's variance explained by a cluster partition, between-group sum of
    squares over total. Answers "is this partition just a split on expert count", where near
    1 means the clusters ARE that descriptor and near 0 means they ignore it.
    """
    finite = np.isfinite(values)
    values, labels = values[finite], labels[finite]
    if len(values) < 2 or values.std() == 0:
        return float("nan")
    grand = values.mean()
    between = sum(len(values[labels == k]) * (values[labels == k].mean() - grand) ** 2
                  for k in np.unique(labels))
    return float(between / ((values - grand) ** 2).sum())


def cluster_quality_curve(link: np.ndarray, distance: np.ndarray, meta: pd.DataFrame,
                          descriptors: pd.DataFrame) -> pd.DataFrame:
    """
    One row per cluster count k, scoring the cut against the structure we expect and against
    the confounds we do not want.

    ari_category, nmi_category   agreement with the categories, member concepts only, since a
                                 category-label word has no parent
    ari_level                    agreement with the abstraction level
    silhouette                   cluster separation in the distance space itself
    largest_cluster_share        guards the silhouette, since a k=2 cut isolating four
                                 outliers scores well and means nothing
    eta2_*                       variance of each descriptor explained by the cut
    """
    rows = []
    # At a strict threshold every surviving word can be a category label, or every one a
    # member of a single category, leaving nothing to score the cut against. The agreement
    # columns are NaN there rather than an exception, since the eta squared columns still
    # describe the cut perfectly well and are the reason to look at a thin scope at all.
    categorized = meta["category"].notna().to_numpy()
    scorable = categorized.sum() >= 2 and meta.loc[categorized, "category"].nunique() >= 2
    levels_scorable = meta["abstraction_level"].nunique() >= 2
    for k in CLUSTER_K_RANGE:
        labels = hierarchy.fcluster(link, t=k, criterion="maxclust")
        row = {
            "k": k,
            "n_clusters_realized": len(np.unique(labels)),
            "largest_cluster_share": float(pd.Series(labels).value_counts().iloc[0] / len(labels)),
            "silhouette": float(silhouette_score(distance, labels, metric="precomputed"))
            if 1 < len(np.unique(labels)) < len(labels) else float("nan"),
            "ari_category": float(adjusted_rand_score(
                meta.loc[categorized, "category"], labels[categorized]))
            if scorable else float("nan"),
            "nmi_category": float(normalized_mutual_info_score(
                meta.loc[categorized, "category"], labels[categorized]))
            if scorable else float("nan"),
            "ari_level": float(adjusted_rand_score(meta["abstraction_level"], labels))
            if levels_scorable else float("nan"),
        }
        row["eta2_expert_count"] = eta_squared(
            np.log10(descriptors["expert_count"].to_numpy(dtype=float)), labels)
        for column in ("peak_bin", "centre_bin", "entropy_bits", "gearys_c"):
            row[f"eta2_{column}"] = eta_squared(descriptors[column].to_numpy(dtype=float), labels)
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_composition(labels: np.ndarray, meta: pd.DataFrame,
                        descriptors: pd.DataFrame) -> pd.DataFrame:
    """
    What each cluster of a chosen cut actually holds: size, descriptor means, how many
    category-label words landed in it, which categories dominate it, and a sample of members.
    The table that answers "unexpected in what way".
    """
    frame = descriptors.assign(cluster=labels).merge(
        meta[["concept", "category", "abstraction_level"]], on="concept", how="left")
    rows = []
    for cluster, group in frame.groupby("cluster"):
        counts = group["category"].value_counts()
        rows.append({
            "cluster": int(cluster),
            "n_words": len(group),
            "n_level_1": int((group["abstraction_level"] == 1).sum()),
            "n_level_2": int((group["abstraction_level"] == 2).sum()),
            "n_categories_present": int(counts.size),
            "top_categories": ", ".join(f"{n} {c}" for n, c in counts.head(3).items()) or "none",
            "purity_pct": round(100.0 * counts.iloc[0] / counts.sum(), 1) if counts.size else float("nan"),
            "median_expert_count": float(group["expert_count"].median()),
            "mean_peak_bin": round(float(group["peak_bin"].mean()), 2),
            "mean_centre_bin": round(float(group["centre_bin"].mean()), 2),
            "mean_entropy_bits": round(float(group["entropy_bits"].mean()), 3),
            "mean_gearys_c": round(float(group["gearys_c"].mean()), 3),
            "members": ", ".join(group.sort_values("expert_count", ascending=False)["concept"].head(12)),
        })
    return pd.DataFrame(rows).sort_values("n_words", ascending=False)


def cluster_category_enrichment(labels: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """
    Category by cluster contingency with an enrichment ratio, observed over the count
    expected if the two labellings were independent. The readable form of the adjusted Rand
    index: a low index with a handful of ratios above 2 means SOME categories are recovered
    and most are not, which one agreement number cannot say.
    """
    frame = meta.assign(cluster=labels).dropna(subset=["category"])
    if frame.empty:
        return pd.DataFrame()
    observed = pd.crosstab(frame["category"], frame["cluster"])
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.to_numpy().sum()
    long = (observed.stack().rename("observed").to_frame()
            .join((observed / expected).stack().rename("enrichment_ratio"))
            .reset_index())
    long["expected"] = (long["observed"] / long["enrichment_ratio"].replace(0, np.nan)).round(2)
    long["enrichment_ratio"] = long["enrichment_ratio"].round(2)
    return long.sort_values("enrichment_ratio", ascending=False)


def _cell_or_nan(frame: pd.DataFrame, column: str, position: int = 0) -> float:
    """
    One cell of a summary frame, or NaN when the frame is empty or lacks the column.

    group_separation returns an EMPTY frame whenever the labelling it was handed has fewer
    than two distinct groups, which is a normal outcome at strict AP thresholds: by AP 0.9
    on a thin sublayer, every category-label word can fall below MIN_PROFILE_EXPERTS, so
    the abstraction level collapses to one value and there is nothing to separate. Reaching
    into that frame positionally is what raised KeyError: 'p_permutation' on the Qwen3
    mlp.down_proj scope at AP 0.9.
    """
    if frame.empty or column not in frame.columns:
        return float("nan")
    return float(frame[column].iloc[position])


def _group_means(distance: np.ndarray, assigned: np.ndarray, sizes: np.ndarray) -> tuple:
    """Mean distance among each group's members and from them to the other items, per one-hot assignment of shape
    (assignments, items, groups)."""
    inside = (assigned * (distance @ assigned)).sum(axis=1)
    outside = np.swapaxes(assigned, 1, 2) @ distance.sum(axis=1) - inside
    with np.errstate(divide="ignore", invalid="ignore"):
        return inside / (sizes * (sizes - 1)), outside / (sizes * (len(distance) - sizes))


def group_separation(distance: np.ndarray, groups: np.ndarray, group_label: str = "group") -> pd.DataFrame:
    """
    How well each group of a labelling holds together in the distance space, one row per
    group plus an ALL GROUPS row.

    within_mean is the mean distance among the group's own members, between_mean the mean
    distance from a member to a non-member, separation their difference. p_permutation is the
    two-sided permutation p over label reassignments drawn from a generator of its own,
    centred at zero, the expected separation of any group under random labels. The
    permutation null is mandatory rather than optional here, since the groups are very
    unequal in size (8 label words against 197 members, categories of 20 to 32) and a plain
    comparison of means would reward the small groups by construction.

    This is the tree's diagnostic, not a separate study. It says whether a low agreement
    between the tree and the categories is the tree's doing or the categories' doing.
    """
    labels = pd.Series(groups)
    usable = labels.notna().to_numpy()
    labels = labels[usable].to_numpy()
    distance = distance[np.ix_(usable, usable)].copy()
    np.fill_diagonal(distance, 0.0)
    unique = np.unique(labels)
    if len(unique) < 2:
        return pd.DataFrame()

    onehot = (labels[:, None] == unique[None, :]).astype(float)
    sizes = onehot.sum(axis=0)
    within, between = (means[0] for means in _group_means(distance, onehot[None], sizes))
    observed = between - within
    draws, null = reassignments(labels), []
    chunk = max(1, 4_000_000 // onehot.size)
    for start in range(0, len(draws), chunk):
        within_null, between_null = _group_means(distance, onehot[draws[start:start + chunk]], sizes)
        null.append(between_null - within_null)
    null = np.vstack(null)
    p = permutation_p(observed, null)
    valid = sizes >= 2

    summary = pd.DataFrame({group_label: unique, "n": sizes.astype(int), "within_mean": within.round(4),
                            "between_mean": between.round(4), "separation": observed.round(4),
                            "p_permutation": np.round(p, 4)}).sort_values("separation", ascending=False)
    summary.loc[len(summary)] = {
        group_label: "ALL GROUPS", "n": len(labels), "within_mean": np.nan, "between_mean": np.nan,
        "separation": round(float(observed[valid].mean()), 4) if valid.any() else np.nan,
        "p_permutation": (round(permutation_p(observed[valid].mean(), null[:, valid].mean(axis=1)), 4)
                          if valid.any() else np.nan),
    }
    summary["silhouette_all_groups"] = round(
        float(silhouette_score(distance, labels, metric="precomputed")), 4)
    return summary


def plot_dendrogram(link: np.ndarray, items: list, meta: pd.DataFrame, color_map: dict,
                    title: str, out_path, cut_k: int) -> None:
    """
    Horizontal dendrogram with every leaf label painted in its category's color and the
    category-label words in bold, so a category-recovering tree is readable as contiguous
    blocks of one color without opening the CSV.

    Each horizontal link is drawn at the height its two clusters merged at, and branches are
    colored by the cut at ``cut_k`` clusters, which is the dashed line the figure marks: every
    link crossing it is severed, and what survives to its left is one cluster.
    """
    category_of = dict(zip(meta["concept"], meta["category"]))
    level_of = dict(zip(meta["concept"], meta["abstraction_level"]))
    fig, axis = plt.subplots(figsize=(11, max(6.0, 0.16 * len(items))))
    threshold = link[-(cut_k - 1), 2] if cut_k > 1 else 0.0

    hierarchy.dendrogram(link, labels=list(items), orientation="left", ax=axis,
                         color_threshold=threshold, above_threshold_color="#9aa0a6",
                         leaf_font_size=7)
    axis.axvline(threshold, color=SERIES_COLORS["secondary"], ls="--", lw=1.2,
                 label=f"cut at k = {cut_k}, height {threshold:.4f}")
    for label in axis.get_yticklabels():
        word = label.get_text()
        label.set_color(color_map.get(category_of.get(word), "#333333"))
        if level_of.get(word) == 1:
            label.set_fontweight("bold")
    set_title(axis, title)
    axis.set_xlabel("Merge height, the distance at which two clusters joined")
    axis.legend(fontsize=9, loc="lower right")
    axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _leaf_strip(axis, strip, order: list, category_of: dict, level_of: dict, color_map: dict) -> None:
    """Leaf names beside one colored cell per leaf, the color naming the category, from the top down."""
    strip.imshow([[to_rgb(color_map[category_of[word]])] for word in order], aspect="auto",
                 extent=(0, 1, 10 * len(order), 0), interpolation="nearest")
    strip.set_xticks([])
    strip.yaxis.tick_right()
    strip.set_yticks(5 + 10 * np.arange(len(order)))
    strip.set_yticklabels([word.replace("__", " (") + ")" if "__" in word else word for word in order],
                          fontsize=TREE_LEAF_SIZE)
    strip.tick_params(axis="y", length=0, pad=1.2)
    for label, word in zip(strip.get_yticklabels(), order):
        label.set_fontweight("bold" if level_of[word] == 1 else "normal")
    for spine in strip.spines.values():
        spine.set_visible(False)
    for spine in ("left", "top", "right"):
        axis.spines[spine].set_visible(False)
    axis.set_ylim(10 * len(order), 0)
    axis.set_yticks([])
    axis.grid(False)


def plot_tree_comparison(trees: list, items: list, meta: pd.DataFrame, color_map: dict, out_paths: list,
                         cut_k: int = CLUSTER_CUT_K) -> None:
    """The categories as a flat tree beside each (title, detail, linkage) tree, on one page at print size."""
    category_of = {row.concept: row.category if pd.notna(row.category) else row.concept
                   for row in meta.itertuples()}
    level_of = dict(zip(meta["concept"], meta["abstraction_level"]))
    categories = sorted(set(category_of.values()))
    flat = [word for category in categories for word in
            [category] + sorted(w for w in items if category_of[w] == category and w != category)]

    with print_style():
        fig = plt.figure(figsize=(PRINT_WIDTH["full"], TREE_PAGE_HEIGHT), layout="none")
        grid = fig.add_gridspec(1, 9, left=0.005, right=0.995, top=0.945, bottom=0.05, wspace=0,
                                width_ratios=[0.75, 0.05, 0.62, 1.47, 0.05, 0.62, 1.47, 0.05, 0.62])

        axis, strip = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
        _leaf_strip(axis, strip, flat, category_of, level_of, color_map)
        rows = {word: 5 + 10 * i for i, word in enumerate(flat)}
        for category in categories:
            spots = [rows[w] for w in flat if category_of[w] == category]
            axis.plot([1, 1], [min(spots), max(spots)], color=TREE_LINE_COLOR, lw=TREE_LINE_WIDTH)
            axis.hlines(spots, 1, 0, color=TREE_LINE_COLOR, lw=TREE_LINE_WIDTH)
            axis.plot([3, 1], [np.mean(spots)] * 2, color=TREE_LINE_COLOR, lw=TREE_LINE_WIDTH)
            axis.text(1.1, np.mean(spots) - 4, category, fontsize=NOTE_SIZE, ha="right", va="bottom",
                      color=DETAIL_COLOR)
        centres = [np.mean([rows[w] for w in flat if category_of[w] == category]) for category in categories]
        axis.plot([3, 3], [min(centres), max(centres)], color=TREE_LINE_COLOR, lw=TREE_LINE_WIDTH)
        axis.set_xlim(3.05, 0)
        axis.set_xticks([])
        axis.spines["bottom"].set_visible(False)
        set_title(axis, "Categories", "reference")

        for slot, (title, detail, link) in zip((3, 6), trees):
            axis, strip = fig.add_subplot(grid[0, slot]), fig.add_subplot(grid[0, slot + 1])
            drawn = hierarchy.dendrogram(link, labels=list(items), no_plot=True, orientation="left")
            order = list(drawn["ivl"])
            for across, height in zip(drawn["icoord"], drawn["dcoord"]):
                axis.plot(height, across, color=TREE_LINE_COLOR, lw=TREE_LINE_WIDTH, solid_capstyle="butt")
            axis.axvline(link[-(cut_k - 1), 2], color=SERIES_COLORS["secondary"], ls="--", lw=0.7)
            _leaf_strip(axis, strip, order, category_of, level_of, color_map)
            axis.set_xlim(link[-1, 2] * 1.02, 0)
            axis.set_xlabel("Merge height")
            set_title(axis, title, detail)

        for out_path in out_paths:
            fig.savefig(out_path, dpi=600)
    plt.close(fig)


def same_first_token(left: str, right: str, first_of: dict, word_of: dict):
    """True when two words open with one token, NA when either has no token, False for one word in two categories."""
    if left not in first_of or right not in first_of:
        return pd.NA
    if word_of.get(left, left.split("__")[0]) == word_of.get(right, right.split("__")[0]):
        return False
    return bool(first_of[left] == first_of[right])


def concept_graph_edges(similarity: np.ndarray, items: list, meta: pd.DataFrame,
                        neighbors: int = GRAPH_NEIGHBORS, tokens: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    The edge list of a concept graph, each node keeping its ``neighbors`` strongest partners,
    one row per retained undirected edge.

    `same_category` and `edge_type` make Fedzechkina's qualitative claims countable: the paper
    reports that within-domain concepts are strongly connected while cross-domain edges are
    sparser, and singles out the cross-domain edges that survive as the interesting ones, its
    examples being "driver" reaching "bus" and "vehicle" and "racing" joining sports to
    vehicles.

    An edge kept by either endpoint is kept once, so a node can end up with more than
    ``neighbors`` edges. That asymmetry is deliberate: dropping an edge one concept counts
    among its strongest because the other does not would hide exactly the hub structure the
    figure exists to show.

    same_first_token marks the edges whose two words open with one token of the model's
    tokenizer (``tokens``, the frame of load_concept_tokens), the written form the expert sets
    pick up, and is missing throughout without a token table.
    """
    category_of = dict(zip(meta["concept"], meta["category"]))
    word_of = dict(zip(meta["concept"], meta["word"])) if "word" in meta else {}
    first_of = {} if tokens is None or tokens.empty else tokens["first_token_id"].to_dict()
    level_of = dict(zip(meta["concept"], meta["abstraction_level"]))
    ranked = np.argsort(-similarity, axis=1)
    keep = set()
    for i in range(len(items)):
        taken = 0
        for j in ranked[i]:
            if int(j) == i:
                continue
            keep.add((min(i, int(j)), max(i, int(j))))
            taken += 1
            if taken >= neighbors:
                break

    rows = []
    for i, j in sorted(keep):
        left, right = items[i], items[j]
        category_left, category_right = category_of.get(left), category_of.get(right)
        both_members = pd.notna(category_left) and pd.notna(category_right)
        same = bool(both_members and category_left == category_right)
        rows.append({
            "concept_a": left,
            "concept_b": right,
            "weight": round(float(similarity[i, j]), 5),
            "category_a": category_left,
            "category_b": category_right,
            "same_category": same,
            "edge_type": ("label to member" if 1 in (level_of.get(left), level_of.get(right))
                          else "within category" if same else "cross category"),
            "same_first_token": same_first_token(left, right, first_of, word_of),
        })
    edges = pd.DataFrame(rows)
    edges["same_first_token"] = edges["same_first_token"].astype("boolean")
    return edges.sort_values("weight", ascending=False)


def graph_domain_structure(edges: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """
    Whether a link graph's edges respect the semantic domains, against the permutation
    baseline the ExpertLens paper uses for the same question.

    That paper validates its domain structure against randomly resampled domain groupings,
    its example being "animal" put with "jacket", "liver", "doctor" and "red". The same logic
    here: the observed share of edges joining two words of one category is compared against
    the share obtained when the category labels are reassigned over the words, which preserves
    the graph and the category sizes and destroys only the assignment. The p is two-sided,
    centred at the share expected under random labels, the sum over categories of
    n_k (n_k - 1) / (N (N - 1)).

    Reported over all edges and over the strongest quartile separately, since the figure
    draws attention to the thick edges and a structure carried only by the weak ones would be
    a different claim.
    """
    categorized = edges.dropna(subset=["category_a", "category_b"])
    if categorized.empty:
        return pd.DataFrame()
    words = meta.dropna(subset=["category"])
    codes = pd.factorize(words["category"])[0]
    slot = dict(zip(words["concept"], range(len(words))))
    sizes = np.bincount(codes)
    expected = float((sizes * (sizes - 1)).sum() / (len(codes) * (len(codes) - 1)))
    assignments = np.vstack([codes, codes[reassignments(codes)]])

    rows = []
    strong = categorized[categorized["weight"] >= categorized["weight"].quantile(0.75)]
    for name, frame in (("all edges", categorized), ("strongest quartile", strong)):
        first, second = (frame[column].map(slot).to_numpy() for column in ("concept_a", "concept_b"))
        shares = (assignments[:, first] == assignments[:, second]).mean(axis=1)
        observed, null = shares[0], shares[1:]
        rows.append({
            "edge_set": name,
            "n_edges": len(frame),
            "within_category_pct": round(100.0 * observed, 1),
            "null_within_category_pct": round(100.0 * float(null.mean()), 1),
            "null_sd_pct": round(100.0 * float(null.std()), 2),
            "ratio_observed_over_null": round(observed / float(null.mean()), 2),
            "p_permutation": round(permutation_p(observed - expected, null - expected), 4),
        })
    return pd.DataFrame(rows)


def _layout_coordinates(distance: np.ndarray) -> np.ndarray:
    """
    2-D positions for one link graph's nodes, from a metric MDS of that graph's OWN
    dissimilarity.

    MDS appears in this module for this one purpose. The paper lays 40 concepts out by hand
    or by force, which with 205 words would be unreadable and would change with the seed, so
    the layout is an embedding instead.

    Each graph is laid out by the same quantity its edges carry, and that is the whole point
    of passing the distance in rather than fixing one layout for both. An earlier version
    positioned both graphs by the layer-profile distance while the Jaccard graph's edges
    carried expert-set overlap, so the layout actively fought the edges: strongly connected
    words were placed far apart because they happened to differ in depth, and the categories
    that the edges recover cleanly came out visually interleaved. Measured on the 2-D
    category silhouette of the Jaccard graph, matching the layout to the edges moves GPT-2
    from -0.120 to +0.073 and Qwen3 from -0.079 to +0.120, which is the difference between
    categories that read as clumps and categories that read as noise.

    Nothing about stress or dimensionality is reported, because the embedding is furniture
    here rather than a result.
    """
    signature = MDS.__init__.__code__.co_varnames
    kwargs = dict(n_components=2, normalized_stress=True, n_init=4, max_iter=500,
                  random_state=CLUSTER_SEED)
    # sklearn 1.8 warns on every fit unless init is explicit, random is its current default.
    if "init" in signature:
        kwargs["init"] = "random"
    model = (MDS(metric="precomputed", metric_mds=True, **kwargs)
             if "metric_mds" in signature
             else MDS(dissimilarity="precomputed", metric=True, **kwargs))
    return model.fit_transform(distance)


def plot_concept_graph(coords: np.ndarray, edges: pd.DataFrame, items: list,
                       meta: pd.DataFrame, color_map: dict, title: str, out_path) -> None:
    """
    The node-link concept graph of Figure 4 of the ExpertLens paper, on this dataset.

    Each node is a word colored by its category, with the category-label words as large
    diamonds. Each edge's thickness is the similarity it was drawn on, and cross-category
    edges are darker so the between-domain connections the paper highlights stand out from
    the within-domain mesh.
    """
    index_of = {word: i for i, word in enumerate(items)}
    level = meta.set_index("concept").loc[items, "abstraction_level"].to_numpy()
    category = meta.set_index("concept").loc[items, "category"]
    is_label = level == 1

    fig, axis = plt.subplots(figsize=(16, 14))
    widths = edges["weight"].to_numpy()
    scale = widths.max() if len(widths) and widths.max() > 0 else 1.0
    for row, width in zip(edges.itertuples(index=False), widths):
        i, j = index_of[row.concept_a], index_of[row.concept_b]
        cross = not row.same_category
        axis.plot(coords[[i, j], 0], coords[[i, j], 1], linewidth=0.3 + 3.2 * width / scale,
                  color="#3d3d5c" if cross else "#b9bfd0",
                  alpha=0.75 if cross else 0.55, zorder=1)

    colors = np.asarray([color_map.get(c, "#999999") for c in category])
    axis.scatter(coords[~is_label, 0], coords[~is_label, 1], c=colors[~is_label], s=70,
                 zorder=2, linewidths=0)
    axis.scatter(coords[is_label, 0], coords[is_label, 1], c=colors[is_label], s=320,
                 marker="D", edgecolors="black", linewidths=1.0, zorder=3)
    for word, (x, y) in zip(items, coords):
        label = is_label[index_of[word]]
        axis.annotate(word, (x, y), fontsize=10 if label else 7,
                      fontweight="bold" if label else "normal",
                      xytext=(0, 6), textcoords="offset points", ha="center", zorder=4)

    handles = [Line2D([], [], marker="o", ls="", color=color, label=name, ms=7)
               for name, color in color_map.items()]
    handles += [Line2D([], [], color="#3d3d5c", lw=2, label="cross-category edge"),
                Line2D([], [], color="#b9bfd0", lw=2, label="within-category edge")]
    axis.legend(handles=handles, fontsize=9, ncol=2, loc="best")
    set_title(axis, title)
    axis.set_xlabel("Layout dimension 1 (MDS of this graph's own similarity)")
    axis.set_ylabel("Layout dimension 2 (MDS of this graph's own similarity)")
    axis.grid(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_link_graph(edges: pd.DataFrame, category_of: dict, color_map: dict, out_path) -> dict:
    """The link graph at print width without the words, laid out by its own links. Returns the position of every
    concept."""
    graph = nx.Graph()
    graph.add_nodes_from(sorted(set(edges.concept_a) | set(edges.concept_b)))
    graph.add_weighted_edges_from(sorted(zip(edges.concept_a, edges.concept_b, edges.weight)))
    place = nx.spring_layout(graph, k=2.0 / np.sqrt(len(graph)), iterations=300, seed=CLUSTER_SEED, weight=None)
    home = lambda concepts: concepts.map(lambda c: category_of.get(c, c))
    within = home(edges.concept_a).eq(home(edges.concept_b)).to_numpy()
    lines = [[place[a], place[b]] for a, b in zip(edges.concept_a, edges.concept_b)]
    width = 0.3 + 1.2 * ((edges.weight - edges.weight.min()) / max(np.ptp(edges.weight), 1e-12)).to_numpy()
    members = [c for c in graph if c in category_of]
    names = [c for c in graph if c not in category_of]
    with print_style():
        fig, ax = plt.subplots(figsize=(PRINT_WIDTH["half"], 3.5))
        for keep, color in ((within, "#b9bfd0"), (~within, "#3d3d5c")):
            ax.add_collection(LineCollection([line for line, k in zip(lines, keep) if k], linewidths=width[keep],
                                             colors=color, zorder=1))
        ax.scatter(*np.array([place[c] for c in members]).T, s=9, c=[color_map[category_of[c]] for c in members],
                   linewidths=0, zorder=2)
        if names:
            ax.scatter(*np.array([place[c] for c in names]).T, s=26, marker="D", linewidths=0.6, edgecolors="black",
                       c=[color_map.get(c, "#999999") for c in names], zorder=3)
        ax.autoscale_view()
        ax.set_axis_off()
        handles = [Line2D([], [], marker="o", ls="", color=color_map[n], ms=4, label=n.capitalize())
                   for n in sorted(color_map)]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, columnspacing=1.0, handletextpad=0.2)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.17)
        fig.savefig(out_path, dpi=600)
        plt.close(fig)
    return place


def _usable_words_summary(spaces: dict, n_items: int) -> str:
    """Words with a usable profile per space, spaces sharing a count folded into one clause."""
    by_count = {}
    for space, (_, usable) in spaces.items():
        by_count.setdefault(int(usable.sum()), []).append(space)
    clauses = [f"{count} of {n_items} usable in "
               + (names[0] if len(names) == 1 else f"{len(names)} spaces")
               for count, names in sorted(by_count.items(), reverse=True)]
    return ", ".join(clauses)


def run_dendrograms(space: str, distance: np.ndarray, usable: np.ndarray, items: list,
                    prob_matrix: pd.DataFrame, meta: pd.DataFrame, descriptors: pd.DataFrame,
                    out_dir, axis_label: str) -> dict:
    """
    The dendrogram deliverable in one dissimilarity space: three trees, the merge table that
    says where their divisions are, the cut at CLUSTER_CUT_K and what it holds, the quality
    curve over every k, and the two group-separation diagnostics.
    """
    keep = np.flatnonzero(usable)
    # A tree needs at least three words to have a shape worth drawing, and scipy raises on
    # an empty condensed matrix rather than returning one. Strict AP thresholds on a thin
    # sublayer thin the usable set out fast, so this is a normal outcome and not an error:
    # the space is skipped, the rest of the study proceeds, and the sweep survives.
    # More words than the cut asks for, so that fcluster and the cut height the dendrogram
    # draws are both well defined. Below that the tree has fewer merges than the cut needs
    # and link[-(cut_k - 1)] would index off the front of the linkage matrix.
    if len(keep) <= CLUSTER_CUT_K:
        log.warning(f"    [{space}] Skipping this space: {len(keep)} of {len(items)} words "
                    f"carry a usable profile, need more than the k={CLUSTER_CUT_K} cut.")
        return {}

    out_dir.mkdir(parents=True, exist_ok=True)
    kept_items = [items[i] for i in keep]
    distance = distance[np.ix_(keep, keep)]
    kept_meta = meta[meta["concept"].isin(kept_items)].set_index(
        "concept").loc[kept_items].reset_index()
    kept_descriptors = descriptors.set_index("concept").loc[kept_items].reset_index()
    prob = prob_matrix.loc[kept_items].to_numpy(dtype=np.float64)

    trees = linkage_set(distance, prob)
    cophenetic = pd.DataFrame([{"method": method, "cophenetic_r": r}
                               for method, (_, r) in trees.items()]
                              ).sort_values("cophenetic_r", ascending=False)
    save_dataframe(cophenetic, out_dir / "linkage_cophenetic.csv")
    best_method = cophenetic.iloc[0]["method"]

    # Every candidate tree is SCORED, so the cophenetic ranking that picks one is evidenced,
    # but only the winner is DRAWN. Three dendrograms per metric across seven metrics would
    # be twenty-one near-identical figures answering a question the ranking CSV answers in
    # one line.
    curves = []
    for method, (link, _) in trees.items():
        curve = cluster_quality_curve(link, distance, kept_meta, kept_descriptors)
        curve.insert(0, "method", method)
        curves.append(curve)
    quality = pd.concat(curves, ignore_index=True)
    save_dataframe(quality, out_dir / "cluster_quality_by_k.csv")
    best_curve = quality[quality["method"] == best_method]
    plot_dendrogram(trees[best_method][0], kept_items, kept_meta, CLUSTER_COLOR_MAP[0],
                    f"{space}, {best_method} linkage, leaves colored by category",
                    out_dir / f"dendrogram_{best_method}.png", CLUSTER_CUT_K)

    best_link = trees[best_method][0]
    merges = merge_height_table(best_link, kept_items)
    save_dataframe(merges, out_dir / "merge_heights.csv")

    labels = hierarchy.fcluster(best_link, t=CLUSTER_CUT_K, criterion="maxclust")
    save_dataframe(cluster_composition(labels, kept_meta, kept_descriptors),
                   out_dir / f"cluster_composition_k{CLUSTER_CUT_K}.csv")
    save_dataframe(kept_descriptors.assign(cluster=labels).merge(
        kept_meta[["concept", "category", "abstraction_level", "human_typicality"]],
        on="concept", how="left"), out_dir / f"word_cluster_assignment_k{CLUSTER_CUT_K}.csv")
    save_dataframe(cluster_category_enrichment(labels, kept_meta),
                   out_dir / f"cluster_category_enrichment_k{CLUSTER_CUT_K}.csv")

    category_separation = group_separation(distance, kept_meta["category"].to_numpy(), "category")
    save_dataframe(category_separation, out_dir / "category_separation.csv")
    level_separation = group_separation(distance, kept_meta["abstraction_level"].to_numpy(),
                                        "abstraction_level")
    save_dataframe(level_separation, out_dir / "level_separation.csv")

    at_cut = best_curve[best_curve["k"] == CLUSTER_CUT_K].iloc[0]
    # The biggest division the tree carries, restricted to the k values the quality curve
    # actually sweeps. The final merge is excluded because it joins everything into one
    # cluster, so its gap is always the largest and cutting there is not a division at all.
    in_range = merges[merges["clusters_after"].between(min(CLUSTER_K_RANGE),
                                                       max(CLUSTER_K_RANGE))]
    biggest = in_range.loc[in_range["height_gap"].idxmax()]
    return {
        "space": space,
        "n_words": len(kept_items),
        "best_linkage": best_method,
        "cophenetic_r": round(float(cophenetic.iloc[0]["cophenetic_r"]), 3),
        "cut_height": round(float(best_link[-(CLUSTER_CUT_K - 1), 2]), 4),
        "largest_height_gap": round(float(biggest["height_gap"]), 4),
        "largest_height_gap_at_k": int(biggest["clusters_after"]),
        "ari_category": round(float(at_cut["ari_category"]), 3),
        "ari_level": round(float(at_cut["ari_level"]), 3),
        "silhouette": round(float(at_cut["silhouette"]), 3),
        "eta2_expert_count": round(float(at_cut["eta2_expert_count"]), 3),
        "eta2_centre_bin": round(float(at_cut["eta2_centre_bin"]), 3),
        "eta2_entropy_bits": round(float(at_cut["eta2_entropy_bits"]), 3),
        "category_silhouette": round(_cell_or_nan(category_separation,
                                                  "silhouette_all_groups"), 3),
        "category_separation_p": _cell_or_nan(category_separation, "p_permutation", -1),
        "level_separation_p": _cell_or_nan(level_separation, "p_permutation", -1),
    }


MODULE_SEEDS = 100
MODULE_DRAWS = 1000


def graph_partitions(edges: pd.DataFrame, items: list, seeds: int = MODULE_SEEDS) -> list:
    """One (modularity, module of every word) per seed of Louvain modularity maximisation on the edge weights of a link
    graph, the highest modularity first, modules numbered from the largest. Words and edges are sorted first, since the
    algorithm visits them in the order given."""
    graph = nx.Graph()
    graph.add_nodes_from(sorted(items))
    graph.add_weighted_edges_from(edges.sort_values(["concept_a", "concept_b"])[["concept_a", "concept_b", "weight"]]
                                  .itertuples(index=False))
    scored = []
    for seed in range(seeds):
        partition = nx.community.louvain_communities(graph, weight="weight", seed=seed)
        ordered = sorted(partition, key=lambda module: (-len(module), min(module)))
        index = {word: number for number, module in enumerate(ordered, 1) for word in module}
        scored.append((float(nx.community.modularity(graph, partition, weight="weight")),
                       pd.Series([index[word] for word in items], index=items)))
    return sorted(scored, key=lambda pair: -pair[0])


def graph_modules(edges: pd.DataFrame, items: list, seeds: int = MODULE_SEEDS) -> tuple[pd.Series, float]:
    """The module of every word in the partition of highest modularity over the seeds, and that modularity."""
    modularity, assignment = graph_partitions(edges, items, seeds)[0]
    return assignment, modularity


def module_purity(assignment: pd.Series, categories: pd.Series, draws: int = MODULE_DRAWS, seed: int = 0) -> dict:
    """Share of the categorized words whose module's most frequent category is their own, its mean and one-sided p under
    categories reassigned over them, and the adjusted Rand index of modules and categories, which corrects for chance.
    """
    own = categories.reindex(assignment.index).dropna()
    modules, labels = pd.factorize(assignment[own.index])[0], pd.factorize(own)[0]

    def purity(shuffled):
        table = np.zeros((modules.max() + 1, labels.max() + 1))
        np.add.at(table, (modules, shuffled), 1)
        return table.max(axis=1).sum() / len(labels)

    rng, observed = np.random.default_rng(seed), purity(labels)
    null = np.array([purity(rng.permutation(labels)) for _ in range(draws)])
    return {"purity": observed, "null_purity": float(null.mean()), "p": upper_permutation_p(observed, null),
            "adjusted_rand": float(adjusted_rand_score(labels, modules))}


def module_contents(assignment: pd.Series, categories: pd.Series) -> pd.DataFrame:
    """One row per module, the largest first: its words by category, its most frequent category and that one's share."""
    rows = []
    for number, words in assignment.groupby(assignment).groups.items():
        own = categories.reindex(words)
        counts = own.value_counts()
        rows.append({"module": number, "n_words": len(words), "main_category": counts.index[0],
                     "main_category_share": counts.iloc[0] / len(words), "n_categories": len(counts),
                     "words": ", ".join(sorted(words, key=lambda word: (-counts[own[word]], own[word], word)))})
    return pd.DataFrame(rows).sort_values(["n_words", "module"], ascending=[False, True], ignore_index=True)


def run_linkgraph(name: str, label: str, similarity: np.ndarray, distance: np.ndarray,
                  items: list, meta: pd.DataFrame, out_dir, tokens: pd.DataFrame | None = None) -> dict:
    """
    One link graph: its figure, its edge list, its domain-structure test, and its Louvain modules against the
    categories.

    ``similarity`` drives the edges and ``distance`` the layout, and the caller passes the
    two forms of the SAME quantity, see _layout_coordinates for why that matters.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    coords = _layout_coordinates(distance)
    edges = concept_graph_edges(similarity, items, meta, tokens=tokens)
    save_dataframe(edges, out_dir / "concept_graph_edges.csv")
    structure = graph_domain_structure(edges, meta)
    save_dataframe(structure, out_dir / "concept_graph_domain_structure.csv")
    plot_concept_graph(coords, edges, items, meta, CLUSTER_COLOR_MAP[0],
                       f"Concept graph, edge thickness = {label} "
                       f"(top {GRAPH_NEIGHBORS} per word)", out_dir / "concept_graph.png")
    categories = meta.dropna(subset=["category"]).set_index("concept")["category"]
    partitions = [
        (value, modules[modules.index.isin(categories.index)]) for value, modules in graph_partitions(edges, items)
    ]
    modularity, assignment = partitions[0]
    modules = {}
    if len(assignment):
        save_dataframe(module_contents(assignment, categories), out_dir / "concept_graph_modules.csv")
        over_seeds = [adjusted_rand_score(categories[found.index], found) for _, found in partitions]
        modules = {**module_purity(assignment, categories), "adjusted_rand_seed_mean": float(np.mean(over_seeds)),
                   "adjusted_rand_seed_sd": float(np.std(over_seeds, ddof=1))}
    counts = edges["edge_type"].value_counts()
    return {
        "graph": name,
        "n_edges": len(edges),
        "within_category": int(counts.get("within category", 0)),
        "label_to_member": int(counts.get("label to member", 0)),
        "cross_category": int(counts.get("cross category", 0)),
        "within_category_pct": _cell_or_nan(structure, "within_category_pct"),
        "null_within_category_pct": _cell_or_nan(structure, "null_within_category_pct"),
        "ratio_observed_over_null": _cell_or_nan(structure, "ratio_observed_over_null"),
        "p_permutation": _cell_or_nan(structure, "p_permutation"),
        "cross_category_same_first_token": (
            int(edges.loc[edges["edge_type"] == "cross category", "same_first_token"].sum())
            if tokens is not None and not tokens.empty else np.nan),
        "n_modules": assignment.nunique(),
        "modularity": modularity,
        **{f"module_{key}": value for key, value in modules.items()},
    }


# Module-level slot holding the category color map for the current scope, so the plotting
# helpers above do not each need it threaded through. A one-element list rather than a bare
# name so the assignment inside execute_study_c is visible to them without a global statement.
CLUSTER_COLOR_MAP = [{}]


def _study_c_summary(trees: pd.DataFrame, graphs: pd.DataFrame) -> dict:
    """
    The three fields module 5 folds into its cross-scope comparison row, taken from the raw
    js_distance tree and the expert-set Jaccard graph, the two directly comparable to what
    the rest of the pipeline reports. Any deliverable a thin scope skipped comes back NaN
    rather than absent, so every scope contributes the same columns to the table.
    """
    def cell(frame, key_column, key, column):
        if frame.empty:
            return float("nan")
        row = frame[frame[key_column] == key]
        return float(row[column].iloc[0]) if len(row) else float("nan")

    return {
        "cluster_ari_category": cell(trees, "space", DEFAULT_PROFILE_METRIC, "ari_category"),
        "cluster_ari_category_expert_set": cell(trees, "space", EXPERT_SET_SPACE,
                                                "ari_category"),
        "cluster_eta2_depth": cell(trees, "space", DEFAULT_PROFILE_METRIC, "eta2_centre_bin"),
        "graph_within_category_pct": cell(graphs, "graph", EXPERT_SET_GRAPH,
                                          "within_category_pct"),
    }


def _study_c_log_lines(trees: pd.DataFrame, graphs: pd.DataFrame) -> list:
    """One log line per deliverable that actually ran, so a skipped space is silent here
    rather than raising on a missing row."""
    lines = []
    raw = trees[trees["space"] == DEFAULT_PROFILE_METRIC] if not trees.empty else trees
    if len(raw):
        row = raw.iloc[0]
        lines.append(f"Study C dendrogram: {row['best_linkage']} linkage at cophenetic "
                     f"{row['cophenetic_r']:.3f}, cut for k={CLUSTER_CUT_K} at height "
                     f"{row['cut_height']:.4f}, largest merge-height gap at "
                     f"{row['largest_height_gap_at_k']} clusters, ARI vs category "
                     f"{row['ari_category']:.3f} against eta squared "
                     f"{row['eta2_centre_bin']:.3f} on depth centre of mass")
    jaccard = graphs[graphs["graph"] == EXPERT_SET_GRAPH] if not graphs.empty else graphs
    if len(jaccard):
        row = jaccard.iloc[0]
        if np.isfinite(row["within_category_pct"]):
            lines.append(f"Study C linkgraph: {row['within_category_pct']:.1f} percent of "
                         f"expert-set Jaccard edges are within category against a "
                         f"{row['null_within_category_pct']:.1f} percent permutation null, "
                         f"ratio {row['ratio_observed_over_null']:.2f} at "
                         f"p = {row['p_permutation']}")
        else:
            lines.append(f"Study C linkgraph: {int(row['n_edges'])} edges drawn, too few "
                         f"categorized words for the domain-structure test")
    return lines


def execute_study_c_concept_structure(scope, concept_metadata: pd.DataFrame,
                                      module_out_dir, tokens: pd.DataFrame | None = None) -> dict:
    """
    Study C: the two unsupervised views of the expert representations, written into
    5.3_concept_structure/dendrograms/ and 5.3_concept_structure/linkgraphs/.

    Self-sufficient from scope.expert_df exactly as studies A and B are, and independent of
    their shared design frame, so it runs even at thresholds where the human-target studies
    have no rows left. Returns the fields module 5 folds into its cross-scope comparison row,
    taken from the raw js_distance tree and the expert-set Jaccard graph, which are the two
    directly comparable to what the rest of the pipeline reports.
    """
    empty = _study_c_summary(pd.DataFrame(), pd.DataFrame())
    if CLUSTER_WHOLE_MODEL_SCOPE_ONLY and not scope.is_whole_model:
        log.info(f"  [{scope.label}] Study C skipped, CLUSTER_WHOLE_MODEL_SCOPE_ONLY is set.")
        return empty

    out_dir = module_out_dir / STUDY_DIRS["C"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # The whole-model scope must be read on the block axis, where the flat layer axis
    # interleaves sublayer types and is not a depth axis at all. A sublayer scope already
    # holds exactly one layer per block, so block aggregation there is an identity relabel.
    expert_axis_df = axis_frame(scope.expert_df, "block" if scope.is_whole_model else "layer")
    axis_label = "block (depth)" if scope.is_whole_model else "layer (depth)"

    # Level 1 words first, then level 2, the ordering convention every other module's tables
    # use, so a row of this study's CSVs lines up with theirs.
    present = set(expert_axis_df["concept"])
    items = [w for w in concept_metadata.sort_values(
        ["abstraction_level", "concept"])["concept"] if w in present]
    if len(items) < 20:
        log.warning(f"  [{scope.label}] Skipping Study C: {len(items)} words with experts, "
                    f"too few for a tree or a graph.")
        return empty

    count_matrix, prob_matrix = build_layer_probability_matrix(expert_axis_df)
    count_matrix = count_matrix.reindex(items).fillna(0)
    prob_matrix = prob_matrix.reindex(items).fillna(0.0)
    descriptors = cluster_word_descriptors(prob_matrix, count_matrix)
    save_dataframe(descriptors, out_dir / "word_profile_descriptors.csv")
    save_dataframe(depth_band_report(descriptors, concept_metadata),
                   out_dir / "depth_band_by_group.csv")
    CLUSTER_COLOR_MAP[0] = build_category_color_map(
        concept_metadata.sort_values(["abstraction_level", "concept"])["category"])

    spaces, agreements = cluster_spaces(expert_axis_df, items)

    # The expert-set space, on the SCOPE frame rather than the depth-aggregated one, since a
    # set is unordered and block aggregation would merge distinct units of one block into one
    # bin and inflate every overlap. Every word in items holds at least one expert, so unlike
    # the profile spaces this one places all of them.
    _, jaccard, _ = expert_set_overlap_matrices(scope.expert_df, items)
    jaccard_distance = 1.0 - jaccard
    np.fill_diagonal(jaccard_distance, 0.0)
    spaces[EXPERT_SET_SPACE] = (jaccard_distance, np.ones(len(items), dtype=bool))
    log.info(f"  [{scope.label}] Study C: {len(items)} words, {prob_matrix.shape[1]} "
             f"{axis_label} bins, {int(count_matrix.to_numpy().sum())} expert rows, "
             f"{_usable_words_summary(spaces, len(items))}")

    tree_rows = [row for space in spaces
                 if (row := run_dendrograms(space, *spaces[space], items, prob_matrix,
                                            concept_metadata, descriptors,
                                            out_dir / "dendrograms" / space, axis_label))]
    trees = pd.DataFrame(tree_rows)
    if not trees.empty:
        save_dataframe(trees, out_dir / "dendrograms" / "dendrogram_summary.csv")

    # The graphs are drawn over the words the profile space could place, so the layout has a
    # position for every node it has to draw. Below three nodes there is no graph to draw
    # and no layout to fit, and the same thin-scope logic as the trees applies.
    keep = np.flatnonzero(spaces[DEFAULT_PROFILE_METRIC][1])
    if len(keep) < 3:
        log.warning(f"  [{scope.label}] Study C: skipping the link graphs, only {len(keep)} "
                    f"words carry a usable profile.")
        return _study_c_summary(trees, pd.DataFrame())
    graph_items = [items[i] for i in keep]
    graph_meta = concept_metadata[concept_metadata["concept"].isin(graph_items)].set_index(
        "concept").loc[graph_items].reset_index()
    # Expert-set Jaccard is computed on the SCOPE frame and not the depth-aggregated one,
    # since a set is unordered and block aggregation would merge distinct units of one block
    # into one bin and inflate every overlap.
    # Each graph carries its similarity for the edges and the matching dissimilarity for
    # the layout, see _layout_coordinates for why the two must be the same quantity. The
    # expert-set pair is sliced from the matrices already built for its dendrogram above.
    graph_block = np.ix_(keep, keep)
    graphs_to_draw = {EXPERT_SET_GRAPH: ("expert-set Jaccard", jaccard[graph_block],
                                         jaccard_distance[graph_block])}
    for metric in CLUSTER_METRICS:
        graphs_to_draw[metric] = (f"{profile_metric_label(metric)} profile agreement",
                                  agreements[metric][graph_block],
                                  spaces[metric][0][graph_block])

    graph_rows = [run_linkgraph(name, *graphs_to_draw[name], graph_items, graph_meta,
                                out_dir / "linkgraphs" / name, tokens=tokens) for name in graphs_to_draw]
    graphs = pd.DataFrame(graph_rows)
    save_dataframe(graphs, out_dir / "linkgraphs" / "linkgraph_summary.csv")

    for line in _study_c_log_lines(trees, graphs):
        log.info(f"  [{scope.label}] {line}")
    return _study_c_summary(trees, graphs)


# --- study D, depth-resolved overlap -----------------------------------------------------

DEPTH_GROUPS = {"within_category": ("Pairs within a category", SERIES_COLORS["primary"]),
                "same_token": ("Pairs across categories, same first token", SERIES_COLORS["secondary"]),
                "other_cross": ("Other pairs across categories", SERIES_COLORS["accent"]),
                "all_units": ("All expert units of the members (reference)", SERIES_COLORS["muted"])}


def _shares(units: np.ndarray) -> np.ndarray:
    """Units over their total, NaN when the total is 0."""
    total = units.sum()
    return units / total if total > 0 else np.full(len(units), np.nan)


def depth_resolved_curve(expert_df: pd.DataFrame, pair_table: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    """Per block, the within-category Spearman of the block's Jaccard index with the ratings, and the rated pairs' units."""
    _, n_blocks = block_coordinates(expert_df)
    design = design if not design.empty else pd.DataFrame(columns=["concept", "category", TARGET])
    items = sorted(set(pair_table.word_a) | set(pair_table.word_b) | set(design.concept) | set(design.category))
    pos = {item: i for i, item in enumerate(items)}
    intersection, union = depth_band_overlap(expert_df, items, n_bands=n_blocks)
    jaccard = band_jaccard(intersection, union)
    first, second = pair_table.word_a.map(pos).to_numpy(), pair_table.word_b.map(pos).to_numpy()
    concept, label = design.concept.map(pos).to_numpy(dtype=int), design.category.map(pos).to_numpy(dtype=int)
    text = [pair_table["text_similarity"]] if "text_similarity" in pair_table else None
    rho = lambda x, y, groups, controls=(): spearman_test(x, y, controls, groups=groups, n_draws=0)["rho"]
    rows = []
    for block in range(n_blocks):
        pair_j = jaccard[block, first, second]
        rows.append({
            "block": block, "quarter": int(depth_bands(block, n_blocks)) + 1,
            "pair_rho": rho(pair_j, pair_table.human_similarity, pair_table.category),
            "pair_rho_given_text": (rho(pair_j, pair_table.human_similarity, pair_table.category, text)
                                    if text else np.nan),
            "typicality_rho": (rho(jaccard[block, concept, label], design[TARGET], design.category)
                               if len(design) else np.nan),
            "shared_units": int(intersection[block, first, second].sum()),
            "union_units": int(union[block, first, second].sum())})
    curve = pd.DataFrame(rows)
    curve["shared_share"] = _shares(curve.shared_units.to_numpy())
    curve["union_share"] = _shares(curve.union_units.to_numpy())
    return curve[["block", "quarter", "pair_rho", "pair_rho_given_text", "typicality_rho",
                  "shared_units", "shared_share", "union_units", "union_share"]]


DEPTH_NULL_DRAWS = 200
DEPTH_NULL_SEED = 0
DEPTH_NULL_BAND = "Random units of the block's size, 95% range"


def random_unit_set(column_rows: np.ndarray, target: float, rng: np.random.Generator) -> np.ndarray:
    """Units of the whole model in random order, up to the first that brings the set to the target count of expert rows."""
    order = rng.permutation(len(column_rows))
    return order[: np.searchsorted(np.cumsum(column_rows[order]), target) + 1]


def _range(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and 2.5th and 97.5th percentiles of the finite values, NaN without any."""
    finite = values[np.isfinite(values)]
    return (float(finite.mean()), *np.percentile(finite, [2.5, 97.5]).tolist()) if len(finite) else (np.nan,) * 3


def size_matched_null(expert_df: pd.DataFrame, pair_table: pd.DataFrame, n_draws: int = DEPTH_NULL_DRAWS,
                      seed: int = DEPTH_NULL_SEED) -> pd.DataFrame:
    """Per block, the rated pairs sharing no unit in it, and the agreement of random unit sets of the block's size drawn from every depth."""
    blocks, n_blocks = block_coordinates(expert_df)
    items = sorted(set(pair_table.word_a) | set(pair_table.word_b))
    pos = {item: i for i, item in enumerate(items)}
    keep = expert_df["concept"].isin(pos).to_numpy()
    rated = expert_df[keep]
    unit = rated["unit"].to_numpy(dtype=np.int64)
    codes = pd.factorize(rated["layer_idx"].to_numpy(dtype=np.int64) * (unit.max() + 1) + unit)[0]
    column_block = np.zeros(codes.max() + 1, dtype=int)
    column_block[codes] = blocks[keep]
    presence = sparse.csr_matrix((np.ones(len(codes)), (rated["concept"].map(pos).to_numpy(), codes)),
                                 shape=(len(items), codes.max() + 1))
    presence = (presence > 0).astype(float).tocsc()
    column_rows = np.asarray(presence.sum(axis=0)).ravel()
    first, second = pair_table.word_a.map(pos).to_numpy(), pair_table.word_b.map(pos).to_numpy()
    text = [pair_table["text_similarity"]] if "text_similarity" in pair_table else None

    def pair_jaccard(columns: np.ndarray) -> np.ndarray:
        sub = presence[:, columns]
        intersection = (sub @ sub.T).toarray()
        sizes = np.asarray(sub.sum(axis=1)).ravel()
        return band_jaccard(intersection, sizes[:, None] + sizes[None, :] - intersection)[first, second]

    def agreement(columns: np.ndarray) -> tuple[float, float, float]:
        jaccard = pair_jaccard(columns)
        rho = lambda controls: spearman_test(jaccard, pair_table.human_similarity, controls,
                                             groups=pair_table.category, n_draws=0)["rho"]
        return rho(()), rho(text) if text else np.nan, float((jaccard == 0).mean())

    rng = np.random.default_rng(seed)
    rows = []
    for block in range(n_blocks):
        columns = np.flatnonzero(column_block == block)
        target = column_rows[columns].sum()
        draws = (np.array([agreement(random_unit_set(column_rows, target, rng)) for _ in range(n_draws)])
                 if target > 0 and n_draws else np.full((1, 3), np.nan))
        plain, given_text = _range(draws[:, 0]), _range(draws[:, 1])
        rows.append({"block": block, "zero_share": float((pair_jaccard(columns) == 0).mean()) if len(columns) else 1.0,
                     "random_pair_rho_mean": plain[0], "random_pair_rho_low": plain[1], "random_pair_rho_high": plain[2],
                     "random_pair_rho_given_text_mean": given_text[0], "random_pair_rho_given_text_low": given_text[1],
                     "random_pair_rho_given_text_high": given_text[2], "random_zero_share": float(np.nanmean(draws[:, 2]))})
    return pd.DataFrame(rows)


def shared_unit_depth(expert_df: pd.DataFrame, members: pd.DataFrame,
                      tokens: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Where member pairs share units, by block, for pairs across categories opening with the same token against the rest."""
    if tokens.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    _, n_blocks = block_coordinates(expert_df)
    items = sorted(members.concept)
    word, category = dict(zip(members.concept, members.word)), dict(zip(members.concept, members.category))
    first_id = tokens["first_token_id"].reindex(items).to_numpy(dtype=float)
    intersection, union = depth_band_overlap(expert_df, items, n_bands=n_blocks)
    pairs = np.array([(a, b) for a, b in itertools.combinations(range(len(items)), 2)
                      if word[items[a]] != word[items[b]]])
    ia, ib = pairs[:, 0], pairs[:, 1]
    same_category = np.array([category[items[a]] == category[items[b]] for a, b in pairs])
    same_token = ~same_category & (first_id[ia] == first_id[ib])
    same_letter = np.array([word[items[a]][:1].lower() == word[items[b]][:1].lower() for a, b in pairs])
    groups = {"within_category": same_category, "same_token": same_token,
              "first_letter_only": ~same_category & ~same_token & same_letter,
              "other_cross": ~same_category & ~same_token}

    full_union = union.sum(axis=0)[ia, ib]
    with np.errstate(invalid="ignore", divide="ignore"):
        jaccard = np.where(full_union > 0, intersection.sum(axis=0)[ia, ib] / full_union, np.nan)
    shared = intersection[:, ia, ib]
    depth = np.arange(n_blocks) / (n_blocks - 1)
    late = depth_bands(np.arange(n_blocks), n_blocks) == DEPTH_BANDS - 1

    def located(units: np.ndarray) -> tuple[float, float]:
        total = units.sum()
        return (float(units @ depth / total), float(units[late].sum() / total)) if total > 0 else (np.nan, np.nan)

    by_block = pd.DataFrame({"block": np.arange(n_blocks)})
    for group in ("within_category", "same_token", "other_cross"):
        by_block[f"{group}_units"] = shared[:, groups[group]].sum(axis=1).astype(int)
    by_block["all_units_units"] = np.einsum("bii->b", intersection).astype(int)
    for group in DEPTH_GROUPS:
        by_block[f"{group}_share"] = _shares(by_block[f"{group}_units"].to_numpy())

    cross = ~same_category & np.isfinite(jaccard)
    percentile = np.full(len(pairs), np.nan)
    percentile[cross] = stats.rankdata(jaccard[cross]) / cross.sum()
    same_rows = []
    for k in np.flatnonzero(same_token):
        shared_depth, late_share = located(shared[:, k])
        same_rows.append({"concept_a": items[ia[k]], "concept_b": items[ib[k]],
                          "first_piece": tokens.loc[items[ia[k]], "first_piece"],
                          "jaccard_pct": 100 * jaccard[k], "percentile": percentile[k],
                          "shared_units": int(shared[:, k].sum()), "shared_depth": shared_depth,
                          "shared_last_quarter_share": late_share})
    same_token_pairs = pd.DataFrame(same_rows, columns=["concept_a", "concept_b", "first_piece", "jaccard_pct",
                                                        "percentile", "shared_units", "shared_depth",
                                                        "shared_last_quarter_share"])

    other_mean = np.nanmean(jaccard[groups["other_cross"]]) if groups["other_cross"].any() else np.nan
    summary = []
    for group in ("same_token", "first_letter_only", "other_cross", "within_category"):
        mask = groups[group]
        mean = np.nanmean(jaccard[mask]) if mask.any() and np.isfinite(jaccard[mask]).any() else np.nan
        units = shared[:, mask].sum(axis=1)
        shared_depth, late_share = located(units)
        summary.append({"group": group, "n_pairs": int(mask.sum()),
                        "n_pairs_with_experts": int(np.isfinite(jaccard[mask]).sum()), "mean_jaccard_pct": 100 * mean,
                        "ratio_to_other_cross": mean / other_mean if other_mean > 0 else np.nan,
                        "shared_units": int(units.sum()), "shared_depth": shared_depth,
                        "shared_last_quarter_share": late_share})
    return by_block, same_token_pairs, pd.DataFrame(summary)


def plot_overlap_by_depth(curve: pd.DataFrame, by_block: pd.DataFrame, jaccard_rho: tuple[float, float],
                          path, print_width: float = None) -> None:
    """Per-block agreement of the Jaccard index with the ratings over the depth of shared units, legends on top in print."""
    printing = print_width is not None
    panels = 1 if by_block.empty else 2
    n_blocks = len(curve)
    with print_style(printing):
        fig, axes = plt.subplots(panels, 1, sharex=True, squeeze=False,
                                 figsize=(print_width or 10.0, (2.6 if printing else 3.4) * panels))
        axes = axes[:, 0]
        line = {"linewidth": 1.2 if printing else 1.8, "markersize": 2.5 if printing else 4, "marker": "o"}
        top = axes[0]
        series = [("pair_rho", ("This block's units", "All units (whole model)"), SERIES_COLORS["primary"]),
                  ("pair_rho_given_text", ("This block's units, text partialled out", "All units, text partialled out"),
                   SERIES_COLORS["secondary"])]
        for (column, (block_label, whole_label), color), whole in zip(series, jaccard_rho):
            if curve[column].notna().any():
                top.plot(curve.block, curve[column], color=color, label=block_label, **line)
            if np.isfinite(whole):
                top.axhline(whole, color=color, linestyle="--", linewidth=0.9, label=whole_label)
        if "random_pair_rho_low" in curve and curve.random_pair_rho_low.notna().any():
            top.fill_between(curve.block, curve.random_pair_rho_low, curve.random_pair_rho_high, linewidth=0,
                             color=SERIES_COLORS["primary"], alpha=0.18, label=DEPTH_NULL_BAND)
        top.axhline(0, color=DETAIL_COLOR, linewidth=0.5)
        top.set_ylabel(r"Agreement with" "\n" r"ratings, $\rho_W$" if printing
                       else r"Agreement of the Jaccard index" "\n" r"with the ratings, $\rho_W$")
        if panels == 2:
            bottom = axes[1]
            for group, (label, color) in DEPTH_GROUPS.items():
                bottom.plot(by_block.block, 100 * by_block[f"{group}_share"], color=color, label=label, **line)
            bottom.set_ylabel("Group's shared units\nin the block (%)" if printing
                              else "Group's shared units in the block (%)")
        bands = depth_bands(np.arange(n_blocks), n_blocks)
        for axis in axes:
            for block in np.flatnonzero(np.diff(bands)) + 1:
                axis.axvline(block - 0.5, color=SERIES_COLORS["band"], linewidth=1.0, zorder=0)
        axes[-1].set_xlabel("Block, rules between quarters of depth")
        axes[-1].set_xticks(range(0, n_blocks, 1 if n_blocks <= 12 else 3))
        if not printing:
            set_title(top, "The Jaccard index block by block",
                      "agreement with the human pair ratings within categories, and where each group's pairs share units")
        for axis in axes:
            if printing:
                axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, borderaxespad=0)
            else:
                axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def execute_study_d_depth_resolved_overlap(scope, concept_metadata: pd.DataFrame, design: pd.DataFrame,
                                           pair_table: pd.DataFrame, tokens: pd.DataFrame, module_out_dir) -> None:
    """Study D: the Jaccard index block by block against the ratings, and where words opening with the same token share units."""
    if not scope.is_whole_model:
        return
    if pair_table.empty:
        log.warning(f"  [{scope.label}] Skipping Study D: Study B fitted no pair table.")
        return
    out_dir = study_dir(module_out_dir, "D")
    curve = depth_resolved_curve(scope.expert_df, pair_table, design).merge(
        size_matched_null(scope.expert_df, pair_table), on="block", how="left")
    save_dataframe(curve, out_dir / "overlap_by_block.csv")
    members = concept_metadata[(concept_metadata["abstraction_level"] == 2)
                               & concept_metadata["category"].notna()][["concept", "word", "category"]]
    by_block, same_token_pairs, summary = shared_unit_depth(scope.expert_df, members, tokens)
    if tokens.empty:
        log.warning(f"  [{scope.label}] Study D: no concept token table for this architecture, "
                    f"shared_unit_depth.csv, same_token_pairs.csv and same_token_summary.csv not written.")
    else:
        save_dataframe(by_block, out_dir / "shared_unit_depth.csv")
        save_dataframe(same_token_pairs, out_dir / "same_token_pairs.csv")
        save_dataframe(summary, out_dir / "same_token_summary.csv")
    text = [pair_table["text_similarity"]] if "text_similarity" in pair_table else None
    whole = lambda controls: spearman_test(pair_table.jaccard_pct, pair_table.human_similarity, controls,
                                           groups=pair_table.category, n_draws=0)["rho"]
    jaccard_rho = (whole(()), whole(text) if text else np.nan)
    plot_overlap_by_depth(curve, by_block, jaccard_rho, out_dir / "overlap_by_depth.png")


# --- study E, category decoding ------------------------------------------------------------

DECODING_FOLDS = 5
DECODING_REPEATS = 10
DECODING_PERMUTATIONS = 1000
DECODING_SEED = 0
DECODING_C = 1.0
DECODING_JOBS = -1
CONFOUND_KNOTS = 5
COUNT_STRATUM = 5
MIN_SUBLAYER_COVERAGE = 0.9
WHOLE_MODEL = "whole_model"
# The properties of a word regressed out of its profile, in the order of the confound columns.
CONFOUNDS = ("size", "tokens", "frequency")
DECODING_FEATURES = {"profile": "Depth profile",
                     **{f"removed_{'_'.join(names)}": f"Removed: {', '.join(names)}"
                        for size in (2, 1) for names in itertools.combinations(CONFOUNDS, size)},
                     "profile_raw": "Removed: nothing", "confounds": "Confounds alone",
                     "descriptors": "Center of mass and entropy",
                     **{f"quarter_{q}": f"Quarter {q} of depth" for q in range(1, DEPTH_BANDS + 1)}}
NULL_FEATURES = ["profile", "descriptors", *(f"quarter_{q}" for q in range(1, DEPTH_BANDS + 1))]


class ConfoundBasis(BaseEstimator, TransformerMixin):
    """The confound columns with the first, log expert count, as a cubic spline with knots at training quantiles, all
    of them linear without knots."""

    def __init__(self, n_knots: int = CONFOUND_KNOTS):
        self.n_knots = n_knots

    def fit(self, Z, y=None):
        if not self.n_knots:
            return self
        self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                         extrapolation="linear").fit(Z[:, :1])
        return self

    def transform(self, Z):
        if not self.n_knots:
            return Z
        return np.column_stack([self.spline_.transform(Z[:, :1]), Z[:, 1:]])


class ConfoundRegression(BaseEstimator, TransformerMixin):
    """The leading feature columns minus their least-squares fit on the basis of the trailing confound columns,
    fitted on the training rows only."""

    def __init__(self, n_confounds: int = 3, n_knots: int = CONFOUND_KNOTS):
        self.n_confounds = n_confounds
        self.n_knots = n_knots

    def _design(self, X):
        return np.column_stack([np.ones(len(X)), self.basis_.transform(X[:, -self.n_confounds:])])

    def fit(self, X, y=None):
        self.basis_ = ConfoundBasis(self.n_knots).fit(X[:, -self.n_confounds:])
        self.beta_ = np.linalg.lstsq(self._design(X), X[:, :-self.n_confounds], rcond=None)[0]
        return self

    def transform(self, X):
        return X[:, :-self.n_confounds] - self._design(X) @ self.beta_


def category_decoder(mode: str, n_confounds: int):
    """L2 multinomial logistic regression on standardized features, after confound regression ("adjusted", or
    "adjusted_linear" when the expert count is not among the confounds), on the features alone ("raw") or on the confound basis alone ("confounds")."""
    first = {"adjusted": [ConfoundRegression(n_confounds)], "adjusted_linear": [ConfoundRegression(n_confounds, 0)],
             "raw": [], "confounds": [ConfoundBasis()]}[mode]
    return make_pipeline(*first, StandardScaler(),
                         LogisticRegression(C=DECODING_C, class_weight="balanced", max_iter=5000))


def cross_validated_predictions(feature_set: tuple, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold predictions of one stratified split, and the test fold of every row."""
    X, mode, n_confounds = feature_set
    predicted, fold = np.empty(len(y), dtype=y.dtype), np.empty(len(y), dtype=int)
    splits = StratifiedKFold(DECODING_FOLDS, shuffle=True, random_state=seed).split(X, y)
    for k, (train, test) in enumerate(splits):
        predicted[test] = category_decoder(mode, n_confounds).fit(X[train], y[train]).predict(X[test])
        fold[test] = k
    return predicted, fold


def decode(feature_set: tuple, y: np.ndarray, seeds) -> dict:
    """Balanced accuracy of the pooled predictions of every repetition and of every test fold, with the predictions."""
    pooled, per_fold, predictions = [], [], []
    for seed in seeds:
        predicted, fold = cross_validated_predictions(feature_set, y, seed)
        pooled.append(balanced_accuracy_score(y, predicted))
        per_fold.append([balanced_accuracy_score(y[fold == k], predicted[fold == k]) for k in range(DECODING_FOLDS)])
        predictions.append(predicted)
    return {"pooled": np.array(pooled), "per_fold": np.array(per_fold), "predictions": np.array(predictions)}


def _permuted_scores(feature_sets: list, y: np.ndarray, seeds) -> list:
    """Mean pooled balanced accuracy of every feature set under one reassignment of the labels."""
    return [float(np.mean([balanced_accuracy_score(y, cross_validated_predictions(feature_set, y, seed)[0])
                           for seed in seeds])) for feature_set in feature_sets]


def count_strata(log_counts: np.ndarray, size: int = COUNT_STRATUM) -> np.ndarray:
    """The stratum of every member, consecutive runs of size members in increasing order of expert count."""
    strata = np.empty(len(log_counts), dtype=int)
    strata[np.argsort(log_counts, kind="stable")] = np.arange(len(log_counts)) // size
    return strata


def stratified_permutation(y: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The labels reassigned at random within each stratum."""
    permuted = y.copy()
    for stratum in np.unique(strata):
        rows = np.flatnonzero(strata == stratum)
        permuted[rows] = y[rng.permutation(rows)]
    return permuted


def permutation_null(feature_sets: list, y: np.ndarray, seeds, strata: np.ndarray,
                     n_permutations: int = DECODING_PERMUTATIONS, seed: int = DECODING_SEED) -> np.ndarray:
    """The whole repeated cross-validation rerun on labels reassigned within strata of expert count,
    (n_permutations, n feature sets), every feature set scored on the same reassignments."""
    rng = np.random.default_rng(seed)
    labels = [stratified_permutation(y, strata, rng) for _ in range(n_permutations)]
    scores = Parallel(n_jobs=DECODING_JOBS)(delayed(_permuted_scores)(feature_sets, permuted, seeds)
                                            for permuted in labels)
    return np.array(scores, dtype=float).reshape(n_permutations, len(feature_sets))


def decoding_counts(expert_df: pd.DataFrame, concepts: list) -> tuple[dict, int]:
    """Each concept's expert count per block, (n concepts, n blocks), for the whole model and then each sub-layer
    type in decreasing order of its expert count."""
    blocks, n_blocks = block_coordinates(expert_df)
    row = pd.Index(concepts).get_indexer(expert_df["concept"].astype(str))
    names = pd.Series(expert_df["layer_name"].cat.categories.astype(str)).str.extract(r"^\d+\.L\.\d+\.(.+)$")[0]
    sublayer = names.to_numpy()[expert_df["layer_name"].cat.codes.to_numpy()]
    keep = row >= 0

    def tally(mask):
        counts = np.zeros((len(concepts), n_blocks))
        np.add.at(counts, (row[mask], blocks[mask]), 1)
        return counts

    counts = {WHOLE_MODEL: tally(keep)}
    for name in pd.Series(sublayer[keep]).dropna().value_counts().index:
        counts[name] = tally(keep & (sublayer == name))
    return counts, n_blocks


def concept_confounds(members: pd.DataFrame, tokens: pd.DataFrame, frequency_column: str | None
                      ) -> tuple[np.ndarray, list]:
    """The confounds every representation shares, the token count and the training-corpus frequency of each
    member where available, NaN where a member lacks one, with their names."""
    columns, names = [], []
    if not tokens.empty:
        columns.append(members["concept"].map(tokens["n_tokens"]).to_numpy(dtype=float))
        names.append("n_tokens")
    if frequency_column and frequency_column in members:
        columns.append(members[frequency_column].to_numpy(dtype=float))
        names.append(frequency_column)
    return (np.column_stack(columns) if columns else np.empty((len(members), 0))), names


def profile_descriptors(profiles: np.ndarray) -> np.ndarray:
    """Centre of mass of each profile on depth scaled to 0..1 and its entropy over the log of the block count."""
    n_blocks = profiles.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(profiles > 0, profiles * np.log(profiles), 0).sum(axis=1) / np.log(n_blocks)
    return np.column_stack([profiles @ (np.arange(n_blocks) / (n_blocks - 1)), entropy])


def representation_features(counts: np.ndarray, shared: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The block profile of the given rows and their confounds, log expert count first."""
    totals = counts[rows].sum(axis=1)
    return counts[rows] / totals[:, None], np.column_stack([np.log(totals), shared[rows]])


def activation_patterns(feature_set: tuple, y: np.ndarray) -> np.ndarray:
    """Haufe et al.'s activation pattern of every category over the decoder's features, fitted on all rows,
    (n features, n categories)."""
    X, mode, n_confounds = feature_set
    decoder = category_decoder(mode, n_confounds).fit(X, y)
    standardized = decoder[:-1].transform(X)
    weights = decoder[-1].coef_
    scores = standardized @ weights.T
    return np.cov(standardized, rowvar=False) @ weights.T @ np.linalg.pinv(np.cov(scores, rowvar=False))


def _accuracy_row(name: str, result: dict, null: np.ndarray | None, **extra) -> dict:
    """One feature set's balanced accuracy over the repetitions with its permutation null when it has one."""
    ba = float(result["pooled"].mean())
    row = {"features": name, "ba": ba, "ba_sd": float(result["pooled"].std(ddof=1)),
           "ba_min": float(result["pooled"].min()), "ba_max": float(result["pooled"].max())}
    if null is not None and len(null):
        row |= {"null_mean": float(null.mean()), "null_p95": float(np.percentile(null, 95)),
                "p": upper_permutation_p(ba, null), "selectivity": ba - float(null.mean())}
    return row | extra


def _repetition_rows(table: str, representation: str, features: str, result: dict) -> list:
    """The pooled balanced accuracy of every repetition, as rows."""
    return [{"table": table, "representation": representation, "features": features, "repetition": r, "ba": ba}
            for r, ba in enumerate(result["pooled"])]


def _fold_rows(table: str, representation: str, features: str, result: dict) -> list:
    """The balanced accuracy of every test fold of every repetition, as rows."""
    return [{"table": table, "representation": representation, "features": features, "repetition": r, "fold": k,
             "ba": ba} for r, folds in enumerate(result["per_fold"]) for k, ba in enumerate(folds)]


def paired_fold_test(result: dict, reference: dict) -> dict:
    """Mean fold-level difference of a feature set from a reference on the same splits, with the corrected
    resampled t and its p."""
    difference = (result["per_fold"] - reference["per_fold"]).ravel()
    t, p = corrected_resampled_t(difference, 1 / (DECODING_FOLDS - 1))
    return {"mean_difference": float(difference.mean()), "t": t, "p": p}


def _category_floor(y: np.ndarray) -> int:
    """Members of the smallest category."""
    return int(np.bincount(y).min()) if len(y) else 0


def count_shape_correlations(
    counts: np.ndarray, categories: np.ndarray, draws: int = 50, seed: int = 0
) -> pd.DataFrame:
    """Spearman correlation of the expert count with the shape of the profile, within the categories (weighted by their
    members) and pooled, over all units and as the mean over draws that cut every set at random to the smallest one."""
    counts, rng = np.asarray(counts, dtype=int), np.random.default_rng(seed)
    totals = counts.sum(axis=1)

    def coefficients(table):
        profiles = table / table.sum(axis=1, keepdims=True)
        centre, entropy = profile_descriptors(profiles).T
        shapes = {
            "entropy": entropy,
            "largest_block_share": profiles.max(axis=1),
            "empty_blocks": (table == 0).sum(axis=1),
            "center_of_mass": centre,
        }
        return pd.DataFrame({name: [spearman_test(totals, shape, groups=groups, n_draws=0)["rho"]
                                    for groups in (categories, None)] for name, shape in shapes.items()},
                            index=["within_rho", "pooled_rho"]).T

    smallest = int(totals.min())
    equal = sum(coefficients(np.array([rng.multivariate_hypergeometric(row, smallest) for row in counts]))
                for _ in range(draws)) / draws
    return (coefficients(counts).join(equal.add_suffix("_equal_size")).rename_axis("shape").reset_index()
            .assign(n_concepts=len(counts), smallest_set=smallest))


def decode_whole_model(counts: np.ndarray, shared: np.ndarray, rows: np.ndarray, y: np.ndarray, n_blocks: int,
                       seeds, n_permutations: int, shared_names: list) -> dict:
    """Every feature set of the whole model on its own usable members, the null of the profile, the descriptors
    and the four quarters, the confusion counts and the activation patterns. The profile is also decoded with every other
    combination of the confounds regressed out, shared_names being "tokens" and "frequency" for the shared columns."""
    profiles, confounds = representation_features(counts, shared, rows)
    k, names = confounds.shape[1], ["size", *shared_names]
    bands = depth_bands(np.arange(n_blocks), n_blocks)
    sets = {"profile": (np.hstack([profiles, confounds]), "adjusted", k),
            **{f"removed_{'_'.join(names[c] for c in chosen)}":
                   (np.hstack([profiles, confounds[:, chosen]]), "adjusted" if 0 in chosen else "adjusted_linear", size)
               for size in range(k - 1, 0, -1) for chosen in map(list, itertools.combinations(range(k), size))},
            "profile_raw": (profiles, "raw", k),
            "confounds": (confounds, "confounds", k),
            "descriptors": (np.hstack([profile_descriptors(profiles), confounds]), "adjusted", k),
            **{f"quarter_{q + 1}": (np.hstack([profiles[:, bands == q], confounds]), "adjusted", k)
               for q in range(DEPTH_BANDS)}}
    results = {name: decode(feature_set, y, seeds) for name, feature_set in sets.items()}
    null = permutation_null([sets[name] for name in NULL_FEATURES], y, seeds, count_strata(confounds[:, 0]),
                            n_permutations)
    nulls = dict(zip(NULL_FEATURES, null.T))
    quarters = [f"quarter_{q}" for q in range(1, DEPTH_BANDS + 1)]
    null_max = null[:, [NULL_FEATURES.index(q) for q in quarters]].max(axis=1)
    rows_out = []
    for name, result in results.items():
        features, mode, n_confounds = sets[name]
        extra = {"n_concepts": len(y), "n_features": features.shape[1] - (n_confounds if mode.startswith("adjusted") else 0)}
        if name in quarters:
            blocks = np.flatnonzero(bands == quarters.index(name))
            extra |= {"first_block": int(blocks[0]), "last_block": int(blocks[-1])}
            if len(null_max):
                extra |= {"null_max_p95": float(np.percentile(null_max, 95)),
                          "p_max": upper_permutation_p(result["pooled"].mean(), null_max)}
        if name != "profile":
            extra |= {f"{key}_vs_profile": value for key, value in paired_fold_test(result, results["profile"]).items()}
        rows_out.append(_accuracy_row(name, result, nulls.get(name), **extra))
    accuracy = pd.DataFrame(rows_out)
    accuracy.insert(1, "label", accuracy["features"].map(DECODING_FEATURES))
    confusion = np.zeros((y.max() + 1, y.max() + 1))
    for predicted in results["profile"]["predictions"]:
        np.add.at(confusion, (y, predicted), 1)
    return {"accuracy": accuracy, "results": results, "null": nulls, "null_max": null_max,
            "confusion": confusion, "patterns": activation_patterns(sets["profile"], y)[:n_blocks]}


def compare_sublayers(counts: dict, shared: np.ndarray, usable: dict, y_all: np.ndarray, seeds,
                      n_permutations: int, reuse: tuple | None = None) -> dict:
    """The whole model and every sub-layer type covering enough of its members, decoded on identical members and
    splits, each against the permutation null and against each other with the corrected resampled t."""
    whole = usable[WHOLE_MODEL]
    covered = [name for name in counts if name != WHOLE_MODEL
               and (usable[name] & whole).sum() >= MIN_SUBLAYER_COVERAGE * whole.sum()]
    left_out = [name for name in counts if name != WHOLE_MODEL and name not in covered]
    rows = whole.copy()
    for name in covered:
        rows &= usable[name]
    y = y_all[rows]
    representations = [WHOLE_MODEL, *covered]
    sets, results, extra, strata = {}, {}, {}, {}
    for name in representations:
        profiles, confounds = representation_features(counts[name], shared, rows)
        k = confounds.shape[1]
        sets[name] = (np.hstack([profiles, confounds]), "adjusted", k)
        strata[name] = count_strata(confounds[:, 0])
        extra[name] = {"ba_raw": decode((profiles, "raw", k), y, seeds)["pooled"].mean(),
                       "ba_confounds": decode((confounds, "confounds", k), y, seeds)["pooled"].mean(),
                       "median_experts": float(np.median(counts[name][rows].sum(axis=1)))}
    reused = reuse is not None and np.array_equal(rows, reuse[0])
    to_null = [name for name in representations if not (reused and name == WHOLE_MODEL)]
    for name in representations:
        results[name] = reuse[1] if reused and name == WHOLE_MODEL else decode(sets[name], y, seeds)
    nulls = {name: permutation_null([sets[name]], y, seeds, strata[name], n_permutations)[:, 0] for name in to_null}
    if reused:
        nulls[WHOLE_MODEL] = reuse[2]
    table = pd.DataFrame([_accuracy_row(name, results[name], nulls[name], n_concepts=int(rows.sum()), **extra[name])
                          for name in representations]).rename(columns={"features": "representation"})
    table.insert(1, "label", table["representation"].map(lambda name: "Whole model" if name == WHOLE_MODEL
                                                         else SUBLAYER_NAMES.get(name, name)))
    if "p" in table:
        table["p_holm"] = holm(table["p"])
    tests = []
    for family, pairs in (("against the whole model", [(WHOLE_MODEL, name) for name in covered]),
                          ("between sub-layers", list(itertools.combinations(covered, 2)))):
        family_rows = []
        for a, b in pairs:
            family_rows.append({"family": family, "representation_a": a, "representation_b": b,
                                **paired_fold_test(results[b], results[a])})
        if family_rows:
            family_frame = pd.DataFrame(family_rows)
            family_frame["p_holm"] = holm(family_frame["p"])
            tests.append(family_frame)
    return {"table": table, "tests": pd.concat(tests, ignore_index=True) if tests else pd.DataFrame(),
            "results": results, "rows": rows, "left_out": left_out}


def execute_study_e_category_decoding(scope, concept_metadata: pd.DataFrame, tokens: pd.DataFrame,
                                      frequency_column: str | None, module_out_dir, sublayer_sweep: bool = True,
                                      n_permutations: int = DECODING_PERMUTATIONS) -> dict:
    """Study E: decode each member's category from its block profile with the confounds regressed out inside the
    training folds, the whole model first, then every sub-layer type on identical members and splits."""
    if not scope.is_whole_model:
        return {}
    log.info(f"  [{scope.label}] Study E: category decoding...")
    started = time.time()
    members = concept_metadata[(concept_metadata["abstraction_level"] == 2)
                               & concept_metadata["category"].notna()].reset_index(drop=True)
    counts, n_blocks = decoding_counts(scope.expert_df, members["concept"].astype(str).tolist())
    shared, shared_names = concept_confounds(members, tokens, frequency_column)
    if len(shared_names) < 2:
        log.warning(f"  [{scope.label}] Study E: only {['log expert count', *shared_names]} as confounds, "
                    f"the token table or the frequency column {frequency_column!r} is missing.")
    finite = np.isfinite(shared).all(axis=1)
    usable = {name: (table.sum(axis=1) >= MIN_PROFILE_EXPERTS) & finite for name, table in counts.items()}
    categories = sorted(members["category"].unique())
    y_all = members["category"].map({c: i for i, c in enumerate(categories)}).to_numpy()
    rows = usable[WHOLE_MODEL]
    y = y_all[rows]
    if len(np.unique(y)) < len(categories) or _category_floor(y) < DECODING_FOLDS:
        log.warning(f"  [{scope.label}] Skipping Study E: a category keeps fewer than {DECODING_FOLDS} members "
                    f"with {MIN_PROFILE_EXPERTS} or more experts.")
        return {}
    out_dir = study_dir(module_out_dir, "E")
    seeds = range(DECODING_REPEATS)
    whole = decode_whole_model(counts[WHOLE_MODEL], shared, rows, y, n_blocks, seeds, n_permutations,
                               ["frequency" if name == frequency_column else "tokens" for name in shared_names])
    whole["accuracy"].insert(0, "confounds_used", ", ".join(["log_expert_count", *shared_names]))
    save_dataframe(whole["accuracy"], out_dir / "decoding_accuracy.csv")
    save_dataframe(count_shape_correlations(counts[WHOLE_MODEL][rows], y), out_dir / "decoding_count_shape.csv")
    repetitions = [row for name, result in whole["results"].items()
                   for row in _repetition_rows("whole_model", WHOLE_MODEL, name, result)]
    folds = [row for name, result in whole["results"].items()
             for row in _fold_rows("whole_model", WHOLE_MODEL, name, result)]
    nulls = pd.DataFrame({"permutation": np.arange(len(whole["null_max"])), **whole["null"],
                          "quarter_max": whole["null_max"]})
    confusion = pd.DataFrame([{"category": categories[a], "predicted": categories[b], "count": int(whole["confusion"][a, b]),
                               "proportion": whole["confusion"][a, b] / whole["confusion"][a].sum()}
                              for a in range(len(categories)) for b in range(len(categories))])
    patterns = pd.DataFrame([{"block": block, "category": category, "pattern": whole["patterns"][block, c]}
                             for block in range(n_blocks) for c, category in enumerate(categories)])
    save_dataframe(confusion, out_dir / "decoding_confusion.csv")
    save_dataframe(patterns, out_dir / "decoding_patterns.csv")
    indexed = whole["accuracy"].set_index("features")
    profile, descriptors = indexed.loc["profile"], indexed.loc["descriptors"]
    log.info(f"  [{scope.label}] Study E: depth profile decodes the category at balanced accuracy {profile.ba:.3f} "
             f"on {int(rows.sum())} members (count-stratified null mean {profile.get('null_mean', np.nan):.3f}, "
             f"95th percentile {profile.get('null_p95', np.nan):.3f}, p {profile.get('p', np.nan):.4f}), the centre "
             f"of mass and entropy {descriptors.ba:.3f} (t = {descriptors.t_vs_profile:.2f}, "
             f"p = {descriptors.p_vs_profile:.4f} against the profile).")

    sublayers = {}
    if sublayer_sweep and len(counts) > 2:
        sublayers = compare_sublayers(counts, shared, usable, y_all, seeds, n_permutations,
                                      reuse=(rows, whole["results"]["profile"], whole["null"]["profile"]))
        if sublayers["left_out"]:
            log.info(f"  [{scope.label}] Study E: {', '.join(sublayers['left_out'])} left out of the sub-layer "
                     f"comparison, below {MIN_SUBLAYER_COVERAGE:.0%} of the whole model's members.")
        if _category_floor(y_all[sublayers["rows"]]) < DECODING_FOLDS:
            log.warning(f"  [{scope.label}] Study E: the sub-layer comparison is skipped, a category keeps fewer "
                        f"than {DECODING_FOLDS} members usable in every sub-layer.")
            sublayers = {}
    if sublayers:
        save_dataframe(sublayers["table"], out_dir / "sublayer_decoding.csv")
        save_dataframe(sublayers["tests"], out_dir / "sublayer_decoding_tests.csv")
        for name, result in sublayers["results"].items():
            repetitions += _repetition_rows("sublayers", name, "profile", result)
            folds += _fold_rows("sublayers", name, "profile", result)
        best = sublayers["table"].sort_values("ba", ascending=False).iloc[0]
        log.info(f"  [{scope.label}] Study E: sub-layer comparison on {int(sublayers['rows'].sum())} members, "
                 f"highest balanced accuracy {best.ba:.3f} ({best.label}).")
    save_dataframe(pd.DataFrame(repetitions), out_dir / "decoding_repetitions.csv")
    save_dataframe(pd.DataFrame(folds), out_dir / "decoding_folds.csv")
    save_dataframe(nulls, out_dir / "decoding_null.csv")
    plot_category_decoding(whole["accuracy"], sublayers.get("table", pd.DataFrame()), pd.DataFrame(repetitions),
                           len(categories), out_dir / "category_decoding.png")
    plot_decoding_patterns(patterns, whole["accuracy"], out_dir / "decoding_patterns.png")
    plot_decoding_confusion(confusion, out_dir / "decoding_confusion.png")
    log.info(f"  [{scope.label}] Study E done in {time.time() - started:.0f} s.")
    return {"accuracy": whole["accuracy"], "sublayers": sublayers.get("table"), "tests": sublayers.get("tests")}


SUBLAYER_GROUP_COLORS = {"mlp": SERIES_COLORS["secondary"], "attn": SERIES_COLORS["accent"]}


def _representation_color(name: str) -> str:
    """Primary for the whole model, one color for feed-forward and one for attention sub-layers."""
    if name == WHOLE_MODEL:
        return SERIES_COLORS["primary"]
    return SUBLAYER_GROUP_COLORS["mlp" if name.startswith("mlp") else "attn"]


def plot_category_decoding(accuracy: pd.DataFrame, sublayers: pd.DataFrame, repetitions: pd.DataFrame,
                           n_categories: int, path, print_width: float = None, xlim: tuple = None) -> None:
    """Balanced accuracy of every whole-model feature set and of every sub-layer, repetitions as dots, the
    permutation null up to its 95th percentile shaded, panels stacked in print."""
    printing = print_width is not None
    panels = [("whole_model", accuracy.assign(name=accuracy["features"]), "Whole model, feature sets")]
    if not sublayers.empty:
        panels.append(("sublayers", sublayers.assign(name=sublayers["representation"]), "Whole model and sub-layers"))
    n_rows = [len(frame) for _, frame, _ in panels]
    dot, mean_size = (8, 26) if printing else (18, 60)
    shape, size = (((len(panels), 1), (print_width, sum(0.22 * n + 0.7 for n in n_rows))) if printing
                   else ((1, len(panels)), (5.2 * len(panels), 0.42 * max(n_rows) + 1.4)))
    top = max(accuracy["ba_max"].max(), sublayers["ba_max"].max() if not sublayers.empty else 0)
    with print_style(printing):
        fig, axes = plt.subplots(*shape, squeeze=False, figsize=size,
                                 gridspec_kw={"height_ratios": n_rows} if printing else None)
        for axis, (table, frame, title) in zip(axes.ravel(), panels):
            for y, row in enumerate(frame.itertuples()):
                if table == "whole_model":
                    color = SERIES_COLORS["muted"] if row.name == "confounds" else SERIES_COLORS["primary"]
                    values = repetitions[(repetitions.table == table) & (repetitions.features == row.name)].ba
                else:
                    color = _representation_color(row.name)
                    values = repetitions[(repetitions.table == table) & (repetitions.representation == row.name)].ba
                if np.isfinite(getattr(row, "null_p95", np.nan)):
                    axis.fill_betweenx([y - 0.32, y + 0.32], 0, row.null_p95, color=SERIES_COLORS["band"],
                                       linewidth=0, zorder=0)
                axis.scatter(values, y + np.linspace(-0.18, 0.18, len(values)), s=dot, color=color, alpha=0.35,
                             linewidth=0, zorder=2)
                axis.scatter([row.ba], [y], s=mean_size, color=color, edgecolor="white", linewidth=0.6, zorder=3)
            axis.axvline(1 / n_categories, color=DETAIL_COLOR, linestyle="--", linewidth=0.8, zorder=1)
            axis.set_yticks(range(len(frame)))
            axis.set_yticklabels(frame["label"])
            axis.set_ylim(len(frame) - 0.5, -0.5)
            axis.set_xlim(*(xlim or (0, min(1.0, top + 0.05))))
            axis.set_xlabel("Balanced accuracy")
            axis.set_title(title)
        handles = [Line2D([], [], marker="o", linestyle="", color=SERIES_COLORS["primary"], markersize=6,
                          markeredgecolor="white", label="Mean over repetitions"),
                   Line2D([], [], marker="o", linestyle="", color=SERIES_COLORS["primary"], alpha=0.35, markersize=4,
                          label="Repetitions"),
                   plt.Rectangle((0, 0), 1, 1, color=SERIES_COLORS["band"], label="Permutation null to its 95th percentile"),
                   Line2D([], [], color=DETAIL_COLOR, linestyle="--", linewidth=0.8, label=f"Chance, 1/{n_categories}")]
        if not printing:
            set_suptitle(fig, "Category decoded from the depth profile, balanced accuracy over repeated "
                              "stratified five-fold cross-validation")
        fig.tight_layout()
        legend_below(list(axes.ravel()), handles, [h.get_label() for h in handles], ncol=2 if printing else 4)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_decoding_patterns(patterns: pd.DataFrame, accuracy: pd.DataFrame, path, print_width: float = None) -> None:
    """Balanced accuracy of each quarter of depth over its blocks, above the activation pattern of every category
    over the blocks."""
    printing = print_width is not None
    grid = patterns.pivot(index="category", columns="block", values="pattern")
    n_blocks = grid.shape[1]
    quarters = accuracy[accuracy["features"].str.startswith("quarter_")]
    with print_style(printing):
        fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(print_width or 9.0, 3.6 if printing else 5.6),
                                          gridspec_kw={"height_ratios": [1, 2.2]}, layout="constrained")
        for row in quarters.itertuples():
            top.plot([row.first_block - 0.45, row.last_block + 0.45], [row.ba, row.ba], color=SERIES_COLORS["primary"],
                     linewidth=2.0, solid_capstyle="butt")
        if "null_max_p95" in quarters and quarters["null_max_p95"].notna().any():
            top.axhline(quarters["null_max_p95"].iloc[0], color=DETAIL_COLOR, linestyle=":", linewidth=0.9,
                        label="95th percentile of the maximum over quarters under the null")
            if not printing:
                top.legend(loc="lower right", frameon=False)
        top.axhline(1 / grid.shape[0], color=DETAIL_COLOR, linestyle="--", linewidth=0.8)
        top.set_ylabel("Balanced\naccuracy")
        top.set_ylim(0, max(0.3, quarters["ba"].max() + 0.05))
        limit = float(np.nanmax(np.abs(grid.to_numpy())))
        image = bottom.imshow(grid.to_numpy(), aspect="auto", cmap=DIVERGING_CMAP, vmin=-limit, vmax=limit,
                              interpolation="nearest")
        bottom.grid(False)
        bottom.set_yticks(range(len(grid)))
        bottom.set_yticklabels(grid.index)
        bands = depth_bands(np.arange(n_blocks), n_blocks)
        for axis in (top, bottom):
            for block in np.flatnonzero(np.diff(bands)) + 1:
                axis.axvline(block - 0.5, color=SERIES_COLORS["band"] if axis is top else "white", linewidth=1.0,
                             zorder=0 if axis is top else 3)
        bottom.set_xticks(range(0, n_blocks, 1 if n_blocks <= 12 else 3))
        bottom.set_xlabel("Block, rules between quarters of depth")
        colorbar = fig.colorbar(image, ax=[top, bottom], fraction=0.05, pad=0.02)
        colorbar.set_label("Activation pattern")
        if not printing:
            set_title(top, "Where in depth the category is decoded",
                      "balanced accuracy of each quarter of depth, and the activation pattern of every category")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_decoding_confusion(confusion: pd.DataFrame, path, print_width: float = None) -> None:
    """Share of each category's held-out predictions given to every category, pooled over the repetitions."""
    printing = print_width is not None
    grid = confusion.pivot(index="category", columns="predicted", values="proportion")
    with print_style(printing):
        side = print_width or 6.0
        fig, axis = plt.subplots(figsize=(side, side * 0.85))
        axis.imshow(grid.to_numpy(), cmap=DENSITY_CMAP, vmin=0, vmax=1)
        axis.grid(False)
        for (a, b), value in np.ndenumerate(grid.to_numpy()):
            axis.text(b, a, f"{100 * value:.0f}", ha="center", va="center", fontsize=NOTE_SIZE,
                      color="white" if value > 0.5 else DETAIL_COLOR)
        axis.set_xticks(range(grid.shape[1]))
        axis.set_xticklabels(grid.columns, rotation=45, ha="right")
        axis.set_yticks(range(grid.shape[0]))
        axis.set_yticklabels(grid.index)
        axis.set_xlabel("Predicted category")
        axis.set_ylabel("True category")
        if not printing:
            set_title(axis, "Which categories the depth profile confuses",
                      "percentage of each category's held-out predictions, pooled over the repetitions")
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def _run_axis_sensitivity(scope, concept_metadata: pd.DataFrame, dir_a, dir_b) -> None:
    """The one robustness line of the axis decision: the jaccard and jaccard_profile cells
    re-fitted with profiles on the FLAT layer axis, label-word reference. Written once, at
    the whole-model scope and REFERENCE_AP only, not swept, its purpose is to show the
    block-axis choice is not load bearing, not to characterise the flat axis.

    The two studies derive their own frames here exactly as the main run does, so the
    sensitivity line is comparable to the number it is a sensitivity of, rather than to a
    differently gated row set.
    """
    design = build_design_frame(scope.expert_df, concept_metadata, ACTIVE_METRICS, axis="layer")
    if design.empty:
        return
    design = add_centroid_features(design, scope.expert_df, ACTIVE_METRICS, axis="layer")
    study_a = design.dropna(subset=study_a_columns(ACTIVE_METRICS, with_text=False)).reset_index(drop=True)
    study_b = design.dropna(subset=study_b_columns(ACTIVE_METRICS)).reset_index(drop=True)

    if len(study_a) >= MIN_TRAIN_CONCEPTS:
        rank_results, _, _, _ = run_typicality_ranking(study_a, ACTIVE_METRICS, with_text=False)
        if not rank_results.empty:
            keep_a = rank_results[(rank_results.reference == "label_word")
                                  & rank_results.model.isin(["jaccard", "jaccard_profile"])]
            save_dataframe(keep_a.assign(axis="layer"), dir_a / "axis_sensitivity.csv")

    if len(study_b) >= MIN_PAIR_CONCEPTS:
        pair_results, _, _, _ = run_pair_similarity(study_b, scope.expert_df, ACTIVE_METRICS,
                                              axis="layer")
        if not pair_results.empty:
            keep_b = pair_results[pair_results.model.isin(["jaccard", "jaccard_profile"])]
            save_dataframe(keep_b.assign(axis="layer"), dir_b / "axis_sensitivity.csv")


@functools.lru_cache(maxsize=2)
def _concept_tokens(architecture: str | None) -> pd.DataFrame:
    """The architecture's token table, read and warned about once per run."""
    return load_concept_tokens(architecture)


def execute_module_5_typicality_prediction(scope, concept_metadata: pd.DataFrame,
                                           model_dir, axis_sensitivity: bool = False,
                                           probing_sentences_dir=None, architecture: str | None = None,
                                           frequency_corpus: str | None = None, sublayer_sweep: bool = True
                                           ) -> tuple[pd.DataFrame, dict]:
    """Execute Module 5: human-typicality ranking (Study A) and human pair-similarity
    regression (Study B) over one generated feature grid, then unsupervised clustering and
    the two unsupervised views of concept structure (Study C).

    Studies A and B share one design frame and are gated on it. Study C reads
    scope.expert_df directly and shares nothing with them, so it runs even when the design
    frame is empty, which is the case at strict thresholds where the human-target studies
    have no rows left.

    Self-sufficient: every feature is computed here from scope.expert_df, so module 2
    need not be enabled and future profile metrics touch no other module. The default
    metric's label-word columns equal section 2.1's CSV values by construction.

    ONE design frame is built and ONE set of centroid features is added, then each study
    derives its OWN row set from it by dropping the rows missing any of that study's own
    candidate features. The identical-rows rule that makes cells comparable is a rule within
    a study, since it exists so the six or twelve cells of one study can be read against each
    other, and the two studies are never compared numerically, having different targets on
    different units. Sharing one dropna across both would gate Study B on the centroid
    columns and on the category label word, neither of which it reads, and at strict
    thresholds that starves it to nothing while a Study-B-appropriate frame has ample data.
    Both row counts are logged so the difference is visible and its cause readable.

    axis_sensitivity=True additionally re-runs the jaccard and jaccard_profile cells on the
    flat layer axis, whole-model scope at REFERENCE_AP only, writing axis_sensitivity.csv
    into each study folder.

    Study E, whole-model scope only, decodes each member's category from its block profile
    with the confounds of frequency_corpus, and with sublayer_sweep compares every sub-layer
    type on the same members and splits.

    Returns (rank_results, summary_row).
    """
    out_dir = scope_out_dir(model_dir, scope)
    empty = pd.DataFrame()
    rank_results, pair_results, rank_weights, pair_weights, pair_table = empty, empty, empty, empty, empty
    per_category, pair_per_category = empty, empty
    text = text_similarity_frame(probing_sentences_dir, list(concept_metadata["concept"]))
    tokens = _concept_tokens(architecture)
    frequency_column = FREQUENCY_CORPORA[frequency_corpus][0] if frequency_corpus else None
    if text is None and scope.is_whole_model:
        log.info(f"  [{scope.label}] No probing_sentences_dir, the text cells and text controls are left out.")

    design = build_design_frame(scope.expert_df, concept_metadata, ACTIVE_METRICS, text=text)
    if design.empty:
        # Studies A and B are out, Study C is not: it needs no design frame and no human
        # target, so an empty design is a reason to skip them and still run the clustering.
        log.warning(f"  [{scope.label}] Studies A and B skipped: the design frame is empty. "
                    f"Study C still runs, it reads scope.expert_df directly.")
        clustering = execute_study_c_concept_structure(scope, concept_metadata, out_dir, tokens=tokens)
        execute_study_e_category_decoding(scope, concept_metadata, tokens, frequency_column, out_dir, sublayer_sweep)
        return empty, scope_summary_row(scope, n_concepts=0, n_concepts_pair_study=0,
                                        **_summary(empty, empty), **clustering)

    design = add_centroid_features(design, scope.expert_df, ACTIVE_METRICS, text=text)
    # The frame every study derives from, before either study's dropna, so it sits at the
    # scope root rather than inside one study's folder.
    save_dataframe(design, out_dir / "typicality_model_design.csv")

    study_a = design.dropna(subset=study_a_columns(ACTIVE_METRICS, with_text=text is not None)).reset_index(drop=True)
    study_b = design.dropna(subset=study_b_columns(ACTIVE_METRICS)).reset_index(drop=True)
    log.info(f"  [{scope.label}] Design frames from {len(design)} gated concepts: "
             f"Study A keeps {len(study_a)} over {study_a['category'].nunique()} categories, "
             f"Study B keeps {len(study_b)} over {study_b['category'].nunique()} categories. "
             f"Each study drops only the rows missing its OWN candidate features, so Study A "
             f"is gated on the label-word and member-centroid columns of every metric while "
             f"Study B, which recomputes its own symmetric pair features and reads neither, "
             f"is not. The two counts coincide at lenient thresholds and diverge as the "
             f"profile columns thin out.")

    log.info(f"  [{scope.label}] Study A: pairwise typicality ranking...")
    dir_a = study_dir(out_dir, "A")
    if len(study_a) >= MIN_TRAIN_CONCEPTS:
        save_dataframe(study_a, dir_a / "study_a_design.csv")
        rank_results, per_category, per_pair, rank_weights = run_typicality_ranking(
            study_a, ACTIVE_METRICS, with_text=text is not None)
        if not rank_results.empty:
            save_dataframe(rank_results, dir_a / "ranker_comparison.csv")
            save_dataframe(per_category, dir_a / "ranker_per_category.csv")
            save_dataframe(rank_weights, dir_a / "ranker_fold_weights.csv")
            save_dataframe(typicality_partials(study_a, ACTIVE_METRICS, with_text=text is not None),
                           dir_a / "ranker_partials.csv")
            plot_ranker_comparison(rank_results, per_category, dir_a)
            plot_category_dumbbell(per_category, dir_a)
            if scope.is_whole_model:
                within_fit, within_detail = run_ranking_within_fits(study_a, with_text=text is not None)
                save_dataframe(within_fit, dir_a / "ranking_within_fit.csv")
                save_dataframe(within_detail, dir_a / "ranking_within_fit_per_category.csv")
        if per_pair:
            plot_accuracy_by_gap(per_pair, dir_a)
            plot_pair_errors(per_pair, study_a, dir_a)
    else:
        log.warning(f"  [{scope.label}] Skipping Study A: {len(study_a)} usable concepts, "
                    f"need >= {MIN_TRAIN_CONCEPTS}.")

    log.info(f"  [{scope.label}] Study B: human pair similarity...")
    dir_b = study_dir(out_dir, "B")
    if len(study_b) >= MIN_PAIR_CONCEPTS:
        # The concepts Study B's pairs are drawn from. The rows actually fitted are the pairs
        # humans rated, built and gated inside run_pair_similarity.
        save_dataframe(study_b, dir_b / "study_b_design.csv")
        pair_results, pair_per_category, pair_weights, pair_table = run_pair_similarity(
            study_b, scope.expert_df, ACTIVE_METRICS, text=text)
        if not pair_results.empty:
            save_dataframe(pair_results, dir_b / "pair_similarity_comparison.csv")
            save_dataframe(pair_per_category, dir_b / "pair_similarity_per_category.csv")
            save_dataframe(pair_weights, dir_b / "pair_similarity_fold_weights.csv")
            save_dataframe(pair_table, dir_b / "pair_similarity_table.csv")
            save_dataframe(pair_partials(pair_table, ACTIVE_METRICS, with_text=text is not None),
                           dir_b / "pair_similarity_partials.csv")
            plot_pair_similarity(pair_results, pair_per_category, dir_b)
            if scope.is_whole_model:
                within_fit, within_detail = run_pair_within_fits(pair_table, with_text=text is not None)
                save_dataframe(within_fit, dir_b / "pair_similarity_within_fit.csv")
                save_dataframe(within_detail, dir_b / "pair_similarity_within_fit_per_category.csv")
                triplets, triplet_detail = run_pair_triplets(pair_table, with_text=text is not None)
                raters = triplet_detail.category.map(rater_split_triplets())
                save_dataframe(triplets.assign(rater_halves=np.average(raters, weights=triplet_detail.triplets)),
                               dir_b / "pair_similarity_triplets.csv")
                save_dataframe(triplet_detail.assign(rater_halves=raters),
                               dir_b / "pair_similarity_triplets_per_category.csv")
                save_dataframe(run_pair_bootstrap(pair_table, with_text=text is not None),
                               dir_b / "pair_similarity_bootstrap.csv")
                save_dataframe(run_pooled_agreement(pair_table, with_text=text is not None),
                               dir_b / "pair_similarity_pooled.csv")
                save_dataframe(run_profile_reliability(scope.expert_df, pair_table), dir_b / "profile_reliability.csv")
                agreement = per_category_agreement(pair_per_category, pair_table)
                save_dataframe(agreement.rename_axis("category").reset_index(), dir_b / "per_category_agreement.csv")
                plot_per_category_agreement(agreement, dir_b / "per_category_agreement.png")
        else:
            log.warning(f"  [{scope.label}] Study B produced no results, too few rated pairs "
                        f"survived on {len(study_b)} concepts.")
    else:
        log.warning(f"  [{scope.label}] Skipping Study B: {len(study_b)} usable concepts, "
                    f"need >= {MIN_PAIR_CONCEPTS}.")

    execute_study_d_depth_resolved_overlap(scope, concept_metadata, study_a, pair_table, tokens, out_dir)

    deltas = added_value_deltas(per_category, pair_per_category)
    if not deltas.empty:
        added_value = added_value_summary(deltas)
        save_dataframe(deltas, out_dir / "added_value_deltas.csv")
        save_dataframe(added_value, out_dir / "added_value.csv")
        plot_added_value(added_value, deltas, out_dir / "added_value.png")
    selected = selected_metric_table(rank_results, pair_results)
    if not selected.empty:
        save_dataframe(selected, out_dir / "selected_metric_comparison.csv")
        plot_selected_metric_comparison(
            selected,
            out_dir / "selected_metric_comparison.png",
            ceilings={**({} if rank_results.empty else {"A": mean_typicality_ceiling()}),
                      **({} if pair_results.empty else {"B": float(pair_results.noise_ceiling_mean.iloc[0])})},
        )

    # Study C needs neither design frame. It reads scope.expert_df directly and keeps
    # every word with a usable profile, labels included, so it runs even at thresholds
    # where the two supervised studies have been starved out.
    log.info(f"  [{scope.label}] Study C: concept structure...")
    clustering = execute_study_c_concept_structure(scope, concept_metadata, out_dir, tokens=tokens)

    if axis_sensitivity and scope.is_whole_model:
        _run_axis_sensitivity(scope, concept_metadata, dir_a, dir_b)

    execute_study_e_category_decoding(scope, concept_metadata, tokens, frequency_column, out_dir, sublayer_sweep)

    return rank_results, scope_summary_row(scope, n_concepts=len(study_a),
                                           n_concepts_pair_study=len(study_b),
                                           **_summary(rank_results, pair_results),
                                           **clustering)
