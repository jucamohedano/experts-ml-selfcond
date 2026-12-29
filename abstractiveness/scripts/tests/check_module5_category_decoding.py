"""
Module 5's Study E decodes the category from the depth profile with confounds removed inside the training folds.

Checks:
  1. corrected_resampled_t equals the Nadeau and Bengio formula, holm matches a hand-worked family and
     upper_permutation_p counts the observed value among the reassignments.
  2. ConfoundRegression is fitted on the training rows only, its training residuals are orthogonal to the
     confound basis, and new rows are corrected with the training coefficients.
  3. decoding_counts tallies every concept's experts per block, the whole model is the sum of its sub-layers,
     and the sub-layers come in decreasing order of expert count.
  4. Labels unrelated to the profiles decode at chance.
  5. Profiles driven by expert count alone, with counts that differ by category, decode well when the
     confounds are kept and much worse once they are regressed out, and what regression leaves is absorbed
     by the null of labels permuted within strata of expert count, which reassigns labels only inside a
     stratum, while a planted signal stays significant against it.
  6. A category signal planted in the third quarter of depth only is decoded, and the third quarter scores
     highest of the four.
  7. The whole study runs on a synthetic expert frame with two sub-layers and writes every table, the
     comparison holding the two families with Holm-adjusted p no smaller than the raw p.
  8. The row that keeps the frequency equals the main row when the frequency is constant, is above it
     when the frequency follows the planted signal, and is left out without a frequency column.
  9. count_shape_correlations gives the within-category and pooled Spearman correlations of the expert count
     with the shape of the profile, and cutting every set to the smallest one removes a relation that comes
     from set size alone and keeps a planted one.

Usage, from scripts/:
    python tests/check_module5_category_decoding.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.analysis_scopes import AnalysisScope
from modules.module_5_typicality_prediction import (ConfoundBasis, ConfoundRegression, WHOLE_MODEL, count_strata,
                                                    count_shape_correlations, decode, decode_whole_model,
                                                    decoding_counts, execute_study_e_category_decoding,
                                                    permutation_null, stratified_permutation)
from utils.statistics import corrected_resampled_t, holm, upper_permutation_p
from _report import run

CATEGORIES, PER_CATEGORY, N_BLOCKS = 8, 20, 12
SEEDS = range(3)


def labels() -> np.ndarray:
    """Eight categories of twenty members."""
    return np.repeat(np.arange(CATEGORIES), PER_CATEGORY)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Rows of logits turned into profiles."""
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def adjusted(profiles: np.ndarray, confounds: np.ndarray, y: np.ndarray) -> float:
    """Mean pooled balanced accuracy with the confounds regressed out."""
    return float(decode((np.hstack([profiles, confounds]), "adjusted", confounds.shape[1]), y, SEEDS)["pooled"].mean())


def expert_frame(counts: dict, sublayers: list) -> pd.DataFrame:
    """Expert rows of GPT-2 sub-layers, counts given per concept as (n_blocks, n_sublayers) arrays."""
    names = [f"{b * len(sublayers) + s + 1}.L.{b}.{name}" for b in range(N_BLOCKS) for s, name in enumerate(sublayers)]
    rows = [(concept, b * len(sublayers) + s + 1, unit, names[b * len(sublayers) + s])
            for concept, table in counts.items() for (b, s), n in np.ndenumerate(table) for unit in range(int(n))]
    frame = pd.DataFrame(rows, columns=["concept", "layer_idx", "unit", "layer_name"])
    frame["layer_name"] = pd.Categorical(frame["layer_name"], categories=names, ordered=True)
    return frame


def checks(failures: list) -> str:
    rng = np.random.default_rng(0)
    differences = rng.normal(0.02, 0.05, 50)
    t, p = corrected_resampled_t(differences, 0.25)
    expected = differences.mean() / np.sqrt((1 / 50 + 0.25) * differences.var(ddof=1))
    assert np.isclose(t, expected) and np.isclose(p, 2 * stats.t.sf(abs(expected), 49)), (t, p)
    assert np.isnan(corrected_resampled_t(np.zeros(10), 0.25)[0]), "constant differences have no t"
    adjusted_p = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adjusted_p[:3], [0.03, 0.06, 0.06]) and np.isnan(adjusted_p[3]), adjusted_p
    assert upper_permutation_p(0.5, np.array([0.1, 0.5, 0.7])) == 0.75

    X = rng.normal(size=(60, 5))
    Z = np.column_stack([rng.normal(5, 1, 60), rng.integers(1, 4, 60), rng.normal(4, 1, 60)])
    X[:, 0] += 2 * Z[:, 0] ** 2
    model = ConfoundRegression(3).fit(np.hstack([X, Z])[:40])
    basis = np.column_stack([np.ones(40), ConfoundBasis().fit(Z[:40]).transform(Z[:40])])
    assert np.abs(basis.T @ model.transform(np.hstack([X, Z])[:40])).max() < 1e-8, "training residuals not orthogonal"
    held_out = np.column_stack([np.ones(20), model.basis_.transform(Z[40:])])
    assert np.allclose(model.transform(np.hstack([X, Z])[40:]), X[40:] - held_out @ model.beta_)

    table = {"a": np.array([[2, 0]] + [[0, 0]] * 10 + [[1, 3]]), "b": np.array([[0, 1]] * 12)}
    counts, n_blocks = decoding_counts(expert_frame(table, ["mlp.c_fc", "attn.c_proj"]), ["a", "b", "z"])
    assert n_blocks == N_BLOCKS and list(counts) == [WHOLE_MODEL, "attn.c_proj", "mlp.c_fc"], list(counts)
    assert np.array_equal(counts["mlp.c_fc"][0], table["a"][:, 0]) and counts[WHOLE_MODEL][2].sum() == 0
    assert np.array_equal(counts[WHOLE_MODEL], counts["mlp.c_fc"] + counts["attn.c_proj"])

    y = labels()
    confounds = np.column_stack([rng.normal(5, 0.5, len(y)), rng.integers(1, 4, len(y)), rng.normal(4, 1, len(y))])
    null_ba = adjusted(softmax(rng.normal(size=(len(y), N_BLOCKS))), confounds, y)
    assert abs(null_ba - 1 / CATEGORIES) < 0.06, f"unrelated labels decode at {null_ba:.3f}"

    log_n = 5 + 0.3 * y + rng.normal(0, 0.3, len(y))
    centred = (log_n - log_n.mean()) / log_n.std()
    count_driven = softmax(np.outer(centred, np.linspace(-1, 1, N_BLOCKS)) + rng.normal(0, 0.3, (len(y), N_BLOCKS)))
    count_confounds = np.column_stack([log_n, confounds[:, 1:]])
    raw = float(decode((count_driven, "raw", 3), y, SEEDS)["pooled"].mean())
    count_ba = adjusted(count_driven, count_confounds, y)
    assert raw > 0.3 and count_ba < 0.2, f"count-only profiles: raw {raw:.3f}, adjusted {count_ba:.3f}"
    strata = count_strata(log_n)
    assert np.bincount(strata).max() == 5 and (np.diff(log_n[np.argsort(log_n)]) >= 0).all()
    shuffled = stratified_permutation(y, strata, np.random.default_rng(1))
    assert all(sorted(shuffled[strata == s]) == sorted(y[strata == s]) for s in np.unique(strata))
    count_null = permutation_null([(np.hstack([count_driven, count_confounds]), "adjusted", 3)], y, SEEDS, strata, 39)
    count_p = upper_permutation_p(count_ba, count_null[:, 0])
    assert count_p > 0.05, f"count-only profiles significant against the count-stratified null, p {count_p:.3f}"

    logits = rng.normal(0, 0.3, (len(y), N_BLOCKS))
    logits[np.arange(len(y)), 6 + y % 3] += 1.5 * (y // 3 + 1) / 3
    planted = softmax(logits)
    planted_ba = adjusted(planted, confounds, y)
    quarters = [adjusted(planted[:, 3 * q:3 * q + 3], confounds, y) for q in range(4)]
    assert planted_ba > 0.3 and int(np.argmax(quarters)) == 2, (planted_ba, quarters)
    planted_null = permutation_null([(np.hstack([planted, confounds]), "adjusted", 3)], y, SEEDS,
                                    count_strata(confounds[:, 0]), 39)
    assert upper_permutation_p(planted_ba, planted_null[:, 0]) == 1 / 40, "planted signal not significant"

    planted_counts = np.vstack(
        [rng.multinomial(n, profile) for n, profile in zip(rng.integers(60, 400, len(y)), planted)]
    )
    every = np.ones(len(y), dtype=bool)
    ba = {}
    for name, frequency in (
        ("constant", np.full(len(y), 4.0)),
        ("signal", planted[:, 6] + rng.normal(0, 0.01, len(y))),
    ):
        table = decode_whole_model(planted_counts, np.column_stack([confounds[:, 1], frequency]), every, y, N_BLOCKS,
                                   SEEDS, 0, ["tokens", "frequency"])["accuracy"].set_index("features").ba
        ba[name] = (table["profile"], table["removed_size_tokens"])
        combinations = {"profile", "profile_raw", "removed_size", "removed_tokens", "removed_frequency",
                        "removed_size_tokens", "removed_size_frequency", "removed_tokens_frequency"}
        assert combinations <= set(table.index), combinations - set(table.index)
        linear = np.hstack([planted_counts / planted_counts.sum(axis=1, keepdims=True), frequency[:, None]])
        direct = decode((linear, "adjusted_linear", 1), y, SEEDS)["pooled"].mean()
        assert np.isclose(table["removed_frequency"], direct), (table["removed_frequency"], direct)
    assert np.isclose(*ba["constant"]) and ba["signal"][1] > ba["signal"][0] + 0.03, ba
    without = decode_whole_model(planted_counts, confounds[:, 1:2], every, y, N_BLOCKS, SEEDS, 0, ["tokens"])["accuracy"]
    assert not any("frequency" in name for name in without.features), "a frequency row without a frequency column"
    assert without.label.notna().all(), without
    linear = ConfoundRegression(2, 0).fit(np.hstack([X, Z[:, 1:]])[:40])
    basis = np.column_stack([np.ones(40), Z[:40, 1:]])
    expected = X[40:] - np.column_stack([np.ones(len(X) - 40), Z[40:, 1:]]) @ np.linalg.lstsq(basis, X[:40], rcond=None)[0]
    assert np.allclose(linear.transform(np.hstack([X, Z[:, 1:]])[40:]), expected), "linear confound regression"

    sizes = np.geomspace(20, 3000, len(y)).astype(int)[rng.permutation(len(y))]
    same = np.vstack(
        [rng.multinomial(n, np.linspace(1, 3, N_BLOCKS) / np.linspace(1, 3, N_BLOCKS).sum()) for n in sizes]
    )
    peaked = np.vstack([rng.multinomial(n, softmax(np.arange(N_BLOCKS)[None] * (n / 3000))[0]) for n in sizes])
    by_size, by_shape = (
        count_shape_correlations(counts_, y).set_index("shape").loc["entropy"] for counts_ in (same, peaked)
    )
    assert by_size.pooled_rho > 0.6 and abs(by_size.pooled_rho_equal_size) < 0.25, by_size.to_dict()
    assert by_shape.pooled_rho_equal_size < -0.5, by_shape.to_dict()
    shape = same / same.sum(axis=1, keepdims=True)
    direct = stats.spearmanr(np.log(same.sum(axis=1)), shape.max(axis=1)).statistic
    assert np.isclose(count_shape_correlations(same, y).set_index("shape").pooled_rho["largest_block_share"], direct)

    concepts = [f"w{i}" for i in range(len(y))]
    member_counts = {c: rng.poisson(4, (N_BLOCKS, 2)) + np.eye(N_BLOCKS, 2, -int(k))[:, ::-1] * 6
                     for c, k in zip(concepts, y % 4)}
    frame = expert_frame(member_counts, ["mlp.c_fc", "attn.c_proj"])
    metadata = pd.DataFrame({"concept": concepts, "category": [f"cat{k}" for k in y], "abstraction_level": 2,
                             "frequency_zipf_openwebtext_lemma": rng.normal(4, 1, len(y))})
    tokens = pd.DataFrame({"n_tokens": rng.integers(1, 4, len(y))}, index=pd.Index(concepts, name="concept"))
    scope = AnalysisScope("whole_model", "whole model", None, True, frame)
    with tempfile.TemporaryDirectory() as folder:
        out = execute_study_e_category_decoding(scope, metadata, tokens, "frequency_zipf_openwebtext_lemma",
                                                Path(folder), n_permutations=9)
        written = {path.name for path in (Path(folder) / "5.5_category_decoding").iterdir()}
    expected_files = {
        "decoding_accuracy.csv",
        "sublayer_decoding.csv",
        "sublayer_decoding_tests.csv",
        "decoding_repetitions.csv",
        "decoding_folds.csv",
        "decoding_null.csv",
        "decoding_confusion.csv",
        "decoding_patterns.csv",
        "decoding_count_shape.csv",
        "category_decoding.png",
        "decoding_patterns.png",
        "decoding_confusion.png",
    }
    assert expected_files <= written, expected_files - written
    tests = out["tests"]
    assert tests.family.value_counts().to_dict() == {"against the whole model": 2, "between sub-layers": 1}, tests
    assert (tests.p_holm >= tests.p - 1e-12).all() and len(out["sublayers"]) == 3
    return (
        f"t and Holm by hand, confounds regressed on training rows, null {null_ba:.3f}, count-only raw "
        f"{raw:.3f} adjusted {count_ba:.3f} (count-stratified p {count_p:.2f}), planted {planted_ba:.3f} with "
        f"quarter 3 highest, entropy against count {by_size.pooled_rho:.2f} from size alone and "
        f"{by_size.pooled_rho_equal_size:.2f} at equal size, study end to end"
    )


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
