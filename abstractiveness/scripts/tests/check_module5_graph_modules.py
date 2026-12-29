"""
Module 5's Study C splits its link graphs into modules by Louvain modularity maximisation.

Checks:
  1. Two cliques without an edge between them give two modules of modularity 0.5, purity 1 and adjusted Rand index 1.
  2. A weak bridge between the cliques changes neither, the weights being used, and the same seeds give the
     same modules.
  3. Purity is the share of words whose module's most frequent category is their own, counted by hand, and
     labels unrelated to the graph give a purity inside its null and an adjusted Rand index near 0. Words without a
     category, such as the category names, are left out.
  4. One module for all words has a purity equal to the largest category's share and an adjusted Rand index of
     0, so splitting or merging alone earns nothing on the index.
  5. squash__sports and squash__vegetables stay two nodes, each in the module of its own category.
  6. The order of the words and of the edges changes nothing, on a random graph with several near-equal partitions,
     graph_partitions returns one partition per seed, the best first, and graph_modules is that one.
  7. module_contents lists every word once, the largest module first, with its most frequent category.

Usage, from scripts/:
    python tests/check_module5_graph_modules.py
"""
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules.module_5_typicality_prediction import graph_modules, graph_partitions, module_contents, module_purity
from _report import run


def clique_edges(*cliques, bridge: float | None = None) -> pd.DataFrame:
    """Every edge inside each clique at weight 1, and one weak edge between the first two."""
    rows = [(a, b, 1.0) for clique in cliques for a, b in itertools.combinations(clique, 2)]
    if bridge is not None:
        rows.append((cliques[0][0], cliques[1][0], bridge))
    return pd.DataFrame(rows, columns=["concept_a", "concept_b", "weight"])


def checks(failures: list) -> str:
    sports = ["golf", "rugby", "squash__sports", "tennis"]
    greens = ["carrot", "leek", "squash__vegetables", "turnip"]
    items = sorted(sports + greens)
    categories = pd.Series({word: "sports" if word in sports else "vegetables" for word in items})
    modules, modularity = graph_modules(clique_edges(sports, greens), items, seeds=5)
    scores = module_purity(modules, categories, draws=200)
    if not (modules.nunique() == 2 and np.isclose(modularity, 0.5) and scores["purity"] == 1.0
            and np.isclose(scores["adjusted_rand"], 1.0) and scores["p"] < 0.05):
        failures.append(f"two cliques: {modules.to_dict()}, Q {modularity}, {scores}")
    bridged, _ = graph_modules(clique_edges(sports, greens, bridge=0.05), items, seeds=5)
    if bridged.nunique() != 2 or bridged["golf"] == bridged["carrot"]:
        failures.append(f"weak bridge: {bridged.to_dict()}")
    if not bridged.equals(graph_modules(clique_edges(sports, greens, bridge=0.05), items, seeds=5)[0]):
        failures.append("the same seeds give other modules")
    if not (modules["squash__sports"] == modules["golf"] != modules["squash__vegetables"] == modules["leek"]):
        failures.append(f"squash: {modules.filter(like='squash').to_dict()}")

    by_hand = module_purity(pd.Series(dict(zip("abcdefg", [0, 0, 0, 1, 1, 1, 1]))),
                            pd.Series(dict(zip("abcdefg", "xxyyyyx"))), draws=50)["purity"]
    if not np.isclose(by_hand, 5 / 7):
        failures.append(f"purity by hand {by_hand}")
    with_names = pd.Series(dict(zip("abcdefgXY", [0, 0, 0, 1, 1, 1, 1, 0, 1])))
    unlabeled = [module_purity(with_names, pd.Series(dict(zip("abcdefgXY", labels))), draws=50)["purity"]
                 for labels in ("xxyyyyx", ["x", "x", "y", "y", "y", "y", "x", None, np.nan])]
    if not np.allclose(unlabeled, 5 / 7):
        failures.append(f"words without a category change the purity: {unlabeled}")
    rng = np.random.default_rng(0)
    words = [f"w{i:03d}" for i in range(200)]
    random = module_purity(
        pd.Series(rng.integers(0, 8, 200), index=words), pd.Series(rng.integers(0, 8, 200), index=words)
    )
    one = module_purity(pd.Series(0, index=words), pd.Series(np.repeat([0, 1], [120, 80]), index=words), draws=50)
    if not (
        abs(random["purity"] - random["null_purity"]) < 0.05
        and abs(random["adjusted_rand"]) < 0.03
        and random["p"] > 0.01
    ):
        failures.append(f"unrelated labels: {random}")
    if not (np.isclose(one["purity"], 0.6) and np.isclose(one["adjusted_rand"], 0.0) and one["p"] == 1.0):
        failures.append(f"one module: {one}")

    names = [f"n{i:02d}" for i in range(60)]
    tangled = pd.DataFrame(
        [
            (names[a], names[b], w)
            for a, b, w in zip(rng.integers(0, 30, 200), rng.integers(30, 60, 200), rng.integers(1, 4, 200))
        ],
        columns=["concept_a", "concept_b", "weight"],
    )
    tangled = tangled.drop_duplicates(["concept_a", "concept_b"])
    partitions = graph_partitions(tangled, names, seeds=20)
    first, value = graph_modules(tangled, names, seeds=20)
    again = graph_partitions(tangled.sample(frac=1, random_state=1), names[::-1], seeds=20)
    scores = [q for q, _ in partitions]
    if not (
        all(q == r and a.equals(b[names]) for (q, a), (r, b) in zip(partitions, again))
        and len(partitions) == 20
        and scores == sorted(scores, reverse=True)
        and value == scores[0]
        and first.equals(partitions[0][1])
        and scores[0] > scores[-1]
    ):
        failures.append("the order of words or edges changes the modules, or the partitions are not sorted")

    contents = module_contents(pd.Series({**modules.to_dict(), "chess": modules["golf"]}),
                               pd.concat([categories, pd.Series({"chess": "sports"})]))
    listed = [word for words in contents.words for word in words.split(", ")]
    if not (sorted(listed) == sorted([*items, "chess"]) and list(contents.n_words) == [5, 4]
            and list(contents.main_category) == ["sports", "vegetables"]):
        failures.append(f"contents:\n{contents.to_string()}")
    return (f"two cliques at Q {modularity:.2f}, unrelated labels at purity {random['purity']:.2f} against a null of "
            f"{random['null_purity']:.2f} and an adjusted Rand index of {random['adjusted_rand']:.2f}")


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
