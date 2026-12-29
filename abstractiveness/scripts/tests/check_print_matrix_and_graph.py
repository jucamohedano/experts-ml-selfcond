"""
The print-size profile matrix opens every category with its name, in alphabetical order and with its rules in place,
and the print-size link graph draws every concept and every link once, linked concepts closer than unlinked ones.

Checks:
1. The matrix rows follow the given order of categories, the name first, and the image holds the reordered values.
2. The rules sit at the borders of the categories, and the axis names the eight categories in order.
3. The graph draws one point per concept and one line per link, only links across categories dark, a name with its own
   member counting as within, and a stronger link is a thicker line.
4. Linked concepts lie closer than unlinked ones in the layout, and two runs give the same positions.

Usage, from scripts/:
    python tests/check_print_matrix_and_graph.py

Explanations: documentation/README.md, Thesis figures.
"""

import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from _figures import closed_figures, points
from _report import run
from modules.module_2_similarities import plot_profile_matrix
from modules.module_5_typicality_prediction import plot_link_graph
from utils.plotting import PRINT_WIDTH, build_category_color_map


def checks(failures: list) -> str:
    rng = np.random.default_rng(0)
    members = {"birds": ["owl", "crow", "duck"], "clothing": ["hat", "coat"], "fruit": ["pear", "date", "fig", "plum"]}
    category_of = {word: name for name, words in members.items() for word in words}
    concepts = list(rng.permutation(list(category_of) + list(members)))
    values = rng.uniform(80, 99, (len(concepts), len(concepts)))
    matrix = pd.DataFrame((values + values.T) / 2, index=concepts, columns=concepts)
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "figure.png"
        _, figures = closed_figures(plot_profile_matrix, matrix, category_of, path, 80.0)
        ax = figures[0].axes[0]
        order = [word for name in members for word in [name] + sorted(members[name])]
        if not np.allclose(np.asarray(ax.images[0].get_array()), matrix.loc[order, order]):
            failures.append("the matrix does not hold the values in the order of the categories")
        rules = sorted({float(line.get_xdata()[0]) for line in ax.lines if len(set(line.get_xdata())) == 1})
        if not np.allclose(rules, [3.5, 6.5]):
            failures.append(f"the vertical rules sit at {rules}, not at the category borders 3.5 and 6.5")
        if [label.get_text() for label in ax.get_yticklabels()] != ["Birds", "Clothing", "Fruit"]:
            failures.append("the axis does not name the categories in alphabetical order")
        if abs(figures[0].get_size_inches()[0] - PRINT_WIDTH["half"]) > 1e-6:
            failures.append("the matrix is not drawn at half the print width")

        edges = pd.DataFrame([(a, b, 5.0, False) for a, b in
                              [("owl", "crow"), ("crow", "duck"), ("owl", "duck"), ("hat", "coat"), ("pear", "date"),
                               ("date", "fig"), ("fig", "plum"), ("pear", "plum"), ("duck", "pear"), ("birds", "owl")]],
                             columns=["concept_a", "concept_b", "weight", "same_category"])
        edges["weight"] = rng.permutation(len(edges)) + 1.0
        colors = build_category_color_map(category_of.values())
        first, figures = closed_figures(plot_link_graph, edges, category_of, colors, path)
        second, _ = closed_figures(plot_link_graph, edges, category_of, colors, path)
    ax = figures[0].axes[0]
    drawn = points(ax)
    if len(drawn) != len(category_of) + 1 or not np.allclose(sorted(drawn[:, 0]), sorted(x for x, _ in first.values())):
        failures.append(f"the graph draws {len(drawn)} points for {len(category_of) + 1} concepts")
    if len(ax.collections[0].get_segments()) + len(ax.collections[1].get_segments()) != len(edges):
        failures.append("the graph does not draw every link once")
    if len(ax.collections[1].get_segments()) != 1:
        failures.append("the one link across categories is not drawn apart")
    width_of = {tuple(np.round(np.ravel(line), 6)): width for links in ax.collections[:2]
                for line, width in zip(links.get_segments(), links.get_linewidths())}
    widths = [width_of[tuple(np.round([*first[a], *first[b]], 6))] for a, b in zip(edges.concept_a, edges.concept_b)]
    if not np.all(np.diff(np.array(widths)[np.argsort(edges.weight)]) > 0):
        failures.append("a stronger link is not a thicker line")
    if any(not np.allclose(first[word], second[word]) for word in first):
        failures.append("two runs give different positions")
    linked = {frozenset(pair) for pair in zip(edges.concept_a, edges.concept_b)}
    words = list(first)
    gaps = {True: [], False: []}
    for i, a in enumerate(words):
        for b in words[i + 1:]:
            gaps[frozenset((a, b)) in linked].append(np.hypot(*np.subtract(first[a], first[b])))
    if np.mean(gaps[True]) > 0.7 * np.mean(gaps[False]):
        failures.append("linked concepts are not closer than unlinked ones")
    return (f"3 categories in order, {len(edges)} links, "
            f"linked at {np.mean(gaps[True]):.2f} against {np.mean(gaps[False]):.2f}")


if __name__ == "__main__":
    run(__file__, checks)
