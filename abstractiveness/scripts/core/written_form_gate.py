"""
The tests of the written-form study corrected over both models, read from module 6's tables.

The gate: sections 6.2 to 6.4 follow only if a removable group has stable units and their removal changes one of the
main measures, at a p Holm-corrected over both models. Writes results/written_form_gate.csv. Then the main tests of
those sections, for the parts that both models have finished, in results/written_form_tests.csv.

Usage, from scripts/, after module 6 has run on both v3 trees:
    python -m core.written_form_gate [--ap 0.6]

Explanations: documentation/module_6_written_form_units.md.
"""

import argparse
import pathlib

import pandas as pd

from modules.module_6_written_form_units import SECTION_DIRS, corrected_tests, written_form_gate
from utils.logging_and_io import save_dataframe

RESULTS_DIR = pathlib.Path(__file__).resolve().parents[2] / "results"
TREES = {"Qwen3-1.7B-Base": "research_plots_qwen_base_richie_hsj_v3", "GPT-2": "research_plots_gpt2_richie_hsj_v3"}


def main() -> None:
    """Read both trees, print the corrected tests and the decision of the gate, and save them."""
    parser = argparse.ArgumentParser(description="Apply the written-form gate to both models.")
    parser.add_argument("--ap", type=float, default=0.6)
    ap = parser.parse_args().ap
    folders = {model: RESULTS_DIR / tree / f"AP_{ap}" / "6_written_form_units" for model, tree in TREES.items()}
    missing = [str(folder) for folder in folders.values() if not (folder / "removal_test.csv").exists()]
    if missing:
        raise SystemExit(f"module 6 has not run in {', '.join(missing)}")
    table, holds = written_form_gate(
        {model: pd.read_csv(folder / "form_unit_stability.csv") for model, folder in folders.items()},
        {model: pd.read_csv(folder / "removal_test.csv") for model, folder in folders.items()},
    )
    save_dataframe(table.assign(gate_holds=holds), RESULTS_DIR / "written_form_gate.csv")
    print(table.round(4).to_string(index=False))
    print(f"gate {'holds' if holds else 'does not hold'}\n")
    paths = {(section, model): folder / name / "tests.csv" for model, folder in folders.items()
             for section, name in SECTION_DIRS.items() if name}
    tests = corrected_tests({key: pd.read_csv(path) for key, path in paths.items() if path.exists()})
    if tests.empty:
        print("sections 6.2 to 6.4 are not complete in both models")
        return
    save_dataframe(tests, RESULTS_DIR / "written_form_tests.csv")
    print(tests.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
