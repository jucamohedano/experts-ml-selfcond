"""
The sentence judge samples generated positives at random, judges them on the criteria the validation rules cannot
check, resumes without judging a sentence twice, and refuses the generator as its own judge.

Checks:
  1. Sample: on the v3 dataset, 5 facts and 5 stories per concept, facts from the first 200 positives and stories
     from the last 200, with the concept's definition and sense hint, the same for one seed and different for another.
  2. Signatures: facts are judged on right_sense, general and true, stories on right_sense and story, both given
     the definition and the sense hint.
  3. Judging: with a scripted predictor in place of the endpoint, each kind gets its own criteria and all_met,
     a raising call is recorded as an error, and a second run retries only the errors.
  4. Summary: per kind and category, counts and percentages of each criterion and of all_met, plus an ALL row.
  5. Refusal: the generator's model as judge stops the run before any call.

Usage, from scripts/:
    python tests/check_sentence_judge.py
"""
import json
import pathlib
import sys
import tempfile
from unittest import mock

import dspy
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import judge_probing_sentences as judge
from _report import run

DATASET = REPO_ROOT / judge.DATASET


def check_sample(failures) -> str:
    """Seeded per-concept sample of facts and stories with their prompt inputs."""
    rows = pd.DataFrame(judge.sample_sentences(DATASET))
    per = rows.groupby(["storage_key", "kind"]).size()
    if len(rows) != 206 * 10 or set(per) != {5}:
        failures.append(f"sample size {len(rows)}, per concept and kind {set(per)}")
    for kind, lo, hi in (("fact", 0, 199), ("story", 0, 199)):
        idx = rows[rows.kind == kind]["index"]
        if idx.min() < lo or idx.max() > hi:
            failures.append(f"{kind} indices {idx.min()} to {idx.max()}")
    bed = rows[rows.storage_key == "bed"]

    record = json.loads((DATASET / "custom/.intermediate/bed.json").read_text(encoding="utf-8"))
    for _, r in bed.iterrows():
        source = record["positives"][r["index"] + (200 if r.kind == "story" else 0)]
        if r.sentence != source or r.definition != record["validation"]["prompt_inputs"]["definition"]:
            failures.append(f"bed {r.kind} {r['index']}: sentence or definition not from its block")
    again = pd.DataFrame(judge.sample_sentences(DATASET))
    other = pd.DataFrame(judge.sample_sentences(DATASET, seed=1))
    if not rows.equals(again) or rows.sentence.equals(other.sentence):
        failures.append("seed does not fix the sample")
    names = rows[rows.storage_key == "furniture"].category
    if set(names) != {""}:
        failures.append(f"category name rows carry category {set(names)}")
    return f"{len(rows)} sentences"


def check_signatures(failures) -> str:
    """Each kind's criteria as outputs, the sense inputs given."""
    for sig, outputs in ((judge.JudgeFact, {"right_sense", "general", "true"}), (judge.JudgeStory, {"right_sense", "story"})):
        if set(sig.output_fields) != outputs or not {"definition", "sense_hint", "sentence"} <= set(sig.input_fields):
            failures.append(f"{sig.__name__}: inputs {list(sig.input_fields)}, outputs {list(sig.output_fields)}")
    return "2 signatures"


ROWS = [{"storage_key": "bed", "concept": "bed", "category": "furniture", "kind": "fact", "index": 3,
         "sentence": "Beds are furniture.", "definition": "d", "sense_hint": "h"},
        {"storage_key": "bed", "concept": "bed", "category": "furniture", "kind": "story", "index": 7,
         "sentence": "She made the bed.", "definition": "d", "sense_hint": "h"},
        {"storage_key": "car", "concept": "car", "category": "vehicles", "kind": "fact", "index": 1,
         "sentence": "Cars fly.", "definition": "d", "sense_hint": "h"}]


def check_judging(failures) -> str:
    """Criteria per kind, errors recorded, only errors retried."""
    calls = []

    def fact(**kw):
        calls.append(kw["sentence"])
        if kw["sentence"] == "Cars fly." and calls.count("Cars fly.") == 1:
            raise RuntimeError("endpoint down")
        return dspy.Prediction(right_sense=True, general=True, true=kw["sentence"] != "Cars fly.", reasoning="r")

    def story(**kw):
        calls.append(kw["sentence"])
        return dspy.Prediction(right_sense=True, story=True, reasoning="r")

    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "j.csv"
        first = judge.judge_sample(ROWS, {"fact": fact, "story": story}, out, workers=2)
        errors = first[first.error != ""]
        if len(errors) != 1 or errors.sentence.iloc[0] != "Cars fly.":
            failures.append(f"errors after first run: {errors.sentence.tolist()}")
        story_row = first[first.kind == "story"].iloc[0]
        if (str(story_row.general), str(story_row.story), str(story_row.all_met)) != ("", "True", "True"):
            failures.append(f"story row {story_row.to_dict()}")
        second = judge.judge_sample(ROWS, {"fact": fact, "story": story}, out, workers=2)
        if len(calls) != 4 or len(second) != 3 or (second.error != "").any():
            failures.append(f"resume: {len(calls)} calls, {len(second)} rows, errors {(second.error != '').sum()}")
        car = second[second.storage_key == "car"].iloc[0]
        if (str(car.true), str(car.all_met)) != ("False", "False"):
            failures.append(f"car verdict {car.to_dict()}")
    return f"{len(calls)} calls"


def check_summary(failures) -> str:
    """Counts and percentages per kind and category with an ALL row."""
    judged = pd.DataFrame({"storage_key": ["a", "b", "c", "d"], "category": ["fruit", "fruit", "", "fruit"],
                           "kind": ["fact"] * 3 + ["story"], "right_sense": ["True", "False", "True", "True"],
                           "general": ["True", "True", "False", ""], "true": ["True", "True", "True", ""],
                           "story": ["", "", "", "False"], "all_met": ["True", "False", "False", "False"], "error": [""] * 4})
    s = judge.summarize(judged).set_index(["kind", "category"])
    want = {("fact", "fruit"): (2, 1, 50.0), ("fact", "category names"): (1, 0, 0.0), ("fact", "ALL"): (3, 1, 33.3),
            ("story", "ALL"): (1, 0, 0.0)}
    for key, (n, met, pct) in want.items():
        got = (s.loc[key, "n"], s.loc[key, "all_met_n"], s.loc[key, "all_met_pct"])
        if got != (n, met, pct):
            failures.append(f"summary {key}: {got}, expected {(n, met, pct)}")
    if "story_pct" not in s.columns or s.loc[("story", "ALL"), "story_pct"] != 0.0:
        failures.append("story criterion missing from the summary")
    return f"{len(s)} summary rows"


def check_refusal(failures) -> str:
    """The generator cannot judge its own sentences."""
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(judge.dspy, "LM") as lm:
        argv = ["judge", "--dataset", str(DATASET), "--out-dir", tmp, "--model", "openai/Qwen/Qwen3-30B-A3B-Instruct-2507"]
        with mock.patch.object(sys, "argv", argv):
            try:
                judge.main()
                failures.append("generator model accepted as judge")
            except SystemExit:
                pass
        if lm.called:
            failures.append("LM configured before the refusal")
    return "generator refused"


def checks(failures) -> str:
    """Every property of the sentence judge."""
    return ", ".join([check_sample(failures), check_signatures(failures), check_judging(failures),
                      check_summary(failures), check_refusal(failures)])


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
