"""
Judge a seeded random sample of the generated positive sentences with a separate LLM, on the prompt criteria the
generator's validation rules cannot check: the intended sense of the word, general and true facts, stories that
narrate.

The judge must not be the generator's model. Any OpenAI-compatible endpoint works through DSPy and litellm, for
instance a vLLM server started with serve_generator_vllm.py --model <judge model>. Explained in
abstractiveness/documentation/dataset_and_metadata.md, section "Checking the sentences".

Usage, from the repository root:
    python scripts/judge_probing_sentences.py --dry-run
    JUDGE_API_KEY=... python scripts/judge_probing_sentences.py --model openai/<judge model> --base-url <url>/v1
    JUDGE_API_KEY=<Anthropic key> python scripts/judge_probing_sentences.py --model anthropic/claude-sonnet-5-5
"""
import argparse
import concurrent.futures
import csv
import json
import os
import pathlib
import random
import typing as t

import dspy
import pandas as pd

DATASET = pathlib.Path("abstractiveness/assets/Qwen3-30B-A3B-Instruct-2507_abstractiveness_Richie_HSJ_cot_v3")
OUT_DIR = pathlib.Path("abstractiveness/results/sentence_judgments")
GENERATOR_MODEL = "Qwen3-30B-A3B-Instruct-2507"
PER_KIND = 5
SEED = 0
CRITERIA = {"fact": ("right_sense", "general", "true"), "story": ("right_sense", "story")}
COLUMNS = ["storage_key", "concept", "category", "kind", "index", "sentence",
           "right_sense", "general", "true", "story", "all_met", "reasoning", "error"]


class JudgeFact(dspy.Signature):
    """Judge one sentence written as a general fact about a concept.

    right_sense: the concept word refers to the intended sense given by the definition and sense hint, not to another
    meaning of the same word.
    general: the sentence states something that holds for the concept in general, not an event involving a
    particular person, object, place or time.
    true: what the sentence states is correct, or a widely accepted generalisation with ordinary exceptions.
    Judge each criterion on its own.
    """

    concept: str = dspy.InputField(desc="The concept word.")
    category: str = dspy.InputField(desc="The category of the concept, blank for a category name.")
    definition: str = dspy.InputField(desc="The WordNet definition of the intended sense.")
    sense_hint: str = dspy.InputField(desc="Synonyms of the intended sense and what kind of thing it is.")
    sentence: str = dspy.InputField(desc="The sentence to judge.")
    right_sense: bool = dspy.OutputField()
    general: bool = dspy.OutputField()
    true: bool = dspy.OutputField()


class JudgeStory(dspy.Signature):
    """Judge one sentence written as a short story about a concept.

    right_sense: the concept word refers to the intended sense given by the definition and sense hint, not to another
    meaning of the same word.
    story: the sentence narrates a particular event or sequence of events, with someone or something acting or
    something happening, rather than stating a general fact or describing the concept.
    Judge each criterion on its own.
    """

    concept: str = dspy.InputField(desc="The concept word.")
    category: str = dspy.InputField(desc="The category of the concept, blank for a category name.")
    definition: str = dspy.InputField(desc="The WordNet definition of the intended sense.")
    sense_hint: str = dspy.InputField(desc="Synonyms of the intended sense and what kind of thing it is.")
    sentence: str = dspy.InputField(desc="The sentence to judge.")
    right_sense: bool = dspy.OutputField()
    story: bool = dspy.OutputField()


def sample_sentences(dataset: pathlib.Path, per_kind: int = PER_KIND, seed: int = SEED) -> t.List[dict]:
    """per_kind facts and per_kind stories drawn without replacement from every concept, with its prompt inputs."""
    rng = random.Random(seed)
    concepts = pd.read_csv(dataset / "concept_list.csv")
    rows = []
    for key in sorted(concepts.concept):
        record = json.loads((dataset / "custom/.intermediate" / f"{key}.json").read_text(encoding="utf-8"))
        n_facts = record["validation"]["facts"]["kept"]
        blocks = {"fact": record["positives"][:n_facts], "story": record["positives"][n_facts:]}
        inputs = record["validation"]["prompt_inputs"]
        for kind, sentences in blocks.items():
            for index in sorted(rng.sample(range(len(sentences)), per_kind)):
                rows.append({"storage_key": key, "concept": record["concept"], "category": record["category"] or "",
                             "kind": kind, "index": index, "sentence": sentences[index],
                             "definition": inputs["definition"], "sense_hint": inputs["sense_hint"]})
    return rows


def judge_one(row: dict, judges: dict) -> dict:
    """The judge's verdict on one sampled sentence, or the error it raised."""
    out = {k: row[k] for k in ("storage_key", "concept", "category", "kind", "index", "sentence")}
    try:
        result = judges[row["kind"]](concept=row["concept"], category=row["category"], definition=row["definition"],
                                     sense_hint=row["sense_hint"], sentence=row["sentence"])
        verdicts = {c: bool(getattr(result, c)) for c in CRITERIA[row["kind"]]}
        out.update(verdicts, all_met=all(verdicts.values()), reasoning=getattr(result, "reasoning", ""), error="")
    except Exception as error:  # noqa: BLE001, a failed call is recorded and retried on the next run
        out["error"] = f"{type(error).__name__}: {error}"
    return out


def judge_sample(rows: t.List[dict], judges: dict, out_csv: pathlib.Path, workers: int = 8) -> pd.DataFrame:
    """Judge every row not already judged without error in out_csv, appending each verdict as it arrives."""
    done = pd.read_csv(out_csv, keep_default_na=False) if out_csv.exists() else pd.DataFrame(columns=COLUMNS)
    done = done[done.error == ""]
    seen = set(zip(done.storage_key, done.kind, done["index"].astype(int)))
    todo = [r for r in rows if (r["storage_key"], r["kind"], r["index"]) not in seen]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done.to_csv(out_csv, index=False, columns=COLUMNS)
    with out_csv.open("a", newline="", encoding="utf-8") as fp, \
            concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(fp, fieldnames=COLUMNS)
        for result in pool.map(lambda r: judge_one(r, judges), todo):
            writer.writerow(result)
            fp.flush()
    return pd.read_csv(out_csv, keep_default_na=False)


def summarize(judged: pd.DataFrame) -> pd.DataFrame:
    """Share of sentences meeting each criterion, per kind and category and per kind over all concepts."""
    ok = judged[judged.error == ""].copy()
    ok["category"] = ok.category.replace("", "category names")
    rows = []
    for kind, by_kind in ok.groupby("kind"):
        for category, group in [*by_kind.groupby("category"), ("ALL", by_kind)]:
            row = {"kind": kind, "category": category, "n": len(group)}
            for criterion in (*CRITERIA[kind], "all_met"):
                met = group[criterion].astype(str).str.lower().eq("true")
                row[f"{criterion}_n"] = int(met.sum())
                row[f"{criterion}_pct"] = round(100 * met.mean(), 1)
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dataset", type=pathlib.Path, default=DATASET)
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    parser.add_argument("--model", default="", help="litellm model name, e.g. openai/<served name>")
    parser.add_argument("--base-url", default="", help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    parser.add_argument("--api-key-env", default="JUDGE_API_KEY")
    parser.add_argument("--per-kind", type=int, default=PER_KIND)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--dry-run", action="store_true", help="write the sample only, call no endpoint")
    args = parser.parse_args()

    rows = sample_sentences(args.dataset, args.per_kind, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_dir / "sentence_sample.csv", index=False)
    print(f"Sampled {len(rows)} sentences ({args.per_kind} facts and {args.per_kind} stories per concept, seed {args.seed})")
    if args.dry_run:
        return
    if not args.model or GENERATOR_MODEL.lower() in args.model.lower():
        raise SystemExit(f"--model must name a judge other than the generator {GENERATOR_MODEL}")
    temperature = None if args.model.startswith("anthropic/") else 0.0  # current Claude models reject a set temperature
    lm = dspy.LM(args.model, api_base=args.base_url or None, api_key=os.environ.get(args.api_key_env, "placeholder"),
                 temperature=temperature, max_tokens=args.max_tokens, cache=False)
    dspy.configure(lm=lm)
    judges = {"fact": dspy.ChainOfThought(JudgeFact), "story": dspy.ChainOfThought(JudgeStory)}
    judged = judge_sample(rows, judges, args.out_dir / "sentence_judgments.csv", args.workers)
    summary = summarize(judged)
    summary.to_csv(args.out_dir / "sentence_judgment_summary.csv", index=False)
    (args.out_dir / "judge.json").write_text(json.dumps({"model": args.model, "seed": args.seed, "per_kind": args.per_kind,
                                                         "temperature": temperature, "n_sampled": len(rows)}, indent=2))
    print(f"Judged {int((judged.error == '').sum())} of {len(rows)}, {int((judged.error != '').sum())} errors, rerun to retry them")
    print(summary[summary.category == "ALL"].to_string(index=False))


if __name__ == "__main__":
    main()
