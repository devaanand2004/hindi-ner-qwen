"""Reproduce the README on CPU from archived outputs and the original Hindi ZIP."""

import argparse
import ast
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from baseline.evaluation import download_test_archive, load_split
from baseline.scoring import mention_counts, metrics, parse_answer
from evaluation.audit_results import MAIN, ROOT, check
from evaluation.checkpoint import CHECKPOINT, digest, saved_baseline
from evaluation.error_analysis import PRED_SHA, lines, review_rows, verify_review_rows
from evaluation.experiment import compare_all

RESULTS = ROOT / "results"


def original_baseline():
    """Read only the literal ZIP from notebook 07. No notebook code is executed."""
    notebook = ROOT / "notebooks/07_Qwen_Hindi_NER_Evaluation_626_Kaggle.ipynb"
    cells = json.loads(notebook.read_bytes())["cells"]
    (cell,) = [c for c in cells if c["id"] == "frozen-baseline"]
    (assignment,) = ast.parse("".join(cell["source"])).body
    check(
        isinstance(assignment, ast.Assign) and assignment.targets[0].id == "BASELINE64",
        "Missing baseline literal",
    )
    return saved_baseline(ast.literal_eval(assignment.value))


def lf(data):
    return data.replace(b"\r\n", b"\n")


def replay(archive):
    inputs = load_split(archive, "test_inputs.jsonl")
    gold = load_split(archive, "test_gold.jsonl")
    reference, expected, baseline = original_baseline()
    runs, raw = {"baseline": reference}, {"baseline": baseline}
    for name, updates in [(MAIN, 72), ("mlp_off", 0)]:
        run = runs[name] = json.loads((RESULTS / name / "run.json").read_bytes())
        identity = {
            **CHECKPOINT,
            "condition": name,
            "mlp_updates": updates,
            "attention_updates": 96,
        }
        check(
            all(run[k] == v for k, v in identity.items()),
            "Unexpected adapter or condition",
        )
        data = lf((RESULTS / name / "raw_generations.jsonl").read_bytes())
        check(digest(data) == run["raw_sha256"], "Changed generated answers")
        raw[name] = [json.loads(line) for line in data.splitlines()]
    predictions = lf((ROOT / "predictions.jsonl").read_bytes())
    check(digest(predictions) == PRED_SHA, "Submission file changed")
    # All 867 original answers passed the schema and were already serialized
    # in submission format. Replacing them here must exactly reproduce their hash.
    for row, line in zip(
        raw[MAIN], predictions.decode("utf8").splitlines(), strict=True
    ):
        check(
            row["raw"] == line and parse_answer(line)[1] == "valid",
            "Changed answer or order",
        )
        row["raw"] = line
    for name, rows in raw.items():
        run = runs[name]
        check(
            sum(x["generated_tokens"] for x in rows)
            == run["token_stats"]["generated_tokens"]["total"],
            "Generated tokens changed",
        )
        check(
            sum(x["finish"] == "length" for x in rows) == run["length_limit_rows"],
            "Token cap count changed",
        )
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        report, _, _ = compare_all(out, inputs, gold, runs, raw, expected)
        for f in (
            "comparison.csv",
            "cost_and_validity.csv",
            "paired_vs_baseline.csv",
            "paired_vs_mlp_off.csv",
        ):
            check(
                lf((out / f).read_bytes()) == lf((RESULTS / f).read_bytes()),
                "Mismatch in " + f,
            )
        check(
            (out / "predictions.jsonl").read_bytes() == predictions,
            "Scoring view changed",
        )
        sample = verify_review_rows(
            inputs,
            gold,
            raw[MAIN],
            lines(predictions),
            (out / "review_sample.jsonl").read_bytes(),
        )
        with_train = (ROOT / "data/processed/train_main.jsonl").is_file()
        _, review = review_rows(*sample, include_training=with_train)
        expected_review = json.loads(
            (ROOT / "reports/error_analysis_counts.json").read_bytes()
        )
        if not with_train:
            expected_review.pop("training_checks")
        check(review == expected_review, "Review counts changed")
        print(
            "Verified all 40 case decisions and counts. Training cross-checks:",
            with_train,
        )
    print(report.split("## Review pending")[0].strip())
    valid = [parse_answer(r["raw"])[1] == "valid" for r in baseline]
    for name in ("baseline", MAIN):
        counts = [0, 0, 0]
        for keep, row, g in zip(valid, raw[name], gold, strict=True):
            if keep:
                for triple in mention_counts(
                    parse_answer(row["raw"])[0], g["entities"]
                ):
                    counts = [a + b for a, b in zip(counts, triple, strict=True)]
        print(
            name,
            "micro-F1 on",
            sum(valid),
            "baseline-valid rows",
            f"{metrics(counts)['f1']:.2%}",
        )
    with zipfile.ZipFile(archive) as source:
        rows = [json.loads(line) for line in source.read("hi_test.json").splitlines()]
    tags = Counter(tag for r in rows for tag in r["ner"] if tag.startswith("B-"))
    words = sum(len(r["words"]) for r in rows)
    tokens = sum(r["sentence_tokens"] for r in baseline)
    print(
        "Source starts",
        dict(tags),
        "· mentions scored",
        sum(len(row["entities"]) for row in gold),
    )
    print(
        tokens,
        "sentence tokens /",
        words,
        "words",
        f"= {tokens / words:.2f} tokens per word",
    )
    for name, rows in raw.items():
        print(
            name,
            "valid empty lists",
            sum(parse_answer(row["raw"]) == ([], "valid") for row in rows),
        )
    train = json.loads((RESULTS / "training/run.json").read_bytes())
    check(
        train["selected"]
        == min(train["epochs"], key=lambda row: row["validation_loss"])
        and train["selected"]["adapter_sha256"] == CHECKPOINT["adapter_sha256"],
        "Checkpoint selection mismatch",
    )
    repeat = json.loads((RESULTS / "training/repeat_run.json").read_bytes())
    check(
        repeat["config"] == train["config"]
        and repeat["selected"]["adapter_sha256"] != CHECKPOINT["adapter_sha256"],
        "Unexpected repeat run",
    )
    timed = train["gpu_wall_seconds"] + sum(
        r["inference_wall_seconds"] for r in runs.values()
    )
    print(
        "Timed GPU stages (s)",
        round(timed, 2),
        "including same-seed repeat",
        round(timed + repeat["gpu_wall_seconds"], 2),
    )
    print("Verified all score tables and", len(inputs), "submission rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Local hi_IndicNER_v1.0.zip for offline scoring"
    )
    args = parser.parse_args()
    replay(args.archive or download_test_archive())
