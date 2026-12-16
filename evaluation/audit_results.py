"""Replay the Part 4 comparison offline from the three original exports."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from baseline.evaluation import (
    ARCHIVE_SHA,
    DATASET_REVISION,
    EXPECTED,
    N_TEST,
    load_split,
    sha256_file,
)
from baseline.scoring import SCORER_VERSION, metrics, parse_answer
from evaluation.checkpoint import (
    BASELINE_HASH,
    BASELINE_RAW,
    CHECKPOINT,
    digest,
    verify_comparable,
)
from evaluation.compare import counts_for
from evaluation.experiment import compare_all
from evaluation.runtime import PINS

ROOT = Path(__file__).resolve().parents[1]
MAIN = "checkpoint_626"
SYSTEMS = ("baseline", MAIN, "mlp_off")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_archive(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        check(len(set(names)) == len(names) == 29, "Unexpected archive members")
        check(sum(i.file_size for i in z.infolist()) < 50_000_000, "Archive too large")
        check(z.testzip() is None, "ZIP CRC failure")
        files = {name: z.read(name) for name in names}
    hashes = json.loads(files.pop("sha256.json"))
    check(hashes == {k: digest(v) for k, v in files.items()}, "Manifest mismatch")
    return files


def check_origins(files, baseline, trained):
    check(sha256_file(baseline) == BASELINE_HASH, "Different baseline")
    check(
        sha256_file(trained) == CHECKPOINT["training_archive_sha256"],
        "Different training run",
    )
    with zipfile.ZipFile(baseline) as z:
        for name in ("raw_generations.jsonl", "scored_entities.jsonl"):
            check(
                z.read(name) == files["baseline/" + name], "Part 1 mismatch in " + name
            )
        check(
            json.loads(z.read("run.json")) == json.loads(files["baseline/run.json"]),
            "Baseline run changed",
        )
        original = json.loads(z.read("metrics.json"))
    with zipfile.ZipFile(trained) as z:
        selected = json.loads(z.read("run.json"))["selected"]
        for key in ("step", "epoch", "validation_loss", "adapter_sha256"):
            check(selected[key] == CHECKPOINT[key], "Wrong selection for " + key)
        for name, key in (
            ("adapter_model.safetensors", "adapter_sha256"),
            ("adapter_config.json", "adapter_config_sha256"),
        ):
            check(digest(z.read("adapter/" + name)) == CHECKPOINT[key], "Wrong " + name)
    protocol = json.loads(files["protocol.json"])
    required = dict(
        CHECKPOINT,
        checkpoint=626,
        submission=MAIN,
        model_libraries=PINS,
        scorer=SCORER_VERSION,
        baseline_archive_sha256=BASELINE_HASH,
        baseline_raw_sha256=BASELINE_RAW,
        input_sha256=EXPECTED["test_inputs.jsonl"],
        gold_sha256=EXPECTED["test_gold.jsonl"],
        archive_sha256=ARCHIVE_SHA,
        source_revision=DATASET_REVISION,
        bootstrap={
            "seed": 42,
            "repeats": 2000,
            "paired": True,
            "unit": "source row",
            "confidence": 0.95,
        },
    )
    for name, value in required.items():
        check(protocol[name] == value, "Protocol mismatch for " + name)
    return original


def audit(path, baseline, trained):
    files = verify_archive(path)
    original = check_origins(files, baseline, trained)
    source = next((ROOT / ".cache/baseline_hub").rglob("hi_IndicNER_v1.0.zip"))
    inputs, gold = [
        load_split(source, f"test_{key}.jsonl") for key in ("inputs", "gold")
    ]
    runs, raw, matrices = {}, {}, {}
    for name in SYSTEMS:
        run = runs[name] = json.loads(files[name + "/run.json"])
        data = files[name + "/raw_generations.jsonl"]
        check(digest(data) == run["raw_sha256"], "Wrong answer digest")
        rows = raw[name] = [json.loads(line) for line in data.splitlines()]
        verify_comparable(runs["baseline"], run, raw["baseline"], rows)
        check(len(rows) == N_TEST == run["rows"], "Incomplete stream")
        check(
            sum(r["finish"] == "length" for r in rows) == run["length_limit_rows"],
            "Cap count mismatch",
        )
        check(
            sum(r["generated_tokens"] for r in rows)
            == run["token_stats"]["generated_tokens"]["total"],
            "Token count mismatch",
        )
        check(
            0 < run["generate_seconds"] <= run["inference_wall_seconds"],
            "Invalid timer",
        )
        if name != "baseline":
            fields = dict(
                CHECKPOINT,
                condition=name,
                attention_updates=96,
                mlp_updates=72 if name == MAIN else 0,
            )
            check(
                all(run[k] == v for k, v in fields.items()),
                "Wrong adapter or condition",
            )
        predictions = [
            json.loads(line)
            for line in files[name + "/scored_entities.jsonl"].splitlines()
        ]
        matrices[name] = counts_for(predictions, gold).sum(axis=1)

    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        _, summaries, paired = compare_all(out, inputs, gold, runs, raw, original)
        # The replay rewrites metrics, diagnostics, predictions, paired tables and review sample.
        for f in out.rglob("*"):
            if f.is_file():
                key = f.relative_to(out).as_posix()
                a, b = files[key], f.read_bytes()
                if f.suffix in (".md", ".json", ".csv"):
                    a, b = a.replace(b"\r\n", b"\n"), b.replace(b"\r\n", b"\n")
                check(a == b, "Replay mismatch in " + key)
    check(
        files["predictions.jsonl"] == files[MAIN + "/scored_entities.jsonl"],
        "Submission differs",
    )
    valid = [parse_answer(row["raw"])[1] == "valid" for row in raw["baseline"]]
    print(
        f"Verified {len(files)} files and {N_TEST} test positions. Baseline-valid rows: {sum(valid)}"
    )
    for name, matrix in matrices.items():
        print(name, summaries[name]["scores"][-1])
        print("On baseline-valid rows", metrics(matrix[valid].sum(axis=0)))
        print("Exact rows under scoring rules", (matrix[:, 1:].sum(axis=1) == 0).sum())
    print("Paired overall F1 change", paired["baseline"][-1])
    print("Predictions SHA-256", digest(files["predictions.jsonl"]))
    print("Archive SHA-256", sha256_file(path))


if __name__ == "__main__":
    downloads = Path.home() / "Downloads"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, nargs="?", default=downloads / "evaluation_results.zip"
    )
    parser.add_argument(
        "--baseline", type=Path, default=downloads / "baseline_results.zip"
    )
    parser.add_argument("--trained", type=Path, default=downloads / "qlora_results.zip")
    args = parser.parse_args()
    audit(args.archive, args.baseline, args.trained)
