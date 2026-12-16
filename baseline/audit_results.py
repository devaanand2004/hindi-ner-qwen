"""Verify a Part 1 notebook export without loading weights or displaying test text."""

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from baseline.evaluation import (
    ARCHIVE_SHA,
    DATASET_REVISION,
    EXPECTED,
    N_TEST,
    TEST_SHA,
    read_chunks,
    sha256_file,
)
from baseline.generation import (
    MODEL_ID,
    MODEL_REVISION,
    TOKENIZER_SHA,
    WEIGHTS_SHA,
    encode_inputs,
    summarize_tokens,
)
from baseline.scoring import TYPES, score_records


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(data):
    return [json.loads(b) for b in data.splitlines()]


def compare_csv(blob, expected, name):
    actual = csv.DictReader(io.StringIO(blob.decode("utf-8-sig"), newline=""))
    for a, b in zip(actual, expected, strict=True):
        require(a == {k: str(v) for k, v in b.items()}, f"Mismatch in {name}")


def read_bundle(path):
    names = {
        "run.json",
        "metrics.json",
        "row_audit.csv",
        "raw_generations.jsonl",
        "entity_metrics.csv",
        "scored_entities.jsonl",
        "sha256.json",
    }
    with zipfile.ZipFile(path) as z:
        require(sorted(z.namelist()) == sorted(names), "Unexpected ZIP contents")
        require(sum(x.file_size for x in z.infolist()) < 50_000_000, "Oversized ZIP")
        require(z.testzip() is None, "Corrupt ZIP member")
        files = {name: z.read(name) for name in names}
    hashes = json.loads(files.pop("sha256.json"))
    require(
        hashes == {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        "Manifest mismatch",
    )
    return files, hashes


def audit(path):
    files, hashes = read_bundle(path)
    run = json.loads(files["run.json"])
    submitted = json.loads(files["metrics.json"])
    raw = records(files["raw_generations.jsonl"])
    instruction = Path("configs/task_instruction.txt").read_text("utf8").strip()
    for k, expected in {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "weights_sha256": WEIGHTS_SHA,
        "tokenizer_hashes": TOKENIZER_SHA,
        "parameters": 494032768,
        "seed": 42,
        "batch_size": 8,
        "rows": N_TEST,
        "instruction": instruction,
        "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        "input_sha256": EXPECTED["test_inputs.jsonl"],
        "raw_sha256": hashes["raw_generations.jsonl"],
    }.items():
        require(run[k] == expected, "Unexpected run metadata for " + k)
    gen = run["generation"]
    require(
        gen["do_sample"] is False
        and gen["num_beams"] == 1
        and gen["max_new_tokens"] == 512,
        "Decoding differs from the baseline",
    )
    require(
        math.isclose(
            N_TEST / run["inference_wall_seconds"], run["sentences_per_second"]
        ),
        "Inconsistent throughput",
    )
    require(
        0 < run["generate_seconds"] <= run["inference_wall_seconds"],
        "Inconsistent timers",
    )
    for name, expected in EXPECTED.items():
        require(
            sha256_file(Path("data/evaluation") / name) == expected,
            "Changed evaluation file",
        )
    inputs, gold = [
        records((Path("data/evaluation") / f"test_{part}.jsonl").read_bytes())
        for part in ("inputs", "gold")
    ]
    require(len(inputs) == len(gold) == len(raw) == N_TEST, "Incorrect result count")
    require(sha256_file("hi_test.json") == TEST_SHA, "Original source changed")
    original = records(Path("hi_test.json").read_bytes())
    for i, (src, x, y) in enumerate(zip(original, inputs, gold, strict=True), 1):
        rid = f"test_{i:06d}"
        require(
            x == dict(id=rid, sentence=" ".join(src["words"])),
            "Input order or content mismatch",
        )
        require(
            y == dict(id=rid, entities=read_chunks(src["words"], src["ner"])),
            "Gold mismatch",
        )
    for name, checksum in TOKENIZER_SHA.items():
        require(sha256_file(Path(".cache") / name) == checksum, "Changed tokenizer")
    tok = AutoTokenizer.from_pretrained(
        ".cache", padding_side="left", local_files_only=True
    )
    encoded = encode_inputs(
        inputs, tok, instruction, run["context"], gen["max_new_tokens"]
    )
    for item, out in zip(encoded, raw, strict=True):
        require(
            (item["id"], len(item["prompt"]), item["sentence_tokens"])
            == (out["id"], out["prompt_tokens"], out["sentence_tokens"]),
            "Prompt audit failed",
        )
        require(
            out["finish"] in ("length", "eos") and 0 < out["generated_tokens"] <= 512,
            "Invalid generation metadata",
        )
        if out["finish"] == "length":
            require(out["generated_tokens"] == 512, "Unexpected cap")
    require(summarize_tokens(raw) == run["token_stats"], "Token statistics mismatch")
    summary, diag, view = score_records(inputs, raw, gold, seed=42, repeats=2000)
    summary.update(
        gold_sha256=EXPECTED["test_gold.jsonl"],
        dataset_revision=DATASET_REVISION,
        raw_sha256=hashes["raw_generations.jsonl"],
        archive_sha256=ARCHIVE_SHA,
    )
    require(summary == submitted, "Replayed scores differ, including bootstrap limits")
    compare_csv(files["entity_metrics.csv"], summary["scores"], "entity metrics")
    compare_csv(files["row_audit.csv"], diag, "row audit")
    require(view == records(files["scored_entities.jsonl"]), "Scored answers mismatch")
    counts = Counter()
    for out, row, p, y in zip(raw, diag, view, gold, strict=True):
        status = row["status"]
        counts[status + "_fn"] += row["fn"]
        counts["cap"] += int(out["finish"] == "length")
        if out["finish"] == "length":
            counts["cap_" + status] += 1
            counts["cap_tokens"] += out["generated_tokens"]
        if status == "invalid_schema":
            obj = json.loads(out["raw"])
            if isinstance(obj, dict) and isinstance(obj.get("entities"), list):
                types = [
                    e["type"]
                    for e in obj["entities"]
                    if isinstance(e, dict) and "type" in e
                ]
                counts["bad_label_rows"] += int(any(t not in TYPES for t in types))
                counts["pos_rows"] += int(
                    any(
                        t
                        in (
                            "NOUN",
                            "VERB",
                            "PRON",
                            "ADV",
                            "ADJ",
                            "DET",
                            "PUNCT",
                            "CONJ",
                            "NUM",
                        )
                        for t in types
                    )
                )
        if status == "valid":
            counts["valid_with_hit"] += int(row["tp"] > 0)
            counts["valid_exact_positive"] += int(
                row["tp"] > 0 and row["fp"] == row["fn"] == 0
            )
            counts["valid_positive"] += int(bool(y["entities"]))
            counts["valid_gold"] += len(y["entities"])
            # Independent cross-check by consuming one occurrence at a time.
            remaining = [(e["text"], e["type"]) for e in y["entities"]]
            surplus = []
            for entity in p["entities"]:
                key = entity["text"], entity["type"]
                if key in remaining:
                    remaining.remove(key)
                else:
                    surplus.append(key)
            require(
                len(remaining) == row["fn"]
                and len(surplus) == row["fp"]
                and len(p["entities"]) - len(surplus) == row["tp"],
                "Alternate count mismatch",
            )
            gold_texts = [s for s, _ in remaining]
            for text, _ in surplus:
                if text in gold_texts:
                    counts["same_text_wrong_type"] += 1
                    gold_texts.remove(text)
    require(counts["cap"] == run["length_limit_rows"], "Finish counts mismatch")
    return run, summary, counts


def report(path):
    run, m, c = audit(path)
    overall = m["scores"][-1]
    valid_f1 = 2 * overall["tp"] / (2 * overall["tp"] + overall["fp"] + c["valid_fn"])
    lines = [
        "# Hindi NER · verified zero-shot baseline",
        "",
        f"**{overall['f1']:.2%} micro-F1** over all {N_TEST} official test positions. "
        f"The 95% sentence-bootstrap interval is {overall['f1_low']:.2%} to {overall['f1_high']:.2%} "
        "(2,000 resamples, seed 42). This quantifies test sampling uncertainty for this run.",
        "",
        "| Type | TP | FP | FN | Precision | Recall | F1 | 95% F1 interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in m["scores"]:
        lines.append(
            f"| {s['type']} | {s['tp']:,} | {s['fp']:,} | {s['fn']:,} | "
            f"{s['precision']:.2%} | {s['recall']:.2%} | {s['f1']:.2%} | "
            f"{s['f1_low']:.2%}–{s['f1_high']:.2%} |"
        )
    lines += [
        "",
        "## Why the score is low",
        "",
        f"- {m['valid']} responses passed the schema. {m['invalid_json']} were invalid JSON and "
        f"{m['invalid_schema']} parsed but violated the schema. Together {m['invalid_total']}/{N_TEST} "
        f"({m['invalid_rate']:.2%}) counted as empty predictions. These rows contained "
        f"{overall['fn'] - c['valid_fn']} reference mentions, accounting for "
        f"{1 - c['valid_fn'] / overall['fn']:.2%} of missed mentions.",
        f"- {c['cap']} responses reached the 512-token cap. {c['cap_invalid_json']} of these failed JSON parsing. "
        f"They used {c['cap_tokens'] / run['token_stats']['generated_tokens']['total']:.2%} of recorded generated tokens. "
        "The cap alone does not establish whether a longer response would have been correct.",
        f"- {c['bad_label_rows']} schema failures included unsupported type values. "
        f"{c['pos_rows']} contained at least one of NOUN, VERB, PRON, ADV, ADJ, DET, PUNCT, CONJ or NUM. "
        "Those are grammatical labels outside the requested entity vocabulary.",
        f"- Among the {m['valid']} valid responses, {c['valid_with_hit']} had an exact entity hit. "
        f"{c['valid_exact_positive']} of {c['valid_positive']} valid rows with nonempty references matched every mention with no extras. "
        f"Valid-only micro-F1 was {valid_f1:.2%}. This diagnostic excludes failures and must not replace the headline score.",
        f"- After exact matching, {c['same_text_wrong_type']} extra predictions could be paired one-to-one with a missed "
        f"mention of identical text and a different type. {m['ungrounded_mentions']} predicted mentions were absent from their "
        "sentence as exact substrings. A substring can still have the wrong boundary or refer to a non-entity.",
        "",
        "## Protocol and cost",
        "",
        f"{run['model']} at `{run['revision']}`, {run['parameters']:,} parameters, {run['dtype']}, "
        f"batch size {run['batch_size']}, greedy decoding and seed {run['seed']}. "
        "The scorer matches exact text and type once per occurrence within each row. It preserves duplicate positions, "
        "the three empty source records and the existing direct chunk readout of seven irregular I-tags.",
        "",
        f"The run logged {run['gpu']}, {run['inference_wall_seconds']:.2f} s wall time, "
        f"{run['generate_seconds']:.2f} s in generation, {run['peak_gpu_allocated_bytes'] / 2**30:.2f} GiB peak PyTorch allocation "
        f"and {run['token_stats']['sentence_tokens']['mean']:.2f} tokens per original sentence. "
        f"Mean prompt length was {run['token_stats']['prompt_tokens']['mean']:.2f} tokens. The longest prompt was "
        f"{run['token_stats']['prompt_tokens']['maximum']} tokens. No input truncation was found in the recorded lengths.",
        "",
        "## Verification and future comparison",
        "",
        "All six member digests, the ZIP CRC, test order, reference reconstruction, prompt lengths, "
        "raw answer hash, scoring view, both CSVs, counts and confidence limits passed. "
        "This replays scoring from saved generations. It does not independently rerun GPU inference or verify hardware and timing beyond the log.",
        "",
        "Keep this run fixed. Use the same scorer, template, decoding policy and test order for a later comparison. "
        "Use validation for development and paired sentence resampling for the later F1 difference.",
        "",
        f"Archive SHA-256 `{sha256_file(path)}`",
        "",
        f"Raw answers SHA-256 `{run['raw_sha256']}`",
        "",
        "Run from the project root using the baseline environment and cached tokenizer.",
        "",
        r"```powershell",
        r'.\.venv-baseline\Scripts\python.exe -m baseline.audit_results "$HOME\Downloads\baseline_results.zip"',
        "```",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zipfile", type=Path)
    args = parser.parse_args()
    result = report(args.zipfile)
    target = Path("reports/BASELINE_AUDIT.md")
    target.write_text(result, encoding="utf8")
    print(result)
