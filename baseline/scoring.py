"""Shared strict entity scorer. No model, tokenization or training dependencies."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

TYPES = ("PER", "ORG", "LOC")
SCORER_VERSION = "strict-exact-multiset-v1"


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate_key")
        obj[key] = value
    return obj


def no_constant(value):
    raise ValueError("nonfinite_number")


def valid_entities(items):
    if type(items) is not list:
        return False
    for item in items:
        if type(item) is not dict or set(item) != {"text", "type"}:
            return False
        if (
            item["type"] not in TYPES
            or type(item["text"]) is not str
            or not item["text"].strip()
        ):
            return False
        try:
            item["text"].encode("utf-8")
        except UnicodeError:
            return False
    return True


def parse_answer(raw):
    """Accept only one complete object, with no code fences, extra keys or type coercion."""
    if type(raw) is not str:
        raise TypeError("Missing raw model string")
    try:
        obj = json.loads(raw, object_pairs_hook=unique_keys, parse_constant=no_constant)
    except (ValueError, RecursionError):
        return [], "invalid_json"
    if (
        type(obj) is not dict
        or set(obj) != {"entities"}
        or not valid_entities(obj["entities"])
    ):
        return [], "invalid_schema"
    return obj["entities"], "valid"


def mention_counts(predicted, reference):
    """One-to-one exact (text, type) matching within one sentence."""

    def bag(xs):
        return Counter((x["text"], x["type"]) for x in xs)

    p, g = bag(predicted), bag(reference)
    common = p & g
    return [
        [
            sum(n for (_, kind), n in group.items() if kind == label)
            for group in (common, p - common, g - common)
        ]
        for label in TYPES
    ]


def metrics(triple):
    tp, fp, fn = map(int, triple)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        support=tp + fn,
        predicted=tp + fp,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    )


def bootstrap_f1(counts, seed=42, repeats=2000):
    """Resample sentence positions with replacement. Same draw for all types."""
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = []
    for offset in range(0, repeats, 64):
        idx = rng.integers(len(counts), size=(min(64, repeats - offset), len(counts)))
        sums = counts[idx].sum(axis=1)
        totals = np.concatenate((sums, sums.sum(axis=1, keepdims=True)), axis=1)
        tp, fp, fn = totals.transpose(2, 0, 1)
        denom = 2 * tp + fp + fn
        draws.append(
            np.divide(
                2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0
            )
        )
    return np.quantile(np.vstack(draws), [0.025, 0.975], axis=0).T


def score_records(inputs, raw_rows, gold, seed=42, repeats=2000):
    counts, diagnostics, outputs = [], [], []
    statuses = Counter()
    seen = set()
    for inp, generated, ref in zip(inputs, raw_rows, gold, strict=True):
        rid = inp["id"]
        if rid in seen or generated["id"] != rid or ref["id"] != rid:
            raise ValueError("Rows must be unique and aligned in source order")
        seen.add(rid)
        if set(ref) != {"id", "entities"} or not valid_entities(ref["entities"]):
            raise ValueError(f"Invalid reference at {rid}")
        pred, status = parse_answer(generated["raw"])
        statuses[status] += 1
        # Hallucinations are retained as false positives. No string normalization or salvage.
        ungrounded = sum(x["text"] not in inp["sentence"] for x in pred)
        row = mention_counts(pred, ref["entities"])
        counts.append(row)
        diagnostics.append(
            dict(
                id=rid,
                status=status,
                ungrounded=ungrounded,
                **metrics(np.sum(row, axis=0)),
            )
        )
        outputs.append({"entities": pred})
    if not counts:
        raise ValueError("Empty evaluation")
    counts = np.asarray(counts, dtype=np.int64)
    total = counts.sum(axis=0)
    limits = bootstrap_f1(counts, seed, repeats)
    scores = []
    for kind, triple, interval in zip(
        (*TYPES, "overall"), [*total, total.sum(axis=0)], limits, strict=True
    ):
        scores.append(
            {
                "type": kind,
                **metrics(triple),
                "f1_low": float(interval[0]),
                "f1_high": float(interval[1]),
            }
        )
    invalid = len(seen) - statuses["valid"]
    summary = dict(
        scorer=SCORER_VERSION,
        rows=len(seen),
        scores=scores,
        valid=statuses["valid"],
        invalid_json=statuses["invalid_json"],
        invalid_schema=statuses["invalid_schema"],
        invalid_total=invalid,
        invalid_rate=invalid / len(seen),
        ungrounded_mentions=sum(r["ungrounded"] for r in diagnostics),
        bootstrap=dict(
            unit="source row",
            repeats=repeats,
            seed=seed,
            confidence=0.95,
            method="percentile",
        ),
    )
    return summary, diagnostics, outputs


def write_scores(folder, summary, diagnostics, outputs):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, records in [
        ("entity_metrics.csv", summary["scores"]),
        ("row_audit.csv", diagnostics),
    ]:
        with (folder / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    # This is the scoring view, not a substitute for the unchanged raw generations.
    with (folder / "scored_entities.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for obj in outputs:
            handle.write(
                json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
