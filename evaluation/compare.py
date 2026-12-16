"""Paired sentence bootstrap and reproducible review set. No training or tuning."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def write_table(path, rows):
    with Path(path).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def counts_for(predicted, gold):
    from baseline.scoring import mention_counts

    return np.array(
        [
            mention_counts(p["entities"], g["entities"])
            for p, g in zip(predicted, gold, strict=True)
        ],
        dtype=np.int64,
    )


def paired_differences(main, control, seed=42, repeats=2000):
    from baseline.scoring import TYPES

    if main.shape != control.shape or main.shape[1:] != (3, 3) or len(main) == 0:
        raise ValueError("Require aligned [sentence, type, TP/FP/FN] counts")

    def values(totals):
        totals = np.concatenate([totals, totals.sum(axis=-2, keepdims=True)], axis=-2)
        tp, fp, fn = np.moveaxis(totals, -1, 0)

        def ratio(n, d):
            return np.divide(n, d, out=np.zeros_like(d, dtype=float), where=d > 0)

        return np.stack(
            [ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)],
            axis=-1,
        )

    rng = np.random.Generator(np.random.PCG64(seed))
    deltas = []
    for offset in range(0, repeats, 64):
        # Every draw contains the SAME source positions for both systems.
        idx = rng.integers(len(main), size=(min(64, repeats - offset), len(main)))
        deltas.append(values(main[idx].sum(axis=1)) - values(control[idx].sum(axis=1)))
    lo, hi = np.quantile(np.concatenate(deltas), [0.025, 0.975], axis=0)
    a, b = values(main.sum(axis=0)), values(control.sum(axis=0))
    return [
        {
            "type": label,
            "metric": name,
            "checkpoint_626": float(a[i, j]),
            "control": float(b[i, j]),
            "delta_pp": float(100 * (a[i, j] - b[i, j])),
            "low_pp": float(100 * lo[i, j]),
            "high_pp": float(100 * hi[i, j]),
        }
        for i, label in enumerate((*TYPES, "overall"))
        for j, name in enumerate(("precision", "recall", "f1"))
    ]


def export_predictions(path, scored, raw):
    from baseline.evaluation import N_TEST, json_bytes
    from baseline.scoring import parse_answer

    if len(scored) != N_TEST or len(raw) != N_TEST:
        raise ValueError("Require every original position")
    encoded = b"".join(json_bytes(row) for row in scored)
    lines = encoded.splitlines()
    if len(lines) != N_TEST:
        raise ValueError("Unexpected JSONL row count")
    for n, (line, source) in enumerate(zip(lines, raw, strict=True), 1):
        parsed, status = parse_answer(line.decode("utf8"))
        if (
            status != "valid"
            or source["id"] != f"test_{n:06d}"
            or parsed != parse_answer(source["raw"])[0]
        ):
            raise ValueError("Submission changed answers or order")
    path.write_bytes(encoded)
    if path.read_bytes() != encoded:
        raise OSError("Failed to verify predictions.jsonl")


def suggest_kind(pred, ref, sentence, status):
    """One provisional tag per error row. The reviewer can override it."""
    if status != "valid":
        return status

    def bag(items):
        return Counter((e["text"], e["type"]) for e in items)

    p, g = bag(pred), bag(ref)
    extra, missing = list((p - g).elements()), list((g - p).elements())
    if any(x == y and a != b for x, a in extra for y, b in missing):
        return "type_confusion"
    if any(x not in sentence for x, _ in extra):
        return "ungrounded_text"
    if any(x != y and (x in y or y in x) for x, _ in extra for y, _ in missing):
        return "possible_boundary"
    if any(e in g for e in extra) or any(e in p for e in missing):
        return "repeat_count"
    if missing and extra:
        return "mixed"
    return "omission" if missing else "extra_mention"


def review_cases(out, inputs, gold, raw, scored, rows, seed=42):
    from baseline.evaluation import json_bytes

    cases = []
    for inp, ref, gen, pred, diag in zip(inputs, gold, raw, scored, rows, strict=True):
        # Require an actual entity discrepancy for the manual sample.
        if diag["fp"] + diag["fn"] == 0:
            continue
        kind = suggest_kind(
            pred["entities"], ref["entities"], inp["sentence"], diag["status"]
        )
        cases.append(
            {
                "id": inp["id"],
                "sentence": inp["sentence"],
                "raw": gen["raw"],
                "gold": ref["entities"],
                "scored": pred["entities"],
                "status": diag["status"],
                "fp": diag["fp"],
                "fn": diag["fn"],
                "suggested_kind": kind,
                "reviewed_kind": "",
                "reason": "",
                "proposed_fix": "",
            }
        )
    # Uniform sample without replacement, independent of the suggested categories.
    order = np.random.Generator(np.random.PCG64(seed)).permutation(len(cases))
    sample = [cases[i] for i in order[:40]]
    (out / "review_sample.jsonl").write_bytes(b"".join(map(json_bytes, sample)))
    stats = {
        "eligible_error_rows": len(cases),
        "sample_rows": len(sample),
        "seed": seed,
        "all_suggested_counts": dict(Counter(c["suggested_kind"] for c in cases)),
        "sample_suggested_counts": dict(Counter(c["suggested_kind"] for c in sample)),
        "manual_review_complete": False,
    }
    save_json(out / "review_summary.json", stats)
    return stats


def effect_text(row):
    if row["low_pp"] > 0:
        return (
            "The interval lies above zero, supporting a gain under sentence resampling."
        )
    if row["high_pp"] < 0:
        return (
            "The interval lies below zero, supporting a drop under sentence resampling."
        )
    return "The interval includes zero. These data do not resolve the direction of the difference."


def report_results(out, summaries, runs, paired, review):
    from baseline.evaluation import N_TEST

    ckpt = runs["checkpoint_626"]
    lines = [
        "# Hindi NER · official test evaluation",
        "",
        f"Checkpoint 626 was fixed on validation loss in epoch 2 before test scoring. All {N_TEST} positions are retained.",
        "",
        f"**Training run** · {ckpt['training_run']} · validation loss {ckpt['validation_loss']:.6f}",
        "",
        f"Adapter SHA-256 `{ckpt['adapter_sha256']}`",
        "",
        "| System | Type | TP | FP | FN | Precision | Recall | F1 | 95% F1 interval |",
        "|:--|:--|--:|--:|--:|--:|--:|--:|:--|",
    ]
    metrics_rows, costs = [], []
    for name, summary in summaries.items():
        for s in summary["scores"]:
            metrics_rows.append({"system": name, **s})
            lines.append(
                f"| {name} | {s['type']} | {s['tp']} | {s['fp']} | {s['fn']} | "
                f"{s['precision']:.2%} | {s['recall']:.2%} | **{s['f1']:.2%}** | "
                f"{s['f1_low']:.2%} to {s['f1_high']:.2%} |"
            )
        r = runs[name]
        costs.append(
            {
                "system": name,
                "gpu": r["gpu"],
                "mean_sentence_tokens": r["token_stats"]["sentence_tokens"]["mean"],
                "mean_prompt_tokens": r["token_stats"]["prompt_tokens"]["mean"],
                "mean_new_tokens": r["token_stats"]["generated_tokens"]["mean"],
                "wall_seconds": r["inference_wall_seconds"],
                "generation_seconds": r["generate_seconds"],
                "peak_allocated_bytes": r["peak_gpu_allocated_bytes"],
                "capped": r["length_limit_rows"],
                **{
                    k: summary[k]
                    for k in (
                        "invalid_json",
                        "invalid_schema",
                        "invalid_total",
                        "invalid_rate",
                        "ungrounded_mentions",
                    )
                },
            }
        )
    write_table(out / "comparison.csv", metrics_rows)
    write_table(out / "cost_and_validity.csv", costs)
    lines += ["", "## Paired differences", ""]
    for control, rows in paired.items():
        write_table(out / f"paired_vs_{control}.csv", rows)
        d = next(x for x in rows if x["type"] == "overall" and x["metric"] == "f1")
        lines += [
            (
                f"**Checkpoint 626 minus {control}** · micro-F1 changed by {d['delta_pp']:+.2f} percentage points "
                f"(95% paired interval {d['low_pp']:+.2f} to {d['high_pp']:+.2f}). {effect_text(d)}"
            ),
            "",
        ]
    lines += [
        (
            "The 2,000 percentile bootstrap draws use PCG64 with seed 42 and identical sentence indices for both systems. "
            "Intervals summarize variation across test positions. They do not measure training-seed variance. "
            "Repeated and correlated sentences may reduce the effective sample size."
        ),
        "",
        "## Output validity and cost",
        "",
        "| System | Invalid JSON | Schema failures | Invalid overall | Capped | Tokens per sentence | Wall time | Device |",
        "|:--|--:|--:|--:|--:|--:|--:|:--|",
    ]
    for row in costs:
        lines.append(
            f"| {row['system']} | {row['invalid_json']} | {row['invalid_schema']} | {row['invalid_total']}/{N_TEST} "
            f"({row['invalid_rate']:.2%}) | {row['capped']} | {row['mean_sentence_tokens']:.2f} | "
            f"{row['wall_seconds']:.2f} s | {row['gpu']} |"
        )
    lines += [
        "",
        (
            "The baseline uses the saved Part 1 run and its original timing. Timers exclude downloads and warm-up. "
            "Wall time includes tokenization, generation, decoding and raw writes. Generation length and batching affect timing."
        ),
        "",
        "## Interpretation",
        "",
        (
            "Within a row, matching uses exact text and type with multiplicity. Invalid responses score as empty. "
            "There is no text cleanup, JSON repair or filtering of ungrounded predictions. Only the main checkpoint feeds predictions.jsonl."
        ),
        "",
        (
            "The inference ablation disables the 72 learned MLP updates and leaves 96 attention updates active. "
            "It tests reliance on the MLP updates after joint training. It cannot estimate the effect of training an attention-only model or changing the data."
        ),
        "",
        "## Review pending",
        "",
        (
            f"The private review file holds {review['sample_rows']} of {review['eligible_error_rows']} error rows. "
            "Review at least 30 examples when available, correct provisional tags and record counts and proposed fixes. "
            "Automated suggestions alone do not constitute manual review."
        ),
    ]
    report = "\n".join(lines) + "\n"
    (out / "evaluation.md").write_text(report, encoding="utf8")
    return report
