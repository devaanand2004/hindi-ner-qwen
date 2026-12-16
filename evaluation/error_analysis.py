"""Verify and summarize an authored review. No model calls or changes to scoring."""

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from baseline.evaluation import EXPECTED, N_TEST, json_bytes, sha256_file
from baseline.scoring import mention_counts, parse_answer
from evaluation.audit_results import ROOT, check, verify_archive
from evaluation.checkpoint import CHECKPOINT, digest
from evaluation.compare import review_cases, save_json
from evaluation.review_view import casebook

SAMPLE_SHA = "bfd3714663d48d856a8da53dc183073a1ee61a73012cd3634309420660fc7384"
PRED_SHA = "43b5b974ffd117e8c2bbe0a029587049f994ece78f42e20b3c6164e87a0958bb"
TRAIN_SHA = "ede1c895e7fe3dd1e67cdbc825361185df9e15baf421656ec335f904543d2304"
DECISIONS = Path(__file__).with_name("review_decisions.tsv")
OUTPUT = ROOT / "artifacts/evaluation_626/error_review"
LABELS = {
    "extra": "Other extra span",
    "boundary": "Boundary only",
    "merge": "Merged mentions",
    "split": "Split mention",
    "miss": "Missed mention",
    "affiliation": "Affiliation as location",
    "span_type": "Boundary and type",
    "type": "Wrong type only",
    "count": "Repetition count",
    "mixed": "Mixed (tie)",
}


def lines(blob):
    return [json.loads(line) for line in blob.splitlines()]


def verified_sample(archive):
    files = verify_archive(archive)
    check(digest(files["predictions.jsonl"]) == PRED_SHA, "Unexpected predictions")
    check(digest(files["review_sample.jsonl"]) == SAMPLE_SHA, "Different review sample")
    run = json.loads(files["checkpoint_626/run.json"])
    check(all(run[k] == v for k, v in CHECKPOINT.items()), "Wrong training run")
    raw_bytes = files["checkpoint_626/raw_generations.jsonl"]
    check(digest(raw_bytes) == run["raw_sha256"], "Answer stream changed")
    inputs, gold = [], []
    for name, records in (("test_inputs.jsonl", inputs), ("test_gold.jsonl", gold)):
        data = (ROOT / "data/evaluation" / name).read_bytes()
        check(digest(data) == EXPECTED[name], "Split changed")
        records.extend(lines(data))
    raw, predicted = lines(raw_bytes), lines(files["predictions.jsonl"])
    return verify_review_rows(inputs, gold, raw, predicted, files["review_sample.jsonl"])


def verify_review_rows(inputs, gold, raw, predicted, sample):
    """Reproduce the sample and totals from either the ZIP or the public replay."""
    check(digest(sample) == SAMPLE_SHA, "Different review sample")
    check(len(raw) == N_TEST, "Unexpected number of generations")
    diagnostics = []
    totals = Counter(rows=N_TEST)
    for x, g, r, p in zip(inputs, gold, raw, predicted, strict=True):
        check(x["id"] == g["id"] == r["id"], "Input order changed")
        entities, status = parse_answer(r["raw"])
        check(
            p == {"entities": entities} and status == "valid",
            "Invalid or changed output",
        )
        tp, fp, fn = np.sum(mention_counts(entities, g["entities"]), axis=0)
        a, b = bag(entities), bag(g["entities"])
        extra = Counter(t for t, _ in (a - b).elements())
        missing = Counter(t for t, _ in (b - a).elements())
        swapped = (extra & missing).total()
        totals.update(
            tp=int(tp),
            fp=int(fp),
            fn=int(fn),
            same_text_different_type=swapped,
            type_rows=int(swapped > 0),
            absent_from_input=sum(t not in x["sentence"] for t in extra.elements()),
        )
        diagnostics.append({"status": status, "fp": int(fp), "fn": int(fn)})
    with tempfile.TemporaryDirectory() as name:
        dest = Path(name)
        stats = review_cases(dest, inputs, gold, raw, predicted, diagnostics, seed=42)
        check(
            (dest / "review_sample.jsonl").read_bytes() == sample,
            "Sampling mismatch",
        )
    rows = lines(sample)
    check(len({r["id"] for r in rows}) == len(rows) == 40, "Invalid row set")
    by_id = {r["id"]: r for r in raw}
    for row in rows:
        row.update({k: by_id[row["id"]][k] for k in ("finish", "generated_tokens")})
    return rows, stats["eligible_error_rows"], dict(totals)


def indices(field):
    return [] if field == "-" else [int(index) for index in field.split(",")]


def events(links):
    # The left and right lists refer to 1-based positions in gold and scored.
    for spec in links.split():
        kind, left, right = spec.split(":")
        g, p = indices(left), indices(right)
        check(kind in LABELS and kind != "mixed" and (g or p), "Invalid event")
        if kind in ("extra", "affiliation"):
            check(not g, "Extra with reference")
            for i in p:
                yield kind, [], [i]
        elif kind == "miss":
            check(not p, "Miss with prediction")
            for i in g:
                yield kind, [i], []
        else:
            yield kind, g, p


def bag(items):
    return Counter((e["text"], e["type"]) for e in items)


def check_link(kind, g, p, row):
    # Check the structure of the reviewer-selected alignment, not semantic intent.
    if kind == "merge":
        return (
            len(g) > 1
            and len(p) == 1
            and all(set(x["text"].split()) & set(p[0]["text"].split()) for x in g)
        )
    if kind == "split":
        return (
            len(p) > 1
            and len(g) == 1
            and all(set(x["text"].split()) & set(g[0]["text"].split()) for x in p)
        )
    if kind == "count":
        return (
            len(g + p) == 1
            and (row["gold"] if g else row["scored"]).count((g + p)[0]) > 1
        )
    if kind == "affiliation":
        return p[0]["type"] == "LOC"
    if kind in ("extra", "miss"):
        return True
    if len(g) != 1 or len(p) != 1:
        return False
    a, b = g[0], p[0]
    if kind == "type":
        return a["text"] == b["text"] and a["type"] != b["type"]
    return (
        a["text"] != b["text"]
        and (a["type"] == b["type"]) == (kind == "boundary")
        and bool(set(a["text"].split()) & set(b["text"].split()))
    )


def annotate(row, decision):
    check(row["id"] == decision["id"], "Decision order differs from sample")
    check(
        all(decision[k] for k in ("observation", "hypothesis", "proposed_fix")),
        "Missing explanation",
    )
    residuals = []
    impact = Counter()
    used = {"gold": set(), "scored": set()}
    for kind, g, p in events(decision["links"]):
        for side, idx in (("gold", g), ("scored", p)):
            for i in idx:
                check(
                    1 <= i <= len(row[side]) and i not in used[side],
                    "Duplicate or invalid index",
                )
                used[side].add(i)
        check(
            check_link(
                kind,
                [row["gold"][i - 1] for i in g],
                [row["scored"][i - 1] for i in p],
                row,
            ),
            f"Bad link in {row['id']}",
        )
        impact[kind] += len(g) + len(p)
        residuals.append({"kind": kind, "gold_indices": g, "prediction_indices": p})
    matched = bag(row["gold"]) & bag(row["scored"])
    for side, count in (("gold", "fn"), ("scored", "fp")):
        untouched = [x for i, x in enumerate(row[side], 1) if i not in used[side]]
        check(
            len(used[side]) == row[count] and bag(untouched) == matched,
            f"Unaccounted errors in {row['id']}",
        )
    leaders = [k for k, v in impact.items() if v == max(impact.values())]
    primary = leaders[0] if len(leaders) == 1 else "mixed"
    return {
        **row,
        **decision,
        "tp": matched.total(),
        "reviewed_kind": primary,
        "reason": decision["observation"] + " " + decision["hypothesis"],
        "events": residuals,
        "discrepancies_by_kind": dict(impact),
    }


def training_checks():
    path = ROOT / "data/processed/train_main.jsonl"
    check(sha256_file(path) == TRAIN_SHA, "Wrong training sample")
    rows = lines(path.read_bytes())

    def has(text, form):
        return f" {form} " in f" {text} "

    counts = Counter()
    for r in rows:
        sentence, entities = r["sentence"], r["entities"]
        words = sentence.split()
        if (
            has(sentence, "जम्मू - कश्मीर")
            and words.count("जम्मू") == words.count("कश्मीर") == 1
        ):
            mentions = [
                (e["text"], e["type"])
                for e in entities
                if any(has(e["text"], word) for word in ("जम्मू", "कश्मीर"))
            ]
            label = {
                (("जम्मू - कश्मीर", "LOC"),): "one_LOC",
                (("जम्मू", "LOC"), ("कश्मीर", "LOC")): "two_LOC",
                (("जम्मू - कश्मीर", "ORG"),): "one_ORG",
            }.get(tuple(mentions), "other")
            counts["region_" + label] += 1
        if words.count("मुख्यमंत्री") == 1:
            included = any(
                e["type"] == "PER" and e["text"].startswith("मुख्यमंत्री ")
                for e in entities
            )
            excluded = not any(has(e["text"], "मुख्यमंत्री") for e in entities) and any(
                e["type"] == "PER" and has(sentence, "मुख्यमंत्री " + e["text"])
                for e in entities
            )
            counts[
                "title_"
                + ("inside" if included else "outside" if excluded else "other")
            ] += 1
        for term, kind in [
            ("डीजल", "ORG"),
            ("राखी", "PER"),
            ("सीएए", "ORG"),
            ("शो", "PER"),
        ]:
            if term in words:
                counts[term + "_rows"] += 1
                counts[term + "_" + kind] += int((term, kind) in bag(entities))
    return {"rows": len(rows), **counts}


def summarize(rows, eligible, *, include_training=True):
    breakdown = {}
    for kind in LABELS:
        links = [e for r in rows for e in r["events"] if e["kind"] == kind]
        breakdown[kind] = {
            "primary": sum(r["reviewed_kind"] == kind for r in rows),
            "affected": sum(kind in r["discrepancies_by_kind"] for r in rows),
            "events": len(links),
            "fp": sum(len(e["prediction_indices"]) for e in links),
            "fn": sum(len(e["gold_indices"]) for e in links),
        }
    check(sum(x["primary"] for x in breakdown.values()) == len(rows), "Primary counts")
    for key in ("fp", "fn"):
        check(
            sum(x[key] for x in breakdown.values()) == sum(r[key] for r in rows),
            "Event counts",
        )
    counts = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn")}
    outlier = max(rows, key=lambda r: r["fp"])

    def family(kinds):
        return {
            "primary_rows": sum(r["reviewed_kind"] in kinds for r in rows),
            "affected_rows": sum(
                bool(kinds.intersection(r["discrepancies_by_kind"])) for r in rows
            ),
            **{k: sum(breakdown[x][k] for x in kinds) for k in ("events", "fp", "fn")},
        }

    boundaries = Counter()
    for row in rows:
        for e in row["events"]:
            if e["kind"] == "boundary":
                g = row["gold"][e["gold_indices"][0] - 1]["text"]
                p = row["scored"][e["prediction_indices"][0] - 1]["text"]
                boundaries[
                    "extended" if g in p else "shortened" if p in g else "shifted"
                ] += 1
    return {
        "reviewer": "OpenAI Codex, case-by-case AI review",
        "independent_human_review": False,
        "sample_sha256": SAMPLE_SHA,
        "predictions_sha256": PRED_SHA,
        "decision_sha256": digest(DECISIONS.read_bytes().replace(b"\r\n", b"\n")),
        "eligible_error_rows": eligible,
        "seed": 42,
        "sample_rows": len(rows),
        "unique_sentences": len({r["sentence"] for r in rows}),
        "multiple_kinds": sum(len(r["discrepancies_by_kind"]) > 1 for r in rows),
        "events": sum(len(r["events"]) for r in rows),
        "gold_mentions": sum(len(r["gold"]) for r in rows),
        "predicted_mentions": sum(len(r["scored"]) for r in rows),
        "additional_spans": family({"extra", "affiliation"}),
        "span_errors": family({"boundary", "merge", "split", "span_type"}),
        "boundary_direction": dict(boundaries),
        "adjudication_ids": [r["id"] for r in rows if r["adjudication_question"]],
        "ungrounded": sum(
            e["text"] not in r["sentence"] for r in rows for e in r["scored"]
        ),
        "finish": dict(Counter(r["finish"] for r in rows)),
        "largest_fp_row": outlier["id"],
        "largest_fp": outlier["fp"],
        "fp_only": sum(r["fn"] == 0 for r in rows),
        "fn_only": sum(r["fp"] == 0 for r in rows),
        "both": sum(r["fp"] > 0 and r["fn"] > 0 for r in rows),
        **counts,
        "categories": breakdown,
        **({"training_checks": training_checks()} if include_training else {}),
    }


def review(archive):
    return review_rows(*verified_sample(archive))


def review_rows(rows, eligible, totals, *, include_training=True):
    with DECISIONS.open(encoding="utf8", newline="") as f:
        decisions = csv.DictReader(f, delimiter="\t")
        reviewed = [annotate(r, d) for r, d in zip(rows, decisions, strict=True)]
    summary = summarize(reviewed, eligible, include_training=include_training)
    return reviewed, {**summary, "full_test": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path.home() / "Downloads/evaluation_results.zip",
    )
    rows, summary = review(parser.parse_args().archive)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "reviewed_cases.jsonl").write_bytes(b"".join(map(json_bytes, rows)))
    (OUTPUT / "casebook.html").write_text(
        casebook(rows, summary, LABELS), encoding="utf8", newline="\n"
    )
    with (OUTPUT / "reviewed_cases.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = [
            "id",
            "reviewed_kind",
            "tp",
            "fp",
            "fn",
            "sentence",
            "gold",
            "scored",
            "observation",
            "hypothesis",
            "proposed_fix",
            "adjudication_question",
            "links",
            "suggested_kind",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    **{
                        k: json.dumps(row[k], ensure_ascii=False)
                        for k in ("gold", "scored")
                    },
                }
            )
    save_json(ROOT / "reports/error_analysis_counts.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
