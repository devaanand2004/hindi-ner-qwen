"""Train-only diagnostics. No semantic candidate changes a label."""

import random
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from .bio_conversion import TYPES, spans, violations
from .common import I, R, csv_rows, js, read, rows, save, table, uid
from .leakage_detection import protected, strict

NAMES = [
    "missing",
    "wrong_type",
    "boundary",
    "illegal_BIO",
    "extra",
    "duplicate_conflict",
    "mismatch",
]
EDGE = {
    "में",
    "ने",
    "को",
    "से",
    "का",
    "की",
    "के",
    "पर",
    "और",
    "भी",
    "है",
    "थे",
    "था",
    "हैं",
    "किया",
    "कहा",
    "श्री",
    "श्रीमती",
    "डॉ",
    "श्रीमान",
    "जी",
    "सुश्री",
}


def edge(s):
    return s in EDGE or all(unicodedata.category(c).startswith("P") for c in s)


def record(kind, i, w, t, why):
    return dict(
        category=kind,
        split="train",
        id=uid("train", i),
        sentence=" ".join(w),
        evidence=why,
        words=js(w),
        labels=js(t),
        decoded_spans=js(spans(w, t, read_chunks=True)),
        review_status="unadjudicated",
    )


def lexicon(c):
    freq = read(I / "lexicon.json")
    high = {}
    disagree = []
    for k, f in freq.items():
        for s, n in f.items():
            if n < c["support"] // 3:
                continue
            counts = [freq[x].get(s, 0) for x in TYPES]
            if (
                counts.index(max(counts)) != TYPES.index(k)
                or sum(counts) < c["support"]
            ):
                continue
            if n / sum(counts) >= c["purity"]:
                high[s] = (k, n, sum(counts))
            if sum(counts) > n:
                disagree.append(
                    dict(
                        surface=s,
                        **dict(zip(TYPES, counts, strict=True)),
                        minority=sum(counts) - n,
                    )
                )
    table("type_disagreements.csv", sorted(disagree, key=lambda x: -x["minority"]))
    return high


def investigate(c):
    high = lexicon(c)
    single = {s: x for s, x in high.items() if " " not in s and len(s) >= 3}
    first = {s.split()[0] for s in high if len(s.split()) == 2}
    n = int(csv_rows("dataset_inventory.csv")[0]["lines"])
    excluded = protected()["train"]
    skip = excluded["test"] | excluded["near"]
    rng = random.Random(c["seed"])
    occurrences = Counter()
    for _, w, _ in rows("train", "token support"):
        occurrences.update(x for x in w if x in single)
    strong = {s for s in single if single[s][1] / occurrences[s] >= 0.90}
    focused = random.Random(c["seed"] + 1)
    # Take the first 100 eligible positions from a uniform random permutation prefix.
    order = random.Random(c["seed"]).sample(range(1, n + 1), 100 + len(skip))
    random_ids = set([i for i in order if i not in skip][:100])
    audit = []
    sample = defaultdict(list)
    hits = Counter()
    eligible = Counter()
    screens = {k: np.zeros(n, dtype=bool) for k in NAMES + ["high_coverage"]}

    def keep(kind, i, w, t, why):
        screens[kind][i - 1] = True
        hits[kind] += 1
        if i in skip:
            return
        eligible[kind] += 1
        j = (
            (focused if kind == "high_coverage" else rng).randrange(eligible[kind])
            if eligible[kind] > 32
            else len(sample[kind])
        )
        if j < 32:
            r = record(kind, i, w, t, why)
            if j == len(sample[kind]):
                sample[kind].append(r)
            else:
                sample[kind][j] = r

    for i, w, t in rows("train", "semantic screens"):
        if i in random_ids:
            audit.append(record("uniform", i, w, t, "random sample"))
        bad = violations(t)
        if bad:
            keep("illegal_BIO", i, w, t, js(bad))
        flags = {}
        for j, x in enumerate(w):
            if x in strong and t[j] == "O":
                if "high_coverage" not in flags:
                    flags["high_coverage"] = (
                        f"{x} is O at {j}, dominant standalone {single[x][1]} / {occurrences[x]} token occurrences"
                    )
            if x in single and t[j] == "O":
                flags["missing"] = (
                    f"{x} at {j} is O. Standalone type, count, total {single[x]}"
                )
            if x in first and j + 1 < len(w):
                pair = x + " " + w[j + 1]
                if pair in high:
                    left, right = t[j : j + 2]
                    if (left == "O") != (right == "O") or (
                        left != "O" and right.startswith("B")
                    ):
                        flags["boundary"] = (
                            f"{pair} at {j} split or partial. Joint evidence {high[pair]}"
                        )
        for item in spans(w, t, read_chunks=True):
            x = item["text"]
            a = item["start"]
            b = item["end"]
            if x in high and high[x][0] != item["type"]:
                flags["wrong_type"] = (
                    f"{x} observed as {item['type']}. Dominant evidence {high[x]}"
                )
            if edge(w[a]) or edge(w[b - 1]):
                flags["extra"] = f"Check edges of {x}"
        for kind, why in flags.items():
            keep(kind, i, w, t, why)
    # All versions of the two NFC conflict groups plus a sample of broader matched groups.
    versions = defaultdict(list)
    for r in read(I / "conflicts.json"):
        if r["split"] == "train" and r["i"] not in skip:
            versions[r["group"]].append(r)
    groups = sorted(
        versions,
        key=lambda g: len({strict(" ".join(z["words"])) for z in versions[g]}) != 1,
    )
    for g in groups[:12]:
        for r in versions[g]:
            sample["duplicate_conflict"].append(
                record(
                    "duplicate_conflict",
                    r["i"],
                    r["words"],
                    r["labels"],
                    f"group {g} {r['kinds']}",
                )
            )
    inv = csv_rows("dataset_inventory.csv")[0]
    hits["mismatch"] = int(inv["mismatch"])
    hits["duplicate_conflict"] = len(excluded["conflict"])
    screens["duplicate_conflict"][
        np.array(sorted(excluded["conflict"]), dtype=int) - 1
    ] = True
    for k, mask in screens.items():
        assert mask.sum() == hits[k]
    np.savez_compressed(I / "screens.npz", **screens)
    assert hits["illegal_BIO"] == int(inv["bio_invalid_rows"])
    summary = []
    for name in NAMES:
        exact = name in ("illegal_BIO", "mismatch")
        summary.append(
            dict(
                category=name,
                rows=hits[name],
                denominator=n,
                pct=100 * hits[name] / n,
                confirmed_structural=hits[name] if exact else "",
                basis="structural"
                if exact
                else "format-key disagreement"
                if name == "duplicate_conflict"
                else "candidate only",
                review_rows=len(sample[name]),
            )
        )
    table("label_noise_summary.csv", summary)
    table("random_audit_sample.csv", audit)
    table("manual_review_candidates.csv", [x for k in NAMES for x in sample[k]])
    if sample["high_coverage"]:
        table("focused_review.csv", sample["high_coverage"])
    table("label_noise_examples.csv", [x for k in NAMES for x in sample[k][:6]])
    save(
        R / "screen_details.json",
        dict(
            high_support_forms=len(high),
            single_forms=len(single),
            high_coverage_forms=len(strong),
            high_coverage_rows=hits["high_coverage"],
            excluded_from_review=len(skip),
        ),
    )
