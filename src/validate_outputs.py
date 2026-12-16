"""Read exported files again. Fail on a single discrepancy."""

from collections import Counter
from itertools import batched
from pathlib import Path
from zipfile import ZipFile
import hashlib

import numpy as np
import orjson
import pyarrow.parquet as pq
from tqdm import tqdm

from .bio_conversion import entities, spans, to_bio, violations
from .common import (
    A,
    D,
    E,
    H,
    I,
    R,
    S,
    csv_rows,
    digest,
    lines,
    read,
    rows,
    save,
    sha,
    sources,
    table,
    uid,
)
from .eda import describe
from .leakage_detection import MODES, keyset
from .tokenizer_analysis import Counter as TokenCounter
from .tokenizer_analysis import messages


def parquet_rows(p):
    for b in pq.ParquetFile(p).iter_batches(batch_size=4096):
        yield from b.to_pylist()


def check_eval(split, reference):
    count = 0
    for x, y, r in zip(
        lines(E / f"{split}_inputs.jsonl"),
        lines(E / f"{split}_gold.jsonl"),
        reference,
        strict=True,
    ):
        assert x == dict(id=r["id"], sentence=r["sentence"])
        assert y == dict(id=r["id"], entities=r["entities"])
        count += 1
    return count


def original_test():
    for (i, w, t), raw in zip(
        rows("test", "order"), lines(E / "test_original_gold.jsonl"), strict=True
    ):
        id_ = uid("test", i)
        assert raw == dict(id=id_, words=w, ner=t)
        # Independent one-pass chunk reader. Never modify the source.
        out = []
        prev = "O"
        for word, label in zip(w, t, strict=True):
            if label != "O":
                if label.startswith("B") or prev[2:] != label[2:]:
                    out.append(dict(text=word, type=label[2:]))
                else:
                    out[-1]["text"] += " " + word
            prev = label
        yield dict(id=id_, sentence=" ".join(w), entities=out)


def compare_sft(name, prefix, audit, tc, c):
    all_lengths = []
    mentions = 0
    neg = 0
    repeat = 0
    lengths = np.load(
        I
        / ("validation_lengths.npy" if prefix == "validation" else "train_lengths.npy")
    )
    data = zip(
        lines(D / f"{name}.jsonl"), lines(S / f"{prefix}_messages.jsonl"), strict=True
    )
    for batch in batched(data, 512):
        chat = []
        expected = []
        for x, m in batch:
            id_ = x["id"]
            ref = audit[id_]
            items = ref["spans"]
            assert name in ref["sets"] and spans(ref["words"], ref["tags"]) == items
            assert to_bio(len(ref["words"]), items) == ref["tags"]
            assert x == dict(
                id=id_, sentence=" ".join(ref["words"]), entities=entities(items)
            )
            assert m == messages(x["sentence"], x["entities"])
            assert orjson.loads(m["messages"][2]["content"]) == {
                "entities": x["entities"]
            }
            assert all(v["text"] in x["sentence"] for v in items)
            chat.append(tc.render(m))
            expected.append(lengths[int(id_.split("_")[1]) - 1, 1])
            mentions += len(items)
            neg += not items
            repeat += len(items) - len({(z["text"], z["type"]) for z in items})
        actual = tc.lengths(chat)
        assert actual == expected and max(actual) <= c["context"]
        all_lengths.extend(actual)
    return dict(
        mentions=mentions,
        empty=neg,
        repeat_mentions=repeat,
        **describe(np.array(all_lengths)),
    )


def validate(c):
    sources(c)
    archive = Path("../hi_IndicNER_v1.0.zip")
    if not archive.exists():
        archive = Path("hi_IndicNER_v1.0.zip")
    if archive.exists():
        with ZipFile(archive) as source:
            for name, expected in c["sources"].items():
                with source.open(name) as blob:
                    assert hashlib.file_digest(blob, "sha256").hexdigest() == expected
        save(
            A / "archive.json",
            {"file": archive.name, "sha256": sha(archive), "members_match": True},
        )
    counts = {
        x.stem: sum(1 for _ in lines(x))
        for p in (D, E, S, A)
        for x in p.glob("*.jsonl")
    }
    inv = {r["split"]: r for r in csv_rows("dataset_inventory.csv")}
    assert check_eval("test", original_test()) == int(inv["test"]["lines"])
    assert (
        check_eval("validation", lines(D / "validation_clean.jsonl"))
        == counts["validation_clean"]
    )
    tc = TokenCounter(c)
    stats = {}
    for sp in ("train", "validation"):
        audit = {x["id"]: x for x in lines(A / f"{sp}_span_audit.jsonl")}
        for name, prefix in (
            [("train_main", "train"), ("train_ablation", "train_ablation")]
            if sp == "train"
            else [("validation_clean", "validation")]
        ):
            stats[name] = compare_sft(name, prefix, audit, tc, c)
    del audit
    for name in ("train_main", "validation_clean"):
        assert list(lines(D / f"{name}.jsonl")) == list(
            parquet_rows(D / f"{name}.parquet")
        )
    for sp, name in [("train", "train_main"), ("validation", "validation_subset")]:
        assert list(lines(D / f"{name}.jsonl")) == list(
            parquet_rows(H / f"data/{sp}.parquet")
        )
    assert counts["train_main"] == counts["train_ablation"] == c["train_size"]
    assert (
        counts["validation_subset"] == c["validation_size"]
        and counts["train_smoke"] == c["smoke_size"]
    )
    ledger = read(R / "cleaning_summary.json")
    pool = pq.ParquetFile(D / "train_pool.parquet").metadata.num_rows
    removed = Counter()
    fixed = Counter()
    tags = Counter()
    for r in parquet_rows(A / "repair_manifest.parquet"):
        assert (
            not violations(r["corrected"])
            and len(violations(r["original"])) == r["changed"]
        )
        fixed[r["split"]] += 1
        tags[r["split"]] += r["changed"]
    # A source line belongs to exactly one of the sample or removal manifest.
    # Recompute the text hash independently, including for eligible unsampled rows.
    skipped = iter(parquet_rows(A / "removal_manifest.parquet"))
    corrections = {r["id"]: r for r in parquet_rows(A / "repair_manifest.parquet")}
    for sp, filename in [("train", "train_main"), ("validation", "validation_subset")]:
        sample = {r["id"]: r for r in lines(D / f"{filename}.jsonl")}
        audit = {r["id"]: r for r in lines(A / f"{sp}_span_audit.jsonl")}
        for i, w, t in rows(sp, "reconcile manifest"):
            rid = uid(sp, i)
            sentence = " ".join(w)
            if rid in sample:
                assert sample.pop(rid)["sentence"] == sentence
            else:
                r = next(skipped)
                assert (
                    r["split"] == sp
                    and r["id"] == rid
                    and r["sha256"] == digest(sentence)
                )
                removed[sp, r["rule"]] += 1
            if rid in corrections:
                correction = corrections.pop(rid)
                assert t == correction["original"]
                t = correction["corrected"]
            if rid in audit:
                ref = audit.pop(rid)
                assert w == ref["words"] and t == ref["tags"]
        assert not audit and not sample
    assert next(skipped, None) is None and not corrections
    for sp, v in ledger.items():
        n = int(inv[sp]["lines"])
        for x in v["stages"]:
            assert n == x["before"] and n - removed[sp, x["stage"]] == x["remaining"]
            n = x["remaining"]
            if x["stage"] == "repair":
                assert fixed[sp] == x["repaired"] and tags[sp] == x["tags"]
            if x["stage"] == "pool":
                assert n == (pool if sp == "train" else counts["validation_clean"])
        assert n == counts["train_main" if sp == "train" else "validation_subset"]
    # Confirm selected content and IDs, including those in the nested subsets.
    manifest = {
        (r["dataset"], r["id"]): r["sha256"] for r in csv_rows("selected_ids.csv")
    }
    main = {r["id"]: r for r in lines(D / "train_main.jsonl")}
    val = {r["id"]: r for r in lines(D / "validation_clean.jsonl")}
    for path in sorted(D.glob("*.jsonl")):
        for x in lines(path):
            assert manifest.pop((path.stem, x["id"])) == digest(x["sentence"])
            if path.stem in ("train_smoke", "train_half"):
                assert main[x["id"]] == x
            if path.stem == "validation_subset":
                assert val[x["id"]] == x
    assert not manifest
    # The broadest equality subsumes the other three. Check all four independently.
    test = [r["sentence"] for r in lines(E / "test_inputs.jsonl")]
    vtexts = [r["sentence"] for r in val.values()]
    held = [
        tuple({keyset(s)[j] for s in group} for j in range(4))
        for group in [test, vtexts]
    ]
    after = []

    def check(name, stream, targets):
        hits = {target: [set() for _ in MODES] for target in targets}
        seen = set()
        n = 0
        for x in stream:
            n += 1
            ks = keyset(x["sentence"])
            if name == "train_pool" and x["id"] in main:
                assert main.pop(x["id"]) == x
            for target in targets:
                for j, k in enumerate(ks):
                    if k in held[int(target == "validation_clean")][j]:
                        hits[target][j].add(k)
            seen.add(ks[-1])
        if name == "train_pool":
            assert n == pool and not main
        else:
            assert n == counts[name]
        if name != "train_ablation":
            assert len(seen) == n
        for target, h in hits.items():
            for m, overlap in zip(MODES, h, strict=True):
                assert not overlap, (name, target, m)
                after.append(
                    dict(
                        mode=m,
                        left=name,
                        right=target,
                        unique=len(overlap),
                        left_rows=n,
                        right_rows=len(test if target == "test" else vtexts),
                        affected_left=0,
                        affected_right=0,
                    )
                )
        return n - len(seen) if seen else None

    for name in (
        "validation_clean",
        "validation_subset",
        "train_main",
        "train_ablation",
        "train_smoke",
        "train_half",
        "train_pool",
    ):
        stream = (
            lines(D / f"{name}.jsonl")
            if name != "train_pool"
            else tqdm(
                parquet_rows(D / "train_pool.parquet"),
                total=pool,
                desc="pool holds",
                mininterval=4,
            )
        )
        excess = check(
            name,
            stream,
            ["test"] if name.startswith("validation") else ["test", "validation_clean"],
        )
        if name in stats:
            stats[name]["format_excess"] = excess
    table("cross_split_overlap_after.csv", after)
    leak = read(R / "leakage_audit.json")
    leak["after"] = after
    save(R / "leakage_audit.json", leak)
    sources(c)
    qa = dict(
        jsonl_counts=counts,
        train_pool=pool,
        sft=stats,
        checks=len(after),
        raw_unchanged=True,
        split_guards=True,
        exact_order=True,
        archive_members_verified=archive.exists(),
        manifest_reconciled=True,
        unique_pool=True,
    )
    save(R / "validation_checks.json", qa)
    return qa
