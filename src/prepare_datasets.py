"""Materialize a streaming pool, paired experimental samples and isolated gold."""

from collections import Counter
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .bio_conversion import entities, repair, spans, to_bio, violations
from .common import (
    A,
    D,
    E,
    H,
    I,
    R,
    S,
    digest,
    js,
    read,
    rows,
    save,
    table,
    uid,
    write_lines,
)
from .leakage_detection import protected
from .sampling import RULES, describe_set, select
from .tokenizer_analysis import messages

STR = pa.string()
PRIMARY = pa.schema(
    [
        ("id", STR),
        ("sentence", STR),
        ("entities", pa.list_(pa.struct([("text", STR), ("type", STR)]))),
    ]
)
REMOVE = pa.schema(
    [(k, STR) for k in ("split", "id", "sha256", "stage", "rule", "reason")]
)


def parquet(path, records):
    pq.write_table(
        pa.Table.from_pylist(records, schema=PRIMARY), path, compression="zstd"
    )


class Batch:
    def __init__(self, stack, path, schema):
        self.file = stack.enter_context(
            pq.ParquetWriter(path, schema, compression="zstd")
        )
        self.schema = schema
        self.buffer = []

    def add(self, x):
        self.buffer.append(x)
        if len(self.buffer) == 8192:
            self.flush()

    def flush(self):
        if self.buffer:
            self.file.write_table(pa.Table.from_pylist(self.buffer, schema=self.schema))
        self.buffer.clear()


def interfaces(split, records):
    write_lines(
        E / f"{split}_inputs.jsonl",
        ({"id": x["id"], "sentence": x["sentence"]} for x in records),
    )
    write_lines(
        E / f"{split}_gold.jsonl",
        ({"id": x["id"], "entities": x["entities"]} for x in records),
    )


def test_files():
    records = []
    exceptions = []
    lossless = []
    for i, w, t in rows("test", "protected readout"):
        bad = violations(t)
        id_ = uid("test", i)
        if not w or bad:
            exceptions.append(dict(id=id_, issue="empty arrays" if not w else js(bad)))
        lossless.append(dict(id=id_, words=w, ner=t))
        # Never call repair on this path. Interpret boundaries directly on the original sequence.
        items = spans(w, t, read_chunks=True)
        records.append(dict(id=id_, sentence=" ".join(w), entities=entities(items)))
    interfaces("test", records)
    write_lines(E / "test_original_gold.jsonl", lossless)
    save(
        R / "test_integrity.json",
        dict(
            rows=len(records),
            exceptions=exceptions,
            removed=0,
            repaired=0,
            policy="Empty arrays map to empty input and list. I after O, at start or across types opens a chunk. Raw arrays preserved separately. Confirm scorer convention.",
        ),
    )


def build(c):
    h = protected()
    clean = {}
    dist = []
    fixed = []
    selected = []
    shared = {}
    with ExitStack() as stack:
        removals = Batch(stack, A / "removal_manifest.parquet", REMOVE)
        full = Batch(stack, D / "train_pool.parquet", PRIMARY)
        for sp in h:
            sets, reasons, repairs, clean[sp], f, lens = select(c, sp, h[sp])
            train = sp == "train"
            names = (
                {
                    "selected": "train_main",
                    "ablation": "train_ablation",
                    "smoke": "train_smoke",
                    "half": "train_half",
                }
                if train
                else {"pool": "validation_clean", "selected": "validation_subset"}
            )
            masks = {}
            for k, indices in sets.items():
                mask = np.zeros(len(f), bool)
                mask[indices] = True
                masks[k] = mask
            if train:
                # Diagnose residual flags only after freezing all selections.
                with np.load(I / "screens.npz") as screens:
                    residual = []
                    for category, mask in screens.items():
                        residual.append(
                            dict(
                                category=category,
                                **{k: int(mask[idx].sum()) for k, idx in sets.items()},
                            )
                        )
                    table("screen_retention.csv", residual)
                diff = np.setdiff1d(sets["ablation"], sets["selected"])
                shared = dict(
                    common=len(sets["selected"]) - len(diff),
                    only_each=len(diff),
                    added_in_A=dict(Counter(list(RULES)[v] for v in reasons[diff])),
                )
            outputs = {k: [] for k in names}
            forms = {k: set() for k in sets if k != "original"}
            original = read(R / f"{sp}_eda.json")["unique_forms"]
            audit = []
            stages = list(RULES)
            for i, w, t in rows(sp, "export"):
                j = i - 1
                id_ = uid(sp, i)
                s = " ".join(w)
                checksum = digest(s)
                if reasons[j]:
                    stage = stages[reasons[j]]
                    removals.add(
                        dict(
                            split=sp,
                            id=id_,
                            sha256=checksum,
                            stage="sampling" if stage == "sample" else "filter",
                            rule=stage,
                            reason=RULES[stage],
                        )
                    )
                if repairs[j]:
                    bad = violations(t)
                    corrected = repair(t, bad)
                    assert not violations(corrected)
                    fixed.append(
                        dict(
                            split=sp,
                            id=id_,
                            original=t,
                            corrected=corrected,
                            reason=js(bad),
                            changed=len(bad),
                            in_pool=bool(masks["pool"][j]),
                            in_sample=bool(masks["selected"][j]),
                        )
                    )
                    t = corrected
                if not (masks["pool"][j] or train and masks["minimal"][j]):
                    continue
                items = spans(w, t)
                assert to_bio(len(w), items) == t and len(items) == sum(
                    x.startswith("B") for x in t
                )
                targets = entities(items)
                record = dict(id=id_, sentence=s, entities=targets)
                texts = [x["text"] for x in items]
                assert all(x in s for x in texts)
                for k, v in forms.items():
                    if masks[k][j]:
                        v.update(texts)
                if train and masks["pool"][j]:
                    full.add(record)
                membership = []
                for k, name in names.items():
                    if masks[k][j]:
                        outputs[k].append(record)
                        membership.append(name)
                        selected.append(
                            dict(
                                dataset=name,
                                id=id_,
                                sha256=checksum,
                                words=len(w),
                                sentence_tokens=int(lens[j, 0]),
                                chat_tokens=int(lens[j, 1]),
                            )
                        )
                if membership:
                    audit.append(
                        dict(id=id_, sets=membership, words=w, tags=t, spans=items)
                    )
            write_lines(A / f"{sp}_span_audit.jsonl", audit)
            for k, name in names.items():
                rec = outputs[k]
                assert len(rec) == len(sets[k])
                write_lines(D / f"{name}.jsonl", rec)
                if name in ("train_main", "validation_clean"):
                    parquet(D / f"{name}.parquet", rec)
                if name in ("train_main", "train_ablation", "validation_clean"):
                    prefix = {
                        "train_main": "train",
                        "train_ablation": "train_ablation",
                        "validation_clean": "validation",
                    }[name]
                    write_lines(
                        S / f"{prefix}_messages.jsonl",
                        (messages(x["sentence"], x["entities"]) for x in rec),
                    )
                if name == "validation_clean":
                    interfaces("validation", rec)
            parquet(H / "data" / f"{sp}.parquet", outputs["selected"])
            for k, v in sets.items():
                dist.append(
                    describe_set(
                        sp + "_" + k,
                        v,
                        f,
                        lens,
                        len(forms[k]) if k != "original" else original,
                        original,
                    )
                )
            del forms
        full.flush()
        removals.flush()
    pq.write_table(
        pa.Table.from_pylist(fixed), A / "repair_manifest.parquet", compression="zstd"
    )
    table("selected_ids.csv", selected)
    table("distributions.csv", dist)
    table(
        "ablation_distribution_comparison.csv",
        [x for x in dist if x["dataset"] in ("train_ablation", "train_selected")],
    )
    save(R / "cleaning_summary.json", clean)
    save(R / "ablation.json", shared)
    test_files()
