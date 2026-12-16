"""Create text-free, ordered annotation tables for the public Hindi NER sample."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.bio_conversion import entities, repair, spans, violations

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/hf_annotations"
FILES = {
    "train": ("hi_train.json", "train_main.jsonl", 10000),
    "validation": ("hi_val.json", "validation_subset.jsonl", 1000),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(split, out):
    source, target, size = FILES[split]
    frozen = json.loads((ROOT / "results/training/run.json").read_bytes())[split]
    data = (ROOT / "data/processed" / target).read_bytes()
    if sha(data) != frozen["sha256"]:
        raise ValueError(f"Wrong experiment file for {split}")
    labels = {r["id"]: r for r in map(json.loads, data.splitlines())}
    if len(labels) != size:
        raise ValueError("The selection has repeated or missing IDs")
    rows = []
    counts = Counter()
    with (ROOT / source).open("rb") as src:
        for n, line in enumerate(src, 1):
            key = f"{split}_{n:06d}"
            if key not in labels:
                continue
            example = json.loads(line)
            words, tags = example["words"], example["ner"]
            bad = violations(tags)
            cleaned = spans(words, repair(tags, bad))
            expected = {
                "id": key,
                "sentence": " ".join(words),
                "entities": entities(cleaned),
            }
            if expected != labels[key]:
                raise ValueError(f"Span readback differs at {key}")
            annotation = [{k: e[k] for k in ("start", "end", "type")} for e in cleaned]
            rows.append({"id": key, "n_tokens": len(words), "spans": annotation})
            counts.update(e["type"] for e in annotation)
            counts.update(
                negative=int(not annotation),
                repairs=len(bad),
                fixed_rows=int(bool(bad)),
            )
    if [r["id"] for r in rows] != list(labels):
        raise ValueError("Source order changed")
    encoded = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    data = encoded.encode("ascii")
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{split}.jsonl").write_bytes(data)
    print(split, len(rows), dict(counts), sha(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    destination = parser.parse_args().out
    for split in FILES:
        build(split, destination)
