"""Shared disk interfaces. Run from the project root."""

import csv
import hashlib
from pathlib import Path

import orjson
import yaml
from tqdm import tqdm

D = Path("data/processed")
A = Path("artifacts")
R = Path("reports")
I = Path("data/intermediate")
E = Path("data/evaluation")
S = Path("data/sft")
H = Path("hf_dataset")
FILES = {
    "train": Path("hi_train.json"),
    "validation": Path("hi_val.json"),
    "test": Path("hi_test.json"),
}
INSTRUCTION = Path("configs/task_instruction.txt").read_text(encoding="utf8").strip()


def config(path="configs/data_config.yaml"):
    for d in [
        D,
        A,
        R,
        I,
        E,
        S,
        H / "data",
        Path(".cache"),
        Path("figures"),
        Path("notebooks"),
    ]:
        d.mkdir(exist_ok=True, parents=True)
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sources(c):
    hashes = {p.name: sha(p) for p in FILES.values()}
    if hashes != c["sources"]:
        raise ValueError(
            "Raw fingerprint changed. Re-audit this release before proceeding."
        )
    save(A / "raw_file_checksums.json", hashes)
    return hashes


def uid(split, i):
    return f"{split}_{i:06d}"


def save(path, x):
    path.write_bytes(
        orjson.dumps(x, option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS)
    )


def read(path):
    return orjson.loads(path.read_bytes())


def js(x):
    return orjson.dumps(x).decode()


def lines(path):
    with path.open("rb") as f:
        for b in f:
            yield orjson.loads(b)


def write_lines(path, rows):
    with path.open("wb") as f:
        for row in rows:
            f.write(orjson.dumps(row) + b"\n")


def table(name, rows, fields=None):
    rows = list(rows)
    with (R / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def csv_rows(name):
    with (R / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def raw(split, desc):
    p = FILES[split]
    with (
        p.open("rb") as f,
        tqdm(
            total=p.stat().st_size,
            desc=desc + " " + split,
            unit="B",
            unit_scale=True,
            mininterval=4,
        ) as bar,
    ):
        for i, b in enumerate(f, 1):
            bar.update(len(b))
            yield i, b


def rows(split, desc):
    for i, b in raw(split, desc):
        r = orjson.loads(b)
        yield i, r["words"], r["ner"]
