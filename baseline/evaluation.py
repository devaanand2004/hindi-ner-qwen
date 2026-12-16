"""Reconstruct the audited evaluation streams from the pinned public release."""

import hashlib
import json
import zipfile
from pathlib import Path

DATASET_REVISION = "9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc"
ARCHIVE_SHA = "051cd8313d55204a84c2e5535147438a8314867c6a772cb45d9f64cb5768fe32"
TEST_SHA = "346755991b6835677606586cac7040c86b440b9be02602dbe8d812ae9b8728b0"
EXPECTED = {
    "test_inputs.jsonl": "f8f5957483a00f56cc01f757e6508d2eb26cb3fc20724041f2d32ef3b5d80325",
    "test_gold.jsonl": "36b33476f20b46d1f22eb57afb466ba90d21f72bca23fe24eb79c768084c0d90",
}
N_TEST = 867


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def json_bytes(obj):
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def read_chunks(words, tags):
    # Direct, lossless readout of the protected labels. No edits to the arrays.
    out = []
    prev = "O"
    for w, t in zip(words, tags, strict=True):
        if t != "O":
            if t.startswith("B-") or prev[2:] != t[2:]:
                out.append({"text": w, "type": t[2:]})
            else:
                out[-1]["text"] += " " + w
        prev = t
    return out


def reconstruct(path, name):
    if sha256_file(path) != ARCHIVE_SHA:
        raise ValueError(
            "Unexpected AI4Bharat archive hash. Refusing to change the evaluation set."
        )
    with zipfile.ZipFile(path) as z:
        data = z.read("hi_test.json")
    if hashlib.sha256(data).hexdigest() != TEST_SHA:
        raise ValueError("Wrong source test file")
    result = bytearray()
    for i, b in enumerate(data.splitlines(), 1):
        raw = json.loads(b)
        item = {"id": f"test_{i:06d}"}
        if name == "test_inputs.jsonl":
            item["sentence"] = " ".join(raw["words"])
        else:
            item["entities"] = read_chunks(raw["words"], raw["ner"])
        result.extend(json_bytes(item))
    return bytes(result)


def download_public(repo, filename, revision, repo_type="model"):
    """Use public files only. Retry transient Hub or CDN errors without changing the revision."""
    import time

    from huggingface_hub import hf_hub_download

    for attempt in range(3):
        try:
            return Path(
                hf_hub_download(
                    repo, filename, repo_type=repo_type, revision=revision, token=False
                )
            )
        except (OSError, RuntimeError) as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Could not retrieve {filename}. Check Kaggle Internet access and retry this cell."
                ) from exc
            print(f"Retrying {filename} after {type(exc).__name__}")
            time.sleep(2 ** (attempt + 1))


def download_test_archive():
    return download_public(
        "ai4bharat/naamapadam", "data/hi_IndicNER_v1.0.zip", DATASET_REVISION, "dataset"
    )


def load_split(path, name):
    if name not in EXPECTED:
        raise ValueError("Only protected test files are supported")
    data = reconstruct(path, name)
    if hashlib.sha256(data).hexdigest() != EXPECTED[name]:
        raise ValueError(
            f"{name} differs from the audited export. Stop and check the source."
        )
    rows = [json.loads(b) for b in data.splitlines()]
    if len(rows) != N_TEST:
        raise ValueError("Missing evaluation positions")
    key = "sentence" if name == "test_inputs.jsonl" else "entities"
    for i, row in enumerate(rows, 1):
        if set(row) != {"id", key} or row["id"] != f"test_{i:06d}":
            raise ValueError(f"Unexpected fields or ordering at row {i}")
    return rows
