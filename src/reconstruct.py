"""Restore the two exact QLoRA inputs from public annotations and the Hindi source ZIP."""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

HUB = "https://huggingface.co/datasets/Deva03/naamapadam-hi-ner-cleaned/resolve/main"
ZIP_SHA = "051cd8313d55204a84c2e5535147438a8314867c6a772cb45d9f64cb5768fe32"
SPLITS = {
    "train": (
        "hi_train.json",
        "train_main.jsonl",
        10000,
        "daa477c206875a41facc948b3643d20584e927a36b771ccedb63cc26dde40dff",
        "ede1c895e7fe3dd1e67cdbc825361185df9e15baf421656ec335f904543d2304",
    ),
    "validation": (
        "hi_val.json",
        "validation_subset.jsonl",
        1000,
        "48e683153a4a5ea2db12cdbd75d916d1883ed9dd0fbf8789eb954960bc2c1c0a",
        "da7de8b5b31eb0a0dd7a38c20abaeeea65715cb85e76603f2502097a886dbc30",
    ),
}


def verified(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    return data


def read_rows(split, directory):
    name = f"{split}.jsonl"
    if directory is None:
        with urllib.request.urlopen(f"{HUB}/{name}", timeout=60) as response:
            payload = response.read()
    else:
        payload = (directory / name).read_bytes()
    rows = verified(payload.replace(b"\r\n", b"\n"), SPLITS[split][3], name)
    records = {item["id"]: item for item in map(json.loads, rows.splitlines())}
    if len(records) != SPLITS[split][2]:
        raise ValueError(f"Missing or duplicate IDs in {name}")
    return records


def restore(archive, split, directory):
    member, output, count, _, expected = SPLITS[split]
    rows = read_rows(split, directory)
    lines = []
    with archive.open(member) as stream:
        for index, line in enumerate(stream, 1):
            key = f"{split}_{index:06d}"
            if key not in rows:
                continue
            words = json.loads(line)["words"]
            label = rows.pop(key)
            if len(words) != label["n_tokens"]:
                raise ValueError(f"Token count changed for {key}")
            entities = []
            last = 0
            for span in label["spans"]:
                i, j, kind = span["start"], span["end"], span["type"]
                if not last <= i < j <= len(words) or kind not in ("PER", "ORG", "LOC"):
                    raise ValueError(f"Invalid span for {key}")
                entities.append({"text": " ".join(words[i:j]), "type": kind})
                last = j
            item = {"id": key, "sentence": " ".join(words), "entities": entities}
            lines.append(
                json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            if not rows:
                break
    if rows or len(lines) != count:
        raise ValueError(f"Source rows missing from {member}")
    return output, verified("".join(lines).encode("utf8"), expected, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, required=True, help="hi_IndicNER_v1.0.zip"
    )
    parser.add_argument("--out", type=Path, default=Path("restored"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--annotations", type=Path, default=Path(__file__).resolve().parent
    )
    group.add_argument(
        "--from-hub", action="store_true", help="Fetch just the two JSONL files"
    )
    args = parser.parse_args()
    directory = None if args.from_hub else args.annotations
    with args.archive.open("rb") as f:
        checksum = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(block)
        if checksum.hexdigest() != ZIP_SHA:
            raise ValueError("Use the pinned original Hindi ZIP, with no repacking")
        f.seek(0)
        with zipfile.ZipFile(f) as archive:
            outputs = [restore(archive, split, directory) for split in SPLITS]
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, data in outputs:
        path = args.out / filename
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to replace a different file at {path}")
        if not path.exists():
            with path.open("xb") as target:
                target.write(data)
        print(
            path,
            len(data.splitlines()),
            "rows verified",
            hashlib.sha256(data).hexdigest(),
        )


if __name__ == "__main__":
    main()
