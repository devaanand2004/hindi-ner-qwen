"""Recover only audited train/dev rows and create exact assistant supervision."""

import base64
import hashlib
import json
import unicodedata
import zipfile
import zlib
from itertools import accumulate

from tqdm.auto import tqdm


def positions(spec):
    # The notebook stores positive gaps between one-based source line numbers.
    block = zlib.decompress(base64.b64decode(spec["gaps"]))
    gaps = [int.from_bytes(block[i : i + 2], "little") for i in range(0, len(block), 2)]
    if len(block) != 2 * spec["rows"] or min(gaps) < 1:
        raise ValueError("Invalid row selection manifest")
    return set(accumulate(gaps))


def read_selected(archive, spec):
    from baseline.evaluation import json_bytes, read_chunks

    wanted = positions(spec)
    rows, digest = [], hashlib.sha256()
    source = {"train": "hi_train.json", "validation": "hi_val.json"}[spec["split"]]
    with zipfile.ZipFile(archive) as bundle, bundle.open(source) as stream:
        for n, line in enumerate(stream, 1):
            if n not in wanted:
                continue
            raw = json.loads(line)
            # Orphan I starts a mention of its own type, just like the audited BIO repair.
            row = {
                "id": f"{spec['split']}_{n:06d}",
                "sentence": " ".join(raw["words"]),
                "entities": read_chunks(raw["words"], raw["ner"]),
            }
            digest.update(json_bytes(row))
            rows.append(row)
    if len(rows) != spec["rows"] or digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Reconstructed {spec['filename']} does not match Part 2")
    print(f"{spec['filename']}  {len(rows):,} rows  SHA-256 verified")
    return rows


def format_key(text):
    compact = "".join(unicodedata.normalize("NFC", text).split())
    compact = compact.replace("\u200b", "").replace("\ufeff", "")
    base = compact.rstrip(".।!?")
    return base if len(base) >= 20 else compact


def recover(archive, specs, variant):
    from baseline.evaluation import ARCHIVE_SHA, sha256_file

    if variant not in ("main", "ablation") or sha256_file(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected variant or Hindi archive fingerprint")
    train = read_selected(archive, specs[variant])
    valid = read_selected(archive, specs["validation"])
    left, right = [{format_key(r["sentence"]) for r in rows} for rows in (train, valid)]
    if (
        left & right
        or len(right) != len(valid)
        or (variant == "main" and len(left) != len(train))
    ):
        raise ValueError("Unexpected split overlap or duplicate")
    return train, valid


def make_chat(row, instruction):
    from baseline.generation import task_turns

    answer = json.dumps(
        {"entities": row["entities"]}, ensure_ascii=False, separators=(",", ":")
    )
    return task_turns(row["sentence"], instruction) + [
        {"role": "assistant", "content": answer}
    ]


def encode_split(rows, tokenizer, instruction, spec, max_length):
    from baseline.evaluation import json_bytes

    examples, digest = [], hashlib.sha256()
    nfc_targets = 0
    for row in tqdm(rows, desc=spec["filename"], mininterval=2):
        chat = make_chat(row, instruction)
        digest.update(json_bytes({"messages": chat}))
        prompt = tokenizer.apply_chat_template(
            chat[:2], tokenize=True, add_generation_prompt=True
        )
        ids = tokenizer.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=False
        )
        if len(ids) > max_length or ids[: len(prompt)] != prompt:
            raise ValueError("Oversize chat or changed prompt boundary at " + row["id"])
        # Qwen ends the turn with <|im_end|> and a final newline. Supervise through EOS.
        start = len(prompt)
        if ids[-2] != tokenizer.eos_token_id or tokenizer.decode(ids[-1:]) != "\n":
            raise ValueError("Unexpected chat terminator")
        target = ids[start:-2]
        decoded = tokenizer.decode(target, clean_up_tokenization_spaces=False)
        # Verify bytes before encoding. Qwen applies NFC inside the pinned tokenizer.
        if not target or decoded != unicodedata.normalize("NFC", chat[2]["content"]):
            raise ValueError("Unexpected assistant tokenization at " + row["id"])
        nfc_targets += decoded != chat[2]["content"]
        examples.append({"ids": ids[:-1], "start": start, "count": len(target) + 1})

    # Also verify the canonical SFT stream, including repeated mentions and empty lists.
    if digest.hexdigest() != spec["chat_sha256"]:
        raise ValueError("SFT messages changed")
    stats = {
        "rows": len(examples),
        "chat_sha256": digest.hexdigest(),
        "nfc_changed_answers": nfc_targets,
        "nfc_changed_sentences": sum(
            unicodedata.normalize("NFC", r["sentence"]) != r["sentence"] for r in rows
        ),
        "full_chat_tokens": sum(len(x["ids"]) + 1 for x in examples),
        "longest_full_chat": max(len(x["ids"]) + 1 for x in examples),
        "answer_tokens_including_eos": sum(x["count"] for x in examples),
        "max_answer_tokens": max(x["count"] for x in examples),
        "empty_targets": sum(not row["entities"] for row in rows),
    }
    print(spec["filename"], stats)
    return examples, stats
