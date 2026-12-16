"""Half-open offsets. Strict by default. Separate decoding and editing."""

TYPES = ("PER", "ORG", "LOC")
LABELS = ("O",) + tuple(f"{b}-{k}" for k in TYPES for b in "BI")


def violations(tags):
    prev = "O"
    bad = []
    for j, t in enumerate(tags):
        if t not in LABELS:
            raise ValueError(f"Unsupported label at {j}: {t!r}")
        if t.startswith("I-") and prev[2:] != t[2:]:
            bad.append(
                (
                    j,
                    "initial"
                    if j == 0
                    else "after_O"
                    if prev == "O"
                    else "type_switch",
                )
            )
        prev = t
    return bad


def repair(tags, bad):
    result = tags.copy()
    for j, _ in bad:
        result[j] = "B" + tags[j][1:]
    return result


def spans(words, tags, *, read_chunks=False):
    if len(words) != len(tags):
        raise ValueError("Word/tag length mismatch")
    if not all(isinstance(w, str) and w.strip() for w in words):
        raise ValueError("Empty/invalid token")
    if violations(tags) and not read_chunks:
        raise ValueError("Invalid BIO transition")
    result = []
    start = None
    kind = None
    for j, t in enumerate(tags + ["O"]):
        # An I continues a chunk only if it has the same active type.
        if kind and t == "I-" + kind:
            continue
        if kind:
            result.append(
                dict(start=start, end=j, type=kind, text=" ".join(words[start:j]))
            )
        start = j
        kind = t[2:] if t != "O" else None
    return result


def to_bio(n, items):
    tags = ["O"] * n
    last = 0
    for x in items:
        i, j, k = x["start"], x["end"], x["type"]
        if not last <= i < j <= n or k not in TYPES:
            raise ValueError("Invalid span")
        tags[i:j] = ["B-" + k] + ["I-" + k] * (j - i - 1)
        last = j
    return tags


def entities(items):
    return [dict(text=x["text"], type=x["type"]) for x in items]


def bio_to_json(words, tags):
    return {"entities": entities(spans(words, tags))}
