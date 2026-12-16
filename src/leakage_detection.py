"""Text-only holds. Compare actual strings, including inside Python hash tables."""

import unicodedata
from collections import Counter, defaultdict
from itertools import combinations

from .bio_conversion import spans
from .common import I, R, read, rows, save, table

SPLITS = ("train", "validation", "test")
MODES = ("raw", "nfc", "compact", "format")
PAIRS = list(combinations(SPLITS, 2)) + [SPLITS]


def strict(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def compact(s):
    return "".join(strict(s).split()).replace("\u200b", "").replace("\ufeff", "")


def formats(k):
    # Only fold a small terminal set on longer strings. Preserve internal punctuation.
    base = k.rstrip(".।!?")
    return base if len(base) >= 20 else k


def keyset(s):
    k = compact(s)
    return (s, strict(s), k, formats(k))


def key(s):
    return formats(compact(s))


def signature(w, a):
    # Token boundaries may differ. Compare typed spans in a whitespace-free NFC coordinate system.
    offsets = [0]
    for word in w:
        offsets.append(offsets[-1] + len(compact(word)))
    return tuple(
        (offsets[x["start"]], offsets[x["end"]], x["type"])
        for x in spans(w, a, read_chunks=True)
    )


def conflicts(first, second):
    labels = set()
    for a, b in ((first, second), (second, first)):
        for l, r, t in a:
            if (l, r, t) in b:
                continue
            if any((l, r) == (i, j) for i, j, _ in b):
                labels.add("type")
            elif any(max(l, i) < min(r, j) for i, j, _ in b):
                labels.add("boundary")
            else:
                labels.add("missing")
    return sorted(labels)


def near_index(k):
    # Two disjoint blocks guarantee retrieval for one substitution at fixed length.
    n = len(k)
    return ((n, 0, k[: n // 2]), (n, 1, k[n // 2 :]))


def detect():
    seen = {}
    repeat = set()
    counts = Counter()
    index = defaultdict(set)
    near = defaultdict(set)
    for sp in reversed(SPLITS):
        for i, w, _ in rows(sp, "identity"):
            counts[sp] += 1
            k = key(" ".join(w))
            if len(k) >= 30:
                a, b = near_index(k)
                if sp == "test":
                    index[a].add(k)
                    index[b].add(k)
                else:
                    for ref in index.get(a, set()) | index.get(b, set()):
                        if (
                            k != ref
                            and sum(x != y for x, y in zip(k, ref, strict=True)) == 1
                        ):
                            near[sp].add(i)
                            break
            item = (sp, i)
            other = seen.setdefault(k, item)
            if other != item:
                repeat.update((other, item))
    del seen
    groups = [defaultdict(lambda: defaultdict(list)) for m in MODES]
    info = {}
    for sp in SPLITS:
        for i, w, t in rows(sp, "resolve groups"):
            if (sp, i) not in repeat:
                continue
            for g, k in zip(groups, keyset(" ".join(w)), strict=True):
                g[k][sp].append(i)
            if sp != "test":
                info[sp, i] = (w, t, signature(w, t))
    holds = {
        sp: {
            x: set()
            for x in ("test", "validation", "conflict", "duplicate", "format_duplicate")
        }
        for sp in SPLITS[:-1]
    }
    within = []
    before = []
    examples = []
    for mode, g in zip(MODES, groups, strict=True):
        for sp in SPLITS:
            d = Counter()
            peak = 1
            for members in g.values():
                ids = members.get(sp, [])
                if len(ids) < 2:
                    continue
                peak = max(peak, len(ids))
                d["groups"] += 1
                d["rows"] += len(ids)
                if sp == "test":
                    continue
                variants = {}
                for i in ids:
                    variants.setdefault(info[sp, i][2], i)
                w0, t0, _ = info[sp, ids[0]]
                same_words = all(info[sp, i][0] == w0 for i in ids)
                d["tokenization_or_spelling_diff"] += not same_words
                d["identical_arrays"] += same_words and all(
                    info[sp, i][1] == t0 for i in ids
                )
                if len(variants) > 1:
                    d["conflict_groups"] += 1
                    d["conflict_rows"] += len(ids)
                    kinds = sorted(
                        set(
                            k
                            for a, b in combinations(variants, 2)
                            for k in conflicts(a, b)
                        )
                    )
                    for k in kinds:
                        d[k] += 1
                    if mode == "format":
                        holds[sp]["conflict"].update(ids)
                    if mode == "format" and "test" not in members:
                        for sig, i in variants.items():
                            w, t, _ = info[sp, i]
                            examples.append(
                                dict(
                                    split=sp,
                                    i=i,
                                    group=ids[0],
                                    kinds=kinds,
                                    words=w,
                                    labels=t,
                                )
                            )
                elif mode == "format":
                    for i in ids[1:]:
                        name = (
                            "duplicate" if info[sp, i][0] == w0 else "format_duplicate"
                        )
                        holds[sp][name].add(i)
            excess = d["rows"] - d["groups"]
            rec = dict(
                mode=mode,
                split=sp,
                total=counts[sp],
                unique=counts[sp] - excess,
                groups=d["groups"],
                rows=d["rows"],
                excess=excess,
                max_repeat=peak,
            )
            for k in [
                "identical_arrays",
                "tokenization_or_spelling_diff",
                "conflict_groups",
                "conflict_rows",
                "type",
                "boundary",
                "missing",
            ]:
                rec[k] = d[k] if sp != "test" else ""
            rec["equivalent_groups"] = (
                d["groups"] - d["conflict_groups"] if sp != "test" else ""
            )
            within.append(rec)
        for pair in PAIRS:
            hit = [m for m in g.values() if all(p in m for p in pair)]
            rec = dict(mode=mode, pair="+".join(pair), unique=len(hit))
            for sp in SPLITS:
                ids = [i for m in hit for i in m[sp]] if sp in pair else []
                rec[sp] = len(ids) if sp in pair else ""
                rec[sp + "_pct"] = 100 * len(ids) / counts[sp] if sp in pair else ""
                if mode == "format" and len(pair) == 2 and sp == pair[0]:
                    holds[sp][pair[1]].update(ids)
            rec["remove_left"] = (
                sum(
                    len(m[pair[0]])
                    for m in hit
                    if pair != ("train", "validation") or "test" not in m
                )
                if len(pair) == 2
                else ""
            )
            before.append(rec)
        matrix(mode, within, before)
    table("within_split_duplicates.csv", within)
    table("cross_split_overlap_before.csv", before)
    save(I / "conflicts.json", examples)
    for s in holds:
        holds[s]["near"] = near[s]
    save(
        I / "holds.json",
        {s: {k: sorted(v) for k, v in r.items()} for s, r in holds.items()},
    )
    save(
        R / "leakage_audit.json",
        dict(
            before=before,
            within=within,
            one_substitution_rows={s: len(near[s]) for s in SPLITS[:2]},
        ),
    )


def matrix(mode, within, before):
    out = []
    for s in SPLITS:
        r = {"split": s}
        for t in SPLITS:
            if s == t:
                r[t] = next(
                    d["unique"] for d in within if d["mode"] == mode and d["split"] == s
                )
            else:
                r[t] = next(
                    d["unique"]
                    for d in before
                    if d["mode"] == mode and set(d["pair"].split("+")) == {s, t}
                )
        out.append(r)
    table("matrix_" + mode + ".csv", out)


def protected():
    return {
        s: {k: set(v) for k, v in r.items()} for s, r in read(I / "holds.json").items()
    }
