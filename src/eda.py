"""Population statistics on projected splits. No test label distribution."""

import hashlib
import re
from collections import Counter

import numpy as np
import orjson

from .bio_conversion import LABELS, TYPES, spans, violations
from .common import FILES, A, I, R, js, raw, save, sha, table, uid
from .leakage_detection import protected

ISSUES = "blank malformed invalid_utf8 non_object missing unexpected_fields null not_array nested bad_type empty empty_token mismatch unknown replacement".split()


def check(b):
    if not b.strip():
        return None, ["blank"]
    try:
        r = orjson.loads(b)
    except orjson.JSONDecodeError:
        try:
            b.decode()
        except UnicodeDecodeError:
            return None, ["invalid_utf8"]
        return None, ["malformed"]
    if not isinstance(r, dict):
        return None, ["non_object"]
    if not {"words", "ner"} <= r.keys():
        return None, ["missing"]
    w, t = r["words"], r["ner"]
    issues = [] if len(r) == 2 else ["unexpected_fields"]
    if w is None or t is None:
        return None, issues + ["null"]
    if not isinstance(w, list) or not isinstance(t, list):
        return None, issues + ["not_array"]
    if not w:
        issues.append("empty")
    if len(w) != len(t):
        issues.append("mismatch")
    for x in w + t:
        if type(x) != str:
            issues.append(
                "null" if x is None else "nested" if type(x) == list else "bad_type"
            )
    if any(type(x) == str and not x.strip() for x in w):
        issues.append("empty_token")
    if any(x not in LABELS for x in t):
        issues.append("unknown")
    if any(type(x) == str and "\ufffd" in x for x in w):
        issues.append("replacement")
    return (w, t), sorted(set(issues))


def inventory():
    results = []
    fail = []
    for split, p in FILES.items():
        counts = Counter()
        invalid = 0
        illegal = 0
        badrows = 0
        unknown = Counter()
        for i, b in raw(split, "schema"):
            data, flags = check(b)
            counts.update(flags)
            if flags:
                invalid += 1
                if flags != ["empty"] or split != "test":
                    fail.append(
                        dict(
                            id=uid(split, i),
                            issues=flags,
                            byte_sha256=hashlib.sha256(b).hexdigest(),
                        )
                    )
                if "unknown" in flags:
                    unknown.update(js(x) for x in data[1] if x not in LABELS)
            else:
                v = violations(data[1])
                illegal += len(v)
                badrows += bool(v)
        results.append(
            dict(
                split=split,
                file=p.name,
                bytes=p.stat().st_size,
                sha256=sha(p),
                encoding="UTF-8",
                format="JSON Lines",
                fields="words:list[str], ner:list[str]",
                lines=i,
                parsed=i
                - sum(counts[x] for x in ("blank", "malformed", "invalid_utf8")),
                valid=i - invalid,
                invalid=invalid,
                bio_invalid_rows=badrows,
                illegal_transitions=illegal,
                strict_valid=i - invalid - badrows,
                unknown_labels=js(unknown),
                **{k: counts[k] for k in ISSUES},
            )
        )
    table("dataset_inventory.csv", results)
    save(A / "quarantine.json", fail)
    if fail:
        raise ValueError(
            "Unexpected schema. Quarantined by source line. Inspect artifacts/quarantine.json before processing."
        )
    return results


def describe(x):
    return dict(
        n=len(x),
        min=int(x.min()),
        max=int(x.max()),
        mean=float(x.mean()),
        sd=float(x.std()),
        median=float(np.median(x)),
        **{
            "p" + str(p): float(np.percentile(x, p))
            for p in [25, 50, 75, 90, 95, 99, 99.9]
        },
    )


PATTERNS = {
    k: re.compile(v)
    for k, v in {
        "URL": r"(?i)https?\s*:\s*/|www\s*\.",
        "email": r"[\w.+-]+\s*@\s*[\w-]+\s*\.\s*[a-zA-Z]+",
        "HTML": r"</?\s*[a-zA-Z][^<>]{0,80}>",
        "control": r"[\x00-\x1f\x7f-\x9f]",
        "invisible": r"[\u200b-\u200f\u202a-\u202e\ufeff]",
        "replacement": r"�",
        "whitespace": r"\s{2,}|^\s|\s$",
        "repeat_char": r"(.)\1{4}",
        "repeat_phrase": r"(?:^| )(\S+ \S+) \1(?: |$)",
        "repeat_word": r"(?:^| )(\S+) \1(?: |$)",
        "split_dots": r"\. \. \.",
        "subword_marker": r"##\w|▁",
        "mojibake": r"Ã.|Â.|à¤|à¥",
    }.items()
}
DEV = re.compile("[\u0900-\u097f]")
LAT = re.compile("[a-zA-Z]")
DIG = re.compile(r"\d")
PUNCT = re.compile(r"[।॥!-/:-@\[-\x60{-~“”‘’–—…]")


def quality(q, text, w):
    d = len(DEV.findall(text))
    l = len(LAT.findall(text))
    n = len(text.replace(" ", ""))
    q["dev_chars"] += d
    q["latin_chars"] += l
    q["dev_rows"] += bool(d)
    q["latin_rows"] += bool(l)
    q["mixed_rows"] += bool(l and d)
    q["numeric_heavy"] += 2 * len(DIG.findall(text)) >= n
    q["punct_heavy"] += 2 * len(PUNCT.findall(text)) >= n
    q["internal_space"] += any(" " in x for x in w)
    for k, p in PATTERNS.items():
        q[k] += bool(p.search(text))


def combination(mask):
    return "+".join(k for j, k in enumerate(TYPES) if mask & (1 << j)) or "none"


def profile(split, exclude):
    from .common import rows

    tok = np.load(I / f"{split}_lengths.npy")
    # columns: words, code points, PER/ORG/LOC mentions, multiword mentions, orphan count
    features = np.zeros((len(tok), 7), dtype="int32")
    vocab = set()
    labels = Counter()
    trans = Counter()
    issues = Counter()
    q = Counter()
    stats = Counter()
    freq = {k: Counter() for k in TYPES}
    lengths = {k: Counter() for k in TYPES}
    extremes = {}
    combos = Counter()
    numbers = Counter()
    for i, w, t in rows(split, "profile"):
        text = " ".join(w)
        vocab.update(w)
        labels.update(t)
        trans.update(zip(t, t[1:]))
        quality(q, text, w)
        bad = violations(t)
        issues.update(z for j, z in bad)
        mentions = spans(w, t, read_chunks=True)
        count = [0, 0, 0]
        multi = 0
        seen = set()
        for x in mentions:
            k = x["type"]
            word = x["text"]
            size = x["end"] - x["start"]
            freq[k][word] += 1
            lengths[k][size] += 1
            count[TYPES.index(k)] += 1
            multi += size > 1
            if (k, word) in seen:
                stats["repeat_" + k] += 1
            seen.add((k, word))
        stats["repeated_in_sentence"] += len(seen) != len(mentions)
        stats["multi_same_type"] += max(count) > 1
        stats["adjacent_B"] += any(
            a != "O" and b.startswith("B") for a, b in zip(t, t[1:])
        )
        features[i - 1] = [len(w), len(text), *count, multi, len(bad)]
        combos[combination(sum(1 << j for j, v in enumerate(count) if v))] += 1
        numbers[len(mentions)] += 1
        if i not in exclude:
            for feature, value in [
                ("short", -len(w)),
                ("long", len(w)),
                ("largest_chat", int(tok[i - 1, 1])),
            ]:
                if feature not in extremes or extremes[feature]["value"] < value:
                    extremes[feature] = dict(
                        value=value,
                        id=uid(split, i),
                        sentence=text,
                        words=len(w),
                        formatted=int(tok[i - 1, 1]),
                        spans=js(mentions),
                    )
    assert i == len(tok)
    np.save(I / f"{split}_features.npy", features)
    # Negation is only used to find the minimum in the streaming maximum loop.
    extremes["short"]["value"] = extremes["short"]["words"]
    table(split + "_extremes.csv", [dict(measure=k, **v) for k, v in extremes.items()])
    table(
        split + "_transitions.csv",
        [dict(previous=a, **{b: trans[a, b] for b in LABELS}) for a in LABELS],
    )
    n = sum(labels.values())
    m = int(features[:, 2:5].sum())
    types = {}
    all_forms = set()
    for j, k in enumerate(TYPES):
        f = freq[k]
        all_forms.update(f)
        mx = sum(f.values())
        types[k] = dict(
            mentions=mx,
            share=mx / m,
            unique=len(f),
            tokens=labels["B-" + k] + labels["I-" + k],
            sentences=int((features[:, 2 + j] > 0).sum()),
            mean_words=sum(l * r for l, r in lengths[k].items()) / mx,
            max_words=max(lengths[k]),
            single=lengths[k][1],
            multi=mx - lengths[k][1],
            singleton_forms=sum(v == 1 for v in f.values()),
            repeated_in_sentence=stats["repeat_" + k],
            lengths=dict(lengths[k]),
            top=f.most_common(20),
            rare=[word for word, v in f.items() if v == 1][:20],
        )
    if split == "train":
        # Persist the observed types and counts for every surface for subsequent diagnostics.
        (I / "lexicon.json").write_bytes(orjson.dumps(freq))
    hist = {
        k: dict(Counter(map(int, x)))
        for k, x in [("words", features[:, 0]), ("chat", tok[:, 1])]
    }
    details = dict(
        rows=i,
        words=n,
        tokens=n,
        vocabulary=len(vocab),
        entities=m,
        unique_forms=len(all_forms),
        repeat_mentions=m - len(all_forms),
        positive=i - numbers[0],
        negative=numbers[0],
        mean_entities=m / i,
        entity_token_pct=100 * (1 - labels["O"] / n),
        O_pct=100 * labels["O"] / n,
        distinct_labels=len(labels),
        labels=labels,
        begin=sum(labels[x] for x in LABELS if x.startswith("B")),
        inside=sum(labels[x] for x in LABELS if x.startswith("I")),
        illegal=issues,
        invalid_rows=int((features[:, -1] > 0).sum()),
        quality=q,
        entity_types=types,
        combinations=combos,
        entities_per_sentence=numbers,
        **stats,
    )
    details["invalid_pct"] = 100 * details["invalid_rows"] / i
    details["lengths"] = {
        k: describe(x)
        for k, x in [
            ("words", features[:, 0]),
            ("characters", features[:, 1]),
            ("sentence_bpe", tok[:, 0]),
            ("chat", tok[:, 1]),
        ]
    }
    details["budget"] = {
        b: float(100 * np.mean(tok[:, 1] <= b)) for b in (256, 384, 512, 768, 1024)
    }
    details["subwords_per_word"] = float(tok[:, 0].sum() / n)
    assert details["begin"] + sum(issues.values()) == m
    save(I / f"{split}_hist.json", hist)
    save(R / f"{split}_eda.json", details)


def eda():
    h = protected()
    for split in ("validation", "train"):
        profile(split, h[split]["test"] | h[split]["near"])
