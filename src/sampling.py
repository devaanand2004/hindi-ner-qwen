"""Sample by stable per-position ranks. All stored positions here are zero-based."""

import numpy as np

from .common import I, csv_rows, table
from .eda import combination

RULES = {
    "original": "All physical source records",
    "malformed": "Invalid UTF-8, JSON or blank line",
    "empty": "Empty sequence",
    "schema": "Missing, nested, null or invalid fields or tokens",
    "mismatch": "No safe token alignment",
    "unknown": "Unrecognized label",
    "test": "Test identity including formatting variants",
    "near": "Precautionary one-substitution hold against test",
    "validation": "Protect original validation identities after test priority",
    "repair": "Start new chunk at orphan I, preserving type",
    "bio_exclude": "Still invalid after deterministic repair",
    "conflict": "Exclude entire group with competing span targets",
    "duplicate": "Redundant copy with identical tokens and equivalent spans",
    "format_duplicate": "Equivalent spans under formatting key, retain earliest",
    "semantic": "Review only, retain uncertain cases and all-O",
    "budget": "Full conversation exceeds configured context",
    "pool": "Eligible before sampling",
    "sample": "Outside selected subset, remains in full pool",
}


def ranks(n, seed):
    return np.random.Generator(np.random.PCG64(seed)).bit_generator.random_raw(n)


def allocate(strata, ids, size):
    counts = np.bincount(strata[ids], minlength=24)
    if len(ids) < size:
        raise ValueError("Insufficient eligible records")
    quotas = counts * size // len(ids)
    order = np.argsort(-(counts * size % len(ids)), kind="stable")
    quotas[order[: size - int(quotas.sum())]] += 1
    return quotas


def sample(ids, strata, rank, quotas):
    result = []
    for j, n in enumerate(quotas):
        group = ids[strata[ids] == j]
        assert len(group) >= n
        result.append(group[np.argsort(rank[group], kind="stable")[:n]])
    return np.sort(np.concatenate(result))


def select(c, sp, h):
    f = np.load(I / f"{sp}_features.npy")
    lens = np.load(I / f"{sp}_lengths.npy")
    n = len(f)
    assert n == len(lens)
    inv = next(r for r in csv_rows("dataset_inventory.csv") if r["split"] == sp)
    assert int(inv["valid"]) == int(inv["lines"]) == n
    strata = ((f[:, 2:5] > 0) @ np.array([1, 2, 4])) * 3 + np.searchsorted(
        [c["short_max"], c["medium_max"]], f[:, 0]
    )
    rank = ranks(n, c["seed"])
    size = c["train_size"] if sp == "train" else c["validation_size"]
    reasons = np.zeros(n, dtype=np.uint8)
    ledger = []
    independent = {}

    def step(name, flag=False, repairs=0, tags=0):
        before = int(n - np.count_nonzero(reasons))
        independent[name] = int(np.count_nonzero(flag))
        reasons[(reasons == 0) & flag] = list(RULES).index(name)
        after = int(n - np.count_nonzero(reasons))
        ledger.append(
            dict(
                stage=name,
                before=before,
                removed=before - after,
                repaired=int(repairs),
                tags=int(tags),
                remaining=after,
                pct_removed=100 * (before - after) / before,
                retained_pct=100 * after / n,
                cumulative_pct=100 * (n - after) / n,
                reason=RULES[name],
            )
        )

    for k in ("original", "malformed", "empty", "schema", "mismatch", "unknown"):
        step(k)
    for k in ("test", "near", "validation"):
        if k == "validation" and sp != "train":
            continue
        mask = np.zeros(n, bool)
        mask[np.array(sorted(h[k]), int) - 1] = True
        step(k, mask)
    repair_mask = (reasons == 0) & (f[:, 6] > 0)
    step("repair", repairs=repair_mask.sum(), tags=f[repair_mask, 6].sum())
    independent["repair"] = int((f[:, 6] > 0).sum())
    step("bio_exclude")
    over = lens[:, 1] > c["context"]
    minimal = np.flatnonzero((reasons == 0) & ~over)
    for k in ("conflict", "duplicate", "format_duplicate"):
        mask = np.zeros(n, bool)
        mask[np.array(sorted(h[k]), int) - 1] = True
        step(k, mask)
    step("semantic")
    step("budget", over)
    step("pool")
    pool = np.flatnonzero(reasons == 0)
    quotas = allocate(strata, pool, size)
    selected = sample(pool, strata, rank, quotas)
    assert np.array_equal(selected, sample(pool, strata, ranks(n, c["seed"]), quotas))
    sets = {"original": np.arange(n), "pool": pool, "selected": selected}
    if sp == "train":
        sets.update(
            minimal=minimal,
            ablation=sample(minimal, strata, rank, quotas),
            random=pool[np.argsort(rank[pool], kind="stable")[:size]],
        )
        small_rank = ranks(n, c["seed"] + 1)
        for name, target in [("smoke", c["smoke_size"]), ("half", size // 2)]:
            sets[name] = sample(
                selected, strata, small_rank, allocate(strata, selected, target)
            )
    keep = np.zeros(n, bool)
    keep[selected] = True
    step("sample", ~keep & (reasons == 0))
    assert (
        len(selected) == size == ledger[-1]["remaining"]
        and sum(x["removed"] for x in ledger) + size == n
    )
    table(sp + "_cleaning_summary.csv", ledger)
    table(
        sp + "_strata.csv",
        [
            dict(
                combination=combination(j // 3),
                length=("short", "medium", "long")[j % 3],
                pool=int((strata[pool] == j).sum()),
                selected=int(q),
                **{
                    k: int((strata[sets[k]] == j).sum())
                    for k in ("random", "ablation")
                    if k in sets
                },
            )
            for j, q in enumerate(quotas)
        ],
    )
    return (
        sets,
        reasons,
        repair_mask,
        dict(stages=ledger, independent=independent),
        f,
        lens,
    )


def describe_set(name, ids, features, lens, unique, original):
    x = features[ids]
    counts = x[:, 2:5].sum(0)
    total = counts.sum()
    m = x[:, 2:5].sum(1)
    return dict(
        dataset=name,
        rows=len(ids),
        **{
            k: 100 * float(v / total)
            for k, v in zip(("PER", "ORG", "LOC"), counts, strict=True)
        },
        negative=100 * float((m == 0).mean()),
        words=float(x[:, 0].mean()),
        sentence_bpe=float(lens[ids, 0].mean()),
        chat=float(lens[ids, 1].mean()),
        mentions=float(m.mean()),
        multiple_pct=100 * float((m > 1).mean()),
        multiword_pct=100 * float(x[:, 5].sum() / total),
        unique_forms=unique,
        form_coverage_pct=100 * unique / original,
    )
