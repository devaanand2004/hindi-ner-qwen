"""Rebuild figures from saved measurements, with no Hindi font dependency."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter

from .bio_conversion import LABELS, TYPES
from .common import I, R, csv_rows, read

BLUE = "#214780"
TEAL = "#007F78"
GOLD = "#C3512C"
INK = "#172E45"


def figures():
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#C1D0D7",
            "axes.titleweight": "bold",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titlepad": 12,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "naamapadam",
        }
    )

    def start(title, subtitle):
        fig, ax = plt.subplots(2, 2, figsize=(13, 8.4))
        fig.subplots_adjust(
            left=0.095, right=0.963, top=0.81, bottom=0.093, hspace=0.58, wspace=0.34
        )
        fig.text(0.052, 0.936, title, fontsize=21, weight="bold")
        fig.text(0.053, 0.892, subtitle, fontsize=11, color="#496476")
        for a in ax.flat:
            a.grid(axis="y", color="#e3ebed")
            a.set_axisbelow(True)
            a.tick_params(length=0, pad=6)
        return fig, ax.flat

    def finish(fig, name):
        for ext in ["png", "svg"]:
            fig.savefig("figures/" + name + "." + ext, dpi=200, metadata={"Date": None})
        plt.close(fig)

    def bars(a, title, labels, values, color=BLUE, scale=False):
        a.set_title(title, loc="left")
        if scale:
            a.set_yscale("log")
        rect = a.bar(labels, values, color=color, width=0.66)
        a.bar_label(rect, labels=[f"{int(x):,}" for x in values], fontsize=9, padding=4)
        a.set_ylim(1 if scale else 0, max(values) * (3.9 if scale else 1.2))
        if scale:
            a.set_ylabel("Count · log scale")
        else:
            a.ticklabel_format(axis="y", style="plain")

    def compare(a, title, labels, series):
        a.set_title(title, loc="left")
        x = np.arange(len(labels))
        width = 0.8 / len(series)
        for j, (name, values) in enumerate(series.items()):
            a.bar(
                x + (j - (len(series) - 1) / 2) * width,
                values,
                width,
                label=name,
                color=[BLUE, TEAL, GOLD][j],
            )
        a.set_xticks(x, labels)
        a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        a.set_ylim(0, a.get_ylim()[1] * 1.22)
        a.legend(frameon=False, ncol=len(series), fontsize=9, loc="upper right")

    train, val = [read(R / f"{s}_eda.json") for s in ("train", "validation")]
    hist = [read(I / f"{s}_hist.json") for s in ("train", "validation")]

    def histplot(a, field, title, step, limit):
        a.set_title(title, loc="left")
        for h, sp, col in zip(hist, ["Train", "Validation"], [BLUE, TEAL], strict=True):
            bins = np.arange(0, limit + step + 1, step)
            v, _ = np.histogram(
                [int(n) for n in h[field]], weights=list(h[field].values()), bins=bins
            )
            a.stairs(100 * v / v.sum(), bins, color=col, lw=2, label=sp)
        a.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
        a.legend(frameon=False)

    fig, (a, b, d, e) = start(
        "01   /   Corpus profile",
        "Full projected splits. Test contributes only its official line count. Percentages use each split as denominator.",
    )
    inv = csv_rows("dataset_inventory.csv")
    bars(
        a,
        "Source rows",
        ["Train", "Validation", "Test"],
        [int(r["lines"]) for r in inv],
        [BLUE, TEAL, GOLD],
        True,
    )
    histplot(b, "words", "Sentence length in words  ·  2-word bins", 2, 100)
    p = ["p25", "p50", "p75", "p90", "p95", "p99", "p99.9"]
    d.set_title("Sentence length at selected percentiles", loc="left")
    for x, col, lab in [(train, BLUE, "Train"), (val, TEAL, "Validation")]:
        d.plot(
            p, [x["lengths"]["words"][k] for k in p], label=lab, color=col, marker="o"
        )
    d.legend(frameon=False)
    d.set_ylabel("Words")
    compare(
        e,
        "Presence of labeled mentions",
        ["All O", "One or more"],
        {
            s: [100 * x[k] / x["rows"] for k in ("negative", "positive")]
            for s, x in [("Train", train), ("Validation", val)]
        },
    )
    finish(fig, "01_corpus")
    fig, (a, b, d, e) = start(
        "02   /   Mention structure",
        "Training split. A mention is one contiguous chunk. An orphan inside tag starts a new chunk for descriptive counts.",
    )
    bars(
        a,
        "Mentions by type",
        TYPES,
        [train["entity_types"][k]["mentions"] for k in TYPES],
        [BLUE, TEAL, GOLD],
    )
    v = train["entities_per_sentence"]
    bars(
        b,
        "Mentions per sentence",
        ["0", "1", "2", "3", "4", "5+"],
        [v[str(i)] for i in range(5)] + [sum(y for k, y in v.items() if int(k) >= 5)],
    )
    compare(
        d,
        "Words per mention within each type",
        ["1", "2", "3", "4", "5+"],
        {
            k: [
                100
                * sum(x for j, x in z["lengths"].items() if min(5, int(j)) == i)
                / z["mentions"]
                for i in range(1, 6)
            ]
            for k, z in train["entity_types"].items()
        },
    )
    labels = [
        "none",
        "PER",
        "ORG",
        "LOC",
        "PER+ORG",
        "PER+LOC",
        "ORG+LOC",
        "PER+ORG+LOC",
    ]
    bars(
        e,
        "Sentences by type combination",
        ["None", "P", "O", "L", "P+O", "P+L", "O+L", "All"],
        [train["combinations"][x] for x in labels],
        TEAL,
    )
    e.set_xlabel("P = PER     O = ORG     L = LOC")
    finish(fig, "02_mentions")
    fig, (a, b, d, e) = start(
        "03   /   Annotation audit",
        "Projected training labels. Screens can overlap. A disagreement identifies a review case, not which label is correct.",
    )
    bars(a, "Raw tag counts", LABELS, [train["labels"][k] for k in LABELS], BLUE, True)
    trans = csv_rows("train_transitions.csv")
    mat = np.array([[int(r[k]) for k in LABELS] for r in trans])
    b.grid(False)
    b.imshow(mat, norm=LogNorm(), cmap="Blues", aspect="auto")
    b.set_xticks(range(7), LABELS, fontsize=8)
    b.set_yticks(range(7), LABELS, fontsize=8)
    for i, j in np.ndindex(mat.shape):
        x = mat[i, j]
        b.text(
            j,
            i,
            f"{x:,}",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if x > 50000 else INK,
        )
    b.set_title("Previous tag ↓   /   next tag →  ·  log color", loc="left")
    bars(
        d,
        "Rows flagged by screen",
        ["O match", "Type", "Edge", "BIO", "Extra", "Conflict", "Align"],
        [int(r["rows"]) for r in csv_rows("label_noise_summary.csv")],
        [TEAL, TEAL, TEAL, GOLD, TEAL, BLUE, GOLD],
    )
    d.set_xlabel("Edge = partial pair    Align = length mismatch")
    bars(
        e,
        "Exact duplicate excess",
        ["Train", "Validation", "Test"],
        [
            int(r["excess"])
            for r in csv_rows("within_split_duplicates.csv")
            if r["mode"] == "raw"
        ],
        TEAL,
        True,
    )
    finish(fig, "03_labels")
    fig, (a, b, d, e) = start(
        "04   /   Leakage and selection",
        "Distinct shared formatting keys off the diagonal. The diagonal is omitted. Test positions are retained, including repeats.",
    )
    for ax, after in [(a, False), (b, True)]:
        ax.grid(False)
        mat = np.zeros((3, 3))
        labs = ["Train", "Val", "Test"]
        before = [
            r
            for r in csv_rows("cross_split_overlap_before.csv")
            if r["mode"] == "format"
        ]
        for j, (i, k) in enumerate([(0, 1), (0, 2), (1, 2)]):
            v = int(before[j]["unique"])
            if after:
                v = int(
                    next(
                        r["unique"]
                        for r in csv_rows("cross_split_overlap_after.csv")
                        if r["mode"] == "format"
                        and r["left"]
                        == ("train_pool" if i == 0 else "validation_clean")
                        and r["right"] == ("test" if k == 2 else "validation_clean")
                    )
                )
            mat[i, k] = mat[k, i] = v
        ax.imshow(
            mat,
            cmap="Blues",
            vmin=0,
            vmax=max(1, int(before[0]["unique"])),
            aspect="auto",
        )
        ax.set_xticks(range(3), labs)
        ax.set_yticks(range(3), labs)
        for i, j in np.ndindex(mat.shape):
            ax.text(
                j,
                i,
                "—" if i == j else f"{mat[i, j]:,.0f}",
                ha="center",
                va="center",
                color="white" if mat[i, j] > 800 else INK,
                weight="bold",
            )
        ax.set_title(
            "After cleaning · full pools"
            if after
            else "Before cleaning · all source rows",
            loc="left",
        )
    ledger = csv_rows("train_cleaning_summary.csv")
    stages = {
        "test": "Test",
        "near": "Near",
        "validation": "Val",
        "conflict": "Conflict",
        "duplicate": "Same",
        "format_duplicate": "Format",
        "budget": "Budget",
    }
    active = [r for r in ledger if int(r["removed"]) and r["stage"] in stages]
    bars(
        d,
        "Train removals in pipeline order",
        [stages[r["stage"]] for r in active],
        [int(r["removed"]) for r in active],
        GOLD,
        True,
    )
    dist = {r["dataset"]: r for r in csv_rows("distributions.csv")}

    def distribution(ax, title, names):
        compare(
            ax,
            title,
            ["PER", "ORG", "LOC", "All O", "Multiword"],
            {
                label: [
                    float(dist["train_" + k][f])
                    for f in ("PER", "ORG", "LOC", "negative", "multiword_pct")
                ]
                for label, k in names.items()
            },
        )

    distribution(
        e,
        "Source, pool and stratified sample",
        {"Source": "original", "Pool": "pool", "Main": "selected"},
    )
    finish(fig, "04_leakage")
    fig, (a, b, d, e) = start(
        "05   /   Training budget and balance",
        "Qwen2.5-0.5B-Instruct with system, user and assistant turns. Type and multiword shares use mentions. All-O share uses sentences.",
    )
    histplot(a, "chat", "Full chat length  ·  20-token bins", 20, 1280)
    a.axvline(512, color=GOLD, ls="--")
    a.set_xlabel("Tokens    /    dashed line = 512")
    b.set_title("Share fitting the budget", loc="left")
    for x, col, lab in [(train, BLUE, "Train"), (val, TEAL, "Validation")]:
        b.plot(
            list(x["budget"]),
            list(x["budget"].values()),
            color=col,
            label=lab,
            marker="o",
        )
    b.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    b.legend(frameon=False)
    b.set_xlabel("Maximum tokens")
    distribution(
        d,
        "Sampling comparison",
        {"Pool": "pool", "Random": "random", "Stratified": "selected"},
    )
    distribution(
        e,
        "Matched experimental variants",
        {"Minimal A": "ablation", "Filtered B": "selected"},
    )
    finish(fig, "05_budget")
