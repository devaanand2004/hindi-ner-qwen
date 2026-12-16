"""Fixed-condition generation, intervention, lossless scoring and result packaging."""

import json
import zipfile
from contextlib import contextmanager

import numpy as np


def split_layers(model):
    mlp, attention = [], []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in mod.lora_A:
            if (
                mod.merged
                or mod.disable_adapters
                or list(mod.active_adapters) != ["default"]
            ):
                raise ValueError("The exported LoRA must be active and unmerged")
            if ".mlp." in name:
                mlp.append(mod)
            elif ".self_attn." in name:
                attention.append(mod)
            else:
                raise ValueError("Unexpected LoRA projection " + name)
    if (len(mlp), len(attention)) != (72, 96):
        raise ValueError(
            "Expected three MLP and four attention LoRA projections per layer"
        )
    return mlp, attention


@contextmanager
def without_mlp_updates(model):
    mlp, attention = split_layers(model)
    try:
        for layer in mlp:
            layer.enable_adapters(False)
        if not all(x.disable_adapters for x in mlp) or any(
            x.disable_adapters for x in attention
        ):
            raise ValueError("Could not isolate the MLP updates")
        yield
    finally:
        for layer in mlp:
            layer.enable_adapters(True)
        model.requires_grad_(False).eval()
        split_layers(model)


def record_pass(inputs, model, tokenizer, instruction, out, condition, checkpoint):
    import peft

    from baseline.generation import run_inference, verify_raw
    from evaluation.compare import save_json

    folder = out / condition
    run = run_inference(inputs, model, tokenizer, instruction, folder, 42, 8, 512)
    run.update(
        condition=condition,
        **checkpoint,
        peft=peft.__version__,
        adapter_dtype="torch.float32",
        attention_updates=96,
        mlp_updates=72 if condition == "checkpoint_626" else 0,
    )
    save_json(folder / "run.json", run)
    raw = verify_raw(folder, inputs)
    print(
        f"{condition} · {len(raw)} answers · {run['inference_wall_seconds']:.2f} s · "
        f"{run['length_limit_rows']} reached the length cap"
    )
    return run, raw


def score_system(out, name, inputs, gold, run, raw):
    from baseline.evaluation import ARCHIVE_SHA, DATASET_REVISION, EXPECTED, json_bytes
    from baseline.scoring import score_records, write_scores
    from evaluation.checkpoint import digest
    from evaluation.compare import counts_for, save_json

    folder = out / name
    folder.mkdir(exist_ok=True)
    raw_bytes = b"".join(map(json_bytes, raw))
    if digest(raw_bytes) != run["raw_sha256"]:
        raise ValueError("Raw answer stream changed")
    if name == "baseline":
        (folder / "raw_generations.jsonl").write_bytes(raw_bytes)
        save_json(folder / "run.json", run)
    summary, diagnostics, scored = score_records(
        inputs, raw, gold, seed=42, repeats=2000
    )
    summary.update(
        gold_sha256=EXPECTED["test_gold.jsonl"],
        dataset_revision=DATASET_REVISION,
        raw_sha256=run["raw_sha256"],
        archive_sha256=ARCHIVE_SHA,
    )
    write_scores(folder, summary, diagnostics, scored)
    return summary, diagnostics, scored, counts_for(scored, gold)


def compare_all(out, inputs, gold, runs, streams, original):
    from evaluation.checkpoint import verify_comparable
    from evaluation.compare import (
        export_predictions,
        paired_differences,
        report_results,
        review_cases,
    )

    summaries, matrices = {}, {}
    for name in ("baseline", "checkpoint_626", "mlp_off"):
        verify_comparable(
            runs["baseline"], runs[name], streams["baseline"], streams[name]
        )
        summary, rows, outputs, matrix = score_system(
            out, name, inputs, gold, runs[name], streams[name]
        )
        if name == "baseline" and summary != original:
            raise ValueError(
                "Baseline replay differs from Part 1. Stop before comparing."
            )
        if name == "checkpoint_626":
            export_predictions(out / "predictions.jsonl", outputs, streams[name])
            review = review_cases(out, inputs, gold, streams[name], outputs, rows)
        summaries[name], matrices[name] = summary, matrix
    paired = {
        key: paired_differences(matrices["checkpoint_626"], matrices[key])
        for key in ("baseline", "mlp_off")
    }
    for key, table in paired.items():
        for row in table:
            point = next(
                s for s in summaries[key]["scores"] if s["type"] == row["type"]
            )
            if not np.isclose(row["control"], point[row["metric"]]):
                raise ValueError("Independent point estimate check failed")
    report = report_results(out, summaries, runs, paired, review)
    return report, summaries, paired


def plot_comparison(out, summaries, paired):
    import matplotlib.pyplot as plt

    colors = ["#687787", "#00776b", "#9b4c13"]
    labels = ["Baseline", "Checkpoint 626", "MLP updates off"]
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11, 4.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.6, 1]},
    )
    y = np.arange(4)
    for (name, summary), color, label, offset in zip(
        summaries.items(), colors, labels, [-0.21, 0, 0.21], strict=True
    ):
        vals = (
            np.array([[s["f1_low"], s["f1"], s["f1_high"]] for s in summary["scores"]])
            * 100
        )
        left.hlines(y + offset, vals[:, 0], vals[:, 2], color=color, lw=2)
        left.scatter(vals[:, 1], y + offset, s=36, c=color, label=label, zorder=4)
    left.set(xlim=(-1, 101), xlabel="Entity F1 (%)", title="Full test set")
    left.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.50, -0.36),
        fontsize=9,
    )
    right.axvline(0, color="#677681", ls="--", lw=1)
    for i, row in enumerate(r for r in paired["baseline"] if r["metric"] == "f1"):
        right.hlines(i, row["low_pp"], row["high_pp"], color=colors[1], lw=2)
        right.scatter(row["delta_pp"], i, color=colors[1], s=38, zorder=4)
        right.annotate(
            f"{row['delta_pp']:+.2f}",
            (row["delta_pp"], i),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    right.set(
        xlabel="F1 difference (percentage points)",
        title="Checkpoint 626 minus baseline",
    )
    right.margins(x=0.18)
    for axis in (left, right):
        axis.set_yticks(y, ["PER", "ORG", "LOC", "Overall"])
        axis.set_ylim(3.5, -0.58)
        axis.grid(axis="x", alpha=0.2)
        axis.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("Hindi NER   /   95% sentence bootstrap intervals", fontweight="bold")
    fig.savefig(out / "comparison.png", dpi=160)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def package_results(out, work):
    import shutil

    from baseline.evaluation import sha256_file
    from evaluation.checkpoint import digest
    from evaluation.compare import save_json

    names = [
        "evaluation.md",
        "comparison.png",
        "comparison.csv",
        "predictions.jsonl",
        "cost_and_validity.csv",
        "paired_vs_baseline.csv",
        "paired_vs_mlp_off.csv",
        "review_sample.jsonl",
        "review_summary.json",
        "protocol.json",
    ]
    names += [
        f"{system}/{name}"
        for system in ("baseline", "checkpoint_626", "mlp_off")
        for name in (
            "run.json",
            "metrics.json",
            "raw_generations.jsonl",
            "scored_entities.jsonl",
            "entity_metrics.csv",
            "row_audit.csv",
        )
    ]
    sums = {key: sha256_file(out / key) for key in names}
    if sums["predictions.jsonl"] != sums["checkpoint_626/scored_entities.jsonl"]:
        raise ValueError("Predictions do not match the checkpoint 626 scoring view")
    save_json(out / "sha256.json", sums)
    destination = work / "evaluation_results.zip"
    if destination.exists():
        destination = work / f"evaluation_results_{out.name}.zip"
    temp = destination.with_suffix(".partial")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in names + ["sha256.json"]:
            z.write(out / name, arcname=name)
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None or json.loads(z.read("sha256.json")) != sums:
            raise ValueError("Damaged ZIP")
        if any(digest(z.read(k)) != v for k, v in sums.items()):
            raise ValueError("ZIP digest mismatch")
    temp.replace(destination)
    if not (work / "predictions.jsonl").exists():
        shutil.copyfile(out / "predictions.jsonl", work / "predictions.jsonl")
    print("Download", destination)
    print("Predictions SHA-256", sums["predictions.jsonl"])
    print("ZIP SHA-256", sha256_file(destination))
    return destination
