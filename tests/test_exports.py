"""Read-only checks against a completed data build. Never display evaluation text."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.common import A, D, E, I, R, csv_rows, lines, read
from src.leakage_detection import key, near_index, protected


def test_review_never_displays_held_out_records():
    hold = protected()["train"]
    excluded = hold["test"] | hold["near"]
    for name in [
        "random_audit_sample.csv",
        "manual_review_candidates.csv",
        "focused_review.csv",
        "label_noise_examples.csv",
        "train_extremes.csv",
    ]:
        for r in csv_rows(name):
            assert r["id"].startswith("train_")
            assert int(r["id"].split("_")[1]) not in excluded


def test_selection_does_not_cross_holds():
    for split, filename in [
        ("train", "train_ablation"),
        ("train", "train_main"),
        ("validation", "validation_clean"),
    ]:
        hold = protected()[split]
        ids = {int(r["id"].split("_")[1]) for r in lines(D / f"{filename}.jsonl")}
        assert ids.isdisjoint(hold["test"] | hold["validation"] | hold["near"])
        if filename != "train_ablation":
            assert ids.isdisjoint(
                hold["duplicate"] | hold["format_duplicate"] | hold["conflict"]
            )


def test_one_substitution_retrieval():
    text = "abcdefghijklmnopqrstuvwxyz0123456789"
    for i in range(len(text)):
        changed = text[:i] + "#" + text[i + 1 :]
        assert set(near_index(changed)).intersection(near_index(text))
    assert key("नाम ।") != key("नाम")
    assert key(text + " ।") == key(text + ".")


def test_exported_budget_and_flags():
    qa = read(R / "validation_checks.json")
    assert qa["manifest_reconciled"] and qa["unique_pool"]
    with np.load(I / "screens.npz") as screens:
        summary = {r["category"]: r for r in csv_rows("screen_retention.csv")}
        for k, mask in screens.items():
            assert int(summary[k]["original"]) == int(mask.sum())
    assert int(summary["duplicate_conflict"]["selected"]) == 0
    for name, stats in qa["sft"].items():
        ids = [int(r["id"].split("_")[1]) - 1 for r in lines(D / (name + ".jsonl"))]
        sp = name.split("_")[0]
        a = np.load(I / (sp + "_lengths.npy"))[ids, 1]
        assert int(max(a)) == stats["max"]
        assert abs(float(a.mean()) - stats["mean"]) < 1e-9


def test_all_test_positions():
    exceptions = read(R / "test_integrity.json")["exceptions"]
    inv = next(r for r in csv_rows("dataset_inventory.csv") if r["split"] == "test")
    assert len(exceptions) == int(inv["empty"]) + int(inv["bio_invalid_rows"])
    for i, (item, ref) in enumerate(
        zip(lines(E / "test_inputs.jsonl"), lines(E / "test_gold.jsonl"), strict=True),
        1,
    ):
        assert item["id"] == ref["id"] == f"test_{i:06d}"
        assert set(item) == {"id", "sentence"}
        assert set(ref) == {"id", "entities"}
        if not item["sentence"]:
            assert ref["entities"] == []
    assert i == int(inv["lines"])


@pytest.mark.parametrize(
    "stem", ["01_corpus", "02_mentions", "03_labels", "04_leakage", "05_budget"]
)
def test_figures(stem):
    with Image.open(Path("figures") / (stem + ".png")) as image:
        assert image.width >= 2000 and image.height >= 1500
        image.verify()
    assert "<svg" in (Path("figures") / (stem + ".svg")).read_text(encoding="utf8")


def test_provenance_of_selected_labels():
    for sp in ["train", "validation"]:
        audit = list(lines(A / f"{sp}_span_audit.jsonl"))
        for r in audit:
            assert sum(t.startswith("B-") for t in r["tags"]) == len(r["spans"])
