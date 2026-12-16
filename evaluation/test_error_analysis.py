"""Regression checks for the original review and the report's counting rules."""

import json
from html import escape
from pathlib import Path

import pytest

from evaluation.error_analysis import LABELS, ROOT, annotate, review
from evaluation.review_view import casebook


@pytest.fixture(scope="module")
def reviewed():
    return review(Path.home() / "Downloads/evaluation_results.zip")


def test_reconciles_every_occurrence(reviewed):
    rows, stats = reviewed
    assert stats == json.loads(
        (ROOT / "reports/error_analysis_counts.json").read_bytes()
    )
    assert len(rows) == stats["unique_sentences"] == 40
    assert len(stats["adjudication_ids"]) == 9
    assert (stats["tp"], stats["fp"], stats["fn"]) == (61, 72, 37)
    assert (
        stats["additional_spans"]["affected_rows"],
        stats["span_errors"]["affected_rows"],
    ) == (24, 16)
    assert stats["events"] == 81 and stats["multiple_kinds"] == 11
    assert stats["full_test"]["absent_from_input"] == 5
    assert stats["full_test"]["same_text_different_type"] == 93
    for r in rows:
        assert sum(r["discrepancies_by_kind"].values()) == r["fp"] + r["fn"]
        assert r["tp"] + r["fn"] == len(r["gold"])
        assert r["tp"] + r["fp"] == len(r["scored"])


def test_extra_and_mixed_cases(reviewed):
    rows, _ = reviewed
    by_id = {r["id"]: r for r in rows}
    assert by_id["test_000473"]["reviewed_kind"] == "mixed"
    assert by_id["test_000743"]["discrepancies_by_kind"] == {
        "extra": 17,
        "miss": 2,
        "count": 1,
    }
    assert by_id["test_000297"]["discrepancies_by_kind"] == {
        "split": 6,
        "miss": 1,
        "extra": 1,
    }
    row = by_id["test_000484"]
    for wrong in ("extra:-:2,2", "extra:-:2,3", "extra:-:2", "extra:-:2,5"):
        with pytest.raises(ValueError):
            annotate(row, dict(row, links=wrong))


def test_every_case_displayed(reviewed):
    rows, summary = reviewed
    page = casebook(rows, summary, LABELS)
    assert page.count("<article ") == 40 and page.count("<aside>") == 9
    assert page.count("<tr><td>") == 81
    for r in rows:
        for k in ("observation", "hypothesis", "proposed_fix", "raw", "sentence"):
            assert escape(r[k]) in page
