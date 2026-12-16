import numpy as np
import pytest

from src.bio_conversion import bio_to_json, repair, spans, to_bio, violations
from src.common import A, D, E, R, csv_rows, lines, read, sha
from src.eda import check
from src.leakage_detection import conflicts, key, signature, strict
from src.sampling import allocate, ranks, sample


@pytest.mark.parametrize(
    "sentence,tags,expected",
    [
        ("मोदी", "B-PER", [("मोदी", "PER")]),
        ("नरेंद्र मोदी गए", "B-PER I-PER O", [("नरेंद्र मोदी", "PER")]),
        ("इसरो", "B-ORG", [("इसरो", "ORG")]),
        ("नई दिल्ली", "B-LOC I-LOC", [("नई दिल्ली", "LOC")]),
        ("राम मुंबई गए", "B-PER B-LOC O", [("राम", "PER"), ("मुंबई", "LOC")]),
        ("राम श्याम", "B-PER B-PER", [("राम", "PER"), ("श्याम", "PER")]),
        ("गए मुंबई", "O B-LOC", [("मुंबई", "LOC")]),
        ("वे चले गए", "O O O", []),
        ("राम और राम", "B-PER O B-PER", [("राम", "PER"), ("राम", "PER")]),
        ("", "", []),
        ("फ़ैज़ - अहमद ।", "B-PER I-PER I-PER O", [("फ़ैज़ - अहमद", "PER")]),
        ("IIT दिल्ली", "B-ORG I-ORG", [("IIT दिल्ली", "ORG")]),
        ("भारतीय रिज़र्व बैंक", "B-ORG I-ORG I-ORG", [("भारतीय रिज़र्व बैंक", "ORG")]),
    ],
)
def test_round_trip(sentence, tags, expected):
    w = sentence.split()
    t = tags.split()
    assert bio_to_json(w, t) == {
        "entities": [{"text": x, "type": k} for x, k in expected]
    }
    assert to_bio(len(w), spans(w, t)) == t


@pytest.mark.parametrize(
    "w,t",
    [
        (["एक"], ["I-PER"]),
        (["एक", "दो"], ["B-ORG", "I-LOC"]),
        (["एक"], ["B-OTHER"]),
        (["x"], []),
        ([""], ["O"]),
        (["x", "y"], ["O", "I-PER"]),
    ],
)
def test_reject(w, t):
    with pytest.raises(ValueError):
        spans(w, t)


def test_read_without_edit():
    tags = ["I-LOC", "I-LOC", "I-PER", "O", "I-ORG"]
    w = list("abcde")
    old = tags.copy()
    bad = violations(tags)
    assert [r for _, r in bad] == ["initial", "type_switch", "after_O"]
    assert spans(w, tags, read_chunks=True) == spans(w, repair(tags, bad))
    assert tags == old


def test_normalization():
    assert strict("  क़  \t क  ") == strict("क़ क")
    assert strict("क") != strict("क़") and strict("नाम!") != strict("नाम")
    assert key("ABC") != key("abc") and key("नाम - पता") == key("नाम-पता")
    assert key("राम") != key("रमा")


def test_boundaries():
    a = signature(["नई", "दिल्ली"], ["B-LOC", "I-LOC"])
    assert a == signature(["नईदिल्ली"], ["B-LOC"])
    assert conflicts(a, signature(["नई", "दिल्ली"], ["O", "B-LOC"])) == ["boundary"]
    assert conflicts(a, signature(["नईदिल्ली"], ["B-ORG"])) == ["type"]
    assert conflicts(a, ()) == ["missing"]


@pytest.mark.parametrize(
    "raw,issue",
    [
        (b"", "blank"),
        (b"{", "malformed"),
        (b"\xff", "invalid_utf8"),
        (b"{}", "missing"),
        (b'{"words":null,"ner":[]}', "null"),
        (b'{"words":[[]],"ner":[]}', "nested"),
        (b'{"words":["a"],"ner":[]}', "mismatch"),
        (b'{"words":["a"],"ner":[1]}', "unknown"),
    ],
)
def test_schema(raw, issue):
    assert issue in check(raw)[1]


def test_ranks():
    ids = np.arange(101)
    s = ids % 7
    q = allocate(s, ids, 51)
    assert q.sum() == 51
    assert np.array_equal(
        sample(ids, s, ranks(101, 42), q), sample(ids[::-1], s, ranks(101, 42), q)
    )


def test_fingerprints():
    for path, value in read(A / "raw_file_checksums.json").items():
        assert sha(path) == value
    for path, value in read(A / "exports.json")["files"].items():
        assert sha(path) == value


def test_integration():
    assert len(csv_rows("label_noise_summary.csv")) == 7
    assert len(csv_rows("random_audit_sample.csv")) == 100
    assert all(int(x["unique"]) == 0 for x in csv_rows("cross_split_overlap_after.csv"))
    assert all(set(r) == {"id", "sentence"} for r in lines(E / "test_inputs.jsonl"))
    assert all(x["selected"] == x["ablation"] for x in csv_rows("train_strata.csv"))
    assert (
        len(
            {r["id"] for r in lines(D / "train_main.jsonl")}
            & {r["id"] for r in lines(D / "train_ablation.jsonl")}
        )
        == read(R / "ablation.json")["common"]
    )
    for s in ["train", "validation"]:
        for x in csv_rows(s + "_cleaning_summary.csv"):
            assert int(x["before"]) - int(x["removed"]) == int(x["remaining"])
