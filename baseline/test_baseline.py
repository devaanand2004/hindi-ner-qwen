"""Local regression checks. Never make model calls on test sentences or write real experiment results."""

import hashlib
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from baseline.evaluation import EXPECTED, N_TEST, json_bytes, load_split
from baseline.scoring import mention_counts, metrics, parse_answer, score_records

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/05_Qwen_Hindi_NER_Zero_Shot_Kaggle.ipynb"
PERSON = {"text": "राम", "type": "PER"}
LOCATION = {"text": "राम", "type": "LOC"}


@pytest.mark.parametrize(
    "text,status",
    [
        ('{"entities":[]}', "valid"),
        ('  {"entities":[{"text":"राम","type":"PER"}]} \n', "valid"),
        ("{}", "invalid_schema"),
        ('{"entities":"none"}', "invalid_schema"),
        ('{"entities":[],"extra":1}', "invalid_schema"),
        ('{"entities":[{"text":" ","type":"ORG"}]}', "invalid_schema"),
        ('{"entities":[{"text":"x","type":"per"}]}', "invalid_schema"),
        ('{"entities":[{"text":"x","type":"PER","start":0}]}', "invalid_schema"),
        ('{"entities":[{"text":"\\ud800","type":"PER"}]}', "invalid_schema"),
        ('{"entities":[{"text":123,"type":"PER"}]}', "invalid_schema"),
        ('{"entities":[],"entities":[]}', "invalid_json"),
        ('{"entities":[NaN]}', "invalid_json"),
        ('{"entities":[]} more', "invalid_json"),
        ('~~~json\n{"entities":[]}\n~~~', "invalid_json"),
        ('{"entities":[', "invalid_json"),
        ("", "invalid_json"),
    ],
)
def test_schema(text, status):
    assert parse_answer(text)[1] == status


def test_multisets():
    assert mention_counts([PERSON, LOCATION, PERSON], [PERSON, LOCATION, LOCATION]) == [
        [1, 1, 0],
        [0, 0, 0],
        [1, 0, 1],
    ]
    assert mention_counts([PERSON], [LOCATION]) == [[0, 1, 0], [0, 0, 0], [0, 0, 1]]
    assert mention_counts([PERSON], [{"text": " राम", "type": "PER"}])[0] == [0, 1, 1]
    assert metrics([0, 0, 0])["f1"] == 0


def test_invalid_rows_count():
    inputs = [dict(id=str(i), sentence="राम") for i in range(4)]
    rows = [
        dict(id=str(i), raw=v)
        for i, v in enumerate(
            [
                "oops",
                "[]",
                json.dumps(dict(entities=[PERSON, PERSON])),
                json.dumps(dict(entities=[dict(text="extra", type="ORG")])),
            ]
        )
    ]
    truth = [
        dict(id=str(i), entities=v) for i, v in enumerate([[PERSON], [], [PERSON], []])
    ]
    result = score_records(inputs, rows, truth, repeats=100)
    summary, _, out = result
    assert result == score_records(inputs, rows, truth, repeats=100)
    overall = summary["scores"][-1]
    assert (
        overall["f1"] == 0.4
        and overall["precision"] == 1 / 3
        and overall["recall"] == 0.5
    )
    assert summary["invalid_rate"] == 0.5 and summary["ungrounded_mentions"] == 1
    assert out[0] == out[1] == {"entities": []}
    with pytest.raises(ValueError):
        score_records(inputs, rows[::-1], truth)
    with pytest.raises(ValueError):
        score_records(inputs, rows[:-1], truth)
    with pytest.raises(ValueError):
        score_records(inputs, rows, truth[::-1])


def test_real_source():
    archive = ROOT.parent / "hi_IndicNER_v1.0.zip"
    if not archive.is_file():
        pytest.skip("Local source archive missing")
    for name in EXPECTED:
        rows = load_split(archive, name)
        assert len(rows) == N_TEST
        assert (
            b"".join(map(json_bytes, rows))
            == (ROOT / "data/evaluation" / name).read_bytes()
        )


def test_no_local_dependency():
    nb = json.loads(NOTEBOOK.read_bytes())
    assert not nb["metadata"]["kaggle"]["dataSources"]
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            text = "".join(cell["source"])
            assert not cell["outputs"]
            compile(text, cell["id"], "exec")
            for banned in (
                "from baseline",
                "from src",
                "/kaggle/input",
                "hi_train.json",
                "hi_val.json",
                "D:/",
                "D:\\",
                "C:\\",
                "Trainer(",
                "fit(",
            ):
                assert banned not in text


def test_notebook_in_empty_folder(tmp_path, monkeypatch):
    """Check the actual notebook cells. Substitute a tiny CPU model and synthetic data for the GPU run only."""
    torch = pytest.importorskip("torch")
    import sys

    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    monkeypatch.chdir(tmp_path)
    assert not list(tmp_path.iterdir())
    ns = {}
    nb = json.loads(NOTEBOOK.read_bytes())
    cells = {
        i: "".join(x["source"])
        for i, x in enumerate(nb["cells"])
        if x["cell_type"] == "code"
    }
    executed = []

    def run(i):
        exec(compile(cells[i], f"<cell-{i}>", "exec"), ns)
        executed.append(i)

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_name", return_value="SYNTHETIC"),
    ):
        run(2)
    run(4)
    assert (
        ns["INSTRUCTION"]
        == (ROOT / "configs/task_instruction.txt").read_text(encoding="utf8").strip()
    )
    run(6)
    archive = ROOT.parent / "hi_IndicNER_v1.0.zip"
    with patch(
        "huggingface_hub.hf_hub_download", return_value=str(archive)
    ) as download:
        run(7)
        assert download.call_args.kwargs["revision"] == ns["DATASET_REVISION"]
    assert ns["inputs"] == load_split(archive, "test_inputs.jsonl")
    for i in [9, 10, 11, 13]:
        run(i)
    tok = AutoTokenizer.from_pretrained(
        ROOT / ".cache", padding_side="left", local_files_only=True
    )
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=151936,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
    ).eval()
    ns["fetch_model"] = lambda: None
    ns["load_model"] = lambda folder: (tok, model)
    for i in [14, 16, 17]:
        run(i)
    encoded = ns["encode_inputs"](ns["inputs"], tok, ns["INSTRUCTION"], 32768, 512)
    assert len(encoded) == 867 and sum(x["sentence_tokens"] == 0 for x in encoded) == 3
    assert max(len(x["prompt"]) for x in encoded) == 516
    assert ns["task_turns"]("x", "y") == [
        {"role": "system", "content": "y"},
        {"role": "user", "content": "x"},
    ]
    with pytest.raises(ValueError):
        ns["encode_inputs"]([dict(id="x", sentence="x", entities=[])], tok, "", 2048, 1)
    tokens = tok.encode("test", add_special_tokens=False)
    assert ns["decode_tail"](tokens + [151645, 151643], tok, [151645, 151643]) == (
        "test",
        len(tokens) + 1,
        "eos",
    )
    # From this point the temporary experiment uses only synthetic rows.
    ns["inputs"] = [
        {"id": str(i), "sentence": s} for i, s in enumerate(["नमस्ते", "", "एक दो"])
    ]
    ns["MAX_NEW_TOKENS"] = 3
    ns["BATCH_SIZE"] = 2
    ns["N_TEST"] = 3
    ns["EXPECTED"] = dict(ns["EXPECTED"])
    ns["EXPECTED"]["test_inputs.jsonl"] = hashlib.sha256(
        b"".join(map(json_bytes, ns["inputs"]))
    ).hexdigest()
    ns["load_split"] = lambda path, name: [
        dict(id=x["id"], entities=[]) for x in ns["inputs"]
    ]
    with (
        patch.object(torch.cuda, "get_device_name", return_value="SYNTHETIC"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
    ):
        run(18)
    run(20)
    if not __import__("importlib").util.find_spec("IPython"):
        monkeypatch.setattr(
            sys, "path", sys.path + [str(ROOT / ".venv/Lib/site-packages")]
        )
    run(21)
    run(23)
    assert executed == list(cells)
    with zipfile.ZipFile(ns["bundle"]) as z:
        assert len(z.namelist()) == 7 and all("gold" not in f for f in z.namelist())
    assert len(ns["raw"]) == 3
    with (ns["OUT"] / "raw_generations.jsonl").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError):
        ns["verify_raw"](ns["OUT"], ns["inputs"])
