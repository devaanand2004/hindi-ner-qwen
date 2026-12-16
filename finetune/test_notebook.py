"""Exercise the submitted cells offline. Never mislabel this small CPU test as a Kaggle run."""

import csv
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from finetune.build_notebook import DEST, ROOT, TASK


def cells():
    nb = json.loads(DEST.read_bytes())
    assert nb["metadata"]["kaggle"]["dataSources"] == []
    return {
        c["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    }


def cached_data():
    archive = next((ROOT / ".cache/baseline_hub").rglob("hi_IndicNER_v1.0.zip"))
    return archive, ROOT / ".cache"


def test_data_identity_and_guards():
    code = cells()
    ns = {}
    for label in ["settings", "row-manifests", "data-functions"]:
        exec(code[label], ns)  # noqa: S102 - local notebook under test
    assert ns["INSTRUCTION"] == TASK
    archive, _ = cached_data()
    specs = ns["SPECS"]
    for variant in ("main", "ablation"):
        train, valid = ns["recover"](archive, specs, variant)
        for name, rows in [(variant, train), ("validation", valid)]:
            local = ROOT / "data/processed" / specs[name]["filename"]
            assert b"".join(ns["json_bytes"](r) for r in rows) == local.read_bytes()
    bad = dict(specs["validation"], sha256="0" * 64)
    with pytest.raises(ValueError, match="does not match"):
        ns["read_selected"](archive, bad)
    with pytest.raises(KeyError):
        ns["read_selected"](archive, dict(bad, split="test"))
    assert (
        len(ns["positions"](specs["main"]) & ns["positions"](specs["ablation"])) == 9517
    )


def test_all_cells_offline(monkeypatch):
    # Replace GPU device selection/telemetry and remote downloads only in this test.
    # Keep the full verified data and tokenizer, but optimize a few rows on a tiny
    # random backbone to test the training, checkpoint selection, reload and ZIP.
    torch.set_num_threads(2)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    archive, cache = cached_data()
    for attr in (
        "synchronize",
        "reset_peak_memory_stats",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, attr, lambda *args: 0)
    with tempfile.TemporaryDirectory() as tmp, monkeypatch.context() as scoped:
        tmp = Path(tmp)
        work, stub = tmp / "empty", tmp / "tiny"
        work.mkdir()
        scoped.chdir(work)
        cfg = Qwen2Config(
            vocab_size=151936,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
            pad_token_id=151643,
            eos_token_id=151645,
            bos_token_id=151643,
            tie_word_embeddings=True,
        )
        torch.manual_seed(42)
        tiny = Qwen2ForCausalLM(cfg)
        count = str(sum(p.numel() for p in tiny.parameters()))
        tiny.save_pretrained(stub)
        del tiny
        for f in ["tokenizer.json", "tokenizer_config.json"]:
            shutil.copyfile(cache / f, stub / f)
        ns = {"__name__": "__main__"}
        for label, body in cells().items():
            if label == "runtime":
                body = (
                    body[: body.index("if not torch.cuda.is_available()")]
                    + """
from types import SimpleNamespace
props = SimpleNamespace(major=0,minor=0,name="tiny CPU test")
native_bf16, free, total = False, 0, 0
DEVICE, DTYPE = torch.device("cpu"), torch.float32
"""
                    + body[body.index("PINS = ") :]
                )
            if label == "recover-data":
                ns["download_public"] = lambda *args: archive
            if label == "tokenize":
                ns["fetch_model"] = lambda: stub
            if label == "prepare-model":
                assert len(ns["train"]) == 10000 and len(ns["valid"]) == 1000
                assert ns["train_stats"]["nfc_changed_answers"] == 3
                assert ns["valid_stats"]["nfc_changed_answers"] == 1
                ns["train"] = ns["train"][:5]
                ns["valid"] = ns["valid"][:2]
                ns["CFG"].update(micro_batch=2, accumulate=2)
                body = body.replace("494032768", count).replace("!= 168", "!= 14")
            exec(compile(body, label, "exec"), ns)  # noqa: S102 - local notebook under test
        with zipfile.ZipFile(work / "qlora_results.zip") as z:
            assert z.testzip() is None
            sums = json.loads(z.read("sha256.json"))
            assert set(sums) == set(z.namelist()) - {"sha256.json"}
            for name, digest in sums.items():
                assert hashlib.sha256(z.read(name)).hexdigest() == digest
            card = z.read("adapter/README.md").decode()
            compile(card.split("```python\n")[1].split("```")[0], "model_card", "exec")
            assert str(tmp) not in card and TASK in card and "import torch" in card
            # Run the model card example on the selected adapter from the ZIP.
            for filename in ("adapter_config.json", "adapter_model.safetensors"):
                z.extract("adapter/" + filename, path=work)
            example = card.split("```python\n")[1].split("```")[0]
            example = example.replace(repr(ns["MODEL_ID"]), repr(str(stub)))
            example = example.replace('to("cuda:0")', 'to("cpu")').replace(
                "torch.float16", "torch.float32"
            )
            example = example.replace("max_new_tokens=512", "max_new_tokens=3")
            example_ns = {}
            exec(compile(example, "exported_card", "exec"), example_ns)  # noqa: S102 - local example
            assert example_ns["y"].shape[1] > example_ns["x"].input_ids.shape[1]
            run = json.loads(z.read("run.json"))
            assert run["selected"] == min(
                run["epochs"], key=lambda r: r["validation_loss"]
            )
            assert run["steps"] == 6
            assert (
                run["selected"]["adapter_sha256"]
                == sums["adapter/adapter_model.safetensors"]
            )
            logs = list(csv.DictReader(io.StringIO(z.read("steps.csv").decode())))
            assert [int(row["rows"]) for row in logs] == [4, 1] * 3
            assert z.read("loss_curve.png").startswith(b"\x89PNG")
