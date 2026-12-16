"""Offline checks. Never treat a scoring replay as a real new prediction run."""

import inspect
import json
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from baseline import generation
from baseline.evaluation import load_split
from evaluation.build_notebook import DEST, DOWNLOADS, ROOT
from evaluation.checkpoint import (
    CHECKPOINT,
    digest,
    locate_adapter,
    saved_baseline,
    verify_loaded,
)
from evaluation.compare import paired_differences, suggest_kind
from evaluation.experiment import split_layers, without_mlp_updates


def notebook_cells():
    data = json.loads(DEST.read_bytes())
    assert (
        data["metadata"]["kaggle"]["dataSources"] == [] and DEST.stat().st_size < 950000
    )
    return {
        c["id"]: "".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code"
    }


def execute(ns, label, body):
    exec(compile(body, label, "exec"), ns)  # noqa: S102 - the local generated notebook is under test


def blobs():
    ns = {}
    for label in ("checkpoint-config", "frozen-baseline"):
        execute(ns, label, notebook_cells()[label])
    return ns["CONFIG64"], ns["BASELINE64"]


def cached_archive():
    return next((ROOT / ".cache/baseline_hub").rglob("hi_IndicNER_v1.0.zip"))


def stub_base():
    # Expand a single shared scalar for each Qwen parameter. Exact module shapes,
    # no network, no real base weights and no inference on this stand-in.
    config = Qwen2Config(
        vocab_size=151936,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        max_position_embeddings=32768,
        tie_word_embeddings=True,
    )
    with torch.device("meta"):
        base = Qwen2ForCausalLM(config)
    data = {
        name: torch.zeros(1, dtype=torch.float16).expand(t.shape)
        for name, t in base.state_dict().items()
    }
    base.load_state_dict(data, assign=True)
    base.tie_weights()
    return base.eval().requires_grad_(False)


def test_real_adapter_and_reversible_ablation(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    config, _ = blobs()
    adapter = locate_adapter([DOWNLOADS / "qlora_results.zip"], config)
    assert (
        digest((adapter / "adapter_model.safetensors").read_bytes())
        == CHECKPOINT["adapter_sha256"]
    )
    model = PeftModel.from_pretrained(
        stub_base(), str(adapter), local_files_only=True, is_trainable=False
    )
    model.requires_grad_(False).eval()
    assert model.dtype == torch.float16
    verify_loaded(model, adapter)
    mlp, attention = split_layers(model)
    with torch.inference_mode():
        x = torch.ones((1, 896), dtype=torch.float16)
        y = mlp[0](x)
        assert torch.count_nonzero(y) > 0
        with without_mlp_updates(model):
            assert all(m.disable_adapters for m in mlp)
            assert not any(m.disable_adapters for m in attention)
            assert not torch.count_nonzero(mlp[0](x))
        assert torch.equal(mlp[0](x), y)
    verify_loaded(model, adapter)
    with pytest.raises(RuntimeError), without_mlp_updates(model):
        raise RuntimeError("simulated exception")
    split_layers(model)


def test_wrong_adapter_rejected(tmp_path):
    config, _ = blobs()
    (tmp_path / "adapter_model.safetensors").write_bytes(b"wrong")
    with pytest.raises(FileNotFoundError):
        locate_adapter([tmp_path], config)
    with pytest.raises(ValueError):
        locate_adapter([tmp_path], "YQ==")


def test_expanded_kaggle_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    root = tmp_path / "input"
    with zipfile.ZipFile(DOWNLOADS / "qlora_results.zip") as z:
        z.extract("adapter/adapter_model.safetensors", root / "qlora_results")
    adapter = locate_adapter([root], blobs()[0])
    assert (
        digest((adapter / "adapter_model.safetensors").read_bytes())
        == CHECKPOINT["adapter_sha256"]
    )
    assert (
        "Verified checkpoint 626 · epoch 2 · validation loss 0.091858"
        in capsys.readouterr().out
    )


def test_different_weights_same_step_rejected(tmp_path):
    with zipfile.ZipFile(DOWNLOADS / "qlora_results.zip") as z:
        original = bytearray(z.read("adapter/adapter_model.safetensors"))
    original[-1] ^= 1
    (tmp_path / "adapter_model.safetensors").write_bytes(original)
    with pytest.raises(ValueError, match="different weights"):
        locate_adapter([tmp_path], blobs()[0])


def test_real_generation_code_on_synthetic_inputs():
    # A tiny random decoder tests actual PEFT generation, including restored adapters.
    tok = AutoTokenizer.from_pretrained(
        ROOT / ".cache", local_files_only=True, padding_side="left"
    )
    torch.manual_seed(31)
    base = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=151936,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=24,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=1024,
            tie_word_embeddings=True,
            eos_token_id=151645,
            pad_token_id=151643,
            bos_token_id=151643,
        )
    )
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=2,
        lora_alpha=4,
        init_lora_weights=False,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(base, lora).eval().requires_grad_(False)
    samples = [
        {"id": "short", "sentence": ""},
        {"id": "long", "sentence": "मीरा दिल्ली गई ।"},
    ]
    batch = generation.encode_inputs(samples, tok, "Return JSON.", 1024, 3)
    config = generation.generation_config(tok, 3)
    before, _ = generation.decode_batch(batch, model, tok, config)
    with without_mlp_updates(model):
        ablated, _ = generation.decode_batch(batch, model, tok, config)
    after, _ = generation.decode_batch(batch, model, tok, config)
    assert before == after and [r["id"] for r in ablated] == ["short", "long"]


def test_pairing():
    main = np.array(
        [[[1, 1, 0], [0, 0, 0], [0, 0, 0]], [[0, 0, 1], [0, 0, 0], [0, 0, 0]]]
    )
    control = np.array(
        [[[0, 0, 1], [0, 0, 0], [0, 0, 0]], [[1, 1, 0], [0, 0, 0], [0, 0, 0]]]
    )
    equal = paired_differences(main, main)
    assert all(x["low_pp"] == x["high_pp"] == x["delta_pp"] == 0 for x in equal)
    effect = paired_differences(main, control)[-1]
    assert effect["delta_pp"] == 0 and effect["low_pp"] < 0 < effect["high_pp"]


def test_suggest_kind():
    x = {"text": "abc", "type": "PER"}
    assert suggest_kind([x], [], "abc", "valid") == "extra_mention"
    assert suggest_kind([], [x], "abc", "valid") == "omission"
    assert suggest_kind([x, x], [x], "abc", "valid") == "repeat_count"
    assert suggest_kind([x], [dict(x, type="ORG")], "abc", "valid") == "type_confusion"
    assert (
        suggest_kind([x], [dict(x, text="ab")], "abc", "valid") == "possible_boundary"
    )


def test_kaggle_version_mismatch_stages_all_six_packages(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from evaluation import runtime

    calls = []
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        runtime.versions, "distribution", lambda _: SimpleNamespace(version="5.20.2")
    )
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda args, check: calls.append(args)
    )
    old_paths = sys.path.copy()
    (target,) = runtime.prepare_libraries()
    (command,) = calls
    assert command[command.index("--target") + 1] == target
    assert "--no-deps" in command and "--ignore-installed" in command
    assert sys.path == old_paths
    assert {arg for arg in command if "==" in arg} == {
        f"{k}=={v}" for k, v in runtime.PINS.items()
    }


def test_preloaded_modules_and_pythonpath_are_isolated(tmp_path, monkeypatch, capsys):
    # Reproduce a stale module in memory plus conflicting packages on PYTHONPATH.
    from evaluation.runtime import prepare_libraries, run_isolated

    libraries = prepare_libraries()
    for name in [
        "transformers",
        "accelerate",
        "huggingface_hub",
        "tokenizers",
        "safetensors",
        "peft",
    ]:
        monkeypatch.setitem(sys.modules, name, None)
        (tmp_path / f"{name}.py").write_text(
            "raise RuntimeError('stale import')", encoding="utf8"
        )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    run_isolated(
        libraries,
        """
import importlib
assert sys.flags.isolated and sys.flags.no_site
for name, version in PINS.items():
    lib = importlib.import_module(name.replace("-", "_"))
    assert lib.__version__ == version
print("Correct versions loaded")
""",
    )
    assert "Correct versions loaded" in capsys.readouterr().out
    assert sys.modules["transformers"] is None


def test_replay_full_notebook(tmp_path, monkeypatch):
    # Swap only GPU setup, downloads and the two expensive generation passes.
    # Use the frozen baseline as identical input to all systems. Every paired
    # interval must collapse to zero. All archives stay in temporary storage.
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    work = tmp_path / "clean"
    work.mkdir()
    monkeypatch.chdir(work)
    shutil.copyfile(DOWNLOADS / "qlora_results.zip", work / "qlora_results.zip")
    archive = cached_archive()
    baseline, expected, raw = saved_baseline(blobs()[1])
    inputs = load_split(archive, "test_inputs.jsonl")
    tok = AutoTokenizer.from_pretrained(
        ROOT / ".cache", local_files_only=True, padding_side="left"
    )
    encoded = generation.encode_inputs(inputs, tok, baseline["instruction"], 32768, 512)
    assert [(len(i["prompt"]), i["sentence_tokens"]) for i in encoded] == [
        (r["prompt_tokens"], r["sentence_tokens"]) for r in raw
    ]
    assert generation.generation_config(tok, 512).to_dict() == baseline["generation"]
    ns = {"__name__": "__main__"}
    for label, body in notebook_cells().items():
        if label == "locate":
            body = body.replace('Path("/kaggle/input")', 'Path("no_inputs")')
        if label == "worker-start":
            body = (
                body[: body.index("if not torch.cuda.is_available()")]
                + body[body.index("import accelerate, transformers") :]
            )
            body = body.replace("torch.cuda.get_device_name(0)", repr("local replay"))
        if label == "inputs":
            body = body.replace(
                "archive = download_test_archive()", f"archive = Path({str(archive)!r})"
            )
        if label == "run-inference":
            ns["LOAD_MODEL"] = ns["LOAD_MODEL"].replace(
                "folder = fetch_model()\ntokenizer, base = load_model(folder)",
                "from transformers import Qwen2Config, Qwen2ForCausalLM\n"
                + inspect.getsource(stub_base)
                + "\ntokenizer, base = None, stub_base()",
            )
            ns["MAIN_PASS"] = f"""
baseline, expected, raw = saved_baseline({blobs()[1]!r})
def run_inference(inps, model, tokenizer, instruction, folder, seed, batch_size, max_new):
    assert (seed, batch_size, max_new) == (42, 8, 512) and instruction == baseline["instruction"]
    assert inps == inputs
    folder.mkdir()
    (folder / "raw_generations.jsonl").write_bytes(b"".join(json_bytes(r) for r in raw))
    return dict(baseline)
""" + ns["MAIN_PASS"]
        execute(ns, label, body)
    assert ns["summaries"]["baseline"] == expected
    assert ns["summaries"]["checkpoint_626"] == expected
    assert all(x["low_pp"] == x["high_pp"] == 0 for x in ns["paired"]["baseline"])
    with zipfile.ZipFile(ns["bundle"]) as z:
        assert not z.testzip()
        for file in ("protocol.json", "checkpoint_626/run.json", "mlp_off/run.json"):
            metadata = json.loads(z.read(file))
            assert all(metadata[k] == v for k, v in CHECKPOINT.items())
        assert "validation loss 0.091858" in z.read("evaluation.md").decode()
        assert len(z.read("predictions.jsonl").splitlines()) == 867
        with zipfile.ZipFile(DOWNLOADS / "baseline_results.zip") as b:
            assert z.read("predictions.jsonl") == b.read("scored_entities.jsonl")
        rows = [json.loads(s) for s in z.read("review_sample.jsonl").splitlines()]
        assert len({r["id"] for r in rows}) == 40
        assert all(r["fp"] + r["fn"] > 0 for r in rows)
        assert all(not name.endswith("safetensors") for name in z.namelist())
        assert set(z.namelist()) == set(json.loads(z.read("sha256.json"))) | {
            "sha256.json"
        }
