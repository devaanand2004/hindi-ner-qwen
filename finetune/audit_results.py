"""Check a saved Part 3 run offline using the original tokenizer and processed rows."""

import csv
import hashlib
import io
import json
import math
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load
from transformers import AutoTokenizer

from baseline.evaluation import ARCHIVE_SHA, DATASET_REVISION, sha256_file
from baseline.generation import MODEL_ID, MODEL_REVISION, TOKENIZER_SHA, WEIGHTS_SHA
from finetune.build_notebook import ROOT, TASK, specs_from_exports
from finetune.data import encode_split
from finetune.settings import CFG

WEIGHTS = "adapter/adapter_model.safetensors"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_zip(path):
    members = {
        "run.json",
        "steps.csv",
        "epochs.csv",
        "task_instruction.txt",
        "adapter/adapter_config.json",
        WEIGHTS,
        "adapter/README.md",
        "loss_curve.png",
    }
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == sorted(members | {"sha256.json"})
        assert sum(f.file_size for f in z.infolist()) <= 100_000_000
        assert z.testzip() is None
        files = {name: z.read(name) for name in members}
        assert {k: digest(v) for k, v in files.items()} == json.loads(
            z.read("sha256.json")
        )
    return files


def check_adapter(files, run):
    conf = json.loads(files["adapter/adapter_config.json"])
    assert conf["base_model_name_or_path"] == run["base_model"] == MODEL_ID
    assert conf["revision"] == run["revision"] == MODEL_REVISION
    assert conf["peft_type"] == "LORA" and conf["task_type"] == "CAUSAL_LM"
    assert conf["r"] == CFG["rank"] and conf["lora_alpha"] == CFG["alpha"]
    assert conf["lora_dropout"] == CFG["dropout"] and conf["inference_mode"]
    assert set(conf["target_modules"]) == set(CFG["targets"])
    shapes = {
        "q_proj": (896, 896),
        "k_proj": (896, 128),
        "v_proj": (896, 128),
        "o_proj": (896, 896),
        "gate_proj": (896, 4864),
        "up_proj": (896, 4864),
        "down_proj": (4864, 896),
    }
    expected = {}
    for i in range(24):
        for key, (inputs, outputs) in shapes.items():
            group = "mlp" if 4864 in (inputs, outputs) else "self_attn"
            prefix = f"base_model.model.model.layers.{i}.{group}.{key}"
            expected[prefix + ".lora_A.weight"] = (conf["r"], inputs)
            expected[prefix + ".lora_B.weight"] = (outputs, conf["r"])
    state = load(files[WEIGHTS])
    assert set(state) == set(expected)
    for name, t in state.items():
        assert t.shape == expected[name] and t.dtype == np.float32
        assert np.isfinite(t).all() and np.any(t != 0), name
    assert (
        sum(t.size for t in state.values())
        == run["parameters"]["adapter_parameters"]
        == 8798208
    )
    assert run["parameters"]["base_parameters"] == 494032768


def check_data(run):
    specs = specs_from_exports()
    cache = ROOT / ".cache"
    for name, sha in TOKENIZER_SHA.items():
        assert sha256_file(cache / name) == sha
    tokenizer = AutoTokenizer.from_pretrained(cache, local_files_only=True)
    for name, key in [("train", run["variant"]), ("validation", "validation")]:
        spec = specs[key]
        local = ROOT / "data/processed" / spec["filename"]
        assert sha256_file(local) == spec["sha256"] == run[name]["sha256"]
        rows = [json.loads(line) for line in local.read_bytes().splitlines()]
        encoded, stats = encode_split(rows, tokenizer, TASK, spec, CFG["max_length"])
        assert run[name] == {**stats, "sha256": spec["sha256"]}
        if name == "train":
            counts = [r["count"] for r in encoded]
    return counts


def table(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf8"))))


def check_steps(files, run, counts):
    steps, epochs = table(files["steps.csv"]), table(files["epochs.csv"])
    batch = CFG["accumulate"] * CFG["micro_batch"]
    n = math.ceil(len(counts) / batch)
    size = n * CFG["epochs"]
    assert len(steps) == run["steps"] == size
    assert len(epochs) == len(run["epochs"]) == CFG["epochs"]
    warm = math.ceil(size * CFG["warmup_ratio"])
    for epoch, (entry, row) in enumerate(zip(run["epochs"], epochs, strict=True), 1):
        assert {k: str(v) for k, v in entry.items()} == row
        assert entry["epoch"] == epoch and entry["step"] == epoch * n
        assert 0 < entry["validation_loss"] < math.inf
        shuffled = counts.copy()
        random.Random(CFG["seed"] + epoch).shuffle(shuffled)
        loss = 0.0
        for j, s in enumerate(steps[(epoch - 1) * n : epoch * n]):
            step = (epoch - 1) * n + j + 1
            group = shuffled[j * batch : (j + 1) * batch]
            assert int(s["step"]) == step and int(s["epoch"]) == epoch
            assert all(math.isfinite(float(v)) for v in s.values())
            assert (
                0 < float(s["grad_norm"])
                and 0 < float(s["train_loss"])
                and 0 < float(s["scale"])
            )
            assert int(s["rows"]) == len(group) and int(s["target_tokens"]) == sum(
                group
            )
            fraction = (
                step / warm
                if step <= warm
                else 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (size - warm))
            )
            assert math.isclose(float(s["lr"]), fraction * CFG["lr"], rel_tol=1e-10)
            loss += float(s["train_loss"]) * sum(group)
        assert math.isclose(loss / sum(counts), entry["train_loss"], abs_tol=1e-10)
    assert sum(int(s["overflow_retries"]) for s in steps) == run["overflow_retries"]
    best = min(run["epochs"], key=lambda r: r["validation_loss"])
    assert best == run["selected"] and best["adapter_sha256"] == digest(files[WEIGHTS])
    assert math.isclose(
        best["validation_loss"],
        run["reloaded_validation_loss"],
        rel_tol=2e-4,
        abs_tol=1e-5,
    )
    for key in ["train_seconds", "validation_seconds"]:
        assert math.isclose(run[key], sum(r[key] for r in run["epochs"]))
    return best


def audit(path):
    if not __debug__:
        raise RuntimeError("Run without -O so integrity checks are active")
    files = read_zip(path)
    run = json.loads(files["run.json"])
    assert run["variant"] in ("main", "ablation") and run["config"] == CFG
    assert (
        run["weights_sha256"] == WEIGHTS_SHA
        and run["tokenizer_sha256"] == TOKENIZER_SHA
    )
    assert (
        run["source_revision"] == DATASET_REVISION
        and run["archive_sha256"] == ARCHIVE_SHA
    )
    assert files["task_instruction.txt"].decode().strip() == TASK == run["instruction"]
    assert run["instruction_sha256"] == digest(TASK.encode())
    check_adapter(files, run)
    best = check_steps(files, run, check_data(run))
    a, b, c = [r["validation_loss"] for r in run["epochs"]]
    print("Verified adapter and logs", best)
    print("Successive relative changes in validation loss", b / a - 1, c / b - 1)
    print("ZIP", sha256_file(path))
    print(
        "GPU wall minutes",
        run["gpu_wall_seconds"] / 60,
        "peak GiB",
        run["peak_training_allocated_bytes"] / 2**30,
    )
    return run


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
