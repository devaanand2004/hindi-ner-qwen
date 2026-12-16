"""Read the exact saved adapter, and verify the baseline without re-generating it."""

import base64
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

WEIGHT_NAME = "adapter_model.safetensors"
CHECKPOINT = {
    "training_run": "Original Part 3 QLoRA run",
    "epoch": 2,
    "step": 626,
    "validation_loss": 0.09185814363831836,
    "adapter_sha256": "d1b4c419ca61e484ef005d401600c5b26fe94c68396ac0cd8e00c21ea38eba48",
    "adapter_config_sha256": "4b501d88f9434e3483fd13d7ae4bc80fe1f207ba6d82e270f04218906551a943",
    "training_archive_sha256": "9404d7fa66caef8db3bb020f9f925fe6f8d1491218886d2eb8586f67a4d8655d",
}
BASELINE_HASH = "9a6b00de5a493aca33b2b6dae32b8ba5de0b520f06b14e7e2c9ed8b2eda62326"
BASELINE_RAW = "65a24f18b70571dc97495e2d63b81582a9b8222e16f744f0eee46da94860aac3"
WEIGHT_SIZE = 35237104


def digest(data):
    return hashlib.sha256(data).hexdigest()


def candidates(root):
    root = Path(root)
    if root.is_file():
        yield root
    elif root.is_dir():
        # Covers a saved notebook output, an expanded archive and the live training session.
        for name in ("qlora_results*.zip", WEIGHT_NAME):
            yield from sorted(root.rglob(name))


def checkpoint_bytes(path):
    if path.name == WEIGHT_NAME and path.stat().st_size == WEIGHT_SIZE:
        yield path.read_bytes()
    elif path.suffix.lower() == ".zip" and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for entry in z.infolist():
                if (
                    Path(entry.filename).name == WEIGHT_NAME
                    and entry.file_size == WEIGHT_SIZE
                ):
                    yield z.read(entry)


def locate_adapter(roots, config64):
    # No archive extraction or executable model code. Only the verified bytes are staged.
    config = base64.b64decode(config64, validate=True)
    if digest(config) != CHECKPOINT["adapter_config_sha256"]:
        raise ValueError("Corrupted checkpoint 626 configuration")
    expected = CHECKPOINT["adapter_sha256"]
    found_weights = False
    for root in roots:
        for path in candidates(root):
            for data in checkpoint_bytes(path):
                found_weights = True
                if digest(data) == expected:
                    adapter = Path(tempfile.mkdtemp(prefix="verified_626_"))
                    (adapter / WEIGHT_NAME).write_bytes(data)
                    (adapter / "adapter_config.json").write_bytes(config)
                    print(
                        f"Verified checkpoint 626 · epoch 2 · validation loss {CHECKPOINT['validation_loss']:.6f}"
                    )
                    print("Adapter SHA-256", expected, "from", path)
                    return adapter
    hint = "Attach the original qlora_results.zip (validation loss 0.091858) as a private input."
    if found_weights:
        raise ValueError(
            f"Found different weights. Expected {CHECKPOINT['training_run']} with SHA-256 {expected}. "
            f"{hint} Do not retrain or change the expected hash."
        )
    raise FileNotFoundError(
        f"Checkpoint 626 is unavailable. {hint} The training .ipynb alone has no weights."
    )


def verify_loaded(model, folder):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(str(folder / WEIGHT_NAME), device="cpu")
    active = get_peft_model_state_dict(model, save_embedding_layers=False)
    if (
        len(active) != 336
        or set(active) != set(saved)
        or sum(t.numel() for t in active.values()) != 8798208
        or any(p.requires_grad for p in model.parameters())
        or model.training
    ):
        raise ValueError("Unexpected adapter, parameters or training mode")
    for name, tensor in active.items():
        if not torch.equal(tensor.detach().cpu(), saved[name]):
            raise ValueError("Checkpoint did not load exactly: " + name)
    print("All 336 LoRA tensors match the audited export.")


def saved_baseline(payload):
    data = base64.b64decode(payload, validate=True)
    if digest(data) != BASELINE_HASH:
        raise ValueError("Embedded Part 1 archive changed")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupted Part 1 files")
        for name, sha in json.loads(z.read("sha256.json")).items():
            if digest(z.read(name)) != sha:
                raise ValueError("Baseline digest mismatch for " + name)
        raw = z.read("raw_generations.jsonl")
        info = json.loads(z.read("run.json"))
        summary = json.loads(z.read("metrics.json"))
    if digest(raw) != BASELINE_RAW or info["raw_sha256"] != BASELINE_RAW:
        raise ValueError("Expected original baseline generations")
    return info, summary, [json.loads(line) for line in raw.splitlines()]


def verify_comparable(reference, current, raw_reference, raw_now):
    for key in (
        "model",
        "revision",
        "weights_sha256",
        "tokenizer_hashes",
        "dtype",
        "attention",
        "batch_size",
        "generation",
        "instruction",
        "instruction_sha256",
        "input_sha256",
        "rows",
        "seed",
        "context",
    ):
        if reference[key] != current[key]:
            raise ValueError(f"Protocol changed for {key}")
    for a, b in zip(raw_reference, raw_now, strict=True):
        if any(a[k] != b[k] for k in ("id", "prompt_tokens", "sentence_tokens")):
            raise ValueError("Input order or tokenization changed")
        if not (1 <= b["generated_tokens"] <= 512 and b["finish"] in ("eos", "length")):
            raise ValueError("Invalid generation record")
