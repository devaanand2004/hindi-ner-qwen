"""Prepare a fresh Kaggle session without replacing its GPU-enabled PyTorch."""

import importlib.metadata as versions
import os
import platform
import subprocess
import sys
import tempfile
import time

session_start = time.perf_counter()
os.environ.update(
    HF_HUB_DISABLE_XET="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    HF_HUB_ETAG_TIMEOUT="45",
    HF_HUB_DOWNLOAD_TIMEOUT="180",
    TOKENIZERS_PARALLELISM="false",
    USE_TF="0",
    USE_FLAX="0",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "Enable a Kaggle GPU (prefer T4), restart the session and run all cells."
    )
torch.cuda.set_device(0)
DEVICE = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)
native_bf16 = props.major >= 8 and torch.cuda.is_bf16_supported()
DTYPE = torch.bfloat16 if native_bf16 else torch.float16
free, total = torch.cuda.mem_get_info()
print(
    f"{props.name} · {free / 2**30:.1f}/{total / 2**30:.1f} GiB free · {DTYPE} · CUDA {torch.version.cuda}"
)
if props.major < 6 or (
    int(torch.version.cuda.split(".")[0]) >= 13 and (props.major, props.minor) < (7, 5)
):
    raise RuntimeError(
        "This GPU/CUDA pair lacks an NF4 kernel. Select a T4 or newer GPU."
    )
if free < 9 * 2**30:
    print(
        "Limited free memory. Use a fresh T4 session if the long-batch check exceeds capacity."
    )

PINS = {
    "transformers": "4.57.3",
    "huggingface-hub": "0.36.0",
    "tokenizers": "0.22.1",
    "safetensors": "0.6.2",
    "peft": "0.18.1",
    "accelerate": "1.12.0",
    "bitsandbytes": "0.49.2",
}


def installed(name):
    try:
        return versions.version(name)
    except versions.PackageNotFoundError:
        return None


if any(installed(k) != v for k, v in PINS.items()):
    packages = tempfile.mkdtemp(prefix="hi_qlora_libs_")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--quiet",
            "--disable-pip-version-check",
            "--retries",
            "4",
            "--timeout",
            "120",
            "--target",
            packages,
            *[f"{k}=={v}" for k, v in PINS.items()],
        ],
        check=True,
    )
    sys.path.insert(0, packages)

import accelerate
import bitsandbytes as bnb
import huggingface_hub
import numpy as np
import peft
import safetensors
import tokenizers
import transformers

loaded = {
    m.__name__.replace("_", "-"): m.__version__
    for m in (
        transformers,
        huggingface_hub,
        tokenizers,
        safetensors,
        peft,
        accelerate,
        bnb,
    )
}
if loaded != PINS:
    raise RuntimeError(f"Start a fresh Kaggle session before Run All. Loaded {loaded}")
runtime = {
    "python": platform.python_version(),
    "packages": loaded,
    "torch": str(torch.__version__),
    "numpy": np.__version__,
    "cuda": torch.version.cuda,
    "gpu": props.name,
    "devices_used": 1,
    "capability": [props.major, props.minor],
    "gpu_total_bytes": total,
    "gpu_free_start_bytes": free,
    "native_bf16": native_bf16,
    "compute_dtype": str(DTYPE),
}
print(runtime)
# Exercise the actual NF4 forward and backward kernels before any large downloads.
probe = bnb.nn.Linear4bit(
    128, 128, compute_dtype=DTYPE, quant_type="nf4", compress_statistics=True
).to(DEVICE)
probe_input = torch.randn(2, 128, dtype=DTYPE, device=DEVICE, requires_grad=True)
probe(probe_input).float().sum().backward()
if not torch.isfinite(probe_input.grad).all():
    raise FloatingPointError("GPU failed the NF4 gradient check")
del probe, probe_input
print("NF4 GPU check passed.")
