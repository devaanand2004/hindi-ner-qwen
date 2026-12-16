"""Run the model in a clean interpreter, independent of notebook imports."""

import importlib.metadata as versions
import subprocess
import sys
import tempfile
from pathlib import Path

PINS = {
    "transformers": "4.57.3",
    "huggingface-hub": "0.36.0",
    "tokenizers": "0.22.1",
    "safetensors": "0.6.2",
    "peft": "0.18.1",
    "accelerate": "1.12.0",
}


def prepare_libraries():
    # Keep CUDA PyTorch and the other system dependencies. Never replace kernel modules.
    paths = []
    for name, version in PINS.items():
        try:
            package = versions.distribution(name)
        except versions.PackageNotFoundError:
            break
        if package.version != version:
            break
        paths.append(str(package.locate_file("")))
    else:
        return list(dict.fromkeys(paths))

    target = tempfile.mkdtemp(prefix="hi_eval_libs_")
    print("Installing the six pinned model packages into a temporary directory.")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--ignore-installed",
            "--quiet",
            "--disable-pip-version-check",
            "--retries",
            "4",
            "--timeout",
            "120",
            "--target",
            target,
            *[f"{k}=={v}" for k, v in PINS.items()],
        ],
        check=True,
    )
    return [target]


def run_isolated(libraries, script, **settings):
    # -I -S skips user hooks, PYTHONPATH and startup imports. Only restore the
    # pinned libraries and installed package directories after the standard library.
    deps = [
        p for p in sys.path if p and Path(p).name in ("site-packages", "dist-packages")
    ]
    paths = list(dict.fromkeys([*libraries, *deps]))
    prelude = (
        f"import sys\nsys.path.extend({paths!r})\n"
        f"PINS = {PINS!r}\nSETTINGS = {settings!r}\n"
    )
    with tempfile.TemporaryDirectory(prefix="hi_eval_worker_") as folder:
        entry = Path(folder) / "evaluate.py"
        entry.write_text(prelude + script, encoding="utf-8")
        command = [sys.executable, "-I", "-S", "-X", "utf8", "-u", str(entry)]
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as child:
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                status = child.wait()
            except BaseException:
                child.kill()
                raise
        if status:
            raise RuntimeError(
                f"Evaluation process stopped (exit {status}). See the traceback above."
            )
