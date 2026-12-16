"""CPU pipeline. Run under Python 3.12 from the project root."""

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil

from src.common import A, D, E, H, I, R, S, config, digest, js, read, save, sha, sources
from src.eda import eda, inventory
from src.leakage_detection import detect
from src.noise_analysis import investigate
from src.prepare_datasets import build
from src.tokenizer_analysis import tokenize
from src.validate_outputs import validate


def hashes():
    paths = [p for d in (D, E, S, H / "data") for p in d.iterdir() if p.is_file()] + [
        R / "selected_ids.csv"
    ]
    return {p.as_posix(): sha(p) for p in paths}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O. Assertions are mandatory.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument(
        "--stage",
        choices=["all", "analysis", "export", "verify", "reports"],
        default="all",
    )
    parser.add_argument("--force-tokenize", action="store_true")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Rebuild all datasets twice and compare byte hashes",
    )
    args = parser.parse_args()
    c = config(args.config)
    sources(c)
    os.environ.update(
        MPLCONFIGDIR=str(Path(".cache/mpl").resolve()),
        IPYTHONDIR=str(Path(".cache/ipy").resolve()),
        JUPYTER_RUNTIME_DIR=str(Path(".cache/jupyter").resolve()),
    )
    fingerprint = digest(
        js(c)
        + sha("configs/task_instruction.txt")
        + sha("requirements.txt")
        + "".join(
            sha("src/" + p + ".py")
            for p in [
                "common",
                "eda",
                "leakage_detection",
                "noise_analysis",
                "bio_conversion",
                "tokenizer_analysis",
                "sampling",
                "prepare_datasets",
            ]
        )
    )
    stamp = I / "analysis.json"
    timing = dict(
        python=platform.python_version(),
        available_bytes=psutil.virtual_memory().available,
        steps={},
        fingerprint=fingerprint,
    )

    def run(name, fn, *a):
        print("Running", name, flush=True)
        t = time.perf_counter()
        fn(*a)
        info = psutil.Process().memory_info()
        timing["steps"][name] = dict(
            seconds=round(time.perf_counter() - t, 2),
            peak_working_set_bytes=getattr(info, "peak_wset", info.rss),
        )
        save(A / ("runtime_" + args.stage + ".json"), timing)

    if args.stage in ("all", "analysis"):
        save(stamp, {})
        run("inventory", inventory)
        run("leakage", detect)
        run("tokenizer", tokenize, c, args.force_tokenize)
        run("eda", eda)
        run("noise", investigate, c)
        files = [p for p in I.iterdir() if p != stamp] + [
            R / p
            for p in [
                "train_eda.json",
                "validation_eda.json",
                "dataset_inventory.csv",
                "label_noise_summary.csv",
                "within_split_duplicates.csv",
                "cross_split_overlap_before.csv",
            ]
        ]
        save(stamp, dict(key=fingerprint, files={str(p): sha(p) for p in files}))
    else:
        meta = read(stamp) if stamp.exists() else {}
        if meta.get("key") != fingerprint or any(
            not Path(p).exists() or sha(p) != h for p, h in meta["files"].items()
        ):
            raise RuntimeError("Missing or stale analysis. Run the full pipeline.")
    if args.stage == "analysis":
        return
    if args.stage in ("all", "export"):
        run("export", build, c)
        one = hashes()
        replayed = False
        if args.replay:
            run("replay", build, c)
            assert hashes() == one, "Reproduction mismatch"
            replayed = True
        save(A / "exports.json", dict(key=fingerprint, files=one, replayed=replayed))
    published = read(A / "exports.json")
    assert published["key"] == fingerprint and published["files"] == hashes(), (
        "Stale exports"
    )
    if args.stage != "reports":
        run("validate", validate, c)
        save(
            A / "verified.json",
            dict(
                export=sha(A / "exports.json"), checks=sha(R / "validation_checks.json")
            ),
        )
    if args.stage in ("all", "reports"):
        assert read(A / "verified.json") == dict(
            export=sha(A / "exports.json"), checks=sha(R / "validation_checks.json")
        )
        from src.documentation import documents
        from src.figures import figures
        from src.notebooks import notebooks

        run("figures", figures)
        run("tests", tests)
        run("reports", documents, c)
        run("notebooks", notebooks)
        sources(c)
    print("Completed", args.stage)


def tests():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
        check=False,
        capture_output=True,
        text=True,
    )
    print(result.stdout, result.stderr)
    result.check_returncode()
    (R / "pytest.txt").write_text(result.stdout, encoding="utf8")


if __name__ == "__main__":
    main()
