"""Assemble the small Part 4 upload. Requires only local audited inputs at build time."""

import argparse
import ast
import base64
import hashlib
import json
import textwrap
import zipfile
from pathlib import Path

import nbformat as nb

from evaluation.checkpoint import BASELINE_HASH, CHECKPOINT, digest

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks/07_Qwen_Hindi_NER_Evaluation_626_Kaggle.ipynb"
DOWNLOADS = Path.home() / "Downloads"


def source(name):
    code = (ROOT / (name + ".py")).read_text("utf8")
    skip = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            ("baseline.", "evaluation.")
        ):
            skip.update(range(node.lineno, node.end_lineno + 1))
    return "\n".join(
        line for i, line in enumerate(code.splitlines(), 1) if i not in skip
    ).strip()


def embedded(key, blob):
    chunks = textwrap.wrap(base64.b64encode(blob).decode(), 800)
    return key + " = (\n" + "\n".join("    " + repr(chunk) for chunk in chunks) + "\n)"


def build(baseline, trained):
    baseline_bytes = baseline.read_bytes()
    if digest(baseline_bytes) != BASELINE_HASH:
        raise ValueError("Expected the audited Part 1 archive")
    if digest(trained.read_bytes()) != CHECKPOINT["training_archive_sha256"]:
        raise ValueError(
            "Expected the original audited Part 3 archive with validation loss 0.091858"
        )
    with zipfile.ZipFile(trained) as z:
        config = z.read("adapter/adapter_config.json")
        training = json.loads(z.read("run.json"))
        if (
            digest(z.read("adapter/adapter_model.safetensors"))
            != CHECKPOINT["adapter_sha256"]
            or digest(config) != CHECKPOINT["adapter_config_sha256"]
            or any(
                training["selected"][key] != CHECKPOINT[key]
                for key in ("epoch", "step", "validation_loss", "adapter_sha256")
            )
        ):
            raise ValueError("Expected the audited checkpoint 626")
    task = (ROOT / "configs/task_instruction.txt").read_text("utf8").strip()
    assert task == training["instruction"]
    cells = []

    def md(s):
        cell = nb.v4.new_markdown_cell(s.strip())
        cell.id = hashlib.sha256(cell.source.encode()).hexdigest()[:12]
        cells.append(cell)

    def code(name, s, hide=False):
        cell = nb.v4.new_code_cell(s.strip())
        cell.id = name
        compile(cell.source, name, "exec")
        if hide:
            cell.metadata.jupyter = {"source_hidden": True}
        cells.append(cell)

    def worker_code(name, key, body, hide=False):
        # Preserve exact Python source and backslashes inside a readable notebook cell.
        compile(body.strip(), name, "exec")
        code(name, key + " = r'''\n" + body.strip() + "\n'''", hide)

    md("""
# Hindi named entity recognition · checkpoint 626
**Part 4** &nbsp; / &nbsp; Qwen2.5-0.5B-Instruct &nbsp; / &nbsp; Naamapadam Hindi · all 867 official test positions

**Original Part 3 run · epoch 2 · validation loss 0.091858**  
Keep your private input from `qlora_results.zip` attached. Its dataset title can be anything. Kaggle can expand the ZIP into the `adapter` folder automatically. Enable Internet and a T4 GPU, then select **Run All**. The first check verifies the weights before downloading the public model and test archive. The original Part 1 answers are included here.

**Question**  Does the adapter selected by validation loss improve exact entity extraction and JSON validity? Epoch 2, step 626 was selected before evaluation. The submission always uses that checkpoint. An additional pass measures what changes when its feed-forward LoRA updates are disabled. There is no training or test-driven selection.

**Deliverable**  Download **`evaluation_results.zip`**. It contains the submission `predictions.jsonl`, comparison tables, paired intervals, a plot, raw answers, run details, checksums and a private review sample. Keep the ZIP private because the sample includes reference labels. Only the main schema-only prediction file is intended for submission.

[Model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Dataset](https://huggingface.co/datasets/ai4bharat/naamapadam) · [Paper](https://arxiv.org/abs/2212.10168) · [PEFT](https://huggingface.co/docs/peft/index)

OpenAI Codex assisted with notebook implementation and verification.
""")
    md("""
## 1 · Find the frozen adapter first

Only a byte-for-byte match to the previously audited weights can pass. This works with the original ZIP, a Kaggle-expanded copy or the exact saved epoch directory. The adapter configuration is embedded. Model weights, reference labels and credentials are excluded from this notebook. If no exact match exists, the run stops before downloading Qwen.
""")
    code("checkpoint-tools", source("evaluation/checkpoint"))
    code("checkpoint-config", embedded("CONFIG64", config), True)
    code(
        "locate",
        f"""
WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
adapter_dir = locate_adapter([Path("/kaggle/input"), WORK], CONFIG64)
OUT = Path(tempfile.mkdtemp(prefix="eval_626_", dir=WORK))
INSTRUCTION = {task!r}
print("Output folder", OUT)
""",
    )
    md("""
## 2 · Isolate the baseline runtime

A fresh Python process uses six pinned packages and Kaggle's CUDA PyTorch. Earlier notebook imports cannot change the versions loaded there. No kernel restart is needed. The setup and inference cells below store the worker code as plain Python text. Section 3 verifies the runtime and section 7 runs both passes. We use the original FP16 base, SDPA and a separate, unmerged PEFT adapter in evaluation mode. NF4 was used for training. This experiment compares generation on the same FP16 base for both systems.
""")
    code(
        "runtime", source("evaluation/runtime") + "\n\nlibraries = prepare_libraries()"
    )
    worker_code(
        "worker-start",
        "WORKER_START",
        """
import os, random
os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                  HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_ETAG_TIMEOUT="45", HF_HUB_DOWNLOAD_TIMEOUT="180",
                  TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU, preferably T4, and run from the first cell.")
import accelerate, transformers, huggingface_hub, tokenizers, safetensors, peft
import numpy as np
from peft import PeftModel
loaded = {m.__name__.replace("_","-"):m.__version__
          for m in (transformers,huggingface_hub,tokenizers,safetensors,peft,accelerate)}
if loaded != PINS:
    raise RuntimeError(f"Isolated process expected {PINS} but loaded {loaded}")
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
print("Verified isolated runtime", torch.cuda.get_device_name(0), torch.__version__, loaded)
""",
    )
    md("""
## 3 · Recreate the protected inputs

The Hindi release, paper and assessment agree on 867 test positions. Reconstruct sentence strings in source order, including repeated and empty rows. Only the ID and original joined sentence leave the input loader. The SHA-256 hash must match the Part 2 input export. Gold decoding waits until both generation passes finish.
""")
    data_code = source("baseline/evaluation")
    code("source", data_code)
    common = source("evaluation/checkpoint") + "\n\n" + data_code
    comparison = source("evaluation/compare")
    common += (
        "\n\n"
        + comparison[
            comparison.index("def save_json") : comparison.index("def counts_for")
        ]
    )
    worker_code("worker-helpers", "WORKER_HELPERS", common, True)
    code(
        "inputs",
        """
setup = WORKER_START + WORKER_HELPERS + r'''
archive = download_test_archive()
Path(SETTINGS["archive_file"]).write_text(str(archive.resolve()), encoding="utf8")
'''
with tempfile.TemporaryDirectory(prefix="hi_eval_input_") as temp:
    pointer = Path(temp) / "archive_path.txt"
    run_isolated(libraries, setup, archive_file=str(pointer))
    archive = Path(pointer.read_text(encoding="utf8"))
inputs = load_split(archive, "test_inputs.jsonl")
print(f"Verified {len(inputs)} rows · {sum(not row['sentence'] for row in inputs)} empty sentences")
print("Input SHA-256",EXPECTED["test_inputs.jsonl"])
""",
    )
    md("""
## 4 · Freeze the scoring rules

Use the Part 1 scorer unchanged. Accept exactly one JSON object whose only field is an entity list. Each entity must contain exactly a nonblank text string and a supported type. Invalid JSON and schema failures are counted separately. Both map to empty predictions and all reference mentions on those rows are missed.

Match exact (text, type) pairs within each sentence, one occurrence at a time. There is no normalization, repair or removal of ungrounded predictions. An extra occurrence is a false positive. Overall F1 uses pooled counts. Empty rows stay in the invalid-rate denominator. A zero metric denominator yields zero.
""")
    code("scorer", source("baseline/scoring"))
    code(
        "sanity",
        """
p = {"text":"नाम","type":"PER"}
assert parse_answer('{"entities":[]}') == ([], "valid")
assert parse_answer('{"entities":[],"entities":[]}')[1] == "invalid_json"
assert parse_answer('{"entities":[{"text":"X","type":"OTHER"}]}')[1] == "invalid_schema"
assert mention_counts([p,p],[p]) == [[1,1,0],[0,0,0],[0,0,0]]
assert metrics([1,1,2])["f1"] == 0.4
print("Scorer checks passed ·",SCORER_VERSION)
""",
    )
    md("""
## 5 · Load the fixed model and check all adapter tensors

The tokenizer, base weights and instruction are pinned to the original run. Check all 336 trained matrices against the saved adapter after loading. Greedy decoding uses a single beam, batch size 8, left padding, 512 **new** tokens and the same stop IDs. No prompt is truncated. Only the sentence and system instruction reach the model.
""")
    gen = source("baseline/generation").replace(
        'desc="Zero-shot batches"', 'desc="Official test batches"'
    )
    worker_code("generation", "GENERATION", gen[: gen.index("def task_turns")])
    worker_code("decode", "DECODE", gen[gen.index("def task_turns") :])
    code("comparison", comparison)
    worker_code(
        "intervention",
        "INTERVENTION",
        source("evaluation/experiment").split("def score_system")[0],
    )
    worker_code(
        "load-model",
        "LOAD_MODEL",
        """
adapter_dir = Path(SETTINGS["adapter"])
OUT = Path(SETTINGS["out"])
INSTRUCTION = SETTINGS["instruction"]
inputs = load_split(Path(SETTINGS["archive"]), "test_inputs.jsonl")
if digest((adapter_dir / WEIGHT_NAME).read_bytes()) != CHECKPOINT["adapter_sha256"]:
    raise ValueError("Adapter changed after verification")
if digest((adapter_dir / "adapter_config.json").read_bytes()) != CHECKPOINT["adapter_config_sha256"]:
    raise ValueError("Adapter config changed after verification")
folder = fetch_model()
tokenizer, base = load_model(folder)
model = PeftModel.from_pretrained(base, str(adapter_dir), local_files_only=True, is_trainable=False)
model.requires_grad_(False).eval()
verify_loaded(model,adapter_dir)
mlp_layers,attention_layers = split_layers(model)
print(f"Active projections · {len(mlp_layers)} feed-forward and {len(attention_layers)} attention")
print(INSTRUCTION)
""",
    )
    md("""
## 6 · Generate the submission answers

One unrelated warm-up precedes timing. Wall time includes prompt preparation, generation, decoding and raw writes. Synchronized generation time covers only generate calls. Raw answers are saved unchanged, hashed and re-read in the original order. We keep length-limited generations and never retry based on answer quality.
""")
    worker_code(
        "main-pass",
        "MAIN_PASS",
        """
print("Generating checkpoint 626 predictions")
main_run, main_raw = record_pass(inputs,model,tokenizer,INSTRUCTION,OUT,"checkpoint_626",CHECKPOINT)
print("Raw SHA-256",main_run["raw_sha256"])
""",
    )
    md("""
## 7 · Controlled inference ablation

Part 3 adapted both attention and feed-forward projections. Disable the **72 feed-forward LoRA updates** while retaining their frozen base layers and the 96 attention updates. Keep model, sentences, tokenization, prompt, precision, order, batch size, and decoding fixed. This measures the contribution of those updates at inference after joint training. It does not test the earlier proposed data cleaning experiment, which would require separate training. Restore the adapter immediately afterward. This pass cannot change the chosen submission.
""")
    worker_code(
        "ablation-pass",
        "ABLATION_PASS",
        """
print("Generating the control predictions with MLP updates disabled")
with without_mlp_updates(model):
    ablation_run, ablation_raw = record_pass(inputs,model,tokenizer,INSTRUCTION,OUT,"mlp_off",CHECKPOINT)
verify_loaded(model,adapter_dir)
verify_comparable(main_run, ablation_run, main_raw, ablation_raw)
""",
    )
    verify = (
        gen[gen.index("MODEL_ID =") : gen.index("WEIGHTS_SHA =")]
        + gen[gen.index("def verify_raw") :]
    )
    code(
        "run-inference",
        verify
        + """

inference_script = "".join([WORKER_START, WORKER_HELPERS, GENERATION, DECODE, INTERVENTION,
                            LOAD_MODEL, MAIN_PASS, ABLATION_PASS])
run_isolated(libraries, inference_script, adapter=str(adapter_dir), out=str(OUT),
             instruction=INSTRUCTION, archive=str(archive))
def read_pass(condition):
    path = OUT / condition
    run = json.loads((path / "run.json").read_bytes())
    if run["condition"] != condition or any(run[k] != v for k, v in CHECKPOINT.items()):
        raise ValueError("Inference metadata does not match the original checkpoint")
    return run, verify_raw(path, inputs)

main_run, main_raw = read_pass("checkpoint_626")
ablation_run, ablation_raw = read_pass("mlp_off")
verify_comparable(main_run, ablation_run, main_raw, ablation_raw)
print("Both passes verified. The GPU process has finished.")
""",
    )
    md("""
## 8 · Replay the saved zero-shot answers

The compressed cell contains the verified Part 1 result archive. Verify its digest, the six member checksums and all row IDs. Recompute the original scores from raw answers using the same reference stream and reject any mismatch. The original wall time is reported separately. No baseline GPU rerun is needed.

For test references, the Part 2 readout opens a new chunk at an incompatible inside tag, leaving the source arrays unchanged. Three empty records keep their original positions.
""")
    code("frozen-baseline", embedded("BASELINE64", baseline_bytes), True)
    code(
        "baseline-replay",
        """
baseline_run, expected_scores, baseline_raw = saved_baseline(BASELINE64)
verify_comparable(baseline_run, main_run, baseline_raw, main_raw)
gold = load_split(archive,"test_gold.jsonl")
runs = {"baseline":baseline_run,"checkpoint_626":main_run,"mlp_off":ablation_run}
streams = {"baseline":baseline_raw,"checkpoint_626":main_raw,"mlp_off":ablation_raw}
print("Verified identical token counts and decoding settings across all three systems.")
""",
    )
    md("""
## 9 · Compare on the same 867 positions

Use 2,000 paired bootstrap draws with seed 42. For each draw, sample 867 positions with replacement once, aggregate each system's TP, FP and FN on those same indices, recompute precision, recall and F1, and subtract the control from checkpoint 626. Percentiles 2.5 and 97.5 give the 95% interval. The primary comparison is overall micro-F1 against the saved baseline. This measures finite-test variation for fixed models. It cannot measure training-seed variability.

The generated report and chart below use only the measured values. Horizontal segments show 95% intervals. All CSV differences are in percentage points.
""")
    exp = source("evaluation/experiment")
    code("results", exp[exp.index("def score_system") :])
    code(
        "report",
        """
from IPython.display import Markdown,display
report,summaries,paired = compare_all(OUT,inputs,gold,runs,streams,expected_scores)
display(Markdown(report))
plot_comparison(OUT,summaries,paired)
""",
    )
    md("""
## 10 · Keep the review sample private and download the results

`review_sample.jsonl` draws up to 40 distinct error positions uniformly without replacement. Only rows with a false positive or false negative qualify. The suggested category is a heuristic. Read at least 30 mistakes if available, verify the cause, count the categories and propose fixes before claiming a completed manual analysis. Do not change the model or prompt based on this review.

`predictions.jsonl` contains exactly one schema-only object per official row, with empty fallbacks for invalid answers. Raw failures remain in the archive for honest scoring. The final cell checks every ZIP member and verifies the submission file against the full adapter's scoring view.
""")
    code(
        "package",
        """
save_json(OUT/"protocol.json", {
    "checkpoint":CHECKPOINT["step"],**CHECKPOINT,"model_libraries":PINS,
    "baseline_archive_sha256":BASELINE_HASH,"baseline_raw_sha256":BASELINE_RAW,
    "input_sha256":EXPECTED["test_inputs.jsonl"],"gold_sha256":EXPECTED["test_gold.jsonl"],
    "source_revision":DATASET_REVISION,"archive_sha256":ARCHIVE_SHA,"scorer":SCORER_VERSION,
    "submission":"checkpoint_626","ablation":"disable MLP LoRA only during inference",
    "bootstrap":{"seed":42,"repeats":2000,"paired":True,"unit":"source row","confidence":0.95},
    "review":"up to 40 error rows, provisional categories, manual review pending",
})
bundle = package_results(OUT,WORK)
""",
    )
    nbobj = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            },
            "language_info": {"name": "python"},
            "kaggle": {
                "accelerator": "gpu",
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
                "dataSources": [],
            },
        },
    )
    nb.validate(nbobj)
    encoded = nb.writes(nbobj).encode()
    if len(encoded) > 950000 or any(
        s in encoded
        for s in (b"from baseline.", b"from evaluation.", b"C:\\\\Users", b"D:\\\\")
    ):
        raise ValueError("Nonportable notebook")
    DEST.write_bytes(encoded)
    print(DEST, len(encoded), "bytes", len(cells), "cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline", type=Path, default=DOWNLOADS / "baseline_results.zip"
    )
    parser.add_argument("--trained", type=Path, default=DOWNLOADS / "qlora_results.zip")
    args = parser.parse_args()
    build(args.baseline, args.trained)
