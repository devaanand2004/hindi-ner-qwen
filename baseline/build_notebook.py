"""Build the standalone Part 1 notebook. Do not package data, credentials or local paths."""

import hashlib
import re
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks/05_Qwen_Hindi_NER_Zero_Shot_Kaggle.ipynb"


def source(name):
    code = (ROOT / "baseline" / (name + ".py")).read_text(encoding="utf-8")
    # All helpers are already defined in the notebook's shared namespace.
    code = re.sub(
        r"^    from baseline\.evaluation import [^\n]+\n", "", code, flags=re.M
    )
    return code.strip()


def build():
    cells = []

    def add(kind, value):
        cell = kind(value.strip())
        cell.id = hashlib.sha256(cell.source.encode()).hexdigest()[:12]
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
        cells.append(cell)

    def md(s):
        add(nb.v4.new_markdown_cell, s)

    def code(s):
        add(nb.v4.new_code_cell, s)

    instruction = (ROOT / "configs/task_instruction.txt").read_text("utf-8").strip()
    md("""
# Hindi NER · Zero-shot baseline
**Part 1** &nbsp; / &nbsp; Qwen2.5-0.5B-Instruct &nbsp; / &nbsp; Naamapadam Hindi · 867 official positions

**On Kaggle** import this notebook, select a GPU, turn Internet on, then choose **Run All** in a fresh session. No attached dataset, Hub login, private key or local module is needed. The public Hindi archive is about 82 MB and model weights are about 988 MB.

**Question**  How accurately does the unmodified instruction model extract Hindi entity mentions into strict JSON? The prompt, checkpoint and decoding rules are fixed before scoring. There are no few-shot examples, training steps or model selection.

**Deliverable**  Download `baseline_results.zip` from the Kaggle Output panel. It contains the complete raw answer stream, a scoring view, metrics, run configuration and audit counts. Keep the raw file for future comparisons. The notebook never prints test examples or reference answers.

[Model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Dataset](https://huggingface.co/datasets/ai4bharat/naamapadam) · [Mhaske et al., Table 3](https://arxiv.org/pdf/2212.10168) · [Transformers generation](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/text_generation)

The model card reports 0.49B total parameters and Apache-2.0 licensing. We check the tied-weight count at runtime. The compact model keeps this experiment feasible on one free GPU. The data audit measured 4.49 sentence subwords per original training word. We report test token costs separately. This baseline uses the original supervised task instruction with the assistant response omitted.
""")
    md("""
## 1 · Prepare the runtime
Keep Kaggle's GPU-enabled PyTorch. Pin the four model libraries in a temporary directory to avoid replacing the notebook image's other packages. A CPU-only session stops before downloading the weights. Record the actual GPU, versions and precision with the result.
""")
    code("""
import importlib.metadata as versions
import os, sys, random, subprocess, tempfile
from pathlib import Path

os.environ.update(
    HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_ETAG_TIMEOUT="45", HF_HUB_DOWNLOAD_TIMEOUT="180",
    TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU accelerator and restart the session before Run All.")

PINS = {"transformers":"4.57.3", "huggingface-hub":"0.36.0",
        "tokenizers":"0.22.1", "safetensors":"0.6.2"}
def installed(package):
    try:
        return versions.version(package)
    except versions.PackageNotFoundError:
        return None

if any(installed(k) != v for k,v in PINS.items()):
    packages = tempfile.mkdtemp(prefix="hi_ner_libs_")
    subprocess.run([sys.executable,"-m","pip","install","--no-deps","--quiet",
                    "--disable-pip-version-check","--retries","4","--timeout","100",
                    "--target",packages,*[f"{k}=={v}" for k,v in PINS.items()]],check=True)
    sys.path.insert(0, packages)

import numpy as np
import transformers, huggingface_hub, tokenizers, safetensors
actual = {lib.__name__.replace("_","-"):lib.__version__
          for lib in (transformers,huggingface_hub,tokenizers,safetensors)}
if actual != PINS:
    raise RuntimeError(f"Start a fresh Kaggle session and run from the first cell. Loaded {actual}")
print("Runtime",actual)
print("GPU", torch.cuda.get_device_name(0), "| PyTorch", torch.__version__, "| CUDA", torch.version.cuda)
""")
    md("""
## 2 · Freeze the experiment
The template receives one system instruction and one user sentence. No row IDs, labels or previous answers are part of the request. The schema fragment specifies a format without supplying a labeled demonstration.

The answer budget is **512 new tokens**. The earlier 512-token training filter does not apply to test prompts. No inputs are truncated or skipped. Greedy decoding uses a single beam. The seed makes resampling reproducible. Exact generation may still differ across GPU types and library builds.
""")
    code(
        """
SEED = 42
BATCH_SIZE = 8
MAX_NEW_TOKENS = 512
BOOTSTRAP_REPEATS = 2000
INSTRUCTION = """
        + repr(instruction)
        + """

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
OUT = WORK / "baseline_results"
print(INSTRUCTION)
"""
    )
    md("""
## 3 · Recreate the protected test inputs
The pinned archive includes all three splits. Only `hi_test.json` is read from it. The card lists 437 Hindi test rows. The downloaded v1.0 archive, paper and assessment agree on 867. Reconstructing with a single space between original tokens reproduces the prepared input file exactly. A SHA-256 mismatch stops the run.

The source bundles words and tags together. Only the ID and joined sentence leave the input loader. We defer reference decoding until after saving all generations. Every source position stays in order, including repeated and empty entries.
""")
    code(source("evaluation"))
    code("""
archive = download_test_archive()
inputs = load_split(archive,"test_inputs.jsonl")
print(f"Verified {len(inputs):,} test positions, including {sum(not r['sentence'] for r in inputs)} empty sentences.")
print("Input SHA-256", EXPECTED["test_inputs.jsonl"])
""")
    md("""
## 4 · Define the scoring contract before generating
Use the same functions for later comparisons. Predictions must be exactly one JSON object containing `entities`. Each item has exactly `text` and `type`. Text must be a nonblank Unicode string and type must be PER, ORG or LOC. No fence removal, case conversion, whitespace repair, Unicode normalization or extraction from prose. Duplicate JSON keys and nonfinite numbers fail parsing.

* An invalid response becomes an empty prediction for scoring. Any gold mentions in that row become false negatives. Invalid rows are counted even if there are no gold mentions.
* Match exact **(text, type)** pairs as multisets within each position. Each gold occurrence can match once. Mention order is requested and preserved but does not affect the score. Ungrounded predictions remain eligible for false-positive counts.
* Sum true positives, false positives and false negatives across rows. Compute precision, recall and F1 by type and overall micro. A zero denominator yields zero. A correct empty row adds no entity counts.
* The 95% percentile intervals use 2,000 bootstrap samples of sentence positions. They measure finite-test-set uncertainty under row resampling. Repeated positions are kept. These intervals do not measure training variance or a future paired gain.
""")
    scorer = source("scoring")
    code(scorer[: scorer.index("def bootstrap_f1")])
    code(scorer[scorer.index("def bootstrap_f1") :])
    code("""
# Synthetic unit checks only. The examples below never enter the model.
person = {"text":"नाम", "type":"PER"}
place = {"text":"नाम", "type":"LOC"}
assert parse_answer('{"entities":[]}') == ([], "valid")
assert parse_answer('{"entities":[],"entities":[]}')[1] == "invalid_json"
assert parse_answer("~~~json {} ~~~")[1] == "invalid_json"
assert parse_answer('{"entities":[{"text":"X","type":"OTHER"}]}')[1] == "invalid_schema"
assert mention_counts([person, person, place], [person]) == [[1,1,0],[0,0,0],[0,1,0]]
assert metrics([1,1,2])["f1"] == 0.4
assert metrics([0,0,0])["f1"] == 0
print("Scoring checks passed.")
""")
    md("""
## 5 · Load the unmodified checkpoint
Fetch a fixed commit and verify the tokenizer and weight checksums. Use FP16 on a single GPU, no quantization or remote Python. The model uses evaluation mode with gradient computation disabled. Loading time is excluded from the inference measurement.
""")
    gen = source("generation")
    code(gen[: gen.index("def task_turns")])
    code("""
model_dir = fetch_model()
tokenizer, model = load_model(model_dir)
print(f"{MODEL_ID} | {sum(p.numel() for p in model.parameters()):,} parameters | {model.dtype}")
print("Revision", MODEL_REVISION)
""")
    md("""
## 6 · Generate one response per official test position
Left-pad each batch and use an attention mask. Slice continuations at the padded width, then remove only the actual stop token and padding that follows it. A length-limited answer is kept unchanged and flagged. No retry depends on output quality.

After one unrelated warm-up, the wall timer covers prompt preparation, generation, decoding and incremental output writes. The synchronized generation timer covers only the model's generate calls. Sentence counts exclude the template. Generated lengths include the first end token when present.
""")
    code(gen[gen.index("def task_turns") : gen.index("def run_inference")])
    code(gen[gen.index("def run_inference") :])
    code("""
run = run_inference(inputs, model, tokenizer, INSTRUCTION, OUT, SEED, BATCH_SIZE, MAX_NEW_TOKENS)
print(f"Saved {run['rows']} raw generations. Length limit reached on {run['length_limit_rows']} rows.")
print(f"Wall time {run['inference_wall_seconds']:.2f} s | generation {run['generate_seconds']:.2f} s")
print(f"Throughput {run['sentences_per_second']:.2f} sentences/s | peak {run['peak_gpu_allocated_bytes']/2**30:.2f} GiB")
for name, stats in run["token_stats"].items():
    print(f"{name:18} mean {stats['mean']:7.2f}   median {stats['median']:6.1f}   p95 {stats['p95']:6.1f}   max {stats['maximum']}")
""")
    md("""
## 7 · Verify raw answers, then load gold and score
The assessment reference is derived from the original tag stream. Three empty array pairs map to empty lists. Seven malformed BIO sequences follow the existing data-phase convention that an incompatible inside tag opens a new chunk. Original tags are unchanged. This convention should be documented if the external scorer interprets them differently.

The scorer reads back the saved responses and checks the hash, row count and IDs. The input and gold hashes are the ones recorded by the local preparation pipeline. The results below are generated by this run.
""")
    code("""
raw = verify_raw(OUT, inputs)
gold = load_split(archive,"test_gold.jsonl")
summary, diagnostics, scored = score_records(inputs,raw,gold,seed=SEED,repeats=BOOTSTRAP_REPEATS)
summary.update(gold_sha256=EXPECTED["test_gold.jsonl"],dataset_revision=DATASET_REVISION,
               raw_sha256=run["raw_sha256"],archive_sha256=ARCHIVE_SHA)
assert summary["rows"] == len(scored) == len(diagnostics) == N_TEST
assert summary["valid"] + summary["invalid_total"] == N_TEST
for key in ("tp","fp","fn"):
    assert sum(s[key] for s in summary["scores"][:3]) == summary["scores"][3][key]
write_scores(OUT,summary,diagnostics,scored)
""")
    code("""
from IPython.display import Markdown, display
table = ["| Entity | TP | FP | FN | Precision | Recall | F1 | 95% F1 interval |",
         "|:---|---:|---:|---:|---:|---:|---:|:---|"]
for s in summary["scores"]:
    table.append(f"| {s['type']} | {s['tp']:,} | {s['fp']:,} | {s['fn']:,} | {s['precision']:.2%} | "
                 f"{s['recall']:.2%} | **{s['f1']:.2%}** | {s['f1_low']:.2%} – {s['f1_high']:.2%} |")
display(Markdown("\\n".join(table)))
print(f"Invalid overall {summary['invalid_total']}/{N_TEST} ({summary['invalid_rate']:.2%})")
print(f"JSON failures {summary['invalid_json']} | schema failures {summary['invalid_schema']}")
print(f"Ungrounded predicted mentions {summary['ungrounded_mentions']}")
""")
    md("""
## 8 · Download the results
Save `baseline_results.zip` from Kaggle Output. `raw_generations.jsonl` contains the original assistant strings, including malformed responses. `scored_entities.jsonl` contains one schema-only object per row in test order, with empty fallbacks for invalid responses. Use the raw stream when reproducing the invalid-output rate.

The archive excludes input sentences, reference files, caches and model weights. Model outputs can contain names. Keep the artifact private until you have reviewed it. This is the baseline record. Reserve the final submission filename for the later fine-tuned run.
""")
    code("""
files = ["run.json","metrics.json","entity_metrics.csv","row_audit.csv",
         "raw_generations.jsonl","scored_entities.jsonl"]
for name in ("raw_generations.jsonl","scored_entities.jsonl"):
    records = [json.loads(b) for b in (OUT/name).read_bytes().splitlines()]
    assert len(records) == N_TEST
assert records == scored
assert json.loads((OUT/"metrics.json").read_bytes()) == summary
manifest = {name:sha256_file(OUT/name) for name in files}
(OUT/"sha256.json").write_text(json.dumps(manifest,indent=2)+"\\n",encoding="utf-8")
bundle = WORK / "baseline_results.zip"
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for name in files+["sha256.json"]:
        z.write(OUT/name,arcname=name)
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
print(f"Complete · {N_TEST} rows · download {bundle}")
""")
    notebook = nb.v4.new_notebook(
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
    nb.validate(notebook)
    for cell in cells:
        if cell.cell_type == "code":
            assert not any(token in cell.source for token in
                ("from baseline", "import baseline", "from src", "/kaggle/input", "hi_train.json", "hi_val.json", "D:\\", "D:/"))
    nb.write(notebook, TARGET)
    print(TARGET, len(cells), "cells")


if __name__ == "__main__":
    build()
