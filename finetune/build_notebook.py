"""Build the single-file Kaggle notebook directly from verified local exports."""

import ast
import base64
import hashlib
import json
import re
import textwrap
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks/06_Qwen_Hindi_NER_QLoRA_Kaggle.ipynb"
TASK = (ROOT / "configs/task_instruction.txt").read_text("utf8").strip()


def verified(name, hashes):
    payload = (ROOT / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != hashes[name]:
        raise ValueError(f"Local export has changed: {name}")
    return [json.loads(line) for line in payload.splitlines()]


def specs_from_exports():
    manifest = json.loads((ROOT / "artifacts/exports.json").read_bytes())
    assert manifest["replayed"]
    files = manifest["files"]
    specs = {}
    validation = verified("data/processed/validation_clean.jsonl", files)
    sft = verified("data/sft/validation_messages.jsonl", files)
    messages = {x["id"]: y for x, y in zip(validation, sft, strict=True)}
    for variant, name, chat in [
        ("main", "train_main", "train_messages"),
        ("ablation", "train_ablation", "train_ablation_messages"),
        ("validation", "validation_subset", None),
    ]:
        key = f"data/processed/{name}.jsonl"
        rows = verified(key, files)
        assert len(rows) == (1000 if variant == "validation" else 10000)
        if chat:
            chat_hash = files[f"data/sft/{chat}.jsonl"]
            verified(f"data/sft/{chat}.jsonl", files)
        else:
            payload = "".join(
                json.dumps(messages[r["id"]], ensure_ascii=False, separators=(",", ":"))
                + "\n"
                for r in rows
            ).encode()
            chat_hash = hashlib.sha256(payload).hexdigest()
        gaps, previous = bytearray(), 0
        for row in rows:
            split, index = row["id"].split("_")
            assert split == ("validation" if variant == "validation" else "train")
            assert 0 < int(index) - previous < 65536
            gaps.extend((int(index) - previous).to_bytes(2, "little"))
            previous = int(index)
        specs[variant] = {
            "filename": Path(key).name,
            "split": split,
            "rows": len(rows),
            "sha256": files[key],
            "chat_sha256": chat_hash,
            "gaps": base64.b64encode(zlib.compress(gaps, 9)).decode(),
        }
    return specs


def embed_specs():
    lines = ["SPECS = {"]
    for variant, spec in specs_from_exports().items():
        gaps = spec.pop("gaps")
        lines.append(f"    {variant!r}: {{")
        lines.extend(f"        {k!r}: {v!r}," for k, v in spec.items())
        lines.append("        'gaps': (")
        lines.extend(f"            {s!r}" for s in textwrap.wrap(gaps, 100))
        lines.append("        )},")
    return "\n".join(lines + ["}"])


def shared(module, names):
    """Copy a small subset of the pinned baseline helpers into the standalone notebook."""
    source = (ROOT / f"baseline/{module}.py").read_text("utf8")
    parts = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            name = node.targets[0].id
        elif isinstance(node, ast.FunctionDef):
            name = node.name
        else:
            continue
        if name in names:
            parts[name] = ast.get_source_segment(source, node)
    return "\n\n".join(parts[name] for name in names)


def standalone(code):
    return re.sub(
        r"^    from (?:baseline|finetune)\.[^\n]+\n", "", code, flags=re.MULTILINE
    ).strip()


def build():
    import nbformat as nb

    cells = []

    def md(s):
        cell = nb.v4.new_markdown_cell(s.strip())
        cell.id = hashlib.sha256(cell.source.encode()).hexdigest()[:12]
        cells.append(cell)

    imports = set()

    def code(label, s, hidden=False):
        source = standalone(s)
        import_lines = {
            node.lineno
            for node in ast.parse(source).body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            and node.lineno == node.end_lineno
        }
        lines = []
        for i, line in enumerate(source.splitlines(), 1):
            if i in import_lines:
                if line in imports:
                    continue
                imports.add(line)
            lines.append(line)
        cell = nb.v4.new_code_cell("\n".join(lines))
        cell.id = label
        compile(cell.source, label, "exec")
        if hidden:
            cell.metadata.jupyter = {"source_hidden": True}
        cells.append(cell)

    def local(name):
        return (ROOT / f"finetune/{name}.py").read_text("utf8")

    md("""
# Hindi named entity recognition · QLoRA
**Part 3** &nbsp; / &nbsp; Qwen2.5-0.5B-Instruct &nbsp; / &nbsp; Naamapadam Hindi

Import this file into **Kaggle**, choose a **T4 GPU**, enable **Internet** and select **Run All** in a fresh session. Only the first GPU is used. No dataset attachment, baseline ZIP, Hub account, API token or manual file path is needed.

**Run All trains one main adapter.** It recovers the exact processed data from Part 2, trains for three epochs, chooses the lowest validation loss, reloads that checkpoint and verifies it. Download **`qlora_results.zip`** from the Output panel. Earlier epochs remain in a separate session folder. Save the output before ending the session. The notebook never publishes anything.

| Training rows | Validation rows | Context | Effective batch | Optimizer updates |
|---:|---:|---:|---:|---:|
| 10,000 | 1,000 | 512 tokens | up to 32 | 939 |

The model must copy all PER, ORG and LOC mentions in order into one JSON object. The original Qwen revision, instruction and chat template are shared with the zero-shot baseline. The official test split stays closed during this entire run. Test scoring belongs to Part 4.

[Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) · [Dataset paper](https://arxiv.org/abs/2212.10168) · [QLoRA](https://arxiv.org/abs/2305.14314) · [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization) · [bitsandbytes GPU support](https://huggingface.co/docs/bitsandbytes/v0.49.2/en/installation)

OpenAI Codex assisted with notebook implementation and verification. All reported losses, timing and hardware details come from the executing session.
""")
    md("""
## 1 · Check the GPU before downloading data

Keep Kaggle's CUDA-enabled PyTorch. Install pinned libraries in a temporary directory when necessary. The first check runs a real NF4 matrix multiplication and backpropagation. T4 uses FP16 with dynamic gradient scaling during training. GPUs with native BF16 use BF16. The notebook records the actual GPU, precision and available memory.

Qwen has 494,032,768 base parameters. Its tokenizer used about 4.49 subwords per original Hindi training word in the Part 2 audit. We limit full chats to 512 tokens and reduce padding within each optimizer batch. Four-bit storage applies to attention and MLP projections. Embeddings, normalization, activations, optimizer state and vocabulary scores still use memory. A long-batch check below measures the actual peak before the full run.
""")
    code("runtime", local("runtime"))
    md("""
## 2 · Fix the experiment

Rank 16 and scaling 32/16 give a moderate adapter budget across all attention and feed-forward projections. LoRA adds a low-rank trainable update to each frozen projection. NF4 compresses base weights and double quantization compresses the scaling statistics. With only adapter parameters to update, ordinary AdamW keeps the optimizer simple. Dropout and a short three-epoch schedule limit exposure to projected label noise. These are prespecified choices, with no search on held-out results.

Leave `VARIANT` at `"main"` for this run. A later controlled experiment can use `"ablation"` in a **separate session**. Only eligibility of duplicate and conflicting groups changes. The two matched samples share 9,517 IDs. No second training job starts automatically.
""")
    code(
        "settings",
        local("settings")
        + "\nINSTRUCTION = "
        + repr(TASK)
        + """
if VARIANT not in ("main", "ablation"):
    raise ValueError("Expected main or ablation")
print(VARIANT, CFG)
print(INSTRUCTION)
""",
    )
    md("""
## 3 · Recover the exact Part 2 data

The public Hindi archive is about 82 MB. It bundles three splits. We open only the training and validation members, scan them once and decode the selected rows. The compact cell below stores compressed gaps between original row numbers and expected SHA-256 hashes. It contains no sentences or labels. The original splits were sampled after leakage checks, structural repair, deduplication and a full-chat length check. The validation pool already excluded 357 rows matching test identities before the 1,000-row sample was drawn.

Each source sentence joins words with a single space. An inside tag without a compatible predecessor starts a new mention. Preserving order and exact text gives byte-identical JSONL. File fingerprints bind this session to the audited rows, including the test exclusions. An independent comparison checks training against validation again after folding whitespace and selected formatting differences.
""")
    code("row-manifests", embed_specs(), hidden=True)
    code(
        "data-functions",
        """
from pathlib import Path
"""
        + local("data")
        + "\n\n"
        + shared(
            "evaluation",
            [
                "DATASET_REVISION",
                "ARCHIVE_SHA",
                "sha256_file",
                "json_bytes",
                "read_chunks",
                "download_public",
            ],
        )
        + "\n\n"
        + shared(
            "generation",
            [
                "MODEL_ID",
                "MODEL_REVISION",
                "WEIGHTS_SHA",
                "TOKENIZER_SHA",
                "fetch_model",
                "task_turns",
            ],
        ),
    )
    code(
        "recover-data",
        """
archive = download_public("ai4bharat/naamapadam", "data/hi_IndicNER_v1.0.zip",
                          DATASET_REVISION, "dataset")
train_rows, valid_rows = recover(archive, SPECS, VARIANT)
print("Verified disjoint training and validation identities.")
""",
    )
    md("""
## 4 · Check the supervision boundary

Download the pinned model files and verify weights and tokenizer hashes. The complete conversation must begin with the exact prompt used at inference. The answer must round-trip as compact JSON under Qwen's built-in NFC normalization. The audit counts Unicode changes explicitly. No external normalization is applied to the source strings or references.

Keep all context as input. Only assistant JSON tokens and the final end-of-turn token are prediction targets. Drop the template's trailing newline after EOS. An oversize chat, boundary mismatch or changed SFT hash stops execution before any updates. The main split should have **2,063,523 full chat tokens** and **405,113 supervised tokens** per epoch, including EOS.
""")
    code(
        "tokenize",
        """
from transformers import AutoTokenizer

model_folder = fetch_model()
tokenizer = AutoTokenizer.from_pretrained(model_folder, use_fast=True, local_files_only=True,
                                         trust_remote_code=False, padding_side="left")
if (tokenizer.pad_token_id, tokenizer.eos_token_id) != (CFG["pad"], CFG["eos"]):
    raise ValueError("Unexpected Qwen tokenizer")
train, train_stats = encode_split(train_rows, tokenizer, INSTRUCTION, SPECS[VARIANT], CFG["max_length"])
valid, valid_stats = encode_split(valid_rows, tokenizer, INSTRUCTION, SPECS["validation"], CFG["max_length"])
if VARIANT == "main" and (train_stats["full_chat_tokens"], train_stats["answer_tokens_including_eos"]) != (2063523, 405113):
    raise ValueError("Token counts differ from the audited main run")
if valid_stats["answer_tokens_including_eos"] != 41632:
    raise ValueError("Unexpected validation token count")
print("Example assistant target from training")
print(make_chat(train_rows[0], INSTRUCTION)[-1]["content"])
""",
    )
    engine = local("engine")
    md("""
## 5 · Attach the adapter and check gradients

Gradient checkpointing recomputes intermediate activations during backpropagation to reduce memory use. The trainable factors stay in FP32. At position `t` the decoder predicts token `t+1`. Gathering the required hidden states before the vocabulary projection avoids storing logits for prompts and padding. The objective equals standard causal cross-entropy with the other labels masked.

The check below uses the longest training rows. It must find finite, nonzero LoRA gradients and a frozen backbone. It clears gradients and makes no update. We reseed before training.
""")
    p = engine.index("@torch.no_grad()")
    q = engine.index("def reload_best")
    code("model-functions", engine[:p])
    code(
        "prepare-model",
        """
import gc

WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
OUT = Path(tempfile.mkdtemp(prefix=f"qlora_{VARIANT}_", dir=WORK))
torch.cuda.synchronize(DEVICE)
gpu_start = time.perf_counter()
torch.cuda.reset_peak_memory_stats(DEVICE)
model, counts = build_model(model_folder, CFG, DEVICE, DTYPE)
if counts["base_parameters"] != 494032768 or counts["nf4_projections"] != 168:
    raise ValueError("Unexpected model architecture")
preflight = smoke_backward(model, train, CFG, DEVICE, DTYPE)
preflight["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(DEVICE)
print(f"Preflight peak {preflight['peak_allocated_bytes']/2**30:.2f} GiB allocated")
print("Session checkpoint folder", OUT)
""",
    )
    md("""
## 6 · Train and select on validation only

Shuffle all rows deterministically each epoch. Group 32 rows per optimizer update and sort **within each group** to reduce padding. Four microbatches of eight normally contribute to one update. The final 16 rows get their own update. Divide summed cross-entropy by the actual number of supervised tokens across each group, so a short microbatch cannot outweigh a long one. Clip the gradient norm after unscaling. If FP16 overflows, retry that group at the reduced scale.

Training loss averages predictions made during the epoch. Validation loss uses the complete fixed subset in evaluation mode at epoch end. Save each adapter immediately. The lowest token-weighted validation loss wins, with earlier epochs winning ties. Projected validation labels are noisy, so this criterion cannot establish an entity F1 improvement.
""")
    code("training-functions", engine[p:q])
    code(
        "train",
        """
torch.cuda.reset_peak_memory_stats(DEVICE)
history, best, overflow_retries = fit(model, train, valid, CFG, DEVICE, DTYPE, OUT)
peak_training = torch.cuda.max_memory_allocated(DEVICE)
peak_reserved = torch.cuda.max_memory_reserved(DEVICE)
chosen = OUT / f"epoch_{best['epoch']}"
print(f"Selected epoch {best['epoch']} · validation loss {best['validation_loss']:.6f}")
print(f"Training and validation peak allocated {peak_training/2**30:.2f} GiB")
""",
    )
    md("""
## 7 · Verify the saved checkpoint

Free the training model and load a fresh quantized base from the verified snapshot. Require a matching adapter digest, finite LoRA tensors, the public model ID and the original revision. Replay validation on all 1,000 examples and check the selected loss within floating-point tolerance. A mismatch prevents packaging.
""")
    code("reload-functions", engine[q:])
    code(
        "replay-validation",
        """
del model
gc.collect()
torch.cuda.empty_cache()
barrier(DEVICE)
replay_start = time.perf_counter()
verified_model, replay_loss = reload_best(chosen, model_folder, valid, CFG, DEVICE, DTYPE, best)
barrier(DEVICE)
replay_end = time.perf_counter()
del verified_model
gc.collect()
torch.cuda.empty_cache()
""",
    )
    md("""
## 8 · Export the adapter and evidence

The ZIP contains only the selected PEFT adapter and model card, exact instruction, step and epoch logs, plot, runtime metadata and SHA-256 manifest. It excludes base weights, examples and login credentials. Each CSV time is measured with CUDA synchronization. GPU wall time also includes loading, the gradient check, checkpoint writes and the independent reload. This measures elapsed time on one allocated GPU, not active kernel time or Kaggle billing.
""")
    code("export-functions", local("results"))
    code(
        "export",
        """
draw_losses(history, OUT / "loss_curve.png")
train_seconds = sum(r["train_seconds"] for r in history)
validation_seconds = sum(r["validation_seconds"] for r in history)
run = dict(
    variant=VARIANT, config=CFG, instruction=INSTRUCTION,
    instruction_sha256=hashlib.sha256(INSTRUCTION.encode()).hexdigest(),
    runtime=runtime, parameters=counts, preflight=preflight,
    base_model=MODEL_ID, revision=MODEL_REVISION, weights_sha256=WEIGHTS_SHA,
    tokenizer_sha256=TOKENIZER_SHA, source="ai4bharat/naamapadam",
    source_revision=DATASET_REVISION, archive_sha256=ARCHIVE_SHA,
    train=dict(train_stats, sha256=SPECS[VARIANT]["sha256"]),
    validation=dict(valid_stats, sha256=SPECS["validation"]["sha256"]),
    optimizer="AdamW, betas 0.9/0.999, eps 1e-8", scheduler="linear warmup, cosine to 10% of peak",
    quantization="NF4, double quantization", gradient_checkpointing="non-reentrant",
    attention="sdpa", loss="assistant JSON and EOS, token-mean cross-entropy",
    selection="minimum validation loss, earliest tie", selected=best, epochs=history,
    steps=history[-1]["step"], overflow_retries=overflow_retries,
    reloaded_validation_loss=replay_loss, peak_training_allocated_bytes=peak_training,
    peak_training_reserved_bytes=peak_reserved, train_seconds=train_seconds,
    validation_seconds=validation_seconds, training_and_validation_seconds=train_seconds+validation_seconds,
    reload_and_check_seconds=replay_end-replay_start, gpu_wall_seconds=replay_end-gpu_start,
    session_through_replay_seconds=replay_end-session_start,
)
name = "qlora_results" if VARIANT == "main" else "qlora_ablation_results"
destination = WORK / (name + ".zip")
if destination.exists():
    destination = WORK / (name + "_" + OUT.name + ".zip")
export_bundle(OUT, chosen, run, destination)
print(f"{run['steps']} updates · {run['gpu_wall_seconds']/60:.2f} GPU wall minutes through replay")
""",
    )
    md("""
### After the run

Download the **ZIP as-is**. The `adapter/` folder inside is the model repository payload for a later reviewed Hub upload. The base model and tokenizer are fetched from the pinned Qwen revision. Public release is separate, and the notebook does not request a write token.

For Part 4, freeze this choice before evaluating. Load the selected adapter on the same FP16 base used for the zero-shot run and reuse the original strict scorer, prompt, greedy decoding and test order. The NF4 training loss replay and that FP16 generation experiment answer different questions. Keep the baseline results ZIP for paired comparison.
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
            assert not any(
                s in cell.source
                for s in (
                    "from baseline",
                    "from finetune",
                    "from src",
                    "/kaggle/input",
                    "hi_test.json",
                    "test_gold",
                    "test_inputs",
                    "push_to_hub",
                    "D:\\",
                    "D:/",
                    "C:\\Users",
                )
            )
    nb.write(notebook, DEST)
    print(DEST, len(cells), "cells")


if __name__ == "__main__":
    build()
