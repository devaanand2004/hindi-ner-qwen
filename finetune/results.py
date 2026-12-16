"""Build a portable adapter, run record, loss plot and tamper-evident ZIP."""

import hashlib
import json
import zipfile


def draw_losses(history, path):
    import matplotlib.pyplot as plt

    x = [r["epoch"] for r in history]
    best = min(history, key=lambda r: r["validation_loss"])
    fig, ax = plt.subplots(figsize=(7.6, 3.7), layout="constrained")
    for key, label, color in [
        ("train_loss", "Training · epoch average", "#166087"),
        ("validation_loss", "Validation · end of epoch", "#b14727"),
    ]:
        ax.plot(
            x, [r[key] for r in history], marker="o", lw=2.2, color=color, label=label
        )
    ax.scatter(
        [best["epoch"]],
        [best["validation_loss"]],
        marker="o",
        s=175,
        facecolors="none",
        edgecolors="#b14727",
        label="Selected",
        zorder=4,
    )
    ax.set(
        xticks=x,
        xlabel="Epoch",
        ylabel="Nats per answer token",
        title="Hindi NER  /  Assistant cross-entropy",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=170)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def model_card(run):
    cfg, env, counts = run["config"], run["runtime"], run["parameters"]
    best = run["selected"]
    variant = run["variant"]
    policy = (
        "Conflict groups were excluded and equivalent copies collapsed."
        if variant == "main"
        else "Duplicate and conflicting groups remained eligible for sampling."
    )
    return f"""---
base_model: {run["base_model"]}
library_name: peft
language:
- hi
datasets:
- ai4bharat/naamapadam
pipeline_tag: text-generation
tags:
- qlora
- named-entity-recognition
- hindi
---

# Hindi entity extraction with Qwen2.5-0.5B-Instruct

PEFT adapter for generative Hindi NER. The intended output is one JSON object with an `entities` array of exact text mentions in order. Types are PER, ORG and LOC. Repeated mentions are retained. The empty response is `{{"entities":[]}}`.

## Data and limitations

This **{variant}** run used {run["train"]["rows"]:,} training rows and {run["validation"]["rows"]:,} disjoint validation rows from [Naamapadam Hindi](https://huggingface.co/datasets/ai4bharat/naamapadam/tree/{run["source_revision"]}). Both have projected labels. The audited pipeline excluded protected test identities and held validation identities out of training. Orphan inside tags open new chunks. {policy} The full chat limit was {cfg["max_length"]} tokens. Sampling used proportional quotas for type combinations and length bands, including empty targets.

Projection can miss entities, assign the wrong type or shift boundaries. The model may copy incorrectly, invent mentions or return malformed JSON. Qwen applies NFC during tokenization. No official test score is provided by this training run. Use independent evaluation before deployment, especially for names or decisions about people.

Training JSONL SHA-256 `{run["train"]["sha256"]}`  
Validation JSONL SHA-256 `{run["validation"]["sha256"]}`

## Training and checkpoint choice

The frozen [base](https://huggingface.co/{run["base_model"]}/tree/{run["revision"]}) has {counts["base_parameters"]:,} parameters. QLoRA uses double-quantized NF4 projections and {counts["adapter_parameters"]:,} trainable parameters. Rank {cfg["rank"]}, alpha {cfg["alpha"]}, dropout {cfg["dropout"]}, targets `{", ".join(cfg["targets"])}`. AdamW, peak learning rate {cfg["lr"]}, weight decay {cfg["weight_decay"]}, cosine decay after {cfg["warmup_ratio"]:.0%} warmup, gradient norm limit {cfg["clip_norm"]}. Seed {cfg["seed"]}. Batch {cfg["micro_batch"]} × {cfg["accumulate"]} on one {env["gpu"]} with {env["compute_dtype"]} compute. Completed {cfg["epochs"]} epochs in {run["training_and_validation_seconds"] / 60:.2f} minutes of synchronized training and validation wall time.

Epoch **{best["epoch"]}** had the lowest validation cross-entropy, **{best["validation_loss"]:.6f}** nats per assistant token including the end-of-turn marker. The independent reload gave {run["reloaded_validation_loss"]:.6f}. This loss measures next-token prediction on noisy labels. Entity F1 requires a separate generation and scoring run.

## Load the exported adapter

Use `transformers=={env["packages"]["transformers"]}` and `peft=={env["packages"]["peft"]}`. From the extracted results directory, load the saved adapter on the original FP16 base for generation. Training and the loss replay use NF4. Use the same tokenizer revision and instruction in both cases.

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

name, revision = {run["base_model"]!r}, {run["revision"]!r}
tok = AutoTokenizer.from_pretrained(name, revision=revision)
base = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float16,
                                           attn_implementation="sdpa").to("cuda:0")
model = PeftModel.from_pretrained(base, "./adapter").eval()
instruction = {run["instruction"]!r}
messages = [{{"role": "system", "content": instruction}},
            {{"role": "user", "content": "मीरा दिल्ली गई ।"}}]
x = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                            return_dict=True, return_tensors="pt").to(model.device)
policy = GenerationConfig(max_new_tokens=512, do_sample=False, num_beams=1,
                          eos_token_id=[tok.eos_token_id, tok.pad_token_id],
                          pad_token_id=tok.pad_token_id)
with torch.inference_mode():
    y = model.generate(**x, generation_config=policy, use_model_defaults=False)
tail = y[0, x.input_ids.shape[1]:].tolist()
if tail and tail[-1] in policy.eos_token_id:
    tail.pop()
print(tok.decode(tail, clean_up_tokenization_spaces=False))
```

## Provenance

Base model [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is listed as Apache-2.0. Review the upstream dataset terms and underlying text rights before redistribution. See [Naamapadam](https://arxiv.org/abs/2212.10168), [QLoRA](https://arxiv.org/abs/2305.14314) and [PEFT](https://huggingface.co/docs/peft/developer_guides/quantization). OpenAI Codex assisted with notebook implementation and verification.
"""


def export_bundle(out, chosen, run, destination):
    from baseline.evaluation import sha256_file

    (out / "run.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    (out / "task_instruction.txt").write_text(
        run["instruction"] + "\n", encoding="utf8"
    )
    (chosen / "README.md").write_bytes(model_card(run).encode("utf8"))
    payload = {
        name: out / name
        for name in (
            "steps.csv",
            "epochs.csv",
            "run.json",
            "loss_curve.png",
            "task_instruction.txt",
        )
    }
    for name in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
        payload["adapter/" + name] = chosen / name
    sums = {name: sha256_file(path) for name, path in payload.items()}
    if sums["adapter/adapter_model.safetensors"] != run["selected"]["adapter_sha256"]:
        raise ValueError("Wrong epoch for export")
    temp = destination.with_suffix(".partial")
    with zipfile.ZipFile(
        temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        for name, path in payload.items():
            z.write(path, arcname=name)
        z.writestr("sha256.json", json.dumps(sums, indent=2) + "\n")
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None or json.loads(z.read("sha256.json")) != sums:
            raise ValueError("Invalid ZIP or checksum manifest")
        for name, expected in sums.items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise ValueError("Damaged file " + name)
    temp.replace(destination)
    print(f"Download {destination}  ({destination.stat().st_size / 2**20:.1f} MiB)")
    print("ZIP SHA-256", sha256_file(destination))
