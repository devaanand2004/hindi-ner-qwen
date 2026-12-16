"""One-device QLoRA with answer-token weighting and validation-only selection."""

import csv
import json
import math
import random
import time

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import load_file
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, BitsAndBytesConfig


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_backbone(folder, device, dtype, training):
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    base = AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=dtype,
        device_map={"": str(device)},
        attn_implementation="sdpa",
        quantization_config=quant,
    )
    base.config.use_cache = False
    # Apply identical frozen-parameter casting for the validation replay.
    return prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=training,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )


def build_model(folder, cfg, device, dtype):
    from baseline.generation import MODEL_ID, MODEL_REVISION

    seed_all(cfg["seed"])
    base = load_backbone(folder, device, dtype, True)
    adapter = LoraConfig(
        task_type="CAUSAL_LM",
        r=cfg["rank"],
        lora_alpha=cfg["alpha"],
        lora_dropout=cfg["dropout"],
        bias="none",
        target_modules=cfg["targets"],
    )
    model = get_peft_model(base, adapter)
    # Loading from a verified snapshot must not put a Kaggle cache path in the export.
    adapter.base_model_name_or_path = MODEL_ID
    adapter.revision = MODEL_REVISION
    layers = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    n, total = model.get_nb_trainable_parameters()
    if (
        not base.is_loaded_in_4bit
        or len(layers) != base.config.num_hidden_layers * len(cfg["targets"])
        or any(
            m.weight.quant_state.quant_type != "nf4" or not m.weight.quant_state.nested
            for m in layers
        )
    ):
        raise RuntimeError(
            "Expected double-quantized NF4 attention and MLP projections"
        )
    if not n or any(
        ("lora_" not in name or p.dtype != torch.float32)
        for name, p in model.named_parameters()
        if p.requires_grad
    ):
        raise RuntimeError("Only FP32 LoRA factors may be optimized")
    if any(p.device != device for p in model.parameters()):
        raise RuntimeError("Unexpected parameter offload")
    counts = {
        "base_parameters": total - n,
        "adapter_parameters": n,
        "nf4_projections": len(layers),
        "trainable_pct": 100 * n / total,
    }
    print(counts)
    return model, counts


def make_batch(rows, pad, device):
    # Right padding keeps all real positions unchanged. Shift targets one place left.
    width = max(len(r["ids"]) for r in rows)
    ids, masks, batch_index, time_index, targets = [], [], [], [], []
    for i, row in enumerate(rows):
        seq, start = row["ids"], row["start"]
        n = len(seq)
        ids.append(seq + [pad] * (width - n))
        masks.append([1] * n + [0] * (width - n))
        batch_index.extend([i] * (n - start))
        time_index.extend(range(start - 1, n - 1))
        targets.extend(seq[start:])
    return tuple(
        torch.tensor(x, device=device, dtype=torch.long)
        for x in (ids, masks, batch_index, time_index, targets)
    )


def answer_nll(model, rows, pad, device, dtype):
    ids, mask, b, t, labels = make_batch(rows, pad, device)
    # PEFT has inserted LoRA directly into the decoder's projection layers.
    # Project only the hidden states that predict assistant tokens into the large vocabulary.
    qwen = model.get_base_model()
    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
        hidden = qwen.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        logits = qwen.lm_head(hidden[b, t])
        return F.cross_entropy(logits.float(), labels, reduction="sum")


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def target_count(rows):
    return sum(r["count"] for r in rows)


def by_length(rows):
    return sorted(rows, key=lambda r: len(r["ids"]), reverse=True)


def smoke_backward(model, rows, cfg, device, dtype):
    # Test a long batch without a parameter update before committing to an epoch.
    model.train()
    batch = by_length(rows)[: cfg["micro_batch"]]
    loss = answer_nll(model, batch, cfg["pad"], device, dtype) / target_count(batch)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), math.inf, error_if_nonfinite=True
    )
    if not (torch.isfinite(loss) and norm > 0) or any(
        (param.grad is not None) != param.requires_grad for param in model.parameters()
    ):
        raise RuntimeError("Gradient flow check failed")
    model.zero_grad(set_to_none=True)
    print(
        f"Long-batch check passed. Loss {loss.item():.5f}, LoRA gradient norm {norm.item():.5f}"
    )
    return {"loss": loss.item(), "grad_norm": norm.item(), "rows": len(batch)}


@torch.no_grad()
def validation_loss(model, rows, cfg, device, dtype):
    model.eval()
    total = 0.0
    for batch in batches(by_length(rows), cfg["micro_batch"]):
        total += answer_nll(model, batch, cfg["pad"], device, dtype).item()
    loss = total / target_count(rows)
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite validation loss")
    return loss


def learning_rate(step, steps, cfg):
    # One-based optimizer step. Warm up, then use cosine decay to 10% of the peak.
    warm = max(1, math.ceil(steps * cfg["warmup_ratio"]))
    if step <= warm:
        return cfg["lr"] * step / warm
    progress = (step - warm) / (steps - warm)
    return cfg["lr"] * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def update_group(model, group, optimizer, scaler, params, cfg, device, dtype):
    count = target_count(group)
    # A smaller last group is still normalized by its own actual token count.
    for retry in range(9):
        optimizer.zero_grad(set_to_none=True)
        nll = torch.zeros((), device=device)
        for batch in batches(by_length(group), cfg["micro_batch"]):
            part = answer_nll(model, batch, cfg["pad"], device, dtype)
            nll += part.detach()
            scaler.scale(part / count).backward()
        if not torch.isfinite(nll):
            raise FloatingPointError("Nonfinite training loss")
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip_norm"])
        if not scaler.is_enabled() and not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient")
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # GradScaler skips an overflowing FP16 update. Retry the same rows at a lower scale.
        if scaler.get_scale() >= before:
            if not torch.isfinite(norm):
                raise FloatingPointError("Gradient norm overflow")
            return nll.item(), count, norm.item(), retry
    raise FloatingPointError("Repeated FP16 gradient overflow")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def barrier(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit(model, train, valid, cfg, device, dtype, out):
    from baseline.evaluation import sha256_file

    seed_all(cfg["seed"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=dtype == torch.float16, init_scale=256.0
    )
    effective = cfg["micro_batch"] * cfg["accumulate"]
    per_epoch = math.ceil(len(train) / effective)
    total_steps = cfg["epochs"] * per_epoch
    best, history, log = None, [], []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        shuffled = list(train)
        random.Random(cfg["seed"] + epoch).shuffle(shuffled)
        barrier(device)
        start = time.perf_counter()
        total, tokens = 0.0, 0
        bar = tqdm(
            batches(shuffled, effective),
            total=per_epoch,
            desc=f"Epoch {epoch}",
            mininterval=3,
        )
        for group in bar:
            step = len(log) + 1
            lr = learning_rate(step, total_steps, cfg)
            optimizer.param_groups[0]["lr"] = lr
            nll, count, norm, retries = update_group(
                model, group, optimizer, scaler, params, cfg, device, dtype
            )
            total += nll
            tokens += count
            log.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "rows": len(group),
                    "target_tokens": count,
                    "train_loss": nll / count,
                    "lr": lr,
                    "grad_norm": norm,
                    "scale": scaler.get_scale(),
                    "overflow_retries": retries,
                }
            )
            if step % 10 == 0 or step == 1:
                bar.set_postfix(
                    loss=f"{total / tokens:.4f}", lr=f"{lr:.2g}", refresh=False
                )
        optimizer.zero_grad(set_to_none=True)
        barrier(device)
        train_end = time.perf_counter()
        if tokens != target_count(train) or len(log) != epoch * per_epoch:
            raise RuntimeError("Epoch coverage failed")
        val = validation_loss(model, valid, cfg, device, dtype)
        barrier(device)
        end = time.perf_counter()
        entry = {
            "epoch": epoch,
            "step": len(log),
            "train_loss": total / tokens,
            "validation_loss": val,
            "train_seconds": train_end - start,
            "validation_seconds": end - train_end,
        }
        history.append(entry)
        # First epoch wins ties. Save each completed epoch independently in a fresh run directory.
        folder = out / f"epoch_{epoch}"
        model.save_pretrained(
            folder, safe_serialization=True, save_embedding_layers=False
        )
        entry["adapter_sha256"] = sha256_file(folder / "adapter_model.safetensors")
        if best is None or val < best["validation_loss"]:
            best = entry
        write_csv(out / "epochs.csv", history)
        write_csv(out / "steps.csv", log)
        print(
            f"Epoch {epoch}  train {total / tokens:.5f}  validation {val:.5f}  best epoch {best['epoch']}"
        )
    return history, best, sum(x["overflow_retries"] for x in log)


def reload_best(folder, base_folder, valid, cfg, device, dtype, best):
    from baseline.evaluation import sha256_file
    from baseline.generation import MODEL_ID, MODEL_REVISION

    info = json.loads((folder / "adapter_config.json").read_bytes())
    weights = folder / "adapter_model.safetensors"
    if (
        info["base_model_name_or_path"] != MODEL_ID
        or info["revision"] != MODEL_REVISION
        or sha256_file(weights) != best["adapter_sha256"]
    ):
        raise ValueError("Saved checkpoint identity changed")
    state = load_file(str(weights), device="cpu")
    if not state or any(
        "lora_" not in k or not torch.isfinite(t).all() for k, t in state.items()
    ):
        raise ValueError("Invalid adapter tensor export")
    base = load_backbone(base_folder, device, dtype, False)
    reloaded = PeftModel.from_pretrained(
        base, str(folder), local_files_only=True, is_trainable=False
    )
    reloaded.eval()
    loss = validation_loss(reloaded, valid, cfg, device, dtype)
    if not math.isclose(loss, best["validation_loss"], rel_tol=2e-4, abs_tol=1e-5):
        raise ValueError(
            f"Reloaded loss {loss} differs from selected loss {best['validation_loss']}"
        )
    print(
        f"Verified epoch {best['epoch']} on {len(valid):,} validation rows. Reloaded loss {loss:.6f}"
    )
    return reloaded, loss
