"""Model loading, input-only batched decoding and run accounting."""

import hashlib
import json
import platform
import time
from pathlib import Path

import huggingface_hub
import numpy as np
import safetensors
import tokenizers
import torch
import transformers
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHTS_SHA = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
TOKENIZER_SHA = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}


def fetch_model():
    from baseline.evaluation import download_public, sha256_file

    # Only the exact files needed by this text-only model. No remote Python or adapters.
    for filename in [
        "config.json",
        "generation_config.json",
        *TOKENIZER_SHA,
        "model.safetensors",
    ]:
        file = download_public(MODEL_ID, filename, MODEL_REVISION)
        expected = {"model.safetensors": WEIGHTS_SHA, **TOKENIZER_SHA}.get(filename)
        if expected and sha256_file(file) != expected:
            raise RuntimeError("Checksum mismatch for " + filename)
    return file.parent


def load_model(folder):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Enable a GPU accelerator in Kaggle and start a fresh session."
        )
    tokenizer = AutoTokenizer.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
        padding_side="left",
    )
    model = AutoModelForCausalLM.from_pretrained(
        folder,
        dtype=torch.float16,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="sdpa",
    )
    model.to("cuda:0").eval()
    model.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != 494032768 or n_params >= 2_000_000_000:
        raise ValueError(f"Unexpected Qwen parameter count: {n_params:,}")
    if tokenizer.pad_token_id != 151643 or tokenizer.eos_token_id != 151645:
        raise ValueError("Unexpected tokenizer delimiters")
    return tokenizer, model


def task_turns(sentence, instruction):
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": sentence},
    ]


def encode_inputs(inputs, tokenizer, instruction, context, max_new):
    if tokenizer.padding_side != "left":
        raise ValueError("Decoder-only generation needs left padding")
    encoded = []
    for item in inputs:
        if set(item) != {"id", "sentence"} or type(item["sentence"]) is not str:
            raise ValueError("This function accepts only IDs and sentence strings")
        sentence = item["sentence"]
        if any(marker in sentence for marker in tokenizer.all_special_tokens):
            raise ValueError("Chat control marker present in input")
        chat = tokenizer.apply_chat_template(
            task_turns(sentence, instruction),
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt = tokenizer.encode(chat, add_special_tokens=False, truncation=False)
        if len(prompt) + max_new > context:
            raise ValueError(
                "Insufficient context. No truncation or filtering permitted."
            )
        encoded.append(
            dict(
                id=item["id"],
                prompt=prompt,
                sentence_tokens=len(
                    tokenizer.encode(sentence, add_special_tokens=False)
                ),
            )
        )
    return encoded


def generation_config(tokenizer, max_new):
    # Qwen's repository generation defaults enable sampling. Explicitly override them.
    return GenerationConfig(
        do_sample=False,
        num_beams=1,
        num_return_sequences=1,
        max_new_tokens=max_new,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
    )


def decode_tail(ids, tokenizer, ends):
    end = next((i for i, x in enumerate(ids) if x in ends), len(ids))
    terminated = end < len(ids)
    text = tokenizer.decode(
        ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return text, end + int(terminated), ("eos" if terminated else "length")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def decode_batch(batch, model, tokenizer, config):
    # With left padding all continuations start at the same padded width.
    features = tokenizer.pad(
        [{"input_ids": r["prompt"]} for r in batch],
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    features = features.to(model.device)
    width = features["input_ids"].shape[1]
    sync(model.device)
    start = time.perf_counter()
    out = model.generate(**features, generation_config=config, use_model_defaults=False)
    sync(model.device)
    seconds = time.perf_counter() - start
    tails = out[:, width:].cpu().tolist()
    results = []
    for row, ids in zip(batch, tails, strict=True):
        raw, n, stop = decode_tail(ids, tokenizer, config.eos_token_id)
        if not 0 < n <= config.max_new_tokens or (
            stop == "length" and n != config.max_new_tokens
        ):
            raise RuntimeError("Unexpected generation length")
        results.append(
            dict(
                id=row["id"],
                raw=raw,
                finish=stop,
                generated_tokens=n,
                sentence_tokens=row["sentence_tokens"],
                prompt_tokens=len(row["prompt"]),
            )
        )
    return results, seconds


def summarize_tokens(rows):
    stats = {}
    for key in ["sentence_tokens", "prompt_tokens", "generated_tokens"]:
        values = np.array([r[key] for r in rows])
        stats[key] = dict(
            total=int(values.sum()),
            mean=float(values.mean()),
            median=float(np.median(values)),
            p95=float(np.percentile(values, 95)),
            maximum=int(values.max()),
        )
    return stats


def run_inference(
    inputs, model, tokenizer, instruction, folder, seed, batch_size, max_new
):
    from baseline.evaluation import EXPECTED, N_TEST, json_bytes, sha256_file

    if len(inputs) != N_TEST or model.training:
        raise ValueError("Require full test split and eval mode")
    if (
        hashlib.sha256(b"".join(map(json_bytes, inputs))).hexdigest()
        != EXPECTED["test_inputs.jsonl"]
    ):
        raise ValueError("Inputs changed after verification")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    config = generation_config(tokenizer, max_new)
    device = model.device
    info = dict(
        model=MODEL_ID,
        revision=MODEL_REVISION,
        weights_sha256=WEIGHTS_SHA,
        tokenizer_hashes=TOKENIZER_SHA,
        parameters=sum(p.numel() for p in model.parameters()),
        dtype=str(model.dtype),
        device=str(device),
        gpu=torch.cuda.get_device_name(device),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        tokenizers=tokenizers.__version__,
        huggingface_hub=huggingface_hub.__version__,
        safetensors=safetensors.__version__,
        numpy=np.__version__,
        seed=seed,
        attention=model.config._attn_implementation,
        batch_size=batch_size,
        generation=config.to_dict(),
        instruction=instruction,
        instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
        input_sha256=EXPECTED["test_inputs.jsonl"],
        context=model.config.max_position_embeddings,
    )
    # One unscored, unrelated warm-up. It is never included as a demonstration.
    warmup = encode_inputs(
        [dict(id="warmup", sentence="नमस्ते")], tokenizer, instruction, info["context"], 4
    )
    decode_batch(warmup, model, tokenizer, generation_config(tokenizer, 4))
    torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    wall_start = time.perf_counter()
    encoded = encode_inputs(inputs, tokenizer, instruction, info["context"], max_new)
    results = []
    seconds = 0.0
    partial = folder / "raw_generations.partial"
    with partial.open("wb") as f:
        for i in tqdm(range(0, len(encoded), batch_size), desc="Zero-shot batches"):
            batch, elapsed = decode_batch(
                encoded[i : i + batch_size], model, tokenizer, config
            )
            seconds += elapsed
            for row in batch:
                f.write(json_bytes(row))
            f.flush()
            results.extend(batch)
    sync(device)
    wall = time.perf_counter() - wall_start
    if [r["id"] for r in results] != [r["id"] for r in inputs]:
        raise ValueError("Lost or reordered outputs")
    raw_path = folder / "raw_generations.jsonl"
    partial.replace(raw_path)
    info.update(
        rows=len(results),
        generate_seconds=seconds,
        inference_wall_seconds=wall,
        sentences_per_second=len(results) / wall,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
        token_stats=summarize_tokens(results),
        length_limit_rows=sum(r["finish"] == "length" for r in results),
        raw_sha256=sha256_file(raw_path),
    )
    (folder / "run.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return info


def verify_raw(folder, inputs):
    from baseline.evaluation import EXPECTED, N_TEST, sha256_file

    folder = Path(folder)
    meta = json.loads((folder / "run.json").read_bytes())
    path = folder / "raw_generations.jsonl"
    if (
        sha256_file(path) != meta["raw_sha256"]
        or meta["input_sha256"] != EXPECTED["test_inputs.jsonl"]
        or meta["model"] != MODEL_ID
        or meta["revision"] != MODEL_REVISION
    ):
        raise ValueError("Raw output provenance mismatch")
    generated = [json.loads(b) for b in path.read_bytes().splitlines()]
    if len(generated) != N_TEST or [r["id"] for r in generated] != [
        r["id"] for r in inputs
    ]:
        raise ValueError("Require a complete, ordered result")
    return generated
