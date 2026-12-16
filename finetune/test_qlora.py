"""Offline integration checks. Use real HF quantization on a tiny random Qwen2."""

import math

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from finetune import engine
from finetune.settings import CFG


@pytest.fixture
def tiny(tmp_path):
    torch.set_num_threads(2)
    folder = tmp_path / "base"
    engine.seed_all(3)
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=2,
            tie_word_embeddings=True,
        )
    ).save_pretrained(folder)
    cfg = dict(
        CFG, pad=0, eos=1, micro_batch=2, accumulate=2, epochs=2, rank=4, alpha=8
    )
    train = [
        {"ids": [2, 6, 5, 7, 8] + [12] * i + [1], "start": 4, "count": i + 2}
        for i in range(5)
    ]
    valid = [{"ids": [2, 6, 3, 9, 12, 1], "start": 4, "count": 2}]
    device, dtype = torch.device("cpu"), torch.float32
    model, counts = engine.build_model(folder, cfg, device, dtype)
    return folder, model, counts, train, valid, cfg, device, dtype


def test_mask_equivalent_to_full_cross_entropy(tiny):
    _folder, model, counts, train, _valid, _cfg, device, dtype = tiny
    model.eval()
    ids, mask, b, t, labels = engine.make_batch(train, 0, device)
    ref = torch.full_like(ids, -100)
    for i, row in enumerate(train):
        ref[i, row["start"] : len(row["ids"])] = torch.tensor(
            row["ids"][row["start"] :]
        )
    assert ref.ne(-100).sum().item() == engine.target_count(train)
    assert torch.equal(ref[b, t + 1], labels)
    ref_loss = model(
        input_ids=ids, attention_mask=mask, labels=ref, use_cache=False
    ).loss
    loss = engine.answer_nll(model, train, 0, device, dtype) / engine.target_count(
        train
    )
    torch.testing.assert_close(loss, ref_loss)
    assert counts["nf4_projections"] == 14


def test_quantized_training_and_reload(tiny, tmp_path):
    folder, model, _counts, train, valid, cfg, device, dtype = tiny
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    engine.smoke_backward(model, train, cfg, device, dtype)
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters())
    hist, best, retries = engine.fit(model, train, valid, cfg, device, dtype, tmp_path)
    assert retries == 0 and len(hist) == 2 and hist[-1]["step"] == 4
    assert best == min(hist, key=lambda x: x["validation_loss"])
    updated = [n for n, p in model.named_parameters() if not torch.equal(before[n], p)]
    assert updated and all("lora_" in key for key in updated)
    epoch = tmp_path / f"epoch_{best['epoch']}"
    loaded, loss = engine.reload_best(epoch, folder, valid, cfg, device, dtype, best)
    assert math.isclose(loss, best["validation_loss"], abs_tol=1e-5)
    assert not any(p.requires_grad for p in loaded.parameters())


def test_token_weighting_including_short_batch(tiny):
    _, model, _, train, _, _, device, dtype = tiny
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    for part in engine.batches(train, 2):
        (
            engine.answer_nll(model, part, 0, device, dtype)
            / engine.target_count(train)
        ).backward()
    gradients = [p.grad.detach().clone() for p in params]
    model.zero_grad(set_to_none=True)
    (
        engine.answer_nll(model, train, 0, device, dtype) / engine.target_count(train)
    ).backward()
    for saved, p in zip(gradients, params, strict=True):
        torch.testing.assert_close(saved, p.grad, atol=1e-6, rtol=1e-4)


def test_best_epoch_can_precede_last(tiny, tmp_path, monkeypatch):
    _, model, _, train, valid, cfg, device, dtype = tiny
    values = iter([1.0, 1.0, 2.0])
    monkeypatch.setattr(engine, "validation_loss", lambda *args: next(values))
    history, best, _ = engine.fit(
        model, train, valid, dict(cfg, epochs=3), device, dtype, tmp_path
    )
    assert best["epoch"] == 1 and best["step"] == 2
    assert best["adapter_sha256"] != history[-1]["adapter_sha256"]


def test_schedule_and_real_shapes():
    steps = CFG["epochs"] * math.ceil(10000 / (CFG["micro_batch"] * CFG["accumulate"]))
    assert steps == 939
    lrs = [engine.learning_rate(step, steps, CFG) for step in range(1, steps + 1)]
    assert max(lrs) == CFG["lr"] and math.isclose(lrs[-1], 0.1 * CFG["lr"])
    with torch.device("meta"):
        base = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=151936,
                hidden_size=896,
                intermediate_size=4864,
                num_hidden_layers=24,
                num_attention_heads=14,
                num_key_value_heads=2,
                tie_word_embeddings=True,
            )
        )
    assert sum(p.numel() for p in base.parameters()) == 494032768
    targets = [
        m for name, m in base.named_modules() if name.split(".")[-1] in CFG["targets"]
    ]
    assert len(targets) == 168
    assert (
        sum((m.in_features + m.out_features) * CFG["rank"] for m in targets) == 8798208
    )
