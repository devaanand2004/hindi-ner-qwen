# The default Run All performs one main experiment. The matched variant is opt-in.
VARIANT = "main"
CFG = {
    "seed": 42,
    "max_length": 512,
    "epochs": 3,
    "micro_batch": 8,
    "accumulate": 4,
    "lr": 2e-4,
    "warmup_ratio": 0.03,
    "clip_norm": 1.0,
    "weight_decay": 0.01,
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "targets": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "pad": 151643,
    "eos": 151645,
}
