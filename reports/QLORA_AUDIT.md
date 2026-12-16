# Hindi NER · QLoRA checkpoint audit

**Keep epoch 2, optimizer step 626.** Its validation loss was the lowest of the three checkpoints. The selected adapter in `qlora_results.zip` has the SHA-256 digest recorded for that epoch. No other checkpoint download is needed.

| Epoch | Step | Training loss | Validation loss | Validation change |
|---:|---:|---:|---:|---:|
| 1 | 313 | 0.136513 | 0.102215 | — |
| **2** | **626** | **0.077440** | **0.091858** | **−10.13%** |
| 3 | 939 | 0.051039 | 0.095298 | +3.75% |

Loss is mean cross-entropy in nats per assistant token, including the end-of-turn marker. Training loss averages updates throughout each epoch. Validation uses a fixed checkpoint at epoch end. The divergence in epoch 3 suggests mild overfitting. Three observations alone do not establish a long-term trend.

## Verification

- All eight archive member hashes and the ZIP CRC passed. The selected safetensors file contains 336 correctly shaped, finite, nonzero FP32 tensors covering 168 projections and 8,798,208 adapter parameters.
- The model revision, tokenizer, instruction, settings and processed file hashes match the main experiment. Retokenizing the 10,000 training and 1,000 validation examples reproduced 405,113 and 41,632 supervised tokens, respectively.
- The seeded shuffle and learning-rate schedule match all 939 logged updates by group size, supervised token count and learning rate. Token-weighted training losses reproduce the epoch summaries. No nonfinite losses or gradient norms appeared. The log records zero FP16 overflow retries.
- The notebook recorded the same validation loss, 0.09185814363831836, after reloading the selected adapter. This offline audit checked the files and logs without rerunning the GPU validation pass.

The run reports one Tesla T4, FP16 compute, 3.16 GiB peak PyTorch allocation during training and validation, 56 min 51 s for training and validation, and 57 min 27 s of GPU wall time through the checkpoint replay.

## Evaluation boundary

Freeze the epoch 2 adapter for Part 4. Validation loss on projected targets cannot determine entity F1 or JSON validity. Compare against the [verified 7.40% zero-shot micro-F1](BASELINE_AUDIT.md) using the same prompt, decoding and strict scoring protocol on the 867 official test positions. No test inference or checkpoint selection on test data was performed in this audit.

## Reproduce

From the project root with the cached Qwen tokenizer and local Part 2 exports, run

```powershell
.\.venv-baseline\Scripts\python.exe -m finetune.audit_results "$HOME\Downloads\qlora_results.zip"
```

ZIP SHA-256 `9404d7fa66caef8db3bb020f9f925fe6f8d1491218886d2eb8586f67a4d8655d`

Adapter SHA-256 `d1b4c419ca61e484ef005d401600c5b26fe94c68396ac0cd8e00c21ea38eba48`
