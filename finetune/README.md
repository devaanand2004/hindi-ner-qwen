# Part 3 · Hindi NER fine-tuning

Import only [06_Qwen_Hindi_NER_QLoRA_Kaggle.ipynb](../notebooks/06_Qwen_Hindi_NER_QLoRA_Kaggle.ipynb) into a fresh Kaggle notebook. Enable Internet, select a T4 GPU and run all cells. Leave `VARIANT = "main"`. One device is used even when two are visible. No attached data, login, secret or baseline archive is needed.

Save **qlora_results.zip** from the Output panel before leaving the session. Each completed epoch also has a separate adapter and logs under `/kaggle/working/qlora_main_…`. These are session files, so a disconnected session can lose them. They do not contain optimizer state for exact mid-run resumption. No automatic Hub upload is performed.

## Experiment

| Setting | Main run |
|---|---|
| Base | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) · 494,032,768 base parameters |
| Data | Part 2 `train_main.jsonl` and `validation_subset.jsonl` · 10,000 and 1,000 rows |
| Adapter | Double-quantized NF4 backbone projections · 8,798,208 trainable parameters across 168 projections |
| LoRA | Rank 16, alpha 32, dropout 0.05 · Q, K, V, O, gate, up and down |
| Memory | Gradient checkpointing, no KV cache, right padding, vocabulary projection only at supervised positions |
| Precision | FP16 with dynamic gradient scaling on T4, BF16 when natively supported, FP32 trainable factors |
| Optimization | Seed 42, AdamW, peak 0.0002, 29 warmup updates, cosine to 0.00002, gradient norm limit 1 |
| Budget | Three epochs, 8 rows per microbatch, up to 4 microbatches per update, 313 updates per epoch |
| Selection | Minimum validation cross-entropy per answer token including EOS, earlier epoch on ties |

The embedded manifest stores one-based row positions as compressed gaps. The notebook retrieves the [fixed Hindi release](https://huggingface.co/datasets/ai4bharat/naamapadam/tree/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc), verifies the archive, opens only the training and validation members, and checks processed JSONL and SFT fingerprints. The [Part 2 overlap audit](../reports/cross_split_overlap_after.csv) applies to these exact exports. The original test member stays unopened.

| Measured offline with the pinned tokenizer | Main | Validation |
|---|---:|---:|
| Full chat tokens including final newline | 2,063,523 | 209,083 |
| Longest full chat | 512 | 510 |
| Supervised JSON and end-of-turn tokens | 405,113 | 41,632 |
| Empty answers | 1,008 | 97 |
| Sentences affected by tokenizer NFC | 14 | 1 |
| Answers affected by tokenizer NFC | 3 | 1 |

NFC is internal to Qwen's tokenizer. The original files are unchanged. The exact-string scorer should keep the baseline policy. Validation loss reflects projected supervision and cannot establish an entity F1 improvement.

## Inspect the returned ZIP

- `adapter/` holds `adapter_model.safetensors`, `adapter_config.json` and a generated model card with loading code. It contains only the chosen checkpoint. Confirm destination and licensing before publication.
- `run.json` records model identity, verified data hashes, token counts, precision, GPU, peak memory, timing, checkpoint selection and the independently reloaded loss.
- `steps.csv` and `epochs.csv` report token-weighted losses and optimizer diagnostics. Check that all 939 updates completed, each epoch covered 10,000 rows and 405,113 targets, and the lowest validation loss belongs to the selected epoch.
- `task_instruction.txt`, `loss_curve.png` and `sha256.json` complete the run record.

The optional `ablation` setting trains the [predefined matched comparison](../reports/ablation_dataset_design.md) in a separate session. Keep the hardware and other settings fixed. Do not choose between variants using test performance.

## Rebuild and verify

From the project root, use the data environment with nbformat to regenerate the notebook. The builder needs the audited Part 2 exports and baseline source. The generated notebook has no local workspace dependency.

```powershell
.\.venv\Scripts\python.exe finetune\build_notebook.py
```

The seven offline tests use a cached public archive, the real tokenizer and tiny random Qwen2 models for NF4 backpropagation. The end-to-end test substitutes CPU hardware and local files, runs all data checks, trains on five examples, replays selection, opens the ZIP and executes its loading example. It exercises the workflow without producing assessment scores. The full CUDA experiment runs on Kaggle.

To repeat in this workspace with the project-local training library cache and plotting packages, run the following from PowerShell.

```powershell
$env:PYTHONPATH = (Resolve-Path .cache/qlora-libs).Path
$env:HF_HUB_OFFLINE = '1'
$env:MPLCONFIGDIR = (Resolve-Path .cache/mpl).Path
.\.venv-baseline\Scripts\python.exe -X utf8 -c "import os,sys,pytest;sys.path.append(os.path.abspath('.venv/Lib/site-packages'));sys.exit(pytest.main(['finetune','-q']))"
```

References include the [QLoRA paper](https://arxiv.org/abs/2305.14314), [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization) and [bitsandbytes support matrix](https://huggingface.co/docs/bitsandbytes/v0.49.2/en/installation). OpenAI Codex assisted with implementation and verification.
