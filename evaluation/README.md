# Evaluate checkpoint 626

Import [notebook 07](../notebooks/07_Qwen_Hindi_NER_Evaluation_626_Kaggle.ipynb) into the private Kaggle evaluation notebook. Keep the private input created from `qlora_results.zip` attached. Any dataset title works, including `qlora_results_626_original`. Enable GPU and Internet. The notebook uses a single T4. The baseline is embedded and the pinned model and original test archive are downloaded at runtime.

## Library versions

Section 2 prepares the six model packages in a temporary directory if needed. Section 3 starts a clean Python interpreter and checks all six versions before downloading the test archive. Look for `Verified isolated runtime` and Transformers 4.57.3. This works even when the notebook kernel has already imported other versions. Section 7 runs both GPU passes in a single fresh process using those same packages. The notebook reads and verifies the outputs before opening the gold labels. The original GPU PyTorch installation stays in place.

## Checkpoint source

The selected checkpoint comes from the [original Part 3 run](../reports/QLORA_AUDIT.md) with validation loss **0.091858**. The separately saved `trained_qwen` Version 1 also selected step 626 but has validation loss 0.091831 and different weights. The evaluation notebook does not fetch that run.

The loader searches Kaggle inputs and session files. It accepts the original ZIP or its expanded `adapter/adapter_model.safetensors` file. Before model download, it checks the weights against SHA-256 `d1b4c419ca61e484ef005d401600c5b26fe94c68396ac0cd8e00c21ea38eba48`. It checks all 336 matrices again after PEFT loads them. The protocol, report and both inference logs identify the selected run.

## Run and collect

1. Import notebook 07 and run all cells. The first pass uses the full checkpoint. The controlled second pass temporarily disables only the 72 feed-forward LoRA updates. This is an inference experiment. The previously designed duplication-policy training study would be separate.
2. Save `evaluation_results.zip` before closing the session. Keep this archive private. It includes raw responses and reference labels for the review sample.
3. Use the archive's `predictions.jsonl` for the submission. It contains 867 JSON objects in original test order. Invalid responses contribute an empty list and remain intact in the raw logs.
4. The [case-by-case analysis](../reports/ERROR_ANALYSIS.md) covers the original 40 sampled errors. The ZIP preserves the unreviewed export. Review decisions and follow-up questions are stored separately.

`evaluation.md`, `comparison.csv`, `comparison.png` and `cost_and_validity.csv` summarize all systems. `paired_vs_baseline.csv` and `paired_vs_mlp_off.csv` give changes in percentage points with paired 95% bootstrap intervals. The primary result is the overall F1 difference from the zero-shot baseline. The baseline is re-scored from its original raw responses. Its timing comes from Part 1.

## Reproduce locally

Run `.\.venv\Scripts\python.exe -m evaluation.error_analysis` to validate the review and rebuild the private casebook, CSV and JSONL. It uses the original evaluation ZIP in Downloads, protected input and gold exports, and `data/processed/train_main.jsonl`. The aggregate output is `reports/error_analysis_counts.json`. Keep the private files in `artifacts/evaluation_626/error_review/` out of public releases.

The [decision ledger](review_decisions.tsv) records case-specific judgments by OpenAI Codex. Each link encodes a kind, one-based reference indices and one-based prediction indices, separated by colons. A dash means the side is empty. For example, `merge:5,6:4` links two reference names to one prediction, while `extra:-:1,2` records two independent extras. Equal repeated strings are interchangeable under the scorer. An index used for a missing copy does not identify a unique source offset. The validator checks that removing every linked occurrence leaves exactly the multiset of true positives on both sides.

Build from the project root with both audited ZIP files in Downloads. To use other local paths, pass `--trained` and `--baseline`. The original archive digests must still match.

```powershell
.\.venv\Scripts\python.exe -m evaluation.build_notebook
```

The offline tests exercise adapter loading against the expected model shapes, reversibility of the ablation, generation on synthetic examples, paired resampling, input identity, baseline scoring and ZIP integrity. They replay the same saved answers on both sides to verify a zero difference. These tests do not run the real GPU evaluation or access private Kaggle outputs.

```powershell
$env:PYTHONPATH = (Resolve-Path .cache/qlora-libs).Path
$env:HF_HUB_OFFLINE = '1'
$env:MPLCONFIGDIR = (Resolve-Path .cache/mpl).Path
.\.venv-baseline\Scripts\python.exe -X utf8 -c "import os,sys,pytest;sys.path.append(os.path.abspath('.venv/Lib/site-packages'));sys.exit(pytest.main(['evaluation','baseline','-q']))"
```
