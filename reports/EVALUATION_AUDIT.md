# Hindi NER · checkpoint 626 versus zero-shot Qwen

**Micro-F1 rose from 7.40% to 64.32%** across all 867 official Hindi test rows. The improvement was **56.91 percentage points** with a paired 95% bootstrap interval of **54.08 to 59.75 points**. The original epoch 2 adapter matched 1,304 of 1,929 reference mentions, up from 140. The adapter was selected on validation loss (0.091858) before test scoring.

| Measure | Zero-shot | Checkpoint 626 | Change |
|---|---:|---:|---:|
| Precision | 7.55% | 61.34% | +53.78 points |
| Recall | 7.26% | 67.60% | +60.34 points |
| Micro-F1 | 7.40% | 64.32% | +56.91 points |
| False positives | 1,714 | 822 | −892 |
| Missed mentions | 1,789 | 625 | −1,164 |
| Invalid outputs | 337 of 867 | 0 of 867 | −337 |
| Responses at the token limit | 193 | 0 | −193 |
| Recorded inference time on a Tesla T4 | 41 min 37 s | 20 min 7 s | −51.64% |

Differences use unrounded scores. Both runs used the same base model revision, prompt, input order, FP16 precision, batch size of eight and greedy decoding. The scorer matches exact text and type once per occurrence within each row. Invalid answers count as empty predictions.

## Where the model improved

| Entity type | Reference mentions | Baseline F1 | Checkpoint F1 | Gain in points | Paired 95% interval for gain |
|---|---:|---:|---:|---:|---:|
| Person | 790 | 5.90% | 67.23% | +61.33 | +56.73 to +65.83 |
| Organization | 525 | 10.72% | 58.47% | +47.75 | +42.96 to +52.13 |
| Location | 614 | 4.83% | 65.53% | +60.70 | +55.95 to +65.29 |

![F1 by entity type and paired gains over the baseline](../figures/06_evaluation_626.png)

**Output formatting explains only part of the gain.** On the same 530 rows where the baseline already produced valid answers, micro-F1 rose from 9.65% to 64.61%. On the remaining 337 rows, checkpoint 626 recovered 593 of 882 reference mentions. The 530-row subset is a diagnostic selected by baseline behavior. The headline score includes every row.

**Organizations were the weakest category.** The checkpoint correctly extracted 321 organization mentions, missed 204 and produced 252 unmatched organization predictions. Across all types, 323 of 867 rows matched every reference mention with no extras. The other 544 had at least one discrepancy. The [case-by-case error analysis](ERROR_ANALYSIS.md) covers all 40 sampled rows. It distinguishes observed errors from hypotheses and flags nine cases for a second reader.

**The inference control shows substantial reliance on the feed-forward updates.** Disabling the 72 feed-forward LoRA updates while retaining the 96 attention updates reduced F1 to 14.48%. Recall fell to 9.28% even though 859 of 867 responses remained valid. This measures the effect of disabling updates after joint training. A separately trained attention-only adapter could behave differently.

## What the audit established

The [offline audit](../evaluation/audit_results.py) checked the ZIP CRC and all 28 member hashes. It matched the recorded adapter digest against the [original Part 3 archive](QLORA_AUDIT.md) and the raw zero-shot outputs against [Part 1](BASELINE_AUDIT.md). Replaying the three answer streams against the pinned official test archive reproduced the scores, paired intervals, review sample and [submission file](../predictions.jsonl). The separate Kaggle Version 1 adapter has different weights.

The 2,000 paired bootstrap resamples used the same source row indices for both models and seed 42. The interval measures test-row variability for these runs. It does not measure training-seed variability, and repeated sentences can reduce the effective sample size. The audit used saved predictions and recorded timings. Mean generated length fell from 179.86 to 48.63 tokens per row, which helps explain the shorter run. The times exclude model downloads, warm-up and the separate control pass.

To reproduce from the project root, keep the three original ZIPs in Downloads and the pinned dataset in the local baseline cache.

```powershell
.\.venv\Scripts\python.exe -m evaluation.audit_results
```

Evaluation ZIP SHA-256 `2c0be33357e6dcdede1e3b0bc3884e40cb989af57f605e29f82122d40c2da060`

Predictions SHA-256 `43b5b974ffd117e8c2bbe0a029587049f994ece78f42e20b3c6164e87a0958bb`
