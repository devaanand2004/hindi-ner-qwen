# Hindi named entity recognition with Qwen2.5 and QLoRA

Fine-tuning on **10,000 Hindi sentences** raised exact entity micro-F1 from **7.40% to 64.32%** on all 867 official Naamapadam Hindi test rows. The gain was **56.91 percentage points** with a paired 95% bootstrap interval of **54.08 to 59.75**. Checkpoint 626 produced valid JSON for every row. Organizations remained the hardest class at 58.47% F1.

[Checkpoint 626](https://huggingface.co/Deva03/qwen2.5-0.5b-hindi-ner-qlora) · [Predictions](predictions.jsonl) · [Reproduction](#reproduce-the-results) · [Data](reports/DATA_PREPARATION_REPORT.md) · [Training](notebooks/06_Qwen_Hindi_NER_QLoRA_Kaggle.ipynb) · [Scorer](baseline/scoring.py) · [Error analysis](reports/ERROR_ANALYSIS.md) · [Submission links](#submission-links)

## Results on the official test split

Each system received the same Hindi sentences in the same order. Precision (P), recall (R) and F1 are percentages. Brackets contain 95% bootstrap intervals for F1. The last row pools mention counts across types.

| Type | Gold | Zero-shot P | R | F1 [95% CI] | Checkpoint 626 P | R | F1 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Person (PER) | 790 | 6.27 | 5.57 | 5.90 [3.79, 8.50] | 63.93 | 70.89 | 67.23 [63.28, 70.93] |
| Organization (ORG) | 525 | 8.65 | 14.10 | 10.72 [8.28, 13.28] | 56.02 | 61.14 | 58.47 [54.19, 62.48] |
| Location (LOC) | 614 | 7.41 | 3.58 | 4.83 [2.13, 8.22] | 62.48 | 68.89 | 65.53 [61.37, 69.55] |
| **Overall micro** | **1,929** | **7.55** | **7.26** | **7.40 [5.98, 8.99]** | **61.34** | **67.60** | **64.32 [61.77, 66.67]** |

![Per-type F1 and paired gains for checkpoint 626 over zero-shot Qwen](figures/06_evaluation_626.png)

**How much did extraction improve?** Correct matches rose from 140 to 1,304. False positives fell from 1,714 to 822 and missed mentions from 1,789 to 625. Even on the 530 rows where the baseline returned valid output, micro-F1 rose from 9.65% to 64.61%. This diagnostic suggests that learning the output format explains only part of the improvement. The headline scores use all rows.

**How certain is the gain?** We drew 2,000 bootstrap samples of 867 row positions with replacement using NumPy PCG64 and seed 42. Each draw used the same indices for every system. We summed true positives, false positives and false negatives, recomputed each metric, then took the 2.5th and 97.5th percentiles of the scores and paired differences. Differences use unrounded values. All three per-type F1 gains exclude zero. The overall gain comfortably exceeds estimated test-sampling noise. Correlated sentences can narrow these intervals, and a single training seed leaves training variability unresolved.

[Scores and counts](results/comparison.csv) · [Paired differences](results/paired_vs_baseline.csv) · [Evaluation audit](reports/EVALUATION_AUDIT.md)

## Model and zero-shot baseline

[Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is an Apache-2.0 instruction model. Its card reports **0.49B total parameters**. The loaded base has 494,032,768 parameters counting tied weights once. We pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`. Its chat template supports a direct extraction instruction, and the small base leaves room for training and evaluation on one Kaggle T4.

Hindi tokenization was a real cost. The tokenizer used 88,747 subword tokens for 19,893 source tokens, or **4.46 per source token**. Sentence-only lengths averaged **102.36**, with a median of 93, a 95th percentile of 218 and a maximum of 448. The full prompt averaged 170.36 tokens. We measured complete conversations when budgeting training data and allowed longer inputs at evaluation. The longest test prompt was 516 tokens.

The [system instruction](configs/task_instruction.txt) stayed fixed from the first baseline through training and evaluation. The user turn contained only the source words joined with single spaces. There were no demonstrations.

> Extract all named entities in the Hindi sentence. PER = person, ORG = organisation, LOC = location. Copy exact text in mention order, including repeats. Return only JSON `{"entities":[{"text":"...","type":"PER"}]}` or `{"entities":[]}` if none.

All inference passes used the pinned FP16 base with scaled dot-product attention, left padding, batches of eight, seed 42 and greedy decoding with one beam. Each answer had up to 512 **new** tokens. Inputs were never truncated. The two adapted passes loaded the unmerged PEFT adapter on the same FP16 base. [Baseline audit](reports/BASELINE_AUDIT.md)

### Scoring and invalid answers

The [strict scorer](baseline/scoring.py) accepts one JSON object with only an `entities` list. Each item must have exactly a nonblank UTF-8 `text` string and a `type` of `PER`, `ORG` or `LOC`. It rejects duplicate keys, nonfinite constants, fences, commentary and extra fields. An invalid answer counts as an empty prediction for that row, so every reference mention remains a false negative. There is no retry or repair.

Within a sentence, each exact **(text, type)** pair can match once per occurrence. Two identical reference mentions require two predictions. An extra copy costs one false positive. A wrong boundary or type normally costs one false positive and one false negative. No Unicode, whitespace, case or punctuation normalization is applied at scoring time. Unmatched predictions count even if absent from the source. The output has no offsets, so the scorer cannot distinguish which occurrence of repeated text was selected. Mention order is requested but unscored.

Precision divides matches by predicted mentions, recall divides matches by gold mentions, and F1 is their harmonic mean. A metric with a zero denominator receives zero. For checkpoint 626, 1,304 matches out of 2,126 predictions give 61.34% precision. The same matches out of 1,929 references give 67.60% recall.

| System | Invalid JSON | Valid JSON with wrong schema | Total invalid | Hit token limit |
|---|---:|---:|---:|---:|
| Zero-shot | 230 | 107 | 337 / 867 (38.87%) | 193 |
| Checkpoint 626 | 0 | 0 | 0 / 867 (0.00%) | 0 |
| Feed-forward LoRA disabled | 6 | 2 | 8 / 867 (0.92%) | 4 |

All 193 capped baseline answers failed validation. The cap column overlaps the invalid counts. [Raw output diagnostics](results/cost_and_validity.csv)

## Building the training set

The [Naamapadam paper](https://arxiv.org/pdf/2212.10168) describes English NER labels projected onto parallel Hindi text through word alignments. Train and validation inherit projection errors. Native speakers reviewed the test set. This makes validation loss a useful checkpoint criterion with an imperfect relationship to test F1.

The [dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam) lists 437 Hindi test rows in its split table. The pinned Hindi archive contains **867**, consistent with Table 3 of the paper. The files are UTF-8 JSON Lines with string arrays `words` and `ner`. The card's numeric example appears to interchange ORG and LOC relative to the loader. Reading the literal BIO labels avoids that mapping ambiguity. [Source discrepancies](reports/documentation_discrepancies.csv)

### What the labels got wrong

| Original training line | Observation | Decision |
|---|---|---|
| 64,122 | `उत्तरकाशी` is B-LOC followed by `में` as I-PER. | Start a new PER chunk. The sequence becomes legal, although the postposition remains implausible as a person. |
| 133,477 | Only `सुनील` in `सुनील ग्रोवर` is marked PER. | Flag a possible missing surname. Adjacent words can also be distinct names. |
| 563,180 | The ORG span `वस्त्र मंत्रालय ने` includes a postposition. | Flag possible overextension. A blanket rule could shorten genuine names. |
| 803,286 | `भारत` is ORG in a discussion of crude oil pricing. | Check the country versus institution reading in context before changing type. |
| 253,401 | `भारत` is tagged O in a geographic context. | Flag a possible omission. Frequent surface forms alone cannot establish a missing label. |

The raw training set contained 5,513 illegal transitions in 3,825 rows. Semantic screens were diagnostic. Their hit rates cannot estimate true label noise. We kept uncertain cases and all-O negatives, and gave each selected example the same sampling weight within its stratum. [Noise analysis and examples](reports/label_noise_analysis.md)

### Leakage and duplicate control

Test took priority over validation, then training. The counts below are **unique shared identities**. Pairwise counts include the three-way intersection. Within splits, exact duplicates beyond the first copy numbered 22,613 in train, five in validation and three in test. All official test positions were retained.

| Identity rule | Train ∩ validation | Train ∩ test | Validation ∩ test | All three |
|---|---:|---:|---:|---:|
| Exact joined sentence | 559 | 16 | 357 | 16 |
| Formatting variants included | 1,321 | 35 | 357 | 35 |

For leakage detection we compared exact text, NFC with collapsed spaces, a compact key removing whitespace and U+200B/U+FEFF, and a key also ignoring terminal `.।!?` runs when at least 20 code points remained. An additional check quarantined one training sentence differing from test by one substitution in a key of at least 30 code points. These checks can overexclude formatting variants and miss paraphrases. All **48 post-filter cross-split checks** returned zero shared keys. [Before](reports/cross_split_overlap_before.csv) · [After](reports/cross_split_overlap_after.csv) · [Method](reports/duplicate_analysis.md)

### Sequential row accounting

The two numeric columns count rows **removed at that step**, except for the totals and sampling rows. We protected the full original validation identities before sampling. The 357 validation rows shared with test were excluded from checkpoint selection.

| Step | Train | Validation | Reason |
|---|---:|---:|---|
| **Source rows** | **985,787** | **13,460** | Count all physical records |
| Malformed, empty, invalid schema, token/tag mismatch or unknown label | 0 | 0 | Each check removed zero rows |
| Test identity, including formatting variants | 41 | 357 | Protect the official test split |
| One substitution from test | 1 | 0 | Quarantine possible edits |
| Remaining validation identities | 1,497 | — | Keep checkpoint selection independent |
| Repair incompatible I tags | 0 | 0 | Change 5,500 tags in 3,814 train rows and 74 in 56 validation rows after holds |
| Residual illegal BIO or uncertain semantics | 0 | 0 | All sequences now legal. Keep semantic suspects for review |
| Conflicting targets for one identity | 4,762 | 2 | Drop every member to avoid choosing an arbitrary label |
| Additional identical copies | 21,864 | 5 | Keep the earliest equivalent target |
| Additional formatting variants | 25,002 | 4 | Avoid overrepresenting the same mention pattern |
| Full chat exceeds 512 tokens | 12,204 | 196 | Avoid cutting names or JSON |
| **Eligible pool** | **920,416** | **12,896** | Available after filtering |
| Outside this draw | 910,416 | 11,896 | Retained in the pool |
| **Used** | **10,000** | **1,000** | Fixed before training |

[Training ledger](reports/train_cleaning_summary.csv) · [Validation ledger](reports/validation_cleaning_summary.csv) · [Cleaning code](src/)

**Why 10,000?** Three epochs fit into roughly one T4 hour while retaining 20,852 mentions and 1,008 negative sentences. The budget limits coverage of rare names. We allocated examples proportionally by largest remainder across 24 strata formed by the eight possible sets of entity types and three sentence lengths (≤15, 16–30, >30 source tokens). Sampling used PCG64 with seed 42. The fixed validation draw contained 97 negatives.

**BIO to JSON.** B starts a mention, matching I extends it and O closes it. An incompatible I starts a new mention of its own type. We join the original span tokens with spaces, preserve repeated mentions in order and emit `{"entities":[]}` for no mentions. For example, `वस्त्र मंत्रालय` tagged B-ORG I-ORG yields `{"entities":[{"text":"वस्त्र मंत्रालय","type":"ORG"}]}`.

The test files stayed unchanged, including three empty rows. The test reader applies the same chunk-start convention during decoding. Counting only B tags reproduces the paper's 1,922 mentions. Seven incompatible I tags add two PER, four ORG and one LOC, yielding **1,929** scored mentions. This convention matters when comparing independent scorers.

## Fine-tuning and checkpoint selection

The [training notebook](notebooks/06_Qwen_Hindi_NER_QLoRA_Kaggle.ipynb) used one Kaggle Tesla T4 with 14.56 GiB of reported device memory. The runtime reported no native BF16 support. We chose FP16 compute with dynamic loss scaling, a frozen double-quantized NF4 base and FP32 LoRA weights. This left enough memory for eight complete examples per microbatch. Peak training and validation allocation was 3.16 GiB. A separate preflight reached 3.67 GiB.

| Choice | Setting and rationale |
|---|---|
| Adaptation | Rank 16, alpha 32, dropout 0.05 on `q/k/v/o` and `gate/up/down` projections in all 24 layers. This lets both attention and feed-forward layers adapt while training only 8,798,208 parameters (1.75% of the combined model). |
| Objective | Cross-entropy on assistant JSON and end-of-turn only. Mask the system turn, user turn and padding. One epoch contained 2,063,523 unpadded chat tokens and 405,113 supervised tokens. |
| Memory and batch | Non-reentrant gradient checkpointing, training KV cache disabled, 512-token context. Accumulate four batches of eight for up to 32 examples per update. Keep the final partial batch. |
| Optimization | AdamW, betas 0.9 and 0.999, epsilon 1e-8, weight decay 0.01, gradient norm clipped at 1. Warm up for 29 updates to 2e-4, then decay by cosine to 2e-5. |
| Selection | Seed 42, three epochs of 313 updates. Minimize validation loss on the same 1,000 held-out rows after each epoch, keeping the earlier checkpoint on a tie. |

| Epoch | Optimizer step | Training loss | Validation loss |
|---:|---:|---:|---:|
| 1 | 313 | 0.136513 | 0.102215 |
| **2** | **626** | **0.077440** | **0.091858** |
| 3 | 939 | 0.051039 | 0.095298 |

Loss is in nats per supervised token. Epoch 3 lowered training loss while validation loss rose by 3.75%, consistent with emerging overfitting. Reloading the epoch 2 adapter on a fresh quantized base reproduced its validation loss. The official test split played no role in checkpoint selection.

[Training configuration](results/training/run.json) · [939 updates](results/training/steps.csv) · [Epoch log](results/training/epochs.csv) · [Checkpoint audit](reports/QLORA_AUDIT.md)

## Ablation and compute cost

**Does the jointly trained checkpoint depend on its feed-forward LoRA updates?** We disabled just the 72 learned updates to `gate_proj`, `up_proj` and `down_proj` at inference. The frozen base layers, 96 attention updates, test order, prompts, precision, decoding and scorer stayed fixed.

| Condition | Precision | Recall | Micro-F1 [95% CI] | Valid empty lists |
|---|---:|---:|---:|---:|
| Full checkpoint | 61.34 | 67.60 | **64.32 [61.77, 66.67]** | 108 |
| Feed-forward LoRA disabled | 32.90 | 9.28 | 14.48 [10.33, 19.15] | 771 |

Removing these updates cost **49.84 F1 points** (paired 95% interval 45.41–53.91). The ablated model still usually produced valid JSON, but it returned empty lists so often that it missed 1,750 of 1,929 mentions. This experiment measures dependence on those updates after joint training. An independently trained attention-only adapter could behave differently. The [alternative duplicate policy](reports/ablation_dataset_design.md) was prepared separately and remains untested.

[Paired ablation results](results/paired_vs_mlp_off.csv) · [Inference implementation](evaluation/experiment.py)

### Time on one Tesla T4

| Full test pass | Mean new tokens per row | Generation (s) | End to end (s) | Peak allocated (GiB) |
|---|---:|---:|---:|---:|
| Zero-shot | 179.86 | 2,495.73 | 2,496.80 | 1.16 |
| Checkpoint 626 | 48.63 | 1,206.47 | 1,207.42 | 1.32 |
| Feed-forward LoRA disabled | 22.63 | 956.10 | 957.02 | 1.19 |

Inference wall time covers preparation, generation, decoding and raw output writes. Model download, loading and warm-up are excluded. Shorter outputs help explain the 51.64% decrease in wall time from baseline to checkpoint 626. These are single-run measurements. [Timing logs](results/cost_and_validity.csv)

Training took 3,323.60 s, validation 87.13 s and reload verification 30.28 s. Including GPU setup between stages, the training run took 3,446.76 s. The original training run and all three inference passes totaled **8,108.01 s (2 h 15 min 8 s)** of timed GPU stages. A [separate same-seed Kaggle run](results/training/repeat_run.json) added 3,442.60 s, bringing the recorded total to **3 h 12 min 31 s**. It also selected step 626, with validation loss 0.091831 and different weights. Only the original 0.091858 adapter was evaluated. These totals exclude setup and idle time.

## Error analysis of 40 failures

The evaluation notebook drew 40 distinct sentences uniformly without replacement from 544 rows with at least one error, using seed 42. OpenAI Codex reviewed the Hindi sentence, gold mentions and predictions case by case. Nine judgments are flagged for a second reader. No independent human adjudication is recorded.

The sample had 61 exact matches, 72 false positives and 37 missed mentions. Each row below gets one primary category based on the largest combined number of false positives and misses. Ties are mixed. Eleven sentences had more than one kind of error. These counts describe sampled failures only.

| Primary error | Rows | Example pattern and proposed fix |
|---|---:|---|
| Extra span | 14 | `देश` followed six correctly extracted cities as a seventh LOC. Train on lists with generic terms alongside names. |
| Correct type, wrong boundary | 7 | `मुख्यमंत्री हरीश रावत` included an office title. Review both included and excluded titles in development data. |
| Omitted mention | 4 | Audit empty responses on single-name sentences and track recall by list position. |
| Merged names | 3 | Include adjacent organizations with no separator and supervise each mention separately. |
| Split name | 3 | Contrast punctuation within a name with punctuation separating distinct names. |
| Affiliation read as location | 3 | Pair nationality modifiers such as `इस्राइली` with actual places in comparable contexts. |
| Boundary and type both wrong | 2 | Resolve which institution or place a phrase denotes before labeling its extent. |
| Same text, wrong type | 1 | Use paired contexts where the same surface form names a person or a place. |
| Mixed tie | 3 | Review each linked discrepancy. Two sentences in the sample also had secondary repetition errors. |
| **Total** | **40** | |

Two observations guide the next experiment. First, **one festival list produced 18 of the 72 false positives**. Even across the full test set, only five of 822 false positives were absent from the input. A verbatim-copy filter would leave 817. Second, the model split both occurrences of `जम्मू - कश्मीर` in one sentence. Among 47 training contexts matching that token pattern, 22 label it as a single LOC and 18 as two LOCs. Conflicting supervision is a plausible explanation for the boundary failures.

[Detailed review](reports/ERROR_ANALYSIS.md) · [40 decisions](evaluation/review_decisions.tsv) · [Category counts](reports/error_analysis_counts.json) · [Review checks](evaluation/error_analysis.py)

## What failed and what comes next

The zero-shot prompt often produced unusable output. An extra epoch worsened validation loss, and removing feed-forward adaptation sharply reduced recall. An initial evaluation session also imported Kaggle's preloaded Transformers 5.20.2 and stopped at the version check. [Notebook 07](notebooks/07_Qwen_Hindi_NER_Evaluation_626_Kaggle.ipynb) now starts an isolated interpreter with Transformers 4.57.3 and verifies all six model packages before generation. We kept the original GPU PyTorch installation.

**With one more week**, I would have two Hindi readers adjudicate a development sample containing titles, punctuation, nationality terms and long lists. I would compare the original and corrected targets on identical training rows, holding the optimizer and prompt fixed. I would track ORG F1, extra mentions per 100 sentences, split and merge counts, and recall on genuine names.

**With a larger GPU**, I would repeat the main run and a separately trained attention-only control across several seeds, then test larger stratified training draws. This would separate seed variability from the effect of adding data or changing adapter placement. I would use disjoint development data for decisions and reserve a fresh holdout for confirmation because the official test errors have now been reviewed.

## Reproduce the results

### Check the submitted predictions on CPU

Download the [pinned Hindi ZIP](https://huggingface.co/datasets/ai4bharat/naamapadam/resolve/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc/data/hi_IndicNER_v1.0.zip) and keep it intact. From the repository root in a Python 3.12 environment, run the commands below. The example assumes the ZIP is one directory above the repository.

```bash
python -m pip install numpy==2.5.5
python -m evaluation.replay_report --archive ../hi_IndicNER_v1.0.zip
```

The [replay script](evaluation/replay_report.py) checks the archive and output hashes, reads the saved zero-shot answers embedded in notebook 07 and scores all three streams against the same test references. It verifies the 867 lines of [predictions.jsonl](predictions.jsonl), the four CSV tables, the sampled errors and all 40 review decisions against the recorded counts. No GPU, adapter or training files are needed. Rebuilding the data first also enables the training-context checks. The expected overall F1 scores are **7.40%, 64.32% and 14.48%** for baseline, checkpoint 626 and the ablation.

### Regenerate predictions from the adapter

1. Download the [adapter weights](https://huggingface.co/Deva03/qwen2.5-0.5b-hindi-ner-qlora/resolve/3d324851dfd95d40ffb8947f927057ba059b2807/adapter_model.safetensors) and [configuration](https://huggingface.co/Deva03/qwen2.5-0.5b-hindi-ner-qlora/resolve/3d324851dfd95d40ffb8947f927057ba059b2807/adapter_config.json) from the [verified step 626 revision](https://huggingface.co/Deva03/qwen2.5-0.5b-hindi-ner-qlora/tree/3d324851dfd95d40ffb8947f927057ba059b2807). The weights have SHA-256 `d1b4c419ca61e484ef005d401600c5b26fe94c68396ac0cd8e00c21ea38eba48`. The original training archive `qlora_results.zip` also works.
2. Import [07 · Evaluate checkpoint 626](notebooks/07_Qwen_Hindi_NER_Evaluation_626_Kaggle.ipynb) into a fresh Kaggle notebook. Attach those files or the ZIP as a private input, enable Internet and a T4 GPU, and choose **Run All**. The input title is arbitrary. The notebook verifies the adapter hash and all 336 LoRA tensors, downloads the pinned model and source data, generates both passes, replays the saved baseline and scores them.
3. Download `evaluation_results.zip` from the Output panel. Its `predictions.jsonl` contains one answer per original test row in order, without IDs or labels. Compare the scores with [comparison.csv](results/comparison.csv). The archived submission file has SHA-256 `43b5b974ffd117e8c2bbe0a029587049f994ece78f42e20b3c6164e87a0958bb`.

The weight digest distinguishes the original adapter from the same-step Kaggle repeat. Fresh training may produce different bytes even with the same seed. Notebook 07 deliberately stops on a different adapter. The [evaluation notes](evaluation/README.md) explain the checks.

### Recover the exact training and validation rows

The [published dataset](https://huggingface.co/datasets/Deva03/naamapadam-hi-ner-cleaned) contains 10,000 training and 1,000 validation records. Each has a source row ID, a word count and the cleaned entity types and token spans in order. The release leaves the Hindi sentences in the [original Hindi archive](https://huggingface.co/datasets/ai4bharat/naamapadam/resolve/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc/data/hi_IndicNER_v1.0.zip).

Use the same ZIP as for CPU scoring. From the project root, run the following command with Python 3.12.

```bash
python -m src.reconstruct --archive ../hi_IndicNER_v1.0.zip --from-hub --out restored
```

For offline use, download `train.jsonl` and `validation.jsonl` from the [verified release](https://huggingface.co/datasets/Deva03/naamapadam-hi-ner-cleaned/tree/fd7481e4cb7c708dbcfa8e6cf95e7e35b53c9ac3) to a directory called `annotations` and replace `--from-hub` with `--annotations annotations`. The [script](src/reconstruct.py) checks both annotation hashes before reading the original words. The reconstructed `train_main.jsonl` and `validation_subset.jsonl` matched the [training run](results/training/run.json) byte for byte. See the [release verification](reports/PUBLICATION_CHECKLIST.md) for counts and hashes.

### Rebuild data, baseline and training

- **Data.** Extract the three JSON files from the pinned ZIP into the repository root. Follow the [Python 3.12 rebuild commands](reports/DATA_PIPELINE.md) using [the configuration](configs/data_config.yaml) and [pipeline](run_data_pipeline.py). [Notebooks 01–04](notebooks/) document discovery, noise, overlap and sampling.
- **Baseline.** Import [05 · Zero-shot](notebooks/05_Qwen_Hindi_NER_Zero_Shot_Kaggle.ipynb) in a fresh Kaggle session, enable Internet and a T4, then run all cells. Save `baseline_results.zip`.
- **Training.** Repeat in a separate session with [06 · QLoRA](notebooks/06_Qwen_Hindi_NER_QLoRA_Kaggle.ipynb) and the default `main` variant. Save `qlora_results.zip`. Both notebooks recover their inputs automatically. [Training notes](finetune/README.md)

The training run used PyTorch 2.11.0+cu130, Transformers 4.57.3, PEFT 0.18.1, bitsandbytes 0.49.2 and Accelerate 1.12.0. The [run log](results/training/run.json) records the remaining versions, input hashes and settings. Recorded wall times are hardware dependent.

## Sources and assistance

- Mhaske et al., [Naamapadam](https://arxiv.org/pdf/2212.10168), especially the annotation procedure and Table 3. The [dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam) and [loader](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) informed the source audit.
- Qwen's [model card and tokenizer files](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) supplied the weights, tokenizer and chat template. The extraction instruction and experiment notebooks are included here.
- Dettmers et al., [QLoRA](https://arxiv.org/abs/2305.14314), the [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization) and [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/v0.49.2/en/installation) informed the training implementation.
- OpenAI Codex assisted with data auditing, code and notebook development, Kaggle troubleshooting, result verification, the 40-case review and report drafting. The numerical results come from the recorded Kaggle runs and local replay.

## Submission links

| Artifact | Availability |
|---|---|
| Test predictions | [867 JSON Lines in official order](predictions.jsonl) |
| Hugging Face model | [Deva03/qwen2.5-0.5b-hindi-ner-qlora](https://huggingface.co/Deva03/qwen2.5-0.5b-hindi-ner-qlora) · Original checkpoint 626 |
| Hugging Face dataset | [Deva03/naamapadam-hi-ner-cleaned](https://huggingface.co/datasets/Deva03/naamapadam-hi-ner-cleaned) · Cleaned spans and [reconstruction instructions](#recover-the-exact-training-and-validation-rows) |
| Résumé | [View résumé on Google Drive](https://drive.google.com/file/d/1HmWSjtaSghfgsMTiCPXS8UEoVOjT_ljL/view?usp=drive_link) |
