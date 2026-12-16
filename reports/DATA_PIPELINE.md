# Rebuilding the data pipeline

[Full findings](DATA_PREPARATION_REPORT.md) · [Cleaning](cleaning_decisions.md) · [Published annotations](PUBLICATION_CHECKLIST.md)

## Rebuild

From the directory containing the three original JSON files, use 64-bit Python 3.12 and PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_data_pipeline.py --config configs/data_config.yaml --replay
.\.venv\Scripts\python.exe -m pytest -q tests
```

Use the default command without `--replay` for a single build. Add `--force-tokenize` to bypass the length cache. The first run needs network access for two pinned tokenizer files. No remote Python code runs. Keep UTF-8 files intact. All paths are relative to this root.

Run `--stage analysis` for discovery through noise analysis. Then `--stage export --replay` rebuilds and verifies the exports. `--stage verify` rechecks current files. `--stage reports` rebuilds figures, tests, documents and executed notebooks after verification. Run from this directory without Python optimization. Changing config, source digests or processing code invalidates reuse. The time and peak process working set for stages are in `artifacts/runtime_*.json`. The peak is cumulative on Windows. Replaying doubles export work.

## Data interfaces

* `data/processed/` contains the full training pool in Parquet, main and ablation draws, nested half and smoke sets, full clean validation and the fixed checkpoint subset.
* `data/sft/` contains complete conversations. The validation messages cover full clean validation. Use `data/processed/validation_subset.jsonl` IDs to restrict checkpoint choice. `src.tokenizer_analysis.messages` formats a subset consistently.
* `data/evaluation/` keeps inputs and references separate. Only `*_inputs.jsonl` can enter later inference. Never supply references, debug manifests, projected copies of held-out text or generated answers as inputs. Keep empty test positions.
* `reports/` includes the ledgers, human review queues, diagnostic tables and exact selected IDs. `artifacts/` contains repair, exclusion and span manifests. `data/intermediate/` contains regenerable arrays and grouping details.
* `notebooks/` contains four data notebooks and three Kaggle experiment notebooks. Choose the local Python 3.12 environment in Jupyter. `figures/` contains the data figures and comparison plot. Plot labels use English. Hindi examples use native Unicode text in the reports and notebooks.
* The [public annotation release](PUBLICATION_CHECKLIST.md) contains source IDs and cleaned token spans. Run `python -m src.export_annotations` after the data build to recreate the tables. The full-text Parquet files in `hf_dataset/` stay local. The separate `src.publish_dataset` utility is for the full-text draft and is unnecessary for reproducing this release.

Mhaske, Kedia, Doddapaneni, Khapra, Kumar, Murthy and Kunchukuttan (2022), [Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages](https://arxiv.org/pdf/2212.10168), §§3–4, Table 3 and ethics statement. See also AI4Bharat’s [dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam), [loader](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) and [Hindi archive](https://huggingface.co/datasets/ai4bharat/naamapadam/tree/main/data). Tokenization uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
