# Published annotations and reconstruction checks

The [Hugging Face dataset](https://huggingface.co/datasets/Deva03/naamapadam-hi-ner-cleaned) contains both processed splits. We downloaded all four release files without signing in and compared them with the local export. The [verified revision](https://huggingface.co/datasets/Deva03/naamapadam-hi-ner-cleaned/tree/fd7481e4cb7c708dbcfa8e6cf95e7e35b53c9ac3) reproduced the exact JSON Lines inputs recorded in the [original training run](../results/training/run.json).

| Split | Selected rows | Mentions | Empty targets | Repaired tags | Rows with a repair |
|---|---:|---:|---:|---:|---:|
| Train | 10,000 | 20,852 | 1,008 | 28 | 21 |
| Validation | 1,000 | 2,154 | 97 | 2 | 2 |

These repair counts cover the final sample. The [cleaning ledger](cleaning_decisions.md) covers the larger pools before selection.

## Contents

Each published row records its one-based source line in `id`, its original token count in `n_tokens` and its ordered `spans`. Each span stores a zero-based start, exclusive end and a type of PER, ORG or LOC. The released files contain no sentence strings, mention strings, test examples or test labels.

The [source card](https://huggingface.co/datasets/ai4bharat/naamapadam) distinguishes the CC0 packaging from ownership of the underlying text. The [legacy loader](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) specifies CC BY-NC 4.0. The release separates derived annotations from the source sentences and credits AI4Bharat. See the dataset card for provenance and limitations. The full-text Parquet export stays local.

## Reproduce the checks

Use the [original Hindi ZIP](https://huggingface.co/datasets/ai4bharat/naamapadam/resolve/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc/data/hi_IndicNER_v1.0.zip) and follow the [reconstruction steps](../README.md#recover-the-exact-training-and-validation-rows). The reconstruction script verifies the ZIP, annotations and final JSONL digests. It never reads the test member.

To recreate the annotation tables from scratch, first [rebuild the data](DATA_PIPELINE.md). From the repository root, run the following commands.

```bash
python -m src.export_annotations --out annotations
python -m src.reconstruct --archive ../hi_IndicNER_v1.0.zip --annotations annotations --out restored
```

The [exporter](../src/export_annotations.py) checks the source-derived spans against every selected training and validation target before writing the annotation files.

## SHA-256 digests

| File | SHA-256 |
|---|---|
| `README.md` | `5f037920680b4a1ba8f995c1ea4acf063ae61ac94cbcac9b7a6a7f4decb3300b` |
| `reconstruct.py` | `f8a50637c82beb35fa848952780a38a477aedb3dfbb2e5d5ee37b7c93e3db202` |
| `train.jsonl` | `daa477c206875a41facc948b3643d20584e927a36b771ccedb63cc26dde40dff` |
| `validation.jsonl` | `48e683153a4a5ea2db12cdbd75d916d1883ed9dd0fbf8789eb954960bc2c1c0a` |
| `restored/train_main.jsonl` | `ede1c895e7fe3dd1e67cdbc825361185df9e15baf421656ec335f904543d2304` |
| `restored/validation_subset.jsonl` | `da7de8b5b31eb0a0dd7a38c20abaeeea65715cb85e76603f2502097a886dbc30` |
