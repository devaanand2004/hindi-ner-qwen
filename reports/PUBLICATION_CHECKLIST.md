# Hindi NER dataset · release checklist

**Status — local draft.** No repository has been created. The suggested short name is `naamapadam-hi-ner-cleaned`. No owner or public destination has been approved.

## Evidence to resolve

The [Hub card](https://huggingface.co/datasets/ai4bharat/naamapadam) carries CC0-1.0 metadata and distinguishes packaging from underlying text. The [paper](https://arxiv.org/pdf/2212.10168) describes CC0 in its ethics statement. The [loader](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) declares CC BY-NC 4.0. The original ZIP contained three JSON files. None resolves the claims about redistribution of the Hindi sentences themselves.

Suggested question for the maintainer, unsent

> May we redistribute a filtered subset of the v1.0 Hindi sentences together with their projected labels and derived JSON spans on a public research dataset repository? Which terms apply to the text, projected labels and packaging, and what attribution or additional restrictions should the card include?

## Local preflight

Run `.\.venv\Scripts\python.exe -m src.publish_dataset` from the project directory. With no arguments this validates the allowlist, verified data hashes, card metadata and credential availability locally. It does not create a repository, check remote privileges or disclose credentials. Keep the release folder limited to the card and two Parquet files. Store rights evidence separately, outside the staging folder.

## After permission is established

1. Record written evidence for the intended redistribution. Set the correct license metadata and replace the hold notice in the card. Make corresponding changes in the card generator before regenerating reports. Review the card and dataset, including any names and sensitive text.
2. Authenticate with the approved personal Hugging Face account. Use the Hub credential store or environment. Never put a token into code, a notebook, shell arguments or the card.
3. Obtain explicit approval for the full owner/repository destination and final card. The uploader requires `--publish`, `--repo`, an identical `--confirm-destination`, `--rights-evidence` pointing to a local text file and `--approved-card-sha256` from the reviewed preflight. It checks the account name and refuses an existing repository. The presence of an evidence file cannot establish rights by itself.
4. The uploader commits only the three allowlisted files, downloads the resulting revision anonymously, checks the hashes, reads both Parquet files and compares them to the local tables. Keep `artifacts/published_receipt.json` as evidence only after the check succeeds. If a remote action fails, inspect its state before retrying. No remote verification was performed in this phase.
