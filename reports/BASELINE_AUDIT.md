# Hindi NER · verified zero-shot baseline

**7.40% micro-F1** over all 867 official test positions. The 95% sentence-bootstrap interval is 5.98% to 8.99% (2,000 resamples, seed 42). This quantifies test sampling uncertainty for this run.

| Type | TP | FP | FN | Precision | Recall | F1 | 95% F1 interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 44 | 658 | 746 | 6.27% | 5.57% | 5.90% | 3.79%–8.50% |
| ORG | 74 | 781 | 451 | 8.65% | 14.10% | 10.72% | 8.28%–13.28% |
| LOC | 22 | 275 | 592 | 7.41% | 3.58% | 4.83% | 2.13%–8.22% |
| overall | 140 | 1,714 | 1,789 | 7.55% | 7.26% | 7.40% | 5.98%–8.99% |

## Why the score is low

- 530 responses passed the schema. 230 were invalid JSON and 107 parsed but violated the schema. Together 337/867 (38.87%) counted as empty predictions. These rows contained 882 reference mentions, accounting for 49.30% of missed mentions.
- 193 responses reached the 512-token cap. 193 of these failed JSON parsing. They used 63.37% of recorded generated tokens. The cap alone does not establish whether a longer response would have been correct.
- 106 schema failures included unsupported type values. 97 contained at least one of NOUN, VERB, PRON, ADV, ADJ, DET, PUNCT, CONJ or NUM. Those are grammatical labels outside the requested entity vocabulary.
- Among the 530 valid responses, 103 had an exact entity hit. 7 of 437 valid rows with nonempty references matched every mention with no extras. Valid-only micro-F1 was 9.65%. This diagnostic excludes failures and must not replace the headline score.
- After exact matching, 190 extra predictions could be paired one-to-one with a missed mention of identical text and a different type. 48 predicted mentions were absent from their sentence as exact substrings. A substring can still have the wrong boundary or refer to a non-entity.

## Protocol and cost

Qwen/Qwen2.5-0.5B-Instruct at `7ae557604adf67be50417f59c2c2f167def9a775`, 494,032,768 parameters, torch.float16, batch size 8, greedy decoding and seed 42. The scorer matches exact text and type once per occurrence within each row. It preserves duplicate positions, the three empty source records and the existing direct chunk readout of seven irregular I-tags.

The run logged Tesla T4, 2496.80 s wall time, 2495.73 s in generation, 1.16 GiB peak PyTorch allocation and 102.36 tokens per original sentence. Mean prompt length was 170.36 tokens. The longest prompt was 516 tokens. No input truncation was found in the recorded lengths.

## Verification and future comparison

All six member digests, the ZIP CRC, test order, reference reconstruction, prompt lengths, raw answer hash, scoring view, both CSVs, counts and confidence limits passed. This replays scoring from saved generations. It does not independently rerun GPU inference or verify hardware and timing beyond the log.

Keep this run fixed. Use the same scorer, template, decoding policy and test order for a later comparison. Use validation for development and paired sentence resampling for the later F1 difference.

Archive SHA-256 `9a6b00de5a493aca33b2b6dae32b8ba5de0b520f06b14e7e2c9ed8b2eda62326`

Raw answers SHA-256 `65a24f18b70571dc97495e2d63b81582a9b8222e16f744f0eee46da94860aac3`

Run from the project root using the baseline environment and cached tokenizer.

```powershell
.\.venv-baseline\Scripts\python.exe -m baseline.audit_results "$HOME\Downloads\baseline_results.zip"
```
