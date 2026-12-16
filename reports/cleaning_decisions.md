# Cleaning decisions

## Sequential accounting

Percent removed uses the preceding row count. A repair changes tags only and may precede a later exclusion. The sample stage leaves unselected records available in the pool. See [independent detections](cleaning_summary.json) and the CSV ledgers for cumulative percentages.

### Training

| stage | before | removed | repaired | tags | remaining | pct_removed | reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 985,787 | 0 | 0 | 0 | 985,787 | 0.000 | All physical source records |
| malformed | 985,787 | 0 | 0 | 0 | 985,787 | 0.000 | Invalid UTF-8, JSON or blank line |
| empty | 985,787 | 0 | 0 | 0 | 985,787 | 0.000 | Empty sequence |
| schema | 985,787 | 0 | 0 | 0 | 985,787 | 0.000 | Missing, nested, null or invalid fields or tokens |
| mismatch | 985,787 | 0 | 0 | 0 | 985,787 | 0.000 | No safe token alignment |
| unknown | 985,787 | 0 | 0 | 0 | 985,787 | 0.000 | Unrecognized label |
| test | 985,787 | 41 | 0 | 0 | 985,746 | 0.004 | Test identity including formatting variants |
| near | 985,746 | 1 | 0 | 0 | 985,745 | 0.000 | Precautionary one-substitution hold against test |
| validation | 985,745 | 1,497 | 0 | 0 | 984,248 | 0.152 | Protect original validation identities after test priority |
| repair | 984,248 | 0 | 3,814 | 5,500 | 984,248 | 0.000 | Start new chunk at orphan I, preserving type |
| bio_exclude | 984,248 | 0 | 0 | 0 | 984,248 | 0.000 | Still invalid after deterministic repair |
| conflict | 984,248 | 4,762 | 0 | 0 | 979,486 | 0.484 | Exclude entire group with competing span targets |
| duplicate | 979,486 | 21,864 | 0 | 0 | 957,622 | 2.232 | Redundant copy with identical tokens and equivalent spans |
| format_duplicate | 957,622 | 25,002 | 0 | 0 | 932,620 | 2.611 | Equivalent spans under formatting key, retain earliest |
| semantic | 932,620 | 0 | 0 | 0 | 932,620 | 0.000 | Review only, retain uncertain cases and all-O |
| budget | 932,620 | 12,204 | 0 | 0 | 920,416 | 1.309 | Full conversation exceeds configured context |
| pool | 920,416 | 0 | 0 | 0 | 920,416 | 0.000 | Eligible before sampling |
| sample | 920,416 | 910,416 | 0 | 0 | 10,000 | 98.914 | Outside selected subset, remains in full pool |

### Validation

| stage | before | removed | repaired | tags | remaining | pct_removed | reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 13,460 | 0 | 0 | 0 | 13,460 | 0.000 | All physical source records |
| malformed | 13,460 | 0 | 0 | 0 | 13,460 | 0.000 | Invalid UTF-8, JSON or blank line |
| empty | 13,460 | 0 | 0 | 0 | 13,460 | 0.000 | Empty sequence |
| schema | 13,460 | 0 | 0 | 0 | 13,460 | 0.000 | Missing, nested, null or invalid fields or tokens |
| mismatch | 13,460 | 0 | 0 | 0 | 13,460 | 0.000 | No safe token alignment |
| unknown | 13,460 | 0 | 0 | 0 | 13,460 | 0.000 | Unrecognized label |
| test | 13,460 | 357 | 0 | 0 | 13,103 | 2.652 | Test identity including formatting variants |
| near | 13,103 | 0 | 0 | 0 | 13,103 | 0.000 | Precautionary one-substitution hold against test |
| repair | 13,103 | 0 | 56 | 74 | 13,103 | 0.000 | Start new chunk at orphan I, preserving type |
| bio_exclude | 13,103 | 0 | 0 | 0 | 13,103 | 0.000 | Still invalid after deterministic repair |
| conflict | 13,103 | 2 | 0 | 0 | 13,101 | 0.015 | Exclude entire group with competing span targets |
| duplicate | 13,101 | 5 | 0 | 0 | 13,096 | 0.038 | Redundant copy with identical tokens and equivalent spans |
| format_duplicate | 13,096 | 4 | 0 | 0 | 13,092 | 0.031 | Equivalent spans under formatting key, retain earliest |
| semantic | 13,092 | 0 | 0 | 0 | 13,092 | 0.000 | Review only, retain uncertain cases and all-O |
| budget | 13,092 | 196 | 0 | 0 | 12,896 | 1.497 | Full conversation exceeds configured context |
| pool | 12,896 | 0 | 0 | 0 | 12,896 | 0.000 | Eligible before sampling |
| sample | 12,896 | 11,896 | 0 | 0 | 1,000 | 92.246 | Outside selected subset, remains in full pool |

| Split | Repaired rows | Edited tags | Repaired in pool | Repaired in sample |
| --- | --- | --- | --- | --- |
| train | 3,814 | 5,500 | 2,661 | 21 |
| validation | 56 | 74 | 39 | 2 |

Structural checks are a fail-closed release gate. Unexpected inputs need investigation before resuming. Within each split we first protect identities, then change incompatible I-X to B-X on surviving projected rows. All conflicts are withheld in the filtered arm even if one variant appears more often. For an equivalent group keep its earliest source line. If that representative later exceeds the budget we do not backfill from that group. No semantic labels are guessed. The removal and repair manifests include IDs and original-to-corrected tag trails. Stage `sampling` does not imply poor quality. The ledger follows B. A bypasses the three within-training group filters.

### Protected evaluation

There are 867 unaltered source positions. Three empty array pairs produce empty input and `{"entities":[]}`. Seven sequences have an initial, after-O or cross-type I. We read chunks directly from the original tags, opening a chunk wherever an I cannot continue the previous type. This is an explicit conversion convention. It leaves every original tag intact in `data/evaluation/test_original_gold.jsonl`. The local `test_integrity.json` records the affected IDs. No test examples informed prompts or thresholds during data preparation. The subsequent error review took place after scoring. Test input contains only ID and sentence. Validation input and reference files cover all 12,896 surviving examples in source order.
