# Matched data experiment

## Selection and future ablation

The main set uses 10,000 examples or 2,063,523 unpadded chat tokens for one pass. This is a planning choice for repeated experiments on a free GPU. It is not a measured memory limit or optimum. The pool contains 920,416 examples. Preserve negative examples so a generator can learn to return an empty array.

Stratify by the eight entity-type combinations and three original word bands (up to 15, through 30, longer). Allocate proportional floors and distribute leftover slots by largest fractional remainder, resolving ties by stratum index. Rank original positions with NumPy PCG64 seed 42. Each stratum takes its lowest ranks. Return to source order. The checkpoint subset uses the same procedure on validation only. The nested smoke and half-size selections use seed + 1 for a fresh rank within main. Complexity is O(N log N) upper bound and O(N) arrays.

Using half the sum of absolute differences over the 24 stratum proportions, the random draw deviated by 1.521 percentage points and the stratified draw by 0.036. This directly measures what quotas control. Random selection can still match individual metrics more closely. Type shares and multiword percentages below use mentions. Negative and multiple percentages use sentences. Unique forms ignore type.

| dataset | rows | PER | ORG | LOC | negative | words | sentence_bpe | chat | mentions | multiple_pct | multiword_pct | unique_forms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_original | 985,787 | 35.081 | 31.515 | 33.405 | 9.571 | 22.347 | 100.388 | 212.884 | 2.222 | 54.552 | 45.403 | 441,449 |
| train_pool | 920,416 | 35.135 | 31.187 | 33.678 | 10.078 | 21.623 | 96.848 | 206.642 | 2.094 | 53.627 | 44.397 | 409,635 |
| train_selected | 10,000 | 34.678 | 31.345 | 33.978 | 10.080 | 21.600 | 96.841 | 206.352 | 2.085 | 53.580 | 43.401 | 11,604 |
| train_minimal | 971,288 | 34.911 | 31.260 | 33.828 | 9.707 | 21.743 | 97.467 | 207.501 | 2.108 | 53.950 | 44.289 | 411,400 |
| train_ablation | 10,000 | 34.851 | 31.385 | 33.763 | 10.080 | 21.626 | 97.007 | 206.522 | 2.086 | 53.550 | 43.432 | 11,634 |
| train_random | 10,000 | 34.720 | 31.364 | 33.916 | 10.160 | 21.562 | 96.696 | 206.075 | 2.077 | 53.250 | 43.533 | 11,596 |
| train_smoke | 150 | 33.227 | 31.310 | 35.463 | 10.000 | 21.153 | 95.073 | 203.660 | 2.087 | 54.000 | 42.173 | 278 |
| train_half | 5,000 | 34.983 | 31.102 | 33.915 | 10.100 | 21.600 | 96.748 | 206.480 | 2.097 | 53.800 | 43.739 | 6,476 |
| validation_original | 13,460 | 34.573 | 32.015 | 33.412 | 9.562 | 22.606 | 101.719 | 215.058 | 2.271 | 55.104 | 44.882 | 15,998 |
| validation_pool | 12,896 | 34.368 | 31.719 | 33.913 | 9.708 | 21.965 | 98.638 | 209.042 | 2.131 | 54.435 | 43.533 | 14,388 |
| validation_selected | 1,000 | 34.587 | 32.126 | 33.287 | 9.700 | 21.999 | 98.451 | 209.083 | 2.154 | 52.100 | 43.825 | 1,606 |

Filtering lowers average length and entity density. The main draw covers 2.63% of original surface forms, so a representative type mix still loses much of the rare-name tail. No deliberate ORG oversampling. See `distributions.csv` and `train_strata.csv`.

**A, minimal** keeps redundant and inconsistent training groups eligible. **B, main** additionally applies one duplicate policy combining conflict exclusion and equivalent-copy collapse. Both use the same protected keys, BIO policy, template, context, seed, shared ranks and B-derived quotas. They share 9,517 IDs with 483 replacements each. Sources entering only A by B exclusion reason are {"conflict":32,"duplicate":228,"format_duplicate":223}. A has 4 excess formatting keys in its draw. This measures changing the eligibility of duplicate groups, not the effect of removing thousands of pairs inside the final sample.

For the future comparison, freeze model revision, training steps, seed, prompt, optimizer, evaluation protocol and checkpoint subset. Change only the duplicate policy. The close overlap may yield a small effect. Do not attribute differences to an individual subrule. A separate nested size comparison is available via `train_half.jsonl` if needed. Neither of these data variants was trained or scored. The main report covers a separate inference ablation.
