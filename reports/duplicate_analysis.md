# Identity audit

## Duplicate groups and leakage

| mode | split | total | unique | groups | rows | excess | max_repeat | conflict_groups | conflict_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | train | 985,787 | 963,174 | 20,128 | 42,741 | 22,613 | 14 | 0 | 0 |
| raw | validation | 13,460 | 13,455 | 5 | 10 | 5 | 2 | 0 | 0 |
| raw | test | 867 | 864 | 2 | 5 | 3 | 3 |  |  |
| nfc | train | 985,787 | 963,172 | 20,128 | 42,743 | 22,615 | 14 | 2 | 7 |
| nfc | validation | 13,460 | 13,455 | 5 | 10 | 5 | 2 | 0 | 0 |
| nfc | test | 867 | 864 | 2 | 5 | 3 | 3 |  |  |
| compact | train | 985,787 | 961,751 | 21,417 | 45,453 | 24,036 | 14 | 344 | 741 |
| compact | validation | 13,460 | 13,455 | 5 | 10 | 5 | 2 | 0 | 0 |
| compact | test | 867 | 864 | 2 | 5 | 3 | 3 |  |  |
| format | train | 985,787 | 936,165 | 45,464 | 95,086 | 49,622 | 14 | 2,231 | 4,780 |
| format | validation | 13,460 | 13,450 | 10 | 20 | 10 | 2 | 1 | 2 |
| format | test | 867 | 864 | 2 | 5 | 3 | 3 |  |  |

Rows counts all members of repeated groups. Excess counts copies beyond the first. Blank conflict cells are deliberate. No test annotations enter grouping. The three empty test positions account for two excess copies. Raw identical training arrays always agree here. NFC exposes two groups in which typed spans disagree. Under the broader key there are 144 training groups with type differences, 1,242 with overlapping boundary differences and 1,214 with an absent span. Categories can coincide. See [group detail](within_split_duplicates.csv).

### Before filtering

| mode | pair | unique | train | validation | test | remove_left |
| --- | --- | --- | --- | --- | --- | --- |
| raw | train+validation | 559 | 690 | 559 |  | 670 |
| raw | train+test | 16 | 20 |  | 16 | 20 |
| raw | validation+test | 357 |  | 357 | 357 | 357 |
| raw | train+validation+test | 16 | 20 | 16 | 16 |  |
| nfc | train+validation | 559 | 690 | 559 |  | 670 |
| nfc | train+test | 16 | 20 |  | 16 | 20 |
| nfc | validation+test | 357 |  | 357 | 357 | 357 |
| nfc | train+validation+test | 16 | 20 | 16 | 16 |  |
| compact | train+validation | 602 | 743 | 602 |  | 722 |
| compact | train+test | 17 | 21 |  | 17 | 21 |
| compact | validation+test | 357 |  | 357 | 357 | 357 |
| compact | train+validation+test | 17 | 21 | 17 | 17 |  |
| format | train+validation | 1,321 | 1,538 | 1,322 |  | 1,497 |
| format | train+test | 35 | 41 |  | 35 | 41 |
| format | validation+test | 357 |  | 357 | 357 | 357 |
| format | train+validation+test | 35 | 41 | 35 | 35 |  |

The three split columns count affected rows, including copies. The final column gives the left-side removals for that representation with test priority. Pairwise rows overlap. The three-way intersection is already included. [Detailed rates](cross_split_overlap_before.csv) use each split's original row count. The raw and NFC matrices have unique sentence counts on their diagonals.

* **Raw** uses one ASCII space between original words. No continuous source text exists in the files.
* **NFC** canonicalizes Unicode and collapses whitespace with split and join. The result preserves meaningful marks including nukta. No case folding, compatibility folding, stemming or punctuation deletion occurs here.
* **Compact** also removes spacing, U+200B and U+FEFF for comparison. ZWJ and ZWNJ stay. A shared compact offset system detects equivalent entity boundaries across tokenizations.
* **Format** also ignores a trailing run of period, danda, question mark or exclamation mark if the remaining body has at least 20 code points. Long otherwise identical statements are a leakage risk even with different terminators. This deliberately errs toward exclusion. Spacing can distinguish words and final punctuation can change intent. These are policy matches, not proven copies.

Python dictionaries hash complete keys and verify string equality on lookup. A first pass collects repeated positions. A second pass resolves their variants and span coordinates. Expected cost is linear in input characters plus comparisons among distinct label variants within repeated groups. Memory scales with unique keys and repeated rows. SHA-256 hashes in manifests identify original joined strings, never decide equivalence alone.

A separate retrieval pass inside the identity scan indexes test keys by length and each half for strings of 30 or more code points. Any one substitution leaves one half intact. Exact Hamming distance one flags 1 training and 0 validation rows. Quarantine those rows without assuming the difference is harmless. Retrieval costs depend on candidate bucket sizes. Short edits, insertions, paraphrases and unrelated wording about the same people are outside this guarantee.

### After filtering

All 48 [direct file comparisons](cross_split_overlap_after.csv) returned zero shared keys, including the full training pool, both arms, nested subsets, full validation and selection subset. This implies zero three-way intersection. Holding out validation first protects checkpoint choice. Test has the highest priority because seeing evaluation text or selecting on it can reward memorization and bias later comparisons.

![Overlap](../figures/04_leakage.png)
