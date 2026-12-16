# Why checkpoint 626 missed Hindi entities

**The main difficulty was deciding which words form a name.** In a review of 40 test sentences with errors, 24 contained an extra prediction unrelated to a missing reference span, including nationality terms treated as locations. In 16 sentences, the model found at least part of a name but selected the wrong boundaries, split one mention or merged several. These groups overlap. All 40 answers were valid JSON and ended normally.

The [official score](EVALUATION_AUDIT.md) stays at **64.32% micro-F1**. The review explains the errors after evaluation. It made no changes to the labels, predictions, checkpoint or prompt.

## How the review was counted

The notebook sampled 40 distinct positions uniformly without replacement from the 544 rows with a false positive or false negative, using seed 42. All 40 sentences were distinct. OpenAI Codex read each Hindi sentence, the reference mentions and the generated answer, then assigned the links in the [decision ledger](../evaluation/review_decisions.tsv). These are AI-assisted judgments. No independent human adjudication is recorded. Nine cases carry a question for a second reader.

The scorer first matches exact text and type one occurrence at a time. Among **98 reference mentions and 133 predictions**, 61 matched. This left **72 false positives (FP)** and **37 missed mentions (FN)**. The review grouped them into 81 events. For example, a title attached to an otherwise correct name creates both an FP and an FN, but has one underlying boundary error.

| Discrepancy | Primary rows | Rows affected | Events | FP | FN | Improvement to test on development data |
|---|---:|---:|---:|---:|---:|---|
| Extra span other than affiliation | 14 | 21 | 42 | 42 | 0 | Contrast genuine names with generic roles, products and list items. |
| Correct type, wrong boundary | 7 | 8 | 10 | 10 | 10 | Review titles, suffixes and surnames on both sides of names. |
| Missed mention | 4 | 11 | 12 | 0 | 12 | Check empty answers on single-entity sentences and recall inside lists. |
| Two names merged | 3 | 3 | 3 | 3 | 6 | Teach adjacent entities, including two organizations with no separating punctuation. |
| One name split | 3 | 3 | 4 | 8 | 4 | Contrast internal punctuation with separators between distinct names. |
| Affiliation treated as location | 3 | 4 | 4 | 4 | 0 | Pair nationality modifiers and demonyms with actual place mentions. |
| Boundary and type both changed | 2 | 2 | 2 | 2 | 2 | Clarify which referent the span denotes before assigning its type. |
| Same text, wrong type | 1 | 2 | 2 | 2 | 2 | Use context pairs with locative and kinship cues. |
| Too many or too few copies | 0 | 2 | 2 | 1 | 1 | Score occurrence counts and preserve genuine repetitions. |
| Mixed, tied for primary | 3 | — | — | — | — | Inspect each component separately. The events are in the rows above. |
| **Total** | **40** | **—** | **81** | **72** | **37** | |

**Primary rows** count each sentence once under the category accounting for the most FP plus FN in that sentence. Ties are mixed. **Rows affected** count each applicable category once per sentence. Eleven rows contained multiple kinds. A split or merge takes precedence over a concomitant type change for the same mentions. Counts describe the sampled failures and cannot be interpreted as rates across all 867 test positions.

## What the Hindi examples reveal

### 1. A span can occur verbatim and still be a false positive

In `test_000091`, the model extracted all six cities correctly, then labeled **देश** (“country”) as a seventh location. In `test_000067`, **इस्राइली** modifies an official's title, while the destination is an actual country. Both received LOC. These mistakes suggest the model sometimes follows a topical cue or continues a list after the last proper name.

The clearest outlier was `test_000743`. A list of festivals and relationships produced 18 person predictions, including a repeated festival and an entire clause. Neither of the two reference names was recovered. **One row alone contributed 18 of 72 false positives (25%).** It would be misleading to count these as 18 independent sentences. Across the remaining 39 cases, the review still found 25 extra spans outside the affiliation and repetition categories.

All 133 sampled predictions occurred as substrings of the input. A separate automated check across **all 867 rows** found only 5 of 822 false positives absent from the source string. A verbatim-copy check alone would leave the other 817 in place. It cannot establish that a copied phrase is a name, that the type is right, or that the number of copies is justified.

### 2. The projected data sometimes teaches competing boundaries

In `test_000526`, **मुख्यमंत्री हरीश रावत** includes the office title. The reference starts at **हरीश रावत**. Of the ten same-type boundary events, seven extended the reference, two shortened it and one shifted both ends. Removing all titles would also cause errors. In `test_000545`, the reference includes **श्री श्री** as part of the person's name, and the model merged the remaining name with another person.

In `test_000297`, the model split both occurrences of **जम्मू - कश्मीर** into separate locations. Those two decisions alone produce four FP and two FN. In the actual 10,000 training rows, 47 contain this spaced form with each constituent appearing exactly once. **22 label it as one LOC and 18 as two LOCs**. Two use one ORG and five have other patterns. The model had examples of both segmentations. This makes conflicting supervision plausible without proving why it generated this answer.

The same surface form is tagged ORG in `test_000145`, in a passage about a region. A geographic reading is plausible there too. That item still has a segmentation error regardless of the reading. The review preserves the official ORG label and flags the convention for adjudication.

### 3. Context distinguishes names from objects and descriptions

In `test_000473`, the sentence describes someone tying a **राखी** to a child. The model tagged the object as PER and skipped the child's name, **यश**. The sole training row containing the token **राखी** uses it as a person in a cast list. Both readings are plausible in Hindi, and a word-level blacklist would erase the valid one. The two unmatched words here count as an extra and a miss because they refer to different things.

In `test_000085`, the model copied **बगदाद** exactly but labeled it PER despite **में** (“in”). In `test_000551`, the word **बेटी** (“daughter”) precedes a name tagged LOC. Across the full test set, matching leftover predictions to missed mentions by identical text with a different type yields **93 pairs on 81 rows**. This is a mechanical diagnostic. The detailed review covered only the 40 sampled rows.

### 4. Some omissions raise questions about the label policy

Three of the four rows whose only error was an omission involve ORG. Two returned empty lists for a named group and a nutrition initiative. Another omitted **सीएए**, an acronym used in a citizenship context. The training sample contains this token in 11 rows and assigns it a standalone ORG label in nine. Lack of exposure alone is a weak explanation. The three-class scheme can leave policy names, programmes and institutions hard to distinguish.

The nine review flags capture questions about the scope of a name or the interpretation of a reference. They do not establish nine labeling mistakes. For example, in `test_000072` the prediction names a district police organization while the reference keeps only the district. In `test_000322` the site and event phrases share just one word. Counting them as a combined span and type error is a judgment call. Treating them as independent discrepancies would leave the official FP and FN unchanged.

## What to try next

1. **Prioritize precision on plausible non-names.** Build a small reviewed set from training and validation containing genuine names beside generic institutions, demonyms, products and long lists. Compare the current sampling policy with one that replaces an equal number of rows with these contrasts. Hold the example budget, optimizer, prompt and decoding fixed. Track FP per 100 validation sentences, empty-list accuracy and recall on genuine names.
2. **Test a consistent boundary policy separately.** Have two Hindi readers label a development subset with titles, punctuation and adjacent names. Resolve disagreements before producing a corrected training variant. Compare it against the same rows with projected labels. Measure exact F1, splits, merges and boundary overextensions. Keep repeated references to the same name.
3. **Measure contextual decisions.** Use held-out development pairs where a form functions as a name in one context and a common noun in another. Track same-text type swaps, missed single organizations and recall by list position. Record ambiguous judgments separately. Avoid token blacklists and blanket title removal.

These are proposed experiments. None was run on the reviewed examples. Develop and select future changes on disjoint training and validation data. Use a fresh holdout for a confirmatory claim if these observations guide later development.

## Reproduction and scope

The [review code](../evaluation/error_analysis.py) checks the original archive, reproduces the random sample, validates every linked occurrence against the strict scorer, and emits [the counts](error_analysis_counts.json). The training checks use exact standalone tokens or token sequences in the frozen main training file. They were chosen after reading the cases and are descriptive. No test examples were added to training.

From the project root with the original Kaggle ZIP in Downloads and the local Part 2 exports, run

```powershell
.\.venv\Scripts\python.exe -m evaluation.error_analysis
```

The private casebook, CSV and JSONL under `artifacts/evaluation_626/error_review/` contain reference labels and full sentences. The original ZIP retains the notebook's provisional categories. This report uses the reviewed links instead.
