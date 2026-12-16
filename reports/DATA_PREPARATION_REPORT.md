# Preparing Hindi named entities for JSON generation

The strongest leakage signal was in validation. **357 validation rows** exactly matched test text. Using the original validation split for checkpoint choice would expose protected sentences. I reserved test identities before any sampling and retained all **867 test positions**.

Of 985,787 projected training examples, 920,416 passed the filtered policy. The main sample contains **10,000 rows** with **20,852 mentions**. Checkpoint selection gets a fixed 1,000 of 12,896 eligible validation rows. This document records the data preparation stage. The final report covers the subsequent baseline, training and evaluation.

## Source and evidence

I used the Hindi `hi` configuration of [AI4Bharat Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) v1.0. The [paper](https://arxiv.org/pdf/2212.10168) describes English BERT-base-NER predictions on Samanantar parallel sentences. The authors project spans through word alignments, compare GIZA++ and Awesome-align, intersect directions and filter for alignment quality. Source omissions, translation changes and imperfect word links can survive. Native speakers checked and corrected pre-annotated test sentences. That distinction matters when interpreting the remaining irregularities.

| split | lines | parsed | blank | malformed | valid | empty | mismatch | unknown | bio_invalid_rows | strict_valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 985,787 | 985,787 | 0 | 0 | 985,787 | 0 | 0 | 0 | 3,825 | 981,962 |
| validation | 13,460 | 13,460 | 0 | 0 | 13,460 | 0 | 0 | 0 | 56 | 13,404 |
| test | 867 | 867 | 0 | 0 | 864 | 3 | 0 | 0 | 7 | 857 |

Counts are physical lines. Valid means aligned, nonempty supported arrays. Strict also enforces BIO. See [inventory](dataset_inventory.csv) for bytes, SHA-256, field and Unicode checks. The loader's `ClassLabel.names` order, enumerated from zero, is **0 = O, 1 = B-PER, 2 = I-PER, 3 = B-ORG, 4 = I-ORG, 5 = B-LOC, 6 = I-LOC**. All observed tags are strings. The three JSON suffixes hide line-delimited records. Source IDs count physical lines starting at one, including empty arrays.

### Discrepancies and qualifications

| Property | Assessment | Hub card | Observed | Evidence | Interpretation | Consequence |
| --- | --- | --- | --- | --- | --- | --- |
| Rows | 985,787 / 13,460 / 867 | 985,787 / 13,460 / 437 | 985,787 / 13,460 / 867 | inventory and paper Table 3 | Card flags its own table for revision. The release history behind 437 is unverified. | Keep every test line. |
| Paper wording | 985,787 train | 985,787 train | 985,787 | paper §3.6 versus Table 3 | Prose exceeds one million for Hindi. Table rounds to 985.8K. | Use measured counts. |
| Raw fields | Tokens and BIO | words, ner with integer example | words and ner are string arrays | inventory and loader _generate_examples | Loader exposes tokens and ner_tags with ClassLabel encoding. | Read UTF-8 JSON Lines directly. |
| Example IDs | Three types | Washington 3, trade union 5/6 | Raw tags are strings | card example vs loader ClassLabel.names | Example appears to interchange ORG and LOC. Intent cannot be proven from one noisy example. | Use loader order, no remapping of strings. |
| Test annotation | Native speakers | Volunteer review | 3 empty pairs and 7 illegal sequences | test_integrity.json and paper §4 | Review began from projected spans. Provenance cannot be verified row by row. | Keep order and original arrays. |
| Split independence | Test identities forbidden | No disjointness guarantee | Repeated identities across all pairs | cross_split_overlap_before.csv | Possible reuse across partitions. Cause unknown. | Reserve test before validation. |
| All-O prevalence | Unspecified | Unspecified | 9.57% train | paper §3.4 and train_eda.json | Upstream retention of about 1% of entity-free English sentences is a different denominator from Hindi all-O prevalence. | Preserve negatives. |
| Loading | Hindi configuration | Legacy load_dataset example | Archive extracted locally | Hub viewer reports unsupported script | Legacy loading code and newer hosted viewer differ. | Supply standard Parquet. |
| License | CC0 | CC0-1.0 with source-text caveat | No license file among the three JSONs | loader _LICENSE vs card licensing and paper ethics | Script declares CC BY-NC 4.0. The card disclaims text ownership. | Hold redistribution pending written clarification. |

The [card](https://huggingface.co/datasets/ai4bharat/naamapadam) lists 437 with a warning that the table needs updating. [Table 3](https://arxiv.org/pdf/2212.10168) and the local count agree on 867. The difference is 430 records. No evidence identifies the exact cause. The [script](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) supplies a filename pattern and schema, no authoritative row count.

Mhaske, Kedia, Doddapaneni, Khapra, Kumar, Murthy and Kunchukuttan (2022), [Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages](https://arxiv.org/pdf/2212.10168), §§3–4, Table 3 and ethics statement. See also AI4Bharat’s [dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam), [loader](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) and [Hindi archive](https://huggingface.co/datasets/ai4bharat/naamapadam/tree/main/data). Tokenization uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).

## What the projected splits contain

| Measure | Training | Validation |
| --- | --- | --- |
| rows | 985,787 | 13,460 |
| tokens | 22,029,408 | 304,282 |
| vocabulary | 378,006 | 28,369 |
| distinct_labels | 7 | 7 |
| O_pct | 82.161 | 82.040 |
| entity_token_pct | 17.839 | 17.960 |
| begin | 2,184,574 | 30,493 |
| inside | 1,745,356 | 24,155 |
| entities | 2,190,087 | 30,567 |
| unique_forms | 441,449 | 15,998 |
| repeat_mentions | 1,748,638 | 14,569 |
| positive | 891,437 | 12,173 |
| negative | 94,350 | 1,287 |
| mean_entities | 2.222 | 2.271 |
| multi_same_type | 419,494 | 5,748 |
| repeated_in_sentence | 25,390 | 315 |
| invalid_rows | 3,825 | 56 |
| invalid_pct | 0.388 | 0.416 |

One original word is one dataset token. Vocabulary and surface counts use exact strings. A repeated mention is an occurrence beyond the first of its surface anywhere in that split. The within-sentence count uses typed surfaces. Raw B counts reproduce the scale of paper Table 3. Descriptive spans additionally count each incompatible I as a chunk start. This preserves all annotated tokens while measuring malformed transitions separately.

| Raw tag | Train tokens | Val tokens |
| --- | --- | --- |
| O | 18,099,478 | 249,634 |
| B-PER | 767,003 | 10,549 |
| I-PER | 712,403 | 9,870 |
| B-ORG | 686,388 | 9,735 |
| I-ORG | 825,713 | 11,506 |
| B-LOC | 731,183 | 10,209 |
| I-LOC | 207,240 | 2,779 |

| Split | Type | Mentions | Share % | Sentences | Tokens | Unique | Singleton forms | One word | Multi | Mean size | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | PER | 768,300 | 35.081 | 432,703 | 1,479,406 | 181,090 | 124,650 | 248,711 | 519,589 | 1.926 | 57 |
| Train | ORG | 690,196 | 31.515 | 413,087 | 1,512,101 | 182,477 | 131,573 | 350,638 | 339,558 | 2.191 | 75 |
| Train | LOC | 731,591 | 33.405 | 390,072 | 938,423 | 96,737 | 69,151 | 596,362 | 135,229 | 1.283 | 49 |
| Val | PER | 10,568 | 34.573 | 5,893 | 20,419 | 6,713 | 5,563 | 3,419 | 7,149 | 1.932 | 32 |
| Val | ORG | 9,786 | 32.015 | 5,761 | 21,241 | 6,125 | 5,133 | 5,044 | 4,742 | 2.171 | 43 |
| Val | LOC | 10,213 | 33.412 | 5,408 | 12,988 | 3,532 | 2,777 | 8,385 | 1,828 | 1.272 | 43 |

| Combination | Train | Validation |
| --- | --- | --- |
| LOC | 188,821 | 2,513 |
| ORG | 200,616 | 2,752 |
| ORG+LOC | 69,297 | 1,015 |
| PER | 204,157 | 2,714 |
| PER+LOC | 85,372 | 1,185 |
| PER+ORG | 96,592 | 1,299 |
| PER+ORG+LOC | 46,582 | 695 |
| none | 94,350 | 1,287 |
| Exactly one | 353,673 | 4,756 |
| Exactly two | 238,025 | 3,224 |
| At least three | 299,739 | 4,193 |

![Mentions](../figures/02_mentions.png)

### Length and text quality

| Split | Unit | Min | Mean | SD | P25 | Median | P75 | P90 | P95 | P99 | P99.9 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | words | 1 | 22.347 | 13.608 | 12.000 | 20.000 | 30.000 | 40.000 | 48.000 | 67.000 | 92.000 | 100 |
| Train | characters | 5 | 110.513 | 70.003 | 59.000 | 97.000 | 147.000 | 202.000 | 241.000 | 341.000 | 481.000 | 684 |
| Train | sentence_bpe | 3 | 100.388 | 63.025 | 54.000 | 88.000 | 133.000 | 182.000 | 217.000 | 307.000 | 435.000 | 627 |
| Train | chat | 77 | 212.884 | 92.202 | 148.000 | 193.000 | 254.000 | 326.000 | 383.000 | 541.000 | 786.214 | 1,266 |
| Val | words | 1 | 22.606 | 13.727 | 12.000 | 20.000 | 30.000 | 40.000 | 48.000 | 68.000 | 90.541 | 100 |
| Val | characters | 5 | 111.961 | 70.548 | 60.000 | 98.000 | 149.000 | 203.100 | 243.000 | 347.230 | 464.623 | 582 |
| Val | sentence_bpe | 5 | 101.719 | 63.500 | 55.000 | 90.000 | 135.000 | 184.000 | 220.000 | 313.820 | 415.164 | 547 |
| Val | chat | 80 | 215.058 | 94.711 | 149.000 | 195.000 | 255.000 | 329.000 | 390.000 | 553.410 | 811.623 | 1,009 |

Population SD uses divisor N. Percentiles use linear interpolation. Characters include joining spaces and count code points. The validation mean is 0.26 words higher. Both medians are 20. Validation has 0.049 more mentions per row and 0.50 percentage points more ORG. All-O rates differ by 0.009 points. Similar marginals can coexist with shared labeling errors.

| Signal | Train | Validation |
| --- | --- | --- |
| dev_chars | 84,620,925 | 1,172,193 |
| latin_chars | 341,480 | 4,447 |
| dev_rows | 985,787 | 13,460 |
| latin_rows | 40,181 | 576 |
| mixed_rows | 40,181 | 576 |
| numeric_heavy | 172 | 2 |
| punct_heavy | 18 | 0 |
| internal_space | 0 | 0 |
| URL | 1,101 | 12 |
| email | 235 | 3 |
| HTML | 8 | 0 |
| control | 0 | 0 |
| invisible | 177 | 1 |
| replacement | 0 | 0 |
| whitespace | 0 | 0 |
| repeat_char | 45 | 0 |
| repeat_phrase | 3,688 | 43 |
| repeat_word | 28,361 | 407 |
| split_dots | 2,249 | 38 |
| subword_marker | 0 | 0 |
| mojibake | 1 | 0 |

Except for character totals these are affected rows. Devanagari means U+0900–097F. Latin means ASCII letters. Mixed script can be a single acronym, so these counts cannot establish code-switching. Mixed rows represent 4.08% vs 4.28%. Heavy means at least half of non-space characters are digits or selected punctuation. Repetition checks cover runs of five characters, adjacent identical tokens and doubled bigrams. URL, email, HTML, mojibake, invisible marks, broken dots and subword markers are regex screens. Review in context before removing any such text.

Training line 8,942 is the one-token `चोरहटिया` with no projected entity. It offers little context and could be a missed name. Line 5,182 is a 100-word MyGov item with a joined `कियेट्विटर` sequence. Line 846,154 lists universities and locations. The many copied targets make that plausible list the longest chat. Validation line 425 is a long regional weather list. Length alone cannot distinguish corruption. See the two extremes CSVs, transition matrices and the EDA JSON files for full distributions, frequent and singleton examples.

![Lengths](../figures/01_corpus.png)

## Seven label checks

| category | rows | denominator | pct | basis | review_rows |
| --- | --- | --- | --- | --- | --- |
| missing | 179,439 | 985,787 | 18.203 | candidate only | 32 |
| wrong_type | 4,013 | 985,787 | 0.407 | candidate only | 32 |
| boundary | 25,023 | 985,787 | 2.538 | candidate only | 32 |
| illegal_BIO | 3,825 | 985,787 | 0.388 | structural | 32 |
| extra | 44,002 | 985,787 | 4.464 | candidate only | 32 |
| duplicate_conflict | 4,780 | 985,787 | 0.485 | format-key disagreement | 24 |
| mismatch | 0 | 985,787 | 0.000 | structural | 0 |

Counts cover training rows once per category. Overlap is possible. Semantic precision and recall are unknown. No human adjudication took place. Candidate rates measure the screens, never population error rates. All examples below use one-based training line numbers. The locally generated records in `label_noise_examples.csv` include source words, labels, decoded text, half-open offsets and selection reasons.

1. **Missing mentions.** English omissions or missing alignment links can leave O. Require at least 100 training mentions and 98% agreement among typed mentions. Look for standalone forms at least three code points long tagged O. In 253401, भारत appears between सालगाँव and के गोवा राज्य but is O. Generic पार्टी in 878875 shows how reuse misleads. A narrower screen requires the dominant standalone count to cover at least 90% of **all** token occurrences. It finds 1,072 rows across a vocabulary of 74 qualifying forms, including सीबीआई in 246748. Verify context and nested names before considering additions.
2. **Type.** Flag an exact span assigned a different type from the same high-support majority. In 803286, भारत in crude oil pricing is ORG. A country reading is plausible. In 379150 दिल्ली has a cricket captain, so a team reading may support ORG. Translation, source model errors and metonymy all generate variation. Inspect the local type counts in `type_disagreements.csv` and require contextual adjudication before any change.
3. **Boundaries.** Search for frequent two-word entities with exactly one O token or a second B after an entity token. In 133477 only सुनील of सुनील ग्रोवर is PER. Line 112461 captures तिहाड़ without जेल. An unmatched word can be a lost alignment, or the two words might belong to separate entities. Check complete noun phrases and longer names. Do not join adjacent B tags by default.
4. **BIO.** An I must follow B or I of the same type. In train, 0 initial, 0 after O and 5,513 type switches across 3,825 rows. Validation has 74 such transitions in 56 rows. A broken projected sequence may switch classes mid-span. In 64122 उत्तरकाशी is B-LOC followed by में as I-PER. Starting a PER chunk restores syntax but still leaves an implausible name. Preserve type and log the change. These repairs certify syntax only.
5. **Extra words.** Projection across the outermost aligned tokens can absorb grammar. Check exact boundary tokens against a short postposition, verb, particle and title list or punctuation-only tokens. In 563180 the ORG includes ने after वस्त्र मंत्रालय. श्री in 167132 may reflect a convention. Review title policy and entity context. Leave uncertain labels unchanged.
6. **Inconsistent copies.** Compare sets of typed offset triples for identical and progressively normalized sentences. Divergent alignments, source variants or segmentation can produce different targets. Lines 396500 and 586444 differ in Unicode representation and supervision, including संयुक्त राष्ट्र. Lines 12 and 745843 differ in final punctuation and inclusion of श्री before पीयूष गोयल. Exclude entire conflicting groups from B. This proves disagreement under a key, not which version is wrong.
7. **Length mismatch.** A dropped token or truncated array would shift all subsequent supervision. Check arrays, fields, element types and exact lengths before traversal. No such case was observed, so no real example exists. Quarantine by physical line and stop on an unexpected source version. Equal lengths alone cannot prove correct alignment.

The frequency screen uses projected train data only, including repeated copies. It can reinforce frequent errors and misses rare names. The uniform sample draws 100 training records without replacement after protecting 42 test-related positions. A separate reservoir per screen holds up to 32 candidates. Duplicate examples prioritize NFC conflicts followed by paired groups. See `random_audit_sample.csv`, `manual_review_candidates.csv` and `focused_review.csv`. Reviewers should annotate independently with a fixed guideline before computing any error estimates. These files are local and contain real text.

![Annotation signals](../figures/03_labels.png)

### Read the tags in context

The window shows the source tags before editing. The last column includes the whole decoded chunk even if it extends beyond the window. In particular, watch what the reader does with में. The output is structurally representable but includes an implausibly long person mention.

| Training ID | Word window | Original tags | Intersecting chunks |
| --- | --- | --- | --- |
| train_253401 | सालगाँव भारत के गोवा राज्य | B-LOC O O B-LOC O | LOC · सालगाँव, LOC · गोवा |
| train_803286 | प्रकाशित भारत के लिए कच्चे तेल | O B-ORG O O O O | ORG · भारत |
| train_379150 | दिल्ली के कप्तान गौतम गंभीर | B-ORG O O B-PER I-PER | ORG · दिल्ली, PER · गौतम गंभीर |
| train_133477 | , सुनील ग्रोवर , | O B-PER O O | PER · सुनील |
| train_064122 | उत्तरकाशी में बाढ़ | B-LOC I-PER I-PER | LOC · उत्तरकाशी, PER · में बाढ़ प्रभावित इलाके का सीएम त्रिवेंद्र सिंह रावत |
| train_563180 | वस्त्र मंत्रालय ने 6 | B-ORG I-ORG I-ORG O | ORG · वस्त्र मंत्रालय ने |
| train_000012 | श्री पीयूष गोयल ने | B-PER I-PER I-PER O | PER · श्री पीयूष गोयल |
| train_745843 | श्री पीयूष गोयल ने | O B-PER I-PER O | PER · पीयूष गोयल |

### What remains in the selected records?

| category | original | pool | random | ablation | selected |
| --- | --- | --- | --- | --- | --- |
| missing | 179,439 | 163,986 | 1,737 | 1,747 | 1,739 |
| wrong_type | 4,013 | 3,565 | 33 | 34 | 35 |
| boundary | 25,023 | 22,085 | 238 | 232 | 239 |
| illegal_BIO | 3,825 | 2,661 | 20 | 23 | 21 |
| extra | 44,002 | 35,751 | 366 | 377 | 363 |
| duplicate_conflict | 4,780 | 0 | 0 | 32 | 0 |
| mismatch | 0 | 0 | 0 | 0 | 0 |
| high_coverage | 1,072 | 950 | 11 | 12 | 11 |

These counts follow original flags by source ID through each selection. The column called selected is the main arm B. Illegal BIO here counts previously flagged rows whose syntax was fixed. No illegal sequences remain in the model targets. The more focused missing-name screen is nested inside the broad missing category. Comparing its count with the other screens cannot establish accuracy. The policy addresses repetition and disagreement while leaving many uncertain semantic cases in place.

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

## Input budget and conversion

We pinned [the tokenizer](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) at `7ae557604adf67be50417f59c2c2f167def9a775`. No model weights were loaded. The tokenizer JSON and tokenizer configuration are hash-checked. We render the shipped Jinja template with the version 1 instruction, Hindi sentence as user content and compact UTF-8 answer, including template delimiters, final end marker and newline. No generation prompt, padding, extra special tokens or truncation. The tokenizer splits surface words into smaller units. The ratio of total sentence subwords to original words is 4.492 in training.

| Max tokens | Train % | Validation % |
| --- | --- | --- |
| 256 | 75.820 | 75.416 |
| 384 | 95.063 | 94.740 |
| 512 | 98.683 | 98.514 |
| 768 | 99.880 | 99.829 |
| 1,024 | 99.997 | 100.000 |

The 512-token setting is a practical planning budget. Longer chats create larger activation and attention costs. A 384-token cap would remove more long or entity-rich examples. A 768-token cap retains more but is untested for free-tier memory. Recompute when changing instruction, model, end tokens or template. No test length exclusion applies.

| Export | Rows | Mean chat | Median | P95 | P99 | Max | Mentions | All O | Repeated mentions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_main | 10,000 | 206.352 | 191.000 | 360.000 | 450.000 | 512 | 20,852 | 1,008 | 254 |
| train_ablation | 10,000 | 206.522 | 191.000 | 360.000 | 451.000 | 512 | 20,860 | 1,008 | 257 |
| validation_clean | 12,896 | 209.042 | 194.000 | 367.000 | 462.000 | 511 | 27,476 | 1,252 | 309 |

Read tags left to right. B closes any current span and starts another. Matching I extends it. O and end of sequence close it. Reject unknowns and misalignment. Store zero-based [start, end) offsets locally. The answer contains only `entities` with `text` and `type`, in occurrence order, including repeats. Rebuild each legal BIO sequence and compare. This takes linear time and space in the input and output. Training and validation source text is never normalized for the model.

![Token budget](../figures/05_budget.png)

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

For the future comparison, freeze model revision, training steps, seed, prompt, optimizer, evaluation protocol and checkpoint subset. Change only the duplicate policy. The close overlap may yield a small effect. Do not attribute differences to an individual subrule. A separate nested size comparison is available via `train_half.jsonl` if needed. The duplicate-policy comparison was designed but has no training or scoring results.

## Verification and release status

* 48 file-level overlap checks passed. Source SHA-256 values matched after processing. All exported JSONL records and assistant payloads parsed. Span order, alignment, grounded text, allowed types, round trips, counts, manifest arithmetic and maximum conversation lengths were checked. Gold and inputs matched by ID in original order.
* Automated suite outcome from [pytest](pytest.txt) was **44 passed**. Byte-for-byte export replay including the selected IDs was **verified**. See `artifacts/exports.json` and [QA counts](validation_checks.json).
* The local Hub staging area contains the card and two standard Parquet files. They match the main training and checkpoint JSONL records. No public upload was performed. Local credentials were not detected. Licensing, account identity and explicit destination approval remain open. No remote load verification is claimed.

* All three source SHA-256 values matched the corresponding decompressed members of the local ZIP. Its fingerprint appears in `artifacts/archive.json`. This checks extraction integrity only. An independent traversal matched every source ID against either the selected sample or a removal manifest row. All full training pool keys are unique under the formatting rule. The maximal key comparison uses actual strings.

### Issues and limits

The first package-index request failed DNS resolution. A tokenizer transfer reset and a retry completed it. Artifact hashes pin the successful download. A NumPy integer prevented the initial cleaning JSON write. Explicit integer conversion fixed the ledger and the exports were rebuilt. An early chart preview preceded the overlap output and was regenerated after verification. This data audit preceded training. It cannot isolate the effect of filtering on F1. The next useful audit is blinded contextual adjudication, especially for type switches, high-frequency aliases and multiword organisations.

### Assessment Part 2

- [x] Choose and justify the dataset size.
- [x] Investigate label errors with training examples.
- [x] Filter and repair with a sequential, reproducible count ledger.
- [x] Audit all split pairs, the three-way intersection and within-split repeats.
- [x] Convert BIO into ordered mention JSON and verify the outputs.
- [ ] Publish the processed training set with its card. Local preparation is complete. The release gates above remain.

The notebook kernel did not start reliably during local preparation. The driver now runs the plain Python cells in order, using a fresh namespace for each notebook and recording the resulting text, Markdown and PNG output. The notebooks also contain the original executable cells for Jupyter. This verifies the code and saved outputs independently of a GUI kernel session.

## Reproduce

From the directory containing the three original JSON files, use 64-bit Python 3.12 and PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_data_pipeline.py --config configs/data_config.yaml --replay
.\.venv\Scripts\python.exe -m pytest -q tests
```

Use the default command without `--replay` for a single build. Add `--force-tokenize` to bypass the length cache. The first run needs network access for two pinned tokenizer files. No remote Python code runs. Keep UTF-8 files intact. All paths are relative to this root.

This work used OpenAI Codex for programming, analysis and drafting. The qualitative examples are researcher aids generated with AI assistance, without independent human adjudication. Cite this assistance and verify the examples against source IDs before submission.

Mhaske, Kedia, Doddapaneni, Khapra, Kumar, Murthy and Kunchukuttan (2022), [Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages](https://arxiv.org/pdf/2212.10168), §§3–4, Table 3 and ethics statement. See also AI4Bharat’s [dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam), [loader](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) and [Hindi archive](https://huggingface.co/datasets/ai4bharat/naamapadam/tree/main/data). Tokenization uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
