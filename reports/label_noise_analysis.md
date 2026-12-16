# Projected supervision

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
