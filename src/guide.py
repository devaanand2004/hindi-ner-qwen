from .common import R, read


def guide(c, tr, va, qa, leak, diff, tv):
    m = qa["sft"]["train_main"]
    screens = read(R / "screen_details.json")
    pairs = [
        (
            "What is the unit of observation?",
            f"Each of the {tr['rows']:,} training lines is one JSON object with words and string ner arrays. IDs retain the original one-based position. Joined text is a deterministic reconstruction because the archive contains no raw spacing field.",
        ),
        (
            "Why could 437 be misleading?",
            "The Hub card itself marks the table for revision. The local file has 867 lines and Table 3 gives 867. I used every position and did not infer which version 437 represented.",
        ),
        (
            "How do you know the mapping?",
            "The loader orders O first, then B and I pairs for PER, ORG and LOC. Its numeric trade-union example on the card appears inconsistent. The archive itself uses names, so conversion validates strings directly.",
        ),
        (
            "Why is Hindi supervision noisy?",
            "An English BERT tagger predicts mentions in parallel text. Word alignments transfer their extent into Hindi. If an acronym disappears in translation, labels can disappear too. Hindi word order can pull extra material into a projected span.",
        ),
        (
            "Was test annotation independent from scratch?",
            "The paper describes native speakers checking projected tags. Human review increases the value of the reference but cannot guarantee legal BIO or independence of annotation conventions. The structural exception ledger remains necessary.",
        ),
        (
            "Why inspect all rows?",
            f"A small sample might miss both NFC conflict groups or the {leak['before'][1]['unique']} exact test keys in training. Streaming lets us count them exactly while keeping only keys, counters and compact feature arrays.",
        ),
        (
            "Why join with spaces even before punctuation?",
            "The tokens are the only known coordinates. One delimiter makes source positions reproducible and each answer a substring of the input. Removing spaces around punctuation in only one view could break exact matching.",
        ),
        (
            "What does NFC preserve?",
            "NFC canonicalizes equivalent Unicode sequences. Köchler in 396500 and Köchler in 586444 have different code points but the same NFC. Nukta remains meaningful. The input never receives the comparison transform.",
        ),
        (
            "What does B mean after another B?",
            "It begins a distinct mention, even for two people next to each other. The converter flushes the active span and starts another one. Blindly merging equal types loses independent mentions.",
        ),
        (
            "When is I illegal?",
            f"It must follow a matching B or I. Training has {sum(tr['illegal'].values()):,} violations, all cross-type, in {tr['invalid_rows']:,} rows. Counting tags and sentences separately avoids inflating row prevalence.",
        ),
        (
            "How can a repair still be wrong?",
            "In train_064122, में follows a location but carries I-PER. Changing the prefix yields a legal start and preserves the class, yet the resulting person span still includes grammar. Syntax and semantic correctness require different evidence.",
        ),
        (
            "Why are there more mentions than raw B labels?",
            f"Descriptive chunk reading counts {tr['begin']:,} B tags and starts a new chunk at {sum(tr['illegal'].values()):,} orphan I tags. The sum is {tr['entities']:,}. On legal exports every mention has exactly one beginning.",
        ),
        (
            "What evidence suggests a missing entity?",
            f"Training 253401 places भारत in a geographic context but gives it O. The stricter screen found {screens['high_coverage_rows']:,} rows where a usually tagged word is O. These are candidates for contextual review, not an error-rate estimate.",
        ),
        (
            "How could a majority vote hurt?",
            "In 379150 दिल्ली has a captain and could refer to a cricket team. Mapping every दिल्ली to LOC would erase that reading. Look at context even if the majority seems overwhelming.",
        ),
        (
            "How do you find short boundaries?",
            "Look up frequently annotated pairs and flag partial or split coverage. In 133477 the decoded person is सुनील while the next token ग्रोवर completes a familiar pair. A two-word screen misses long organisations and can flag valid neighbors.",
        ),
        (
            "Why not strip postpositions?",
            "वस्त्र मंत्रालय ने in 563180 looks too long. But a phrase inside a formal title may be legitimate. The edge list creates a review queue, and stripping without a guideline could systematically shorten organisations.",
        ),
        (
            "How would you estimate semantic noise honestly?",
            "Freeze the annotation guide and have independent fluent reviewers label a uniform sample without seeing heuristic flags. Adjudicate differences, define denominators and report uncertainty. Our 100-row queue has no adjudicated labels. The targeted reservoir would overrepresent suspicious rows.",
        ),
        (
            "How is a group different from excess?",
            f"An identity occurring five times contributes one group, five affected rows and four copies beyond the first. Training has {leak['within'][0]['groups']:,} raw groups and {leak['within'][0]['excess']:,} excess positions. A conflicting group can lose all copies.",
        ),
        (
            "Why exclude disagreements together?",
            "Conflicting targets assign different answers to nearly the same prompt. Duplicate counts can reflect a repeated source rather than independent votes. Group exclusion avoids selecting a winner but reduces coverage of ambiguous forms.",
        ),
        (
            "How can differently tokenized copies agree?",
            "Convert each mention to its start and end in the whitespace-free NFC string plus its type. If the underlying characters and typed offsets agree, different token counts alone should not create a conflict.",
        ),
        (
            "How efficient is overlap detection?",
            "Hash-table lookup is constant expected time after hashing. Reading, normalizing and hashing scale with total characters. Full string equality verifies a candidate. A second pass inspects repeated groups. Storage scales with distinct sentences and candidate positions.",
        ),
        (
            "How do near matches work?",
            "For length at least 30, index each test key by length and its two disjoint halves. A single substitution cannot change both halves. Verify candidate distance before quarantine. This does not cover arbitrary insertions or paraphrases.",
        ),
        (
            "Why reserve validation as well?",
            f"Checkpoint choice optimizes against validation feedback. {leak['before'][2]['validation']} exact test rows in validation could influence selection without a single training update. Remove them, and protect original validation keys from training.",
        ),
        (
            "Why not add all three leakage counts?",
            "The exact train/test keys also occur in validation. Removing test matches first avoids charging them twice. The before CSV reports independent matches and the ledger reports sequential removals.",
        ),
        (
            "Why keep three empty test records?",
            "They are positions in the official file. Removing one shifts downstream ordering and changes the denominator. The reader emits empty input and an empty list, and preserves original arrays with stable IDs.",
        ),
        (
            "What about the seven malformed test transitions?",
            "No test labels are edited. Both a direct span reader and a separate state machine decode a noncontinuing I as a new chunk. Confirm this convention against the official scorer before comparing results.",
        ),
        (
            "Why retain all-O examples?",
            f"The main draw has {m['empty']:,} empty targets. They exercise the valid empty-list response. Deleting them would distort the task, though some may be missed names.",
        ),
        (
            "Why ten thousand?",
            f"The main draw totals {round(m['n'] * m['mean']):,} unpadded chat tokens. It leaves room to plan multiple experiments. The choice is a compute hypothesis. No hardware throughput or training time was measured.",
        ),
        (
            "Why proportional quotas?",
            f"The pool contains very different proportions of type combinations. Largest remainders preserve those proportions within integer rounding. Joint total variation was {tv('selected'):.3f} percentage points versus {tv('random'):.3f} for a random draw. This says nothing about model quality.",
        ),
        (
            "Where can selection bias enter?",
            "The context limit penalizes long lists with many copied entities. Duplicate collapse downweights common boilerplate. Stratification can recover pool shares but cannot restore excluded examples or guarantee rare-name coverage.",
        ),
        (
            "Why count tokenizer units?",
            f"The training split uses {tr['subwords_per_word']:.2f} sentence tokens per word in aggregate under Qwen. The answer repeats names and adds JSON syntax. A word limit alone cannot ensure the full answer fits.",
        ),
        (
            "What happens above the context cap?",
            f"At {c['context']} tokens {tr['budget'][str(c['context'])]:.2f}% of source training conversations fit. Overlong rows are ineligible. A cut inside a multi-token mention can teach broken JSON. Test has no such filter.",
        ),
        (
            "What is the JSON invariant?",
            f"Take half-open word slices in sentence order. Emit only exact text and type. The main data has {m['mentions']:,} mentions, including {m['repeat_mentions']} repeated occurrences beyond the first within a row. Test round trips preserve adjacent B tags and repeated mentions.",
        ),
        (
            "What does the ablation isolate?",
            f"A keeps repeated and conflicting groups eligible. B applies the group policy. They share {diff['common']:,} source IDs and the same stratum counts. Keep other settings fixed later. A small difference cannot identify separate effects of conflict and redundancy removal.",
        ),
        (
            "How do you prove reproducibility?",
            "Compare source hashes before and after, pin Python dependencies and the tokenizer revision, regenerate ranks, and compare exports including the ID manifest. A fixed seed alone does not protect against source drift or a changed chat template.",
        ),
        (
            "Which files should inference read?",
            "Use only test_inputs.jsonl with the fixed instruction. Keep test_gold.jsonl and test_original_gold.jsonl outside model inputs. Validation selection uses validation_subset IDs. Check generation headroom separately because training lengths include answers.",
        ),
        (
            "What still prevents submission?",
            "The Hub packaging and loader disagree on licensing. Resolve reuse rights for text and labels, verify the authenticated owner, confirm the exact repository and obtain explicit release approval. The other assessment parts still require separate model work.",
        ),
    ]
    text = "# Hindi NER data phase · interview guide\n\nUse the source IDs to reconstruct each example. Explain the assumptions in your own words and distinguish measured counts from hypotheses.\n\n"
    text += "\n\n".join(f"### {i}. {q}\n\n{a}" for i, (q, a) in enumerate(pairs, 1))
    (R / "DATA_PHASE_INTERVIEW_GUIDE.md").write_text(text + "\n", encoding="utf8")
