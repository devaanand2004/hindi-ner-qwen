"""Generate human-readable evidence from run tables."""

import json

import pyarrow.parquet as pq
from huggingface_hub import DatasetCard, get_token

from .bio_conversion import LABELS
from .common import A, D, H, R, csv_rows, js, lines, read, save, sha, table

CARD = "https://huggingface.co/datasets/ai4bharat/naamapadam"
PAPER = "https://arxiv.org/pdf/2212.10168"
SCRIPT = CARD + "/blob/main/naamapadam.py"
MODEL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
REF = f"""Mhaske, Kedia, Doddapaneni, Khapra, Kumar, Murthy and Kunchukuttan (2022), [Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages]({PAPER}), §§3–4, Table 3 and ethics statement. See also AI4Bharat’s [dataset card]({CARD}), [loader]({SCRIPT}) and [Hindi archive]({CARD}/tree/main/data). Tokenization uses [Qwen2.5-0.5B-Instruct]({MODEL})."""
RUN = r"""From the directory containing the three original JSON files, use 64-bit Python 3.12 and PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_data_pipeline.py --config configs/data_config.yaml --replay
.\.venv\Scripts\python.exe -m pytest -q tests
```

Use the default command without `--replay` for a single build. Add `--force-tokenize` to bypass the length cache. The first run needs network access for two pinned tokenizer files. No remote Python code runs. Keep UTF-8 files intact. All paths are relative to this root."""


def pipeline_guide():
    return f"""# Rebuilding the data pipeline

[Full findings](DATA_PREPARATION_REPORT.md) · [Interview guide](DATA_PHASE_INTERVIEW_GUIDE.md) · [Cleaning](cleaning_decisions.md) · [Release checklist](PUBLICATION_CHECKLIST.md)

## Rebuild

{RUN}

Run `--stage analysis` for discovery through noise analysis. Then `--stage export --replay` rebuilds and verifies the exports. `--stage verify` rechecks current files. `--stage reports` rebuilds figures, tests, documents and executed notebooks after verification. Run from this directory without Python optimization. Changing config, source digests or processing code invalidates reuse. The time and peak process working set for stages are in `artifacts/runtime_*.json`. The peak is cumulative on Windows. Replaying doubles export work.

## Data interfaces

* `data/processed/` contains the full training pool in Parquet, main and ablation draws, nested half and smoke sets, full clean validation and the fixed checkpoint subset.
* `data/sft/` contains complete conversations. The validation messages cover full clean validation. Use `data/processed/validation_subset.jsonl` IDs to restrict checkpoint choice. `src.tokenizer_analysis.messages` formats a subset consistently.
* `data/evaluation/` keeps inputs and references separate. Only `*_inputs.jsonl` can enter later inference. Never supply references, debug manifests, projected copies of held-out text or generated answers as inputs. Keep empty test positions.
* `reports/` includes the ledgers, human review queues, diagnostic tables and exact selected IDs. `artifacts/` contains repair, exclusion and span manifests. `data/intermediate/` contains regenerable arrays and grouping details.
* `notebooks/` contains four executed data notebooks and three Kaggle experiment notebooks. Choose the local Python 3.12 environment in Jupyter. `figures/` contains the data figures and comparison plot. Plot labels use English. Hindi examples use native Unicode text in the reports and notebooks.
* `hf_dataset/` is a local draft only. Do not redistribute the staged text or examples until licensing is clarified. `python -m src.publish_dataset` performs local preflight only. Git ignores raw files, protected evaluation, environments, credentials and release data. Review all narrative examples too before any future public commit.

{REF}
"""


def md(path, text):
    path.write_text(text.strip() + "\n", encoding="utf8")


def fmt(x):
    if isinstance(x, float):
        return f"{x:,.3f}"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, str) and x.isdigit():
        return f"{int(x):,}"
    try:
        return f"{float(x):,.3f}" if isinstance(x, str) and "." in x else str(x)
    except ValueError:
        return str(x)


def grid(headers, rows):
    def line(row):
        return "| " + " | ".join(fmt(x).replace("|", r"\|") for x in row) + " |"

    return "\n".join(
        [line(headers), line(["---"] * len(headers))] + [line(v) for v in rows]
    )


def show(rows, cols, labels=None):
    keys = cols.split()
    return grid(labels or keys, [[r[k] for k in keys] for r in rows])


def examples_table():
    """Windows from the inspected seed-42 review set, with complete intersecting spans."""
    windows = {
        253401: (0, 5),
        803286: (18, 24),
        379150: (0, 5),
        133477: (6, 10),
        64122: (1, 4),
        563180: (0, 4),
        12: (4, 8),
        745843: (4, 8),
    }
    data = []
    for r in csv_rows("label_noise_examples.csv"):
        number = int(r["id"].split("_")[1])
        if number not in windows:
            continue
        start, end = windows[number]
        words = json.loads(r["words"])[start:end]
        tags = json.loads(r["labels"])[start:end]
        spans = [
            x["type"] + " · " + x["text"]
            for x in json.loads(r["decoded_spans"])
            if x["start"] < end and x["end"] > start
        ]
        data.append((r["id"], " ".join(words), " ".join(tags), ", ".join(spans)))
    return grid(
        ["Training ID", "Word window", "Original tags", "Intersecting chunks"], data
    )


def documents(c):
    tr, va = [read(R / (sp + "_eda.json")) for sp in ("train", "validation")]
    inv = csv_rows("dataset_inventory.csv")
    n, v, t = [int(x["lines"]) for x in inv]
    qa = read(R / "validation_checks.json")
    test = read(R / "test_integrity.json")
    clean = read(R / "cleaning_summary.json")
    diff = read(R / "ablation.json")
    dist = csv_rows("distributions.csv")
    by = {r["dataset"]: r for r in dist}
    m = qa["sft"]["train_main"]
    a = qa["sft"]["train_ablation"]
    val = qa["sft"]["validation_clean"]
    docs = [
        (
            "Rows",
            "985,787 / 13,460 / 867",
            "985,787 / 13,460 / 437",
            f"{n:,} / {v:,} / {t:,}",
            "inventory and paper Table 3",
            "Card flags its own table for revision. The release history behind 437 is unverified.",
            "Keep every test line.",
        ),
        (
            "Paper wording",
            "985,787 train",
            "985,787 train",
            f"{n:,}",
            "paper §3.6 versus Table 3",
            "Prose exceeds one million for Hindi. Table rounds to 985.8K.",
            "Use measured counts.",
        ),
        (
            "Raw fields",
            "Tokens and BIO",
            "words, ner with integer example",
            "words and ner are string arrays",
            "inventory and loader _generate_examples",
            "Loader exposes tokens and ner_tags with ClassLabel encoding.",
            "Read UTF-8 JSON Lines directly.",
        ),
        (
            "Example IDs",
            "Three types",
            "Washington 3, trade union 5/6",
            "Raw tags are strings",
            "card example vs loader ClassLabel.names",
            "Example appears to interchange ORG and LOC. Intent cannot be proven from one noisy example.",
            "Use loader order, no remapping of strings.",
        ),
        (
            "Test annotation",
            "Native speakers",
            "Volunteer review",
            f"{inv[2]['empty']} empty pairs and {inv[2]['bio_invalid_rows']} illegal sequences",
            "test_integrity.json and paper §4",
            "Review began from projected spans. Provenance cannot be verified row by row.",
            "Keep order and original arrays.",
        ),
        (
            "Split independence",
            "Test identities forbidden",
            "No disjointness guarantee",
            "Repeated identities across all pairs",
            "cross_split_overlap_before.csv",
            "Possible reuse across partitions. Cause unknown.",
            "Reserve test before validation.",
        ),
        (
            "All-O prevalence",
            "Unspecified",
            "Unspecified",
            f"{tr['negative'] / n:.2%} train",
            "paper §3.4 and train_eda.json",
            "Upstream retention of about 1% of entity-free English sentences is a different denominator from Hindi all-O prevalence.",
            "Preserve negatives.",
        ),
        (
            "Loading",
            "Hindi configuration",
            "Legacy load_dataset example",
            "Archive extracted locally",
            "Hub viewer reports unsupported script",
            "Legacy loading code and newer hosted viewer differ.",
            "Supply standard Parquet.",
        ),
        (
            "License",
            "CC0",
            "CC0-1.0 with source-text caveat",
            "No license file among the three JSONs",
            "loader _LICENSE vs card licensing and paper ethics",
            "Script declares CC BY-NC 4.0. The card disclaims text ownership.",
            "Hold redistribution pending written clarification.",
        ),
    ]
    headers = "property assessment card observation evidence possible_explanation impact".split()
    table(
        "documentation_discrepancies.csv",
        [dict(zip(headers, z, strict=True)) for z in docs],
    )
    provenance = f"""## Source and evidence

I used the Hindi `hi` configuration of [AI4Bharat Naamapadam]({CARD}) v1.0. The [paper]({PAPER}) describes English BERT-base-NER predictions on Samanantar parallel sentences. The authors project spans through word alignments, compare GIZA++ and Awesome-align, intersect directions and filter for alignment quality. Source omissions, translation changes and imperfect word links can survive. Native speakers checked and corrected pre-annotated test sentences. That distinction matters when interpreting the remaining irregularities.

{show(inv, "split lines parsed blank malformed valid empty mismatch unknown bio_invalid_rows strict_valid")}

Counts are physical lines. Valid means aligned, nonempty supported arrays. Strict also enforces BIO. See [inventory](dataset_inventory.csv) for bytes, SHA-256, field and Unicode checks. The loader's `ClassLabel.names` order, enumerated from zero, is **{", ".join(str(i) + " = " + x for i, x in enumerate(LABELS))}**. All observed tags are strings. The three JSON suffixes hide line-delimited records. Source IDs count physical lines starting at one, including empty arrays.

### Discrepancies and qualifications

{grid(["Property", "Assessment", "Hub card", "Observed", "Evidence", "Interpretation", "Consequence"], docs)}

The [card]({CARD}) lists 437 with a warning that the table needs updating. [Table 3]({PAPER}) and the local count agree on {t}. The difference is {t - 437} records. No evidence identifies the exact cause. The [script]({SCRIPT}) supplies a filename pattern and schema, no authoritative row count.

{REF}"""
    md(R / "dataset_audit.md", "# Dataset audit\n\n" + provenance)
    eda = f"""## What the projected splits contain

{grid(["Measure", "Training", "Validation"], [(k, tr[k], va[k]) for k in ("rows", "tokens", "vocabulary", "distinct_labels", "O_pct", "entity_token_pct", "begin", "inside", "entities", "unique_forms", "repeat_mentions", "positive", "negative", "mean_entities", "multi_same_type", "repeated_in_sentence", "invalid_rows", "invalid_pct")])}

One original word is one dataset token. Vocabulary and surface counts use exact strings. A repeated mention is an occurrence beyond the first of its surface anywhere in that split. The within-sentence count uses typed surfaces. Raw B counts reproduce the scale of paper Table 3. Descriptive spans additionally count each incompatible I as a chunk start. This preserves all annotated tokens while measuring malformed transitions separately.

{grid(["Raw tag", "Train tokens", "Val tokens"], [(k, tr["labels"][k], va["labels"][k]) for k in LABELS])}

{grid(["Split", "Type", "Mentions", "Share %", "Sentences", "Tokens", "Unique", "Singleton forms", "One word", "Multi", "Mean size", "Max"], [(s, k, z["mentions"], 100 * z["share"], z["sentences"], z["tokens"], z["unique"], z["singleton_forms"], z["single"], z["multi"], z["mean_words"], z["max_words"]) for s, r in [("Train", tr), ("Val", va)] for k, z in r["entity_types"].items()])}

{grid(["Combination", "Train", "Validation"], [(k, tr["combinations"][k], va["combinations"][k]) for k in sorted(tr["combinations"])] + [(k, sum(m for j, m in tr["entities_per_sentence"].items() if pred(int(j))), sum(m for j, m in va["entities_per_sentence"].items() if pred(int(j)))) for k, pred in [("Exactly one", lambda j: j == 1), ("Exactly two", lambda j: j == 2), ("At least three", lambda j: j >= 3)]])}

![Mentions](../figures/02_mentions.png)

### Length and text quality

{grid(["Split", "Unit", "Min", "Mean", "SD", "P25", "Median", "P75", "P90", "P95", "P99", "P99.9", "Max"], [(s, k, *[d[p] for p in "min mean sd p25 p50 p75 p90 p95 p99 p99.9 max".split()]) for s, r in [("Train", tr), ("Val", va)] for k, d in r["lengths"].items()])}

Population SD uses divisor N. Percentiles use linear interpolation. Characters include joining spaces and count code points. The validation mean is {va["lengths"]["words"]["mean"] - tr["lengths"]["words"]["mean"]:.2f} words higher. Both medians are {tr["lengths"]["words"]["median"]:.0f}. Validation has {va["mean_entities"] - tr["mean_entities"]:.3f} more mentions per row and {100 * (va["entity_types"]["ORG"]["share"] - tr["entity_types"]["ORG"]["share"]):.2f} percentage points more ORG. All-O rates differ by {abs(va["negative"] / v - tr["negative"] / n) * 100:.3f} points. Similar marginals can coexist with shared labeling errors.

{grid(["Signal", "Train", "Validation"], [(k, z, va["quality"][k]) for k, z in tr["quality"].items()])}

Except for character totals these are affected rows. Devanagari means U+0900–097F. Latin means ASCII letters. Mixed script can be a single acronym, so these counts cannot establish code-switching. Mixed rows represent {tr["quality"]["mixed_rows"] / n:.2%} vs {va["quality"]["mixed_rows"] / v:.2%}. Heavy means at least half of non-space characters are digits or selected punctuation. Repetition checks cover runs of five characters, adjacent identical tokens and doubled bigrams. URL, email, HTML, mojibake, invisible marks, broken dots and subword markers are regex screens. Review in context before removing any such text.

Training line 8,942 is the one-token `चोरहटिया` with no projected entity. It offers little context and could be a missed name. Line 5,182 is a 100-word MyGov item with a joined `कियेट्विटर` sequence. Line 846,154 lists universities and locations. The many copied targets make that plausible list the longest chat. Validation line 425 is a long regional weather list. Length alone cannot distinguish corruption. See the two extremes CSVs, transition matrices and the EDA JSON files for full distributions, frequent and singleton examples.

![Lengths](../figures/01_corpus.png)"""
    md(R / "exploration.md", "# Population analysis\n\n" + eda)
    screens = read(R / "screen_details.json")
    noise = f"""## Seven label checks

{show(csv_rows("label_noise_summary.csv"), "category rows denominator pct basis review_rows")}

Counts cover training rows once per category. Overlap is possible. Semantic precision and recall are unknown. No human adjudication took place. Candidate rates measure the screens, never population error rates. All examples below use one-based training line numbers. The locally generated records in `label_noise_examples.csv` include source words, labels, decoded text, half-open offsets and selection reasons.

1. **Missing mentions.** English omissions or missing alignment links can leave O. Require at least {c["support"]} training mentions and {c["purity"]:.0%} agreement among typed mentions. Look for standalone forms at least three code points long tagged O. In 253401, भारत appears between सालगाँव and के गोवा राज्य but is O. Generic पार्टी in 878875 shows how reuse misleads. A narrower screen requires the dominant standalone count to cover at least 90% of **all** token occurrences. It finds {screens["high_coverage_rows"]:,} rows across a vocabulary of {screens["high_coverage_forms"]} qualifying forms, including सीबीआई in 246748. Verify context and nested names before considering additions.
2. **Type.** Flag an exact span assigned a different type from the same high-support majority. In 803286, भारत in crude oil pricing is ORG. A country reading is plausible. In 379150 दिल्ली has a cricket captain, so a team reading may support ORG. Translation, source model errors and metonymy all generate variation. Inspect the local type counts in `type_disagreements.csv` and require contextual adjudication before any change.
3. **Boundaries.** Search for frequent two-word entities with exactly one O token or a second B after an entity token. In 133477 only सुनील of सुनील ग्रोवर is PER. Line 112461 captures तिहाड़ without जेल. An unmatched word can be a lost alignment, or the two words might belong to separate entities. Check complete noun phrases and longer names. Do not join adjacent B tags by default.
4. **BIO.** An I must follow B or I of the same type. In train, {tr["illegal"].get("initial", 0)} initial, {tr["illegal"].get("after_O", 0)} after O and {tr["illegal"].get("type_switch", 0):,} type switches across {tr["invalid_rows"]:,} rows. Validation has {sum(va["illegal"].values())} such transitions in {va["invalid_rows"]} rows. A broken projected sequence may switch classes mid-span. In 64122 उत्तरकाशी is B-LOC followed by में as I-PER. Starting a PER chunk restores syntax but still leaves an implausible name. Preserve type and log the change. These repairs certify syntax only.
5. **Extra words.** Projection across the outermost aligned tokens can absorb grammar. Check exact boundary tokens against a short postposition, verb, particle and title list or punctuation-only tokens. In 563180 the ORG includes ने after वस्त्र मंत्रालय. श्री in 167132 may reflect a convention. Review title policy and entity context. Leave uncertain labels unchanged.
6. **Inconsistent copies.** Compare sets of typed offset triples for identical and progressively normalized sentences. Divergent alignments, source variants or segmentation can produce different targets. Lines 396500 and 586444 differ in Unicode representation and supervision, including संयुक्त राष्ट्र. Lines 12 and 745843 differ in final punctuation and inclusion of श्री before पीयूष गोयल. Exclude entire conflicting groups from B. This proves disagreement under a key, not which version is wrong.
7. **Length mismatch.** A dropped token or truncated array would shift all subsequent supervision. Check arrays, fields, element types and exact lengths before traversal. No such case was observed, so no real example exists. Quarantine by physical line and stop on an unexpected source version. Equal lengths alone cannot prove correct alignment.

The frequency screen uses projected train data only, including repeated copies. It can reinforce frequent errors and misses rare names. The uniform sample draws 100 training records without replacement after protecting {screens["excluded_from_review"]} test-related positions. A separate reservoir per screen holds up to 32 candidates. Duplicate examples prioritize NFC conflicts followed by paired groups. See `random_audit_sample.csv`, `manual_review_candidates.csv` and `focused_review.csv`. Reviewers should annotate independently with a fixed guideline before computing any error estimates. These files are local and contain real text.

![Annotation signals](../figures/03_labels.png)"""
    noise += f"""

### Read the tags in context

The window shows the source tags before editing. The last column includes the whole decoded chunk even if it extends beyond the window. In particular, watch what the reader does with में. The output is structurally representable but includes an implausibly long person mention.

{examples_table()}

### What remains in the selected records?

{show(csv_rows("screen_retention.csv"), "category original pool random ablation selected")}

These counts follow original flags by source ID through each selection. The column called selected is the main arm B. Illegal BIO here counts previously flagged rows whose syntax was fixed. No illegal sequences remain in the model targets. The more focused missing-name screen is nested inside the broad missing category. Comparing its count with the other screens cannot establish accuracy. The policy addresses repetition and disagreement while leaving many uncertain semantic cases in place."""
    md(R / "label_noise_analysis.md", "# Projected supervision\n\n" + noise)

    leak = read(R / "leakage_audit.json")
    dupe = f"""## Duplicate groups and leakage

{show(leak["within"], "mode split total unique groups rows excess max_repeat conflict_groups conflict_rows")}

Rows counts all members of repeated groups. Excess counts copies beyond the first. Blank conflict cells are deliberate. No test annotations enter grouping. The three empty test positions account for two excess copies. Raw identical training arrays always agree here. NFC exposes two groups in which typed spans disagree. Under the broader key there are {leak["within"][-3]["type"]} training groups with type differences, {leak["within"][-3]["boundary"]:,} with overlapping boundary differences and {leak["within"][-3]["missing"]:,} with an absent span. Categories can coincide. See [group detail](within_split_duplicates.csv).

### Before filtering

{show(leak["before"], "mode pair unique train validation test remove_left")}

The three split columns count affected rows, including copies. The final column gives the left-side removals for that representation with test priority. Pairwise rows overlap. The three-way intersection is already included. [Detailed rates](cross_split_overlap_before.csv) use each split's original row count. The raw and NFC matrices have unique sentence counts on their diagonals.

* **Raw** uses one ASCII space between original words. No continuous source text exists in the files.
* **NFC** canonicalizes Unicode and collapses whitespace with split and join. The result preserves meaningful marks including nukta. No case folding, compatibility folding, stemming or punctuation deletion occurs here.
* **Compact** also removes spacing, U+200B and U+FEFF for comparison. ZWJ and ZWNJ stay. A shared compact offset system detects equivalent entity boundaries across tokenizations.
* **Format** also ignores a trailing run of period, danda, question mark or exclamation mark if the remaining body has at least 20 code points. Long otherwise identical statements are a leakage risk even with different terminators. This deliberately errs toward exclusion. Spacing can distinguish words and final punctuation can change intent. These are policy matches, not proven copies.

Python dictionaries hash complete keys and verify string equality on lookup. A first pass collects repeated positions. A second pass resolves their variants and span coordinates. Expected cost is linear in input characters plus comparisons among distinct label variants within repeated groups. Memory scales with unique keys and repeated rows. SHA-256 hashes in manifests identify original joined strings, never decide equivalence alone.

A separate retrieval pass inside the identity scan indexes test keys by length and each half for strings of 30 or more code points. Any one substitution leaves one half intact. Exact Hamming distance one flags {leak["one_substitution_rows"]["train"]} training and {leak["one_substitution_rows"]["validation"]} validation rows. Quarantine those rows without assuming the difference is harmless. Retrieval costs depend on candidate bucket sizes. Short edits, insertions, paraphrases and unrelated wording about the same people are outside this guarantee.

### After filtering

All {qa["checks"]} [direct file comparisons](cross_split_overlap_after.csv) returned zero shared keys, including the full training pool, both arms, nested subsets, full validation and selection subset. This implies zero three-way intersection. Holding out validation first protects checkpoint choice. Test has the highest priority because seeing evaluation text or selecting on it can reward memorization and bias later comparisons.

![Overlap](../figures/04_leakage.png)"""
    md(R / "duplicate_analysis.md", "# Identity audit\n\n" + dupe)

    def ledger(sp):
        return show(
            clean[sp]["stages"],
            "stage before removed repaired tags remaining pct_removed reason",
        )

    fixed = pq.read_table(A / "repair_manifest.parquet").to_pylist()
    repaired = [
        (
            sp,
            sum(x["split"] == sp for x in fixed),
            sum(x["changed"] for x in fixed if x["split"] == sp),
            sum(x["in_pool"] for x in fixed if x["split"] == sp),
            sum(x["in_sample"] for x in fixed if x["split"] == sp),
        )
        for sp in ["train", "validation"]
    ]
    rules = f"""## Sequential accounting

Percent removed uses the preceding row count. A repair changes tags only and may precede a later exclusion. The sample stage leaves unselected records available in the pool. See [independent detections](cleaning_summary.json) and the CSV ledgers for cumulative percentages.

### Training

{ledger("train")}

### Validation

{ledger("validation")}

{grid(["Split", "Repaired rows", "Edited tags", "Repaired in pool", "Repaired in sample"], repaired)}

Structural checks are a fail-closed release gate. Unexpected inputs need investigation before resuming. Within each split we first protect identities, then change incompatible I-X to B-X on surviving projected rows. All conflicts are withheld in the filtered arm even if one variant appears more often. For an equivalent group keep its earliest source line. If that representative later exceeds the budget we do not backfill from that group. No semantic labels are guessed. The removal and repair manifests include IDs and original-to-corrected tag trails. Stage `sampling` does not imply poor quality. The ledger follows B. A bypasses the three within-training group filters.

### Protected evaluation

There are {test["rows"]} unaltered source positions. Three empty array pairs produce empty input and `{{"entities":[]}}`. Seven sequences have an initial, after-O or cross-type I. We read chunks directly from the original tags, opening a chunk wherever an I cannot continue the previous type. This is an explicit conversion convention. It leaves every original tag intact in `data/evaluation/test_original_gold.jsonl`. The local `test_integrity.json` records the affected IDs. No test examples informed prompts or thresholds during data preparation. The subsequent error review took place after scoring. Test input contains only ID and sentence. Validation input and reference files cover all {val["n"]:,} surviving examples in source order."""
    md(R / "cleaning_decisions.md", "# Cleaning decisions\n\n" + rules)
    strata = csv_rows("train_strata.csv")

    def tv(k):
        return 50 * sum(
            abs(int(x[k]) / m["n"] - int(x["pool"]) / qa["train_pool"]) for x in strata
        )

    budgets = grid(
        ["Max tokens", "Train %", "Validation %"],
        [(k, p, va["budget"][k]) for k, p in tr["budget"].items()],
    )
    distribution = show(
        dist,
        "dataset rows PER ORG LOC negative words sentence_bpe chat mentions multiple_pct multiword_pct unique_forms",
    )
    budget = f"""## Input budget and conversion

We pinned [the tokenizer]({MODEL}/tree/{c["revision"]}) at `{c["revision"]}`. No model weights were loaded. The tokenizer JSON and tokenizer configuration are hash-checked. We render the shipped Jinja template with the version {c["instruction_version"]} instruction, Hindi sentence as user content and compact UTF-8 answer, including template delimiters, final end marker and newline. No generation prompt, padding, extra special tokens or truncation. The tokenizer splits surface words into smaller units. The ratio of total sentence subwords to original words is {tr["subwords_per_word"]:.3f} in training.

{budgets}

The {c["context"]}-token setting is a practical planning budget. Longer chats create larger activation and attention costs. A 384-token cap would remove more long or entity-rich examples. A 768-token cap retains more but is untested for free-tier memory. Recompute when changing instruction, model, end tokens or template. No test length exclusion applies.

{grid(["Export", "Rows", "Mean chat", "Median", "P95", "P99", "Max", "Mentions", "All O", "Repeated mentions"], [(k, *[z[q] for q in ["n", "mean", "median", "p95", "p99", "max", "mentions", "empty", "repeat_mentions"]]) for k, z in qa["sft"].items()])}

Read tags left to right. B closes any current span and starts another. Matching I extends it. O and end of sequence close it. Reject unknowns and misalignment. Store zero-based [start, end) offsets locally. The answer contains only `entities` with `text` and `type`, in occurrence order, including repeats. Rebuild each legal BIO sequence and compare. This takes linear time and space in the input and output. Training and validation source text is never normalized for the model.

![Token budget](../figures/05_budget.png)"""
    sampling = f"""## Selection and future ablation

The main set uses {m["n"]:,} examples or {round(m["mean"] * m["n"]):,} unpadded chat tokens for one pass. This is a planning choice for repeated experiments on a free GPU. It is not a measured memory limit or optimum. The pool contains {qa["train_pool"]:,} examples. Preserve negative examples so a generator can learn to return an empty array.

Stratify by the eight entity-type combinations and three original word bands (up to {c["short_max"]}, through {c["medium_max"]}, longer). Allocate proportional floors and distribute leftover slots by largest fractional remainder, resolving ties by stratum index. Rank original positions with NumPy PCG64 seed {c["seed"]}. Each stratum takes its lowest ranks. Return to source order. The checkpoint subset uses the same procedure on validation only. The nested smoke and half-size selections use seed + 1 for a fresh rank within main. Complexity is O(N log N) upper bound and O(N) arrays.

Using half the sum of absolute differences over the 24 stratum proportions, the random draw deviated by {tv("random"):.3f} percentage points and the stratified draw by {tv("selected"):.3f}. This directly measures what quotas control. Random selection can still match individual metrics more closely. Type shares and multiword percentages below use mentions. Negative and multiple percentages use sentences. Unique forms ignore type.

{distribution}

Filtering lowers average length and entity density. The main draw covers {float(by["train_selected"]["form_coverage_pct"]):.2f}% of original surface forms, so a representative type mix still loses much of the rare-name tail. No deliberate ORG oversampling. See `distributions.csv` and `train_strata.csv`.

**A, minimal** keeps redundant and inconsistent training groups eligible. **B, main** additionally applies one duplicate policy combining conflict exclusion and equivalent-copy collapse. Both use the same protected keys, BIO policy, template, context, seed, shared ranks and B-derived quotas. They share {diff["common"]:,} IDs with {diff["only_each"]} replacements each. Sources entering only A by B exclusion reason are {js(diff["added_in_A"])}. A has {a["format_excess"]} excess formatting keys in its draw. This measures changing the eligibility of duplicate groups, not the effect of removing thousands of pairs inside the final sample.

For the future comparison, freeze model revision, training steps, seed, prompt, optimizer, evaluation protocol and checkpoint subset. Change only the duplicate policy. The close overlap may yield a small effect. Do not attribute differences to an individual subrule. A separate nested size comparison is available via `train_half.jsonl` if needed. The duplicate-policy comparison was designed but has no training or scoring results."""
    md(R / "ablation_dataset_design.md", "# Matched data experiment\n\n" + sampling)

    replay = read(A / "exports.json")["replayed"]
    examples = [
        js(x)
        for x in lines(D / "train_main.jsonl")
        if x["id"] in ("train_000744", "train_000766")
    ]
    if len(examples) < 2:
        examples = [js(x) for x in list(lines(D / "train_main.jsonl"))[:2]]
    card = f"""---
language:
- hi
task_categories:
- token-classification
- text-generation
tags:
- named-entity-recognition
- hindi
- weak-supervision
pretty_name: Naamapadam Hindi NER, filtered sample
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
---

# Naamapadam Hindi NER · cleaned sample v1.0

A small research set for generating ordered Hindi entity mentions from space-joined source words. This is a derived sample of AI4Bharat Naamapadam `hi`, built for resource-constrained experiments. The original release has {n:,} training, {v:,} validation and {t:,} test rows. The processed files contain **{m["n"]:,} training** and **{int(by["validation_selected"]["rows"]):,} validation** rows. Only the designated checkpoint subset is included. The full eligible validation set contains {val["n"]:,} rows. No test or ablation records are distributed as separate splits.

### Schema

`id` is a source split plus one-based physical row. `sentence` contains the unmodified words joined by a space. `entities` is a list of text/type records. PER denotes a person, ORG an organisation and LOC a location. Keep order, duplicates and original spelling. Empty arrays are valid. Training has {m["mentions"]:,} mentions and {m["empty"]:,} all-O examples.

```jsonl
{chr(10).join(examples)}
```

### Creation

An English tagger annotated Samanantar pairs. Word alignments projected spans into Hindi. Both distributed splits are machine-labeled. The separate native-speaker-reviewed test is reserved. No evaluation labels inform sample selection. The projection process can introduce omissions, boundary shifts and class disagreements.

{show([by["train_selected"], by["validation_selected"]], "dataset rows PER ORG LOC negative words mentions unique_forms")}

PER, ORG and LOC are percentages of mentions. Negative is the percentage of rows without mentions. Words and mentions are averages per row.

{rules.split("### Protected evaluation")[0]}

Reserve the test identities, then validation, then train. Compare NFC strings without whitespace, zero-width space or BOM, ignoring trailing period, danda, question or exclamation marks only for bodies of at least 20 code points. Also quarantine a single same-length substitution against test from 30 code points. Remove incompatible typed span groups and collapse equivalent copies. Rewrite orphan inside tags only on eligible projected data before deduplication. Filter complete Qwen2.5-0.5B-Instruct chats over {c["context"]} tokens. Sample in proportion to type combinations and word bands (up to {c["short_max"]}, through {c["medium_max"]}, longer) with PCG64 seed {c["seed"]} and largest-remainder quotas. The main arm alone is packaged.

### Limitations and responsible use

Frequent names and news-style text may dominate. Long lists and rare variants lose coverage. Duplicate rules may conflate different meanings. Labels can contain bias, real names or sensitive context. Do not treat an entity association as a verified fact, use it to profile people or rely on it for consequential decisions. Avoid comparing validation results to a human benchmark.

### Licensing and attribution

Redistribution is on hold. The card specifies CC0-1.0 for packaging and disclaims ownership of underlying text. The paper describes CC0. The loader declares CC BY-NC 4.0. No new license is asserted here. Confirm rights and update this notice before release.

{REF}

### Reproduction

Use the companion data preparation code and the extracted Hindi v1.0 archive. `configs/data_config.yaml` pins raw and tokenizer SHA-256 values. `configs/task_instruction.txt` holds the instruction. `reports/selected_ids.csv` identifies the exact rows.

{RUN}"""
    md(H / "README.md", card)
    DatasetCard.load(str(H / "README.md"))
    paths = [H / "README.md", H / "data/train.parquet", H / "data/validation.parquet"]
    save(
        A / "publication.json",
        dict(
            files={p.relative_to(H).as_posix(): sha(p) for p in paths},
            auth_present=bool(get_token()),
            uploaded=False,
        ),
    )
    archive_note = (
        "All three source SHA-256 values matched the corresponding decompressed members of the local ZIP. "
        "Its fingerprint appears in `artifacts/archive.json`. This checks extraction integrity only."
        if qa["archive_members_verified"]
        else "The optional local source ZIP was unavailable for member verification."
    )
    qa_text = f"""## Verification and release status

* {qa["checks"]} file-level overlap checks passed. Source SHA-256 values matched after processing. All exported JSONL records and assistant payloads parsed. Span order, alignment, grounded text, allowed types, round trips, counts, manifest arithmetic and maximum conversation lengths were checked. Gold and inputs matched by ID in original order.
* Automated suite outcome from [pytest](pytest.txt) was **{(R / "pytest.txt").read_text().strip().splitlines()[-1].split(" in ")[0]}**. Byte-for-byte export replay including the selected IDs was **{"verified" if replay else "not requested for this build"}**. See `artifacts/exports.json` and [QA counts](validation_checks.json).
* The local Hub staging area contains the card and two standard Parquet files. They match the main training and checkpoint JSONL records. No public upload was performed. Local credentials {"were detected but not used" if get_token() else "were not detected"}. Licensing, account identity and explicit destination approval remain open. No remote load verification is claimed.

* {archive_note} An independent traversal matched every source ID against either the selected sample or a removal manifest row. All full training pool keys are unique under the formatting rule. The maximal key comparison uses actual strings.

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

{RUN}

This work used OpenAI Codex for programming, analysis and drafting. The qualitative examples are researcher aids generated with AI assistance, without independent human adjudication. Cite this assistance and verify the examples against source IDs before submission.

{REF}"""
    intro = f"""# Preparing Hindi named entities for JSON generation

The strongest leakage signal was in validation. **{leak["before"][2]["validation"]} validation rows** exactly matched test text. Using the original validation split for checkpoint choice would expose protected sentences. I reserved test identities before any sampling and retained all **{t} test positions**.

Of {n:,} projected training examples, {qa["train_pool"]:,} passed the filtered policy. The main sample contains **{m["n"]:,} rows** with **{m["mentions"]:,} mentions**. Checkpoint selection gets a fixed {c["validation_size"]:,} of {val["n"]:,} eligible validation rows. This document records the data preparation stage. The final report covers the subsequent baseline, training and evaluation."""
    md(
        R / "DATA_PREPARATION_REPORT.md",
        "\n\n".join(
            [intro, provenance, eda, noise, dupe, rules, budget, sampling, qa_text]
        ),
    )
    # The repository README is the final research report. Only emit the data guide here.
    md(R / "DATA_PIPELINE.md", pipeline_guide())
    from .guide import guide

    guide(c, tr, va, qa, leak, diff, tv)
