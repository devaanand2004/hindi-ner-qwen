"""Generate small, executed notebooks from verified tables and shared code."""

from pathlib import Path

import nbformat as nb
from contextlib import redirect_stdout
from io import StringIO
from base64 import b64encode
from IPython.display import Markdown, Image

from .common import R, read


def notebooks():
    tr = read(R / "train_eda.json")
    qa = read(R / "validation_checks.json")
    ab = read(R / "ablation.json")
    init = """from pathlib import Path
import os
if Path.cwd().name == 'notebooks':
    os.chdir('..')
from IPython.display import Image, display
from src.common import R, D, I, read, lines, csv_rows
from src.documentation import grid, show
from IPython.display import Markdown
def display_rows(file, fields):
    display(Markdown(show(csv_rows(file), fields)))
def plot(name):
    display(Image(filename='figures/' + name + '.png', width=920))
"""

    def make(file, title, steps):
        cells = [
            nb.v4.new_markdown_cell(
                "# "
                + title
                + "\n\nStart after running the data pipeline. All examples are from projected training data. The shared imports below read verified tables and display the saved figures."
            ),
            nb.v4.new_code_cell(init),
        ]
        for q, why, method, code, result, decision, limit in steps:
            cells.extend(
                [
                    nb.v4.new_markdown_cell(f"## {q}\n\n{why}\n\n**Method.** {method}"),
                    nb.v4.new_code_cell(code),
                    nb.v4.new_markdown_cell(
                        f"**Finding.** {result}\n\n**Decision.** {decision}\n\n**Limit.** {limit}"
                    ),
                ]
            )
        book = nb.v4.new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {
                    "display_name": "Python 3",
                    "name": "python3",
                    "language": "python",
                }
            },
        )
        # Plain Python cells, isolated per notebook. No kernel sockets required.
        namespace = {}
        number = 0
        for cell in book.cells:
            if cell.cell_type != "code":
                continue
            number += 1
            cell.execution_count = number
            buf = StringIO()

            def flush():
                if buf.tell():
                    cell.outputs.append(
                        nb.v4.new_output("stream", name="stdout", text=buf.getvalue())
                    )
                    buf.seek(0)
                    buf.truncate()

            def capture(value):
                flush()
                if isinstance(value, Markdown):
                    data = {"text/markdown": value.data}
                elif isinstance(value, Image):
                    data = {"image/png": b64encode(value.data).decode("ascii")}
                else:
                    raise TypeError(type(value))
                cell.outputs.append(
                    nb.v4.new_output(
                        "display_data", data=data, metadata=value.metadata or {}
                    )
                )

            with redirect_stdout(buf):
                exec(compile(cell.source, f"{file}/cell-{number}", "exec"), namespace)
            flush()
            namespace["display"] = capture
            if number > 1:
                assert cell.outputs, f"No output in {file} cell {number}"
        nb.validate(book)
        nb.write(book, Path("notebooks") / (file + ".ipynb"))

    make(
        "01_dataset_audit_and_eda",
        "01  ·  What was downloaded?",
        [
            (
                "Which source counts can we defend?",
                "Documentation can lag an archive. Each physical line must remain traceable.",
                "The inventory streams UTF-8 lines and checks arrays and transitions in linear time. Read the saved results and rehash each file without printing its contents.",
                """from src.common import sha, A
from src.bio_conversion import LABELS
for filename, expected in read(A/'raw_file_checksums.json').items():
    assert sha(filename) == expected
print(dict(enumerate(LABELS)))
display_rows('dataset_inventory.csv', 'split lines parsed valid empty mismatch bio_invalid_rows')
display_rows('documentation_discrepancies.csv', 'property observation impact')""",
                "All three counts match the assessment. The card lists 437 instead of 867 for Hindi test. Three test records have empty arrays.",
                "Use one-based line IDs and keep all 867 positions.",
                "File checks cannot establish authorship or license rights.",
            ),
            (
                "How large and varied are sentences?",
                "Context cost and label density affect future batching. Unicode code points, words and tokenizer units differ.",
                "Load population aggregates from the streaming counters. Linear interpolation between ranks produces fractional percentiles. Inspect the full length chart and the shortest and longest training lines.",
                """train = read(R/'train_eda.json')
for unit, values in train['lengths'].items():
    print(unit, values)
print(train['quality'])
for r in csv_rows('train_extremes.csv'):
    print(r['id'], r['formatted'], r['sentence'][:140])
plot('01_corpus')""",
                f"Mean training length is {tr['lengths']['words']['mean']:.2f} words. A university list reaches {tr['lengths']['chat']['max']} chat tokens.",
                "Filter complete conversation lengths only. Retain mixed writing.",
                "Word count cannot distinguish a long legitimate list from concatenated content.",
            ),
            (
                "What does the label mix hide?",
                "A person may use multiple tokens. Counting inside tags as new persons double-counts mentions.",
                "Compare contiguous spans, distinct surface strings and original token counts. Accumulate counts in one traversal with vocabulary-sized storage.",
                """for split in ('train','validation'):
    data = read(R/(split+'_eda.json'))
    print(split, data['combinations'])
    for k, z in data['entity_types'].items():
        print(k, z['mentions'], z['tokens'], z['unique'], z['top'][:3], z['rare'][:3])
plot('02_mentions')""",
                f"Training has {tr['entities']:,} decoded mentions but {tr['unique_forms']:,} distinct surfaces. ORG spans are longest on average.",
                "Track mentions and token counts separately.",
                "Two people can share a surface. Frequency does not identify individuals.",
            ),
        ],
    )
    make(
        "02_label_noise_analysis",
        "02  ·  Is a flag evidence of an error?",
        [
            (
                "What is structurally invalid?",
                "A legal transition is testable without a fluent human annotator.",
                "An I needs a preceding B or I of the same type. In O(words) time record violations, change only unsupported I prefixes in a copy, then reconstruct legal spans.",
                """import json
from src.bio_conversion import violations, repair, spans
examples = csv_rows('label_noise_examples.csv')
r = next(x for x in examples if x['category']=='illegal_BIO')
w, tags = json.loads(r['words']), json.loads(r['labels'])
bad = violations(tags)
print(r['id'], bad)
for j, reason in bad:
    print(w[j-1:j+2], tags[j-1:j+2])
print(spans(w, repair(tags, bad)))
plot('03_labels')""",
                f"All {sum(tr['illegal'].values()):,} illegal training transitions change class. There are fewer affected rows.",
                "Log originals and corrections. Leave protected references untouched.",
                "Starting a span fixes syntax while possibly preserving bad semantics.",
            ),
            (
                "Which semantic cases need a reader?",
                "Type agreement conditional on being labeled ignores all untagged uses.",
                "Review a uniform sample separately from targeted reservoirs. The stronger missing-name test divides dominant standalone uses by all occurrences. Inspect a candidate per category.",
                """display_rows('label_noise_summary.csv','category rows pct basis')
print(read(R/'screen_details.json'))
for category in dict.fromkeys(x['category'] for x in examples):
    x = next(r for r in examples if r['category']==category)
    print(x['id'], x['sentence'][:110], x['evidence'])
print('Uniform queue', len(csv_rows('random_audit_sample.csv')))
print('Focused example', csv_rows('focused_review.csv')[0]['evidence'])""",
                "The stronger screen yields 1,072 rows. Generic terms like पार्टी and team names show why weaker evidence can mislead.",
                "Keep semantic candidates for human review. Do not relabel by majority vote.",
                "Both dictionaries learn from noisy labels. Only independent adjudication can estimate error rates.",
            ),
        ],
    )
    make(
        "03_leakage_and_cleaning",
        "03  ·  Which rows must stay apart?",
        [
            (
                "What counts as the same sentence?",
                "Unicode composition can hide competing targets. Contradictory prompts give inconsistent supervision.",
                "Hash full normalized strings and verify equality in dictionaries. Expected scan cost scales with characters and memory with unique identities. The broader key checks formatting. Inspect an actual pair.",
                """from src.leakage_detection import strict, key
pair = [x for x in csv_rows('label_noise_examples.csv') if x['category']=='duplicate_conflict'][:2]
for x in pair:
    print(x['id'], x['decoded_spans'])
a, b = (x['sentence'] for x in pair)
print('Raw', a==b, 'NFC', strict(a)==strict(b))
display_rows('within_split_duplicates.csv','mode split unique groups excess conflict_groups')""",
                "Unicode normalization reveals inconsistent copies. The raw test set has three excess positions.",
                "Use normalized keys for comparison only. Exclude conflicting groups from main.",
                "Formatting equivalence can erase a meaningful word break.",
            ),
            (
                "Why reserve validation before training?",
                "Selection on test copies allows test-specific feedback to influence a checkpoint even if the optimizer never saw test.",
                "Compute pairwise and three-way intersections first. Apply test priority to avoid counting a removal twice. Recheck the written files independently.",
                """display_rows('cross_split_overlap_before.csv','mode pair unique train validation test')
checks = csv_rows('cross_split_overlap_after.csv')
assert all(int(r['unique']) == 0 for r in checks)
print(len(checks), 'post-export checks')
for split in ('train','validation'):
    display_rows(split+'_cleaning_summary.csv','stage before removed repaired tags remaining')
plot('04_leakage')""",
                f"357 exact validation matches make the original split unsafe for selection. The filtered pool contains {qa['train_pool']:,} training rows.",
                "Use only the protected checkpoint subset.",
                "String checks cannot establish that there are no paraphrases.",
            ),
        ],
    )
    make(
        "04_dataset_preparation",
        "04  ·  What will a future experiment consume?",
        [
            (
                "How do we control the sample mix?",
                "Uniform draws fluctuate across rare combinations. Changing the mix between arms confounds a comparison.",
                "Allocate proportional counts by largest remainder. Reuse PCG64 ranks within each stratum. Sorting has O(N log N) worst-case growth with O(N) array space. Compare the saved counts.",
                """display_rows('train_strata.csv','combination length pool selected random ablation')
display_rows('distributions.csv','dataset rows negative mentions chat unique_forms')
print(read(R/'ablation.json'))""",
                f"The two draws share {ab['common']:,} IDs and match all 24 quotas.",
                "Vary the within-training duplicate policy only.",
                "The two arms can have similar error rates. Quotas do not control lexical coverage.",
            ),
            (
                "Does a full answer fit?",
                "The chat template, copied names and delimiters all consume tokens. A partial JSON target changes the task.",
                "Render and re-encode one actual conversation. The validator does this in batches for every exported conversation and verifies exact entity order.",
                """from src.common import config
from src.tokenizer_analysis import messages, Counter
sample = next(x for x in lines(D/'train_main.jsonl') if len(x['entities'])==2)
chat = messages(sample['sentence'],sample['entities'])
tc = Counter(config())
print(sample['id'], chat['messages'][1:])
print('Complete tokens',tc.lengths([tc.render(chat)])[0])
print(read(R/'validation_checks.json')['sft']['train_main'])
plot('05_budget')""",
                f"The largest main example reaches {qa['sft']['train_main']['max']} tokens. Empty targets and repeated mentions are preserved.",
                "Keep every output complete. Supply only sentences at inference.",
                "A different template or an added end token requires rechecking lengths. No model was run.",
            ),
        ],
    )
