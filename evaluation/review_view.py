"""Offline, searchable case notes. The HTML includes test labels and stays private."""

from html import escape


def side(row, key, indices):
    parts = []
    for i in indices:
        e = row[key][i - 1]
        parts.append(
            f'<span class="entity"><b>{i} · {escape(e["type"])}</b> <span lang="hi">{escape(e["text"])}</span></span>'
        )
    return "".join(parts) or '<span class="none">—</span>'


def card(i, row, labels):
    question = escape(row["adjudication_question"])
    primary = row["reviewed_kind"]
    tags = " ".join(row["discrepancies_by_kind"])
    details = []
    for e in row["events"]:
        details.append(
            f"<tr><td>{labels[e['kind']]}</td><td>{side(row, 'gold', e['gold_indices'])}</td><td>{side(row, 'scored', e['prediction_indices'])}</td></tr>"
        )
    note = (
        f"<aside><strong>For a second reviewer</strong> {question}</aside>"
        if question
        else ""
    )
    return f"""
<article id="{row["id"]}" data-main="{primary}" data-tags="{tags}" data-flag="{int(bool(question))}">
  <div class="line"><a href="#{row["id"]}">{i:02d} &nbsp; / &nbsp; {row["id"]}</a>
  <small>{row["tp"]} matches &nbsp; · &nbsp; {row["fp"]} FP &nbsp; · &nbsp; {row["fn"]} FN</small></div>
  <h2>{labels[primary]}</h2>
  <p class="text" lang="hi">{escape(row["sentence"])}</p>
  <table><thead><tr><th>Discrepancy</th><th>Reference</th><th>Checkpoint 626</th></tr></thead>
    <tbody>{"".join(details)}</tbody></table>
  <p><strong>What happened</strong> {escape(row["observation"])}</p>
  <p><strong>Possible explanation</strong> {escape(row["hypothesis"])}</p>
  <p><strong>What to test</strong> {escape(row["proposed_fix"])}</p>
  {note}
  <details><summary>All mentions and raw response</summary>
  <h3>Reference</h3>{side(row, "gold", range(1, len(row["gold"]) + 1))}
  <h3>Prediction</h3>{side(row, "scored", range(1, len(row["scored"]) + 1))}
  <h3>Raw response · {row["generated_tokens"]} tokens · {escape(row["finish"])}</h3>
  <pre>{escape(row["raw"])}</pre></details>
</article>"""


def casebook(rows, summary, labels):
    options = "".join(f'<option value="{k}">{v}</option>' for k, v in labels.items())
    cards = "".join(card(i, r, labels) for i, r in enumerate(rows, 1))
    return (
        HEADER
        + f"""
<header><small>PRIVATE &nbsp; / &nbsp; NAAMAPADAM HINDI &nbsp; / &nbsp; QWEN 2.5</small>
<h1>Where checkpoint 626 went wrong</h1>
<p>{len(rows)} of {summary["eligible_error_rows"]} test rows with errors, sampled without replacement using seed 42.
The review accounts for {summary["fp"]} false positives (FP) and {summary["fn"]} missed mentions (FN).
Each table pairs discrepancies after exact matches. Numbers next to entity types give the original list positions.</p>
<p>The heading uses the category with the most unmatched mentions in each row. Equal leaders give a mixed case.
Explanations are hypotheses. OpenAI Codex reviewed the examples individually. No independent human adjudication is recorded.</p></header>
<nav aria-label="Filter cases">
<input type="search" aria-label="Find a case" id="search" placeholder="Search Hindi, notes or ID">
<select aria-label="Error kind" id="kind"><option value="">All categories</option>{options}</select>
<label><input type="checkbox" id="primary"> Primary only</label>
<label><input type="checkbox" id="flagged"> Review flags ({len(summary["adjudication_ids"])})</label>
<button type="button" id="reset">Reset</button><output id="total" aria-live="polite">{len(rows)} cases</output>
</nav>
<main>{cards}</main>
"""
        + FOOTER
    )


HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Hindi NER · 40 reviewed errors</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}
body{color:#192e39;background:#f0f4f4;max-width:1040px;margin:0 auto;padding:26px 18px 64px;font:16px/1.55 "Segoe UI",sans-serif}
header,article{background:#fff;border:1px solid #d4dfe2;border-radius:12px;padding:26px 32px;margin:0 0 18px}
header{background:#123341;color:#edf9f7;border:none}
header small{letter-spacing:.1em;color:#94dcd3;font-weight:650}
header p{max-width:92ch}
h1,h2,h3{line-height:1.2;margin:12px 0}
h1{font:600 clamp(26px,4vw,40px)/1.15 Georgia,serif}
h2{font-size:23px}h3{font-size:15px}
nav,.line{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:space-between}
nav{position:sticky;top:0;z-index:1;background:#f0f4f4;padding:12px 0 18px;font-size:14px}
input,select,button{font:inherit;padding:8px;border:1px solid #aec4c8;border-radius:6px;background:white;color:#19343b}
output,summary,a,strong{color:#00665f;font-weight:650}button,summary{cursor:pointer}
article{scroll-margin-top:90px}article:target{outline:2px solid #007970}
a{text-decoration:none}small{font-size:14px;color:#526773}
[lang=hi]{font-family:"Nirmala UI","Noto Sans Devanagari","Mangal",sans-serif;font-size:18px;line-height:1.8}
.text{background:#f1f6f8;border-left:3px solid #519293;padding:12px 16px;font-size:20px}
table{width:100%;border-collapse:collapse;table-layout:fixed;margin:16px 0 24px}
th,td{padding:10px;text-align:left;border-bottom:1px solid #d7e2e2;vertical-align:top;overflow-wrap:anywhere}
th{background:#f4f6f4;font-size:14px}
th:first-child{width:23%}td:first-child{color:#586778;font-size:15px}
td:nth-child(3) b{color:#a14316}
.entity{display:block}b{font-size:12px;color:#00665f;white-space:nowrap;padding-right:5px}
.none{color:#798a90}strong{margin-right:6px}aside{padding:12px 16px;background:#fff4df;border-radius:6px}
aside strong{color:#854218}details{margin-top:16px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;line-height:1.8}
@media(max-width:780px){header,article{padding:16px}nav{position:static}td,th{padding:6px}body{padding:10px}.text{font-size:18px}}
@media print{body{background:white;padding:0}nav,details{display:none}article{break-inside:avoid}header,header small{color:#123341}tr{break-inside:avoid}}
</style></head><body>"""

FOOTER = """
<script>
const byId = id => document.getElementById(id);
const cases = Array.from(document.querySelectorAll('article'));
function filterCases() {
  const query = byId('search').value.trim().normalize().toLowerCase();
  const key = byId('kind').value;
  let visible = 0;
  for (const node of cases) {
    const d = node.dataset;
    const matches = !key || d.main === key || (!byId('primary').checked && d.tags.split(' ').includes(key));
    node.hidden = !matches || (byId('flagged').checked && d.flag !== '1') || !node.textContent.normalize().toLowerCase().includes(query);
    if (!node.hidden) visible++;
  }
  byId('total').textContent = visible + ' / ' + cases.length;
}
document.querySelector('nav').addEventListener('input',filterCases);
byId('reset').onclick = () => {
  byId('search').value = byId('kind').value = '';
  byId('primary').checked = byId('flagged').checked = false;
  filterCases();
};
</script></body></html>"""
