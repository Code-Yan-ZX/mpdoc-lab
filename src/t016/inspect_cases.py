"""Reproduce three source-text evidence-chain checks, not accuracy judging."""
import hashlib
import json
from pathlib import Path

import pymupdf

ROOT=Path(__file__).resolve().parents[2]
samples=json.loads((ROOT/'data/MMLongBench/samples.json').read_text())
notes={
    'mmlb-1041':dict(
        operands=[{'page':59,'metric':'FY2021 cost of sales','value':24576,'unit':'USD million'},
                  {'page':61,'metric':'2021 inventory','value':6854,'unit':'USD million'},
                  {'page':61,'metric':'2020 inventory','value':7367,'unit':'USD million'}],
        calculation='24576 / ((6854 + 7367) / 2)',calculated=24576/((6854+7367)/2),
        diagnosis='The missing income-statement page 59 supplies the numerator; page 61 supplies both inventory endpoints. Page 59 is outside cached top-30, so more within-pool cycles cannot acquire it.',
        scope='The conventional cost-of-sales / average-inventory formula reproduces 3.46; source values verified in PDF text. No new judge score.'),
    'mmlb-1023':dict(
        operands=[{'page':38,'metric':'current long-term debt','value':799,'unit':'USD million'},
                  {'page':38,'metric':'noncurrent long-term debt','value':6692,'unit':'USD million'},
                  {'page':38,'metric':'total assets','value':59268,'unit':'USD million'},
                  {'page':53,'metric':'total lease liabilities','value':3916,'unit':'USD million'}],
        calculation='(799 + 6692 + 3916) / 59268',calculated=(799+6692+3916)/59268,
        diagnosis='The GT-compatible definition includes all lease liabilities from page 53, outside top-30. The read balance sheet alone yields (799+6692)/59268 = 0.12639. Definitions of debt differ; the benchmark question does not explicitly prescribe this convention.',
        scope='Verified operands and a GT-compatible chain, not a unique interpretation or an independent correctness score.'),
    'mmlb-0111':dict(
        operands=[{'page':27,'metric':'Rep/Lean Rep stronger-relationship share','value':26,'unit':'percent'},
                  {'page':39,'metric':'Rep/Lean Rep unweighted sample n','value':1106,'unit':'respondents'}],
        calculation='0.26 * 1106 = 287.56, rounded to nearest hundred = 300',calculated=.26*1106,
        diagnosis='Page 39 is rank 18 in top-30; adaptive strategies read it, fixed top-9 does not. This is a concrete within-pool targeted-completion example. However, multiplying a weighted reported percentage by an unweighted group size does not establish an exact respondent count.',
        scope='The multiplication reproduces the benchmark rounding, but the PDF does not identify an exact observed count. Preserve the annotation/convention ambiguity.')}
cache=json.loads((ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json').read_text())['entries']
by={(r['doc_id'],' '.join(r['question'].split())):r['top_pages'] for r in cache.values()}
records=[]
for sid,note in notes.items():
    sample=samples[int(sid[-4:])]
    path=ROOT/'data/MMLongBench/documents'/sample['doc_id']
    with pymupdf.open(path) as doc:
        texts={p:doc[p-1].get_text() for p in sample['evidence_pages']}
    for operand in note['operands']:
        assert f"{operand['value']:,}" in texts[operand['page']],operand
    candidates=by[sample['doc_id'],' '.join(sample['question'].split())]
    record=dict(sample_id=sid,input=sample,**note,
        evidence_ranks={str(p):candidates.index(p)+1 if p in candidates else None for p in texts},
        source_pdf_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_page_text=texts,not_an_accuracy_judgment=True)
    records.append(record)
(ROOT/'research/results/T016/source_case_checks.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print('Three source-text checks saved; no model calls or accuracy labels produced.')
