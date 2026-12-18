"""Convert financial pipeline/baseline rows to evaluator input, resolving exact GT strings."""
import json, re, sys
from pathlib import Path
ROOT = Path("research/results/T104")
GT = json.load(open("data/MMLongBench/samples.json"))
BY = {}
for s in GT:
    BY.setdefault(s["doc_id"], []).append(s)
def norm(q):
    return re.sub(r"\s+", " ", q.lower()).strip()
def resolve(doc, q):
    cands = BY.get(doc, [])
    nq = norm(q)
    best = None
    for s in cands:
        ns = norm(s["question"])
        if ns == nq or ns.startswith(nq[:80]) or nq.startswith(ns[:80]):
            best = s["question"]; break
    return best or q
def fmt(r):
    k=r['kind']; q=r['question'].lower()
    if k=='effective_tax' and 'percentage' in q: return f"{r['raw_ratio']*100:.1f}%"
    if k in ('cash_ratio','inventory_turnover','receivables_turnover','payables_turnover','sales_to_working_capital','fixed_asset_turnover','current_ratio','quick_ratio'): return f"{r['raw_ratio']:.2f}"
    if k in ('advertising_to_sales','sales_to_equity','roa','roe','effective_tax','cash_to_liabilities','ocf_to_cl','gross_profit_to_assets','roce','ocf_ratio'): return f"{r['raw_ratio']:.3f}"
    if k=='rnd_to_assets': return f"{r['raw_ratio']*100:.2f}%"
    if k=='capex': return f"{r['raw_ratio']:.0f}"
    return str(r['raw_ratio'])
rows=json.load(open(ROOT/'fin_statements.json'))
with open(ROOT/'fin_statements_toeval.jsonl','w') as f:
    for r in rows:
        f.write(json.dumps({'doc_id':r['doc_id'],'question':resolve(r['doc_id'],r['question']),'final_answer':fmt(r),'evidence_pages':[]},ensure_ascii=False)+'\n')
# baseline: dedupe and resolve
base=[json.loads(l) for l in open(ROOT/'fin_baseline.jsonl')]
for k in [2,6]:
    seen={}
    for r in base:
        if r['k']==k: seen[(r['doc_id'],norm(r['question']))]=r
    with open(f'{ROOT}/fin_base{k}_toeval.jsonl','w') as f:
        for r in seen.values():
            f.write(json.dumps({'doc_id':r['doc_id'],'question':resolve(r['doc_id'],r['question']),'final_answer':(r.get('parsed') or {}).get('answer',r['raw']),'evidence_pages':[]},ensure_ascii=False)+'\n')
print('written')
