"""T006: compare sufficiency-loop vs R2 baseline on the same 604-sample subset (deepseek-flash judge)."""
import json
from collections import Counter

sel = [json.loads(l) for l in open('research/results/T006/sufficiency_results.jsonl')]
sel = [r for r in sel if not r.get('skip')]
keys = {(r['doc_id'], r['question']) for r in sel}

r2 = {(r['input']['doc_id'], r['input']['question']): r
      for r in json.load(open('research/results/T002/full_R2_results.json'))}
r2f = {(r['doc_id'], r['question']): r['score']
       for r in map(json.loads, open('research/results/T005/R2_eval_deepseekflash.jsonl'))}
t6f = {(r['doc_id'], r['question']): r['score']
       for r in map(json.loads, open('research/results/T006/sufficiency_eval_deepseekflash.jsonl'))}
gt = {(s['doc_id'], s['question']): s for s in json.load(open('data/MMLongBench/samples.json'))}

rows = []
for k in keys:
    g = gt.get(k, {})
    is_na = g.get('answer') == 'Not answerable'
    rows.append({
        'key': k, 'is_na': is_na,
        'r2': r2f.get(k), 't6': t6f.get(k),
        'n_pages': next((r['n_pages'] for r in sel if (r['doc_id'], r['question']) == k), None),
        'n_qa': next((r['n_qa_calls'] for r in sel if (r['doc_id'], r['question']) == k), None),
        't6_final_type': next((r['response_type'] for r in sel if (r['doc_id'], r['question']) == k), None),
    })

def acc(rows, field):
    v = [r[field] for r in rows if r[field] is not None]
    return (sum(v) / len(v) * 100 if v else float('nan'), len(v))

for name, filt in [('all', lambda r: True), ('NA', lambda r: r['is_na']),
                   ('answerable-multi', lambda r: not r['is_na'])]:
    sub = [r for r in rows if filt(r)]
    a6, n6 = acc(sub, 't6'); a2, n2 = acc(sub, 'r2')
    both = [r for r in sub if r['t6'] is not None and r['r2'] is not None]
    wins = sum(1 for r in both if r['t6'] > r['r2']); losses = sum(1 for r in both if r['t6'] < r['r2'])
    print(f"{name:18s} n={len(sub):4d}  T006={a6:5.2f}% (n={n6})  R2={a2:5.2f}% (n={n2})  "
          f"paired win/loss={wins}/{losses}")

np = [r['n_pages'] for r in rows if r['n_pages']]
nq = [r['n_qa'] for r in rows if r['n_qa'] is not None]
print(f"pages used: mean={sum(np)/len(np):.2f} dist={dict(sorted(Counter(np).items()))}")
print(f"qa calls: dist={dict(sorted(Counter(nq).items()))}")
types = Counter(r['t6_final_type'] for r in rows)
print(f"final types: {dict(types)}")
# ledger question types
qtypes = Counter()
for r in sel:
    for rd in r.get('rounds', []):
        qt = (rd.get('ledger') or {}).get('question_type')
        if qt:
            qtypes[qt] += 1
            break
print(f"ledger question types (first round): {dict(qtypes)}")

out = {'n': len(rows),
       'acc': {'t006_all': acc(rows, 't6')[0], 'r2_all': acc(rows, 'r2')[0],
               't006_na': acc([r for r in rows if r['is_na']], 't6')[0],
               'r2_na': acc([r for r in rows if r['is_na']], 'r2')[0],
               't006_multi': acc([r for r in rows if not r['is_na']], 't6')[0],
               'r2_multi': acc([r for r in rows if not r['is_na']], 'r2')[0]},
       'pages_mean': sum(np) / len(np), 'qa_calls_dist': dict(Counter(nq)),
       'final_types': dict(types), 'ledger_qtypes': dict(qtypes)}
with open('research/results/T006/compare_metrics.json', 'w') as f:
    json.dump(out, f, indent=2)
print('saved compare_metrics.json')
