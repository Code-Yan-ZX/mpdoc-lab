"""Materialize the combined sum closure policy (identity+scope and per-column agreement)."""
import json
from pathlib import Path
ROOT=Path('research/results/T104')
def det(v,g):
    if v is None: return None
    try: g=float(str(g).replace(',',''))
    except: return False
    return abs(v-g)<=max(1e-6,1e-4*abs(g))
verify={r['qid']:r for r in json.load(open(ROOT/'pubtables_sum_verify.json'))}
agree={r['qid']:r for r in json.load(open(ROOT/'pubtables_sum_colcheck20.json'))}
rows=[]
for qid,vr in verify.items():
    ar=agree.get(qid)
    agree_ok=bool(ar and ar['complete'])
    final=vr['value'] if (vr['value'] is not None and agree_ok) else None
    rows.append({'qid':qid,'doc_id':vr['doc_id'],'question':vr['question'],'gold':vr['answer'],
                 'identity':vr['identity'],'scope_ok':vr['scope_ok'],'agreement_ok':agree_ok,
                 'value':final,'answered':final is not None,'correct':det(final,vr['answer'])})
ans=[r for r in rows if r['answered']]
summary={'n':len(rows),'answered':len(ans),'correct':sum(1 for r in ans if r['correct']),
         'abstained':len(rows)-len(ans),
         'precision':round(sum(1 for r in ans if r['correct'])/len(ans),4) if ans else None,
         'coverage':round(len(ans)/len(rows),4)}
json.dump({'summary':summary,'rows':rows},open(ROOT/'pubtables_sum_policy.json','w'),indent=1)
print(summary)
