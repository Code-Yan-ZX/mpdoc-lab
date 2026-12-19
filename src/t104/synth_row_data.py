"""Synthetic row/role operation examples from T090 clean cross-page tables."""
import json,random,re,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t091 import common
ROOT=Path('research/results/T104')
def row_labels(doc):
    labels=[]
    for part,views in doc['groups'].items():
        for v in views:
            for row in (v.get('rows') or []):
                cells=row.get('cells') or []
                if not cells: continue
                txt=' '.join(str(c.get('text','')) for c in cells[:2]).strip()
                if txt and len(txt)<80: labels.append(txt)
    return list(dict.fromkeys(labels))
def main():
    docs=common.load_documents()
    rng=random.Random(20261221)
    rows=[]
    for doc in docs:
        case=doc['case']; ref=doc['reference']
        roles=[str(r) for r in (case.get('roles') or [])]
        vals=ref.get('values') or []
        if len(roles)<2 or len(vals)<2: continue
        try:
            v1=float(str(vals[0]).replace(',','')); v2=float(str(vals[1]).replace(',',''))
        except Exception: continue
        row_label=str(case.get('row_label') or '')
        if not row_label: continue
        labels=row_labels(doc) or [row_label]
        if row_label not in labels: labels=[row_label]+labels
        qs=[('lookup',roles[0],None,v1),('lookup',roles[1],None,v2),
            ('diff',roles[0],roles[1],v1-v2)]
        if v2: qs.append(('ratio',roles[0],roles[1],v1/v2))
        for op,ra,rb,ans in qs:
            if op=='lookup': q=f"What is the value of {ra} for the row '{row_label}'?"
            elif op=='diff': q=f"What is the difference between {ra} and {rb} for the row '{row_label}'?"
            else: q=f"What is the ratio of {ra} to {rb} for the row '{row_label}'?"
            rows.append({'id':doc['id'],'question':q,'roles':roles,'labels':labels[:60],
                         'target':{'row':row_label,'role_a':ra,'role_b':rb,'op':op},
                         'answer':ans})
    docs_ids=sorted({r['id'] for r in rows}); rng.shuffle(docs_ids)
    n=len(docs_ids); test=set(docs_ids[:int(n*0.3)])
    out={'train':[],'test':[]}
    for r in rows: out['test' if r['id'] in test else 'train'].append(r)
    for sp,v in out.items():
        Path(ROOT/f'synth_row_{sp}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in v)+'\n')
        print(sp,len(v),'docs',len({x['id'] for x in v}))
    print(json.dumps(out['train'][0],ensure_ascii=False)[:600])
if __name__=='__main__': main()
