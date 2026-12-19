"""Row-cell synthetic questions from PubTables-QA gold cells (unified schema)."""
import json,random,re
from pathlib import Path
ANN=Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl')
DATA=Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl')
ROOT=Path('research/results/T104')
def main():
    docmap={}
    for line in open(DATA):
        q=json.loads(line); docmap[q['qid']]=q['doc_id']
    rng=random.Random(20261222); rows=[]
    for line in open(ANN):
        d=json.loads(line); a=d['annotation']; cells=a.get('cell_values') or []
        bycol={}
        for c in cells:
            try: v=float(str(c.get('value')).replace(',','').strip())
            except Exception: continue
            col=str(c.get('column_header')); rl=str(c.get('row_label'))
            if col and rl: bycol.setdefault(col,{})[rl]=v
        cols=list(bycol); labels=list(dict.fromkeys(rl for col in cols for rl in bycol[col]))
        if not cols or len(labels)<2: continue
        for col in cols:
            rs=list(bycol[col])
            if len(rs)<2: continue
            pairs=[]
            for _ in range(min(3,len(rs)*(len(rs)-1)//2)):
                x,y=rng.sample(rs,2); pairs.append((x,y))
            for x,y in pairs:
                vx,vy=bycol[col][x],bycol[col][y]
                for op in ['diff','ratio']:
                    if op=='ratio' and vy==0: continue
                    ans=vx-vy if op=='diff' else vx/vy
                    if op=='diff': q=f"What is the difference between {col} for the row '{x}' and the row '{y}'?"
                    else: q=f"What is the ratio of {col} for the row '{x}' to the row '{y}'?"
                    rows.append({'qid':d['qid'],'doc_id':docmap.get(d['qid']) or re.match(r'(PMC\d+)',d['qid']).group(1),
                                 'question':q,'columns':cols[:12],'labels':labels[:60],
                                 'target':{'row_a':x,'row_b':y,'column':col,'op':op},'answer':ans})
    ids=sorted({r['doc_id'] for r in rows}); rng.shuffle(ids)
    n=len(ids); test=set(ids[:int(n*0.3)])
    out={'train':[],'test':[]}
    for r in rows: out['test' if r['doc_id'] in test else 'train'].append(r)
    for sp,v in out.items():
        Path(ROOT/f'synth_rowcell_{sp}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in v)+'\n')
        print(sp,len(v),'docs',len({x['doc_id'] for x in v}))
    print(json.dumps(out['train'][0],ensure_ascii=False)[:500])
if __name__=='__main__': main()
