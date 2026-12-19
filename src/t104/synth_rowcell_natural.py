"""Derive natural row-cell targets by searching the gold grid for the operation matching the answer."""
import json,itertools,random
from pathlib import Path
ANN=Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl')
ROOT=Path('research/results/T104')
def main():
    ann={}
    for line in open(ANN):
        d=json.loads(line); ann[d['qid']]=d['annotation']
    rows=json.load(open(ROOT/'pubtables_cell_full.json'))
    out=[]
    for r in rows:
        a=ann.get(r['qid'])
        if not a: continue
        cells=a.get('cell_values') or []
        bycol={}
        for c in cells:
            try: v=float(str(c.get('value')).replace(',','').strip())
            except Exception: continue
            col=str(c.get('column_header')); rl=str(c.get('row_label'))
            if col and rl: bycol.setdefault(col,{})[rl]=v
        try: gold=float(str(r['answer']).replace(',',''))
        except Exception: continue
        matches=[]
        for col,vals in bycol.items():
            for x,y in itertools.permutations(vals,2):
                for op in ['diff','ratio']:
                    v=vals[x]-vals[y] if op=='diff' else (vals[x]/vals[y] if vals[y] else None)
                    if v is not None and abs(v-gold)<=max(1e-6,1e-4*abs(gold)):
                        matches.append({'row_a':x,'row_b':y,'column':col,'op':op})
        if not matches: continue
        columns=list(bycol); labels=list(dict.fromkeys(rl for v in bycol.values() for rl in v))
        out.append({'qid':r['qid'],'doc_id':r['doc_id'],'question':r['question'],'columns':columns[:12],
                    'labels':labels[:60],'target':matches[0],'n_matches':len(matches),'answer':gold})
    docs=sorted({x['doc_id'] for x in out}); random.seed(20261223); random.shuffle(docs)
    n=len(docs); test=set(docs[:int(n*0.35)])
    tr=[x for x in out if x['doc_id'] not in test]; te=[x for x in out if x['doc_id'] in test]
    for name,v in [('train',tr),('test',te)]:
        Path(ROOT/f'natural_rowcell_{name}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in v)+'\n')
        print(name,len(v),'docs',len({x['doc_id'] for x in v}))
    print('unique-match',sum(1 for x in out if x['n_matches']==1),'/',len(out))
if __name__=='__main__': main()
