"""Build supervised (question -> row-cell operation) examples from PubTables-QA annotations."""
import json,random,re
from pathlib import Path
ANN=Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl')
ROOT=Path('research/results/T104')
def main():
    docmap={}
    for line in open('/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl'):
        q=json.loads(line); docmap[q['qid']]=q['doc_id']
    rows=[]
    for line in open(ANN):
        d=json.loads(line); a=d['annotation']
        d['doc_id']=docmap.get(d['qid']) or re.match(r'(PMC\d+)',d['qid']).group(1)
        cells=a.get('cell_values') or []
        th=(a.get('table_headers') or [{}])[0]
        ql=d['question'].lower()
        if not re.search(r'difference between|ratio of|compare .* (and|to)',ql): continue
        if re.search(r'largest|smallest|how many|list all|average|total of',ql): continue
        used_r=th.get('used_row_labels') or []; used_c=th.get('used_column_headers') or []
        headers=list(dict.fromkeys(str(c.get('column_header')) for c in cells if c.get('column_header')))
        labels=list(dict.fromkeys(str(c.get('row_label')) for c in cells if c.get('row_label')))
        if len(used_r)<2 or not used_c: continue
        # two distinct row labels that actually have numeric cells
        num_rows={str(c.get('row_label')) for c in cells if c.get('value') not in (None,'')}
        r2=[x for x in used_r if x in num_rows]
        if len(r2)<2: continue
        target={'column':used_c[0],'row_a':r2[0],'row_b':r2[1],
                'op':'ratio' if 'ratio' in d['question'].lower() else 'diff'}
        rows.append({'qid':d['qid'],'doc_id':d['doc_id'],'question':d['question'],
                     'headers':headers,'labels':labels[:80],'target':target,'answer':d['answer']})
    docs=sorted({r['doc_id'] for r in rows}); rng=random.Random(20261220); rng.shuffle(docs)
    n=len(docs); dev=set(docs[:int(n*0.25)]); test=set(docs[int(n*0.25):int(n*0.4)])
    out={'train':[],'dev':[],'test':[]}
    for r in rows:
        sp='train' if r['doc_id'] not in dev and r['doc_id'] not in test else ('dev' if r['doc_id'] in dev else 'test')
        out[sp].append(r)
    for sp,v in out.items():
        Path(ROOT/f'learn_table_op_{sp}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in v)+'\n')
        print(sp,len(v),'docs',len({x['doc_id'] for x in v}))
    print(json.dumps(out['train'][0],ensure_ascii=False)[:600])
if __name__=='__main__': main()
