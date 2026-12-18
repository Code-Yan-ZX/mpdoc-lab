"""Paired VLM baselines on the row-cell (20) and sum (20) question sets."""
import json,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.pubtables_vlm_paired import ensure_pngs
from src.t104.clec import VLM, ANSWER
ROOT=Path('research/results/T104')
def main():
    rows=[]
    for f in ['pubtables_cell.json']:
        rows+=json.load(open(ROOT/f))
    sumrows=json.load(open(ROOT/'pubtables_sum_colcheck20.json'))
    rows+=sumrows
    print('questions',len(rows),flush=True)
    vlm=VLM(); out=ROOT/'pubtables_vlm_sets.jsonl'
    done=set()
    if out.exists(): done={json.loads(l)['qid'] for l in out.open()}
    with out.open('a') as fh:
        for r in rows:
            qid=r['qid']
            if qid in done: continue
            pages=[p for p in (r.get('pages') or []) if isinstance(p,int)]
            pages=ensure_pngs(r['doc_id'],pages)
            if not pages: continue
            raw,par,_=vlm.gen(r['doc_id']+'.pdf',pages,ANSWER.format(k=len(pages),q=r['question'],fmt='Float'),max_new_tokens=60)
            rec={'qid':qid,'doc_id':r['doc_id'],'question':r['question'],'answer':r['answer'],'pages':pages,'raw':raw,'parsed':par}
            fh.write(json.dumps(rec,ensure_ascii=False)+'\n'); fh.flush()
            print(qid,(par or {}).get('answer'),flush=True)
if __name__=='__main__': main()
