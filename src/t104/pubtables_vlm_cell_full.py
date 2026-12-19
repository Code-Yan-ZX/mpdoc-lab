import json,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.pubtables_vlm_paired import ensure_pngs
from src.t104.clec import VLM, ANSWER
ROOT=Path('research/results/T104')
def main():
    rows=json.load(open(ROOT/'pubtables_cell_full.json'))
    print('questions',len(rows),flush=True)
    vlm=VLM(); out=ROOT/'pubtables_vlm_cell_full.jsonl'
    done=set()
    if out.exists(): done={json.loads(l)['qid'] for l in out.open()}
    with out.open('a') as fh:
        for r in rows:
            if r['qid'] in done: continue
            pages=[p for p in (r.get('pages') or []) if isinstance(p,int)]
            pages=ensure_pngs(r['doc_id'],pages)
            if not pages: continue
            raw,par,_=vlm.gen(r['doc_id']+'.pdf',pages,ANSWER.format(k=len(pages),q=r['question'],fmt='Float'),max_new_tokens=60)
            fh.write(json.dumps({'qid':r['qid'],'doc_id':r['doc_id'],'question':r['question'],'answer':r['answer'],'pages':pages,'raw':raw,'parsed':par},ensure_ascii=False)+'\n'); fh.flush()
            print(r['qid'],(par or {}).get('answer'),flush=True)
if __name__=='__main__': main()
