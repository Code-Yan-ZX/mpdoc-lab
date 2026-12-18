"""Paired VLM baseline on the 53 order-statistic questions (gold evidence pages)."""
import json,os,sys,re
from pathlib import Path
import pymupdf
sys.path.insert(0,'.')
from src.t104.clec import VLM, ANSWER
ROOT=Path('research/results/T104'); PNG=Path('/home/yzx/doct/artifacts/pagecache/dpi150')
ROOTS=[Path('/DataDisk2/yzx/doct/artifacts/T093/pdfs'),Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs')]
def pdf_path(d):
    for r in ROOTS:
        p=r/(d+'.pdf')
        if p.exists(): return p
    return None
def ensure_pngs(doc_id, pages):
    out=PNG/doc_id; out.mkdir(parents=True,exist_ok=True)
    p=pdf_path(doc_id); doc=pymupdf.open(p); n=len(doc)
    valid=[x for x in pages if 1<=x<=n]
    for i in valid:
        f=out/f'page_{i:04d}.png'
        if not f.exists(): doc[i-1].get_pixmap(dpi=150).save(f)
    doc.close(); return valid
def main():
    rows=[]
    for f in ['pubtables_top2_full.json','pubtables_extremes.json']:
        rows+=json.load(open(ROOT/f))
    print('questions',len(rows),flush=True)
    vlm=VLM(); out=ROOT/'pubtables_vlm_paired.jsonl'
    done=set()
    if out.exists(): done={json.loads(l)['qid'] for l in out.open()}
    with out.open('a') as fh:
        for r in rows:
            if r['qid'] in done: continue
            pages=[p for p in r['pages'] if isinstance(p,int)]
            pages=ensure_pngs(r['doc_id'],pages)
            if not pages: continue
            raw,par,_=vlm.gen(r['doc_id']+'.pdf',pages,ANSWER.format(k=len(pages),q=r['question'],fmt='Float'),max_new_tokens=60)
            rec={'qid':r['qid'],'doc_id':r['doc_id'],'question':r['question'],'answer':r['answer'],'pages':pages,'raw':raw,'parsed':par}
            fh.write(json.dumps(rec,ensure_ascii=False)+'\n'); fh.flush()
            print(r['qid'],(par or {}).get('answer'),flush=True)
if __name__=='__main__': main()
