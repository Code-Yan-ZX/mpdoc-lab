"""Per-page member extraction + merge for enumerate, vs one global list."""
import json,sys,re
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM
ROOT=Path('research/results/T104')
PER="""This is one page of a document.
Question: {q}
List every item on THIS PAGE that belongs to the requested set. Copy names literally.
Return only JSON: {{"items": ["...", ...]}}"""
GLOB="""You are reading {k} pages of a document.
Question: {q}
List every item in the requested set that appears on these pages. Copy names literally.
Return only JSON: {{"answer": ["...", ...]}}"""

def main():
    sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
    sel=[s for s in sample if s['split']=='dev' and s['task']=='enumerate'][:8]
    vlm=VLM(); out=ROOT/'set_decompose.jsonl'
    with out.open('a') as f:
        for s in sel:
            pages=[p for p in s['gold'] if p<=s['n_pages']][:10]
            per=[]
            for p in pages:
                raw,par,_=vlm.gen(s['doc_id'],[p],PER.format(q=s['question']),max_new_tokens=180)
                items=[]
                if par and isinstance(par.get('items'),list): items=[str(x) for x in par['items']]
                per.append({'page':p,'items':items})
            merged=[]
            for x in per:
                for it in x['items']:
                    if it.lower().strip() not in {m.lower().strip() for m in merged}: merged.append(it)
            rawg,parg,_=vlm.gen(s['doc_id'],pages,GLOB.format(k=len(pages),q=s['question']),max_new_tokens=220)
            glob=(parg or {}).get('answer') if isinstance(parg,dict) else None
            rec={'doc_id':s['doc_id'],'question':s['question'],'gold_pages':pages,'per_page':per,'merged':merged,'global':glob,'global_raw':rawg}
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
            print(len(pages),'merged',len(merged),'global',len(glob) if isinstance(glob,list) else glob,flush=True)

if __name__=='__main__': main()
