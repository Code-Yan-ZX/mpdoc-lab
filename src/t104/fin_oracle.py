"""VLM on gold evidence pages for the financial questions (composition upper bound)."""
import ast,json,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM, ANSWER
ROOT=Path('research/results/T104')
rows=json.load(open(ROOT/'fin_statements.json'))
GT={}
for s in json.load(open('data/MMLongBench/samples.json')):
    GT.setdefault(s['doc_id'],[]).append(s)
import re
def norm(q): return re.sub(r'\s+',' ',q.lower()).strip()
def gt(doc,q):
    for s in GT.get(doc,[]):
        ns=norm(s['question']); nq=norm(q)
        if ns==nq or ns.startswith(nq[:80]) or nq.startswith(ns[:80]): return s
    return None
vlm=VLM(); out=ROOT/'fin_oracle.jsonl'
with out.open('a') as f:
    for r in rows:
        s=gt(r['doc_id'],r['question'])
        if not s: print('no gt',r['question'][:40]); continue
        gp=s.get('evidence_pages') or []
        if isinstance(gp,str):
            try: gp=ast.literal_eval(gp)
            except Exception: gp=[]
        pages=[int(p) for p in gp if isinstance(p,int) and p>=1][:6]
        if not pages: continue
        raw,par,sec=vlm.gen(r['doc_id'],pages,ANSWER.format(k=len(pages),q=s['question'],fmt='Float'))
        rec={'doc_id':r['doc_id'],'question':s['question'],'pages':pages,'raw':raw,'parsed':par}
        f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
        print(r['kind'],pages,(par or {}).get('answer'),flush=True)
