"""Minimal diverse evidence: ColPali top-1 + BM25 top-1, and RRF top-2."""
import json,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM, ANSWER
from src.t104.textret import bm25_rank, load as load_tokens
from src.t104.eval_plans import rrf
ROOT=Path('research/results/T104')
sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
col={(r['doc_id'],r['question']):r['pages_ranking'] for r in map(json.loads,open('research/results/T008/retrieved/base_shard0.jsonl'))}
tok=load_tokens()
cap={'lookup':16,'count':16,'enumerate':8}; seen={k:0 for k in cap}; sel=[]
for s in sample:
    if s['split']!='dev' or s['task'] not in cap: continue
    if not col.get((s['doc_id'],s['question'])): continue
    if seen[s['task']]<cap[s['task']]: sel.append(s); seen[s['task']]+=1
vlm=VLM(); out=ROOT/'answer_minimal.jsonl'; done=set()
if out.exists(): done={json.loads(l)['key'] for l in out.open()}
with out.open('a') as f:
    for s in sel:
        n=s['n_pages']; cr=[p for p in col[(s['doc_id'],s['question'])] if p<=n]
        br=[p for p in bm25_rank(s['question'],tok[s['doc_id']]) if p<=n]
        arms={
          'cp1bm1': list(dict.fromkeys(cr[:1]+br[:1]))[:2],
          'rrf2': rrf([cr,br])[:2],
          'cp2': cr[:2],
        }
        for arm,pages in arms.items():
            key=f"{s['doc_id']}|{s['question']}|{arm}"
            if key in done: continue
            raw,par,sec=vlm.gen(s['doc_id'],pages,ANSWER.format(k=len(pages),q=s['question'],fmt=s['fmt']))
            rec={'key':key,'arm':arm,'doc_id':s['doc_id'],'question':s['question'],'task':s['task'],'fmt':s['fmt'],'gold':s['gold'],'pages':pages,'raw':raw,'parsed':par,'secs':sec}
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
            print(arm,s['task'],pages,(par or {}).get('answer'),flush=True)
