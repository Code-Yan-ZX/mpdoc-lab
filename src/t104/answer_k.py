"""Fixed-k answers on the closure-probe sample (same questions, ANSWER prompt)."""
import json,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM, ANSWER
ROOT=Path('research/results/T104')
sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
col={(r['doc_id'],r['question']):r['pages_ranking'] for r in map(json.loads,open('research/results/T008/retrieved/base_shard0.jsonl'))}
cap={'lookup':16,'count':16,'enumerate':8}; seen={k:0 for k in cap}; sel=[]
for s in sample:
    if s['split']!='dev' or s['task'] not in cap: continue
    if not col.get((s['doc_id'],s['question'])): continue
    if seen[s['task']]<cap[s['task']]: sel.append(s); seen[s['task']]+=1
vlm=VLM(); out=ROOT/'answer_k.jsonl'
done=set()
if out.exists(): done={json.loads(l)['key'] for l in out.open()}
with out.open('a') as f:
    for s in sel:
        rank=[p for p in col[(s['doc_id'],s['question'])] if p<=s['n_pages']]
        for k in [3,6]:
            key=f"{s['doc_id']}|{s['question']}|{k}"
            if key in done: continue
            pages=rank[:k]
            raw,par,sec=vlm.gen(s['doc_id'],pages,ANSWER.format(k=len(pages),q=s['question'],fmt=s['fmt']))
            rec={'key':key,'doc_id':s['doc_id'],'question':s['question'],'task':s['task'],'fmt':s['fmt'],'gold':s['gold'],'k':k,'pages':pages,'raw':raw,'parsed':par,'secs':sec}
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
            print(k,s['task'],(par or {}).get('answer'),flush=True)
