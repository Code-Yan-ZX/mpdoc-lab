import json,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM, ANSWER

ROOT=Path('research/results/T104')
sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
col={(r['doc_id'],r['question']):r['pages_ranking'] for r in map(json.loads,open('research/results/T008/retrieved/base_shard0.jsonl'))}
sel=[s for s in sample if s['split']=='dev' and s['task']=='lookup'][:12]
vlm=VLM(); out=ROOT/'baseline_topk.jsonl'
with out.open('a') as f:
    for s in sel:
        rank=col.get((s['doc_id'],s['question']),[])
        if not rank: continue
        for k in [3,6]:
            pages=[p for p in rank if p<=s['n_pages']][:k]
            key=f"{s['doc_id']}|{s['question']}|top{k}"
            raw,par,sec=vlm.gen(s['doc_id'],pages,ANSWER.format(k=len(pages),q=s['question'],fmt=s['fmt']))
            f.write(json.dumps({'key':key,'doc_id':s['doc_id'],'question':s['question'],'task':s['task'],'fmt':s['fmt'],'gold':s['gold'],'k':k,'pages':pages,'raw':raw,'parsed':par,'secs':sec},ensure_ascii=False)+'\n'); f.flush()
            print(k,pages,(par or {}).get('answer'),flush=True)
