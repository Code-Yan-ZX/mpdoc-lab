import json,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM, ANSWER
ROOT=Path('research/results/T104')
cases=json.load(open(ROOT/'fin_statements.json'))
col={(r['doc_id'],r['question']):r['pages_ranking'] for r in map(json.loads,open('research/results/T008/retrieved/base_shard0.jsonl'))}
vlm=VLM(); out=ROOT/'fin_baseline.jsonl'
with out.open('a') as f:
    for c in cases:
        rank=col.get((c['doc_id'],c['question']),[])
        if not rank: print('no rank',c['question'][:50]); continue
        for k in [2,6]:
            pages=rank[:k]
            raw,par,sec=vlm.gen(c['doc_id'],pages,ANSWER.format(k=len(pages),q=c['question'],fmt='Float'))
            rec={'doc_id':c['doc_id'],'question':c['question'],'k':k,'pages':pages,'raw':raw,'parsed':par}
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
            print(k,c['kind'],(par or {}).get('answer'),flush=True)
