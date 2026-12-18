"""Per-page map-reduce reading: answer from each page independently, then aggregate."""
import json,sys,collections
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM
ROOT=Path('research/results/T104')
PER="""You are reading exactly ONE page of a document.
Question: {q}
If this page alone contains the answer, return it. Otherwise set found to false.
Return only JSON: {{"found": true/false, "answer": <answer or null>, "quote": "short exact text"}}"""

def main():
    sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
    cap={'lookup':16,'count':16,'enumerate':8}; seen={k:0 for k in cap}; sel=[]
    col={(r['doc_id'],r['question']):r['pages_ranking'] for r in map(json.loads,open('research/results/T008/retrieved/base_shard0.jsonl'))}
    for s in sample:
        if s['split']!='dev' or s['task'] not in cap: continue
        if not col.get((s['doc_id'],s['question'])): continue
        if seen[s['task']]<cap[s['task']]: sel.append(s); seen[s['task']]+=1
    base=[r for r in map(json.loads,open(ROOT/'answer_k.jsonl')) if r['k']==6]
    rk={(r['doc_id'],r['question']):r['pages'] for r in base}
    vlm=VLM(); out=ROOT/'mapreduce.jsonl'
    done=set()
    if out.exists(): done={json.loads(l)['key'] for l in out.open()}
    with out.open('a') as f:
        for s in sel:
            k=(s['doc_id'],s['question'])
            if k not in rk: continue
            key=f"{s['doc_id']}|{s['question']}|mapred"
            if key in done: continue
            pages=rk[k]
            per=[]
            for p in pages:
                raw,par,_=vlm.gen(s['doc_id'],[p],PER.format(q=s['question']),max_new_tokens=80)
                per.append({'page':p,'parsed':par,'raw':raw})
            found=[(x['page'],(x['parsed'] or {}).get('answer')) for x in per if (x['parsed'] or {}).get('found') and (x['parsed'] or {}).get('answer') not in (None,'')]
            # aggregate: majority normalized answer, tie -> first
            norm=lambda a: json.dumps(a,sort_keys=True,ensure_ascii=False).lower().strip() if not isinstance(a,str) else a.lower().strip()
            c=collections.Counter(norm(a) for _,a in found)
            if c:
                best=c.most_common(1)[0][0]
                agg=next(a for _,a in found if norm(a)==best)
            else:
                agg=None
            rec={'key':key,'doc_id':s['doc_id'],'question':s['question'],'task':s['task'],'fmt':s['fmt'],'gold':s['gold'],'pages':pages,'per_page':per,'found':found,'answer':agg,'used_pages':[p for p,a in found]}
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
            print(s['task'],'found',found[:3],'->',agg,flush=True)

if __name__=='__main__': main()
