"""Two-step read: select needed pages from a retrieved set, then answer from them."""
import json,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM, ANSWER
ROOT=Path('research/results/T104')
SELECT="""You are given {k} retrieved pages from a long document.
Question: {q}

Which of these pages actually contain evidence needed to answer the question? Exclude
pages that are only topically related. If none contains the evidence, return [].
Return only JSON: {{"pages": [page numbers]}}"""

def main():
    sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
    sel=[s for s in sample if s['split']=='dev' and s['task'] in ('lookup','enumerate')][:24]
    vlm=VLM(); out=ROOT/'focus.jsonl'
    done=set()
    if out.exists(): done={json.loads(l)['key'] for l in out.open()}
    # ranked pages from answer_k (top6)
    base=[r for r in map(json.loads,open(ROOT/'answer_k.jsonl')) if r['k']==6]
    rk={(r['doc_id'],r['question']):r['pages'] for r in base}
    with out.open('a') as f:
        for s in sel:
            key0=(s['doc_id'],s['question'])
            if key0 not in rk: continue
            pages=rk[key0][:4]
            key=f"{s['doc_id']}|{s['question']}|focus"
            if key in done: continue
            raw,par,_=vlm.gen(s['doc_id'],pages,SELECT.format(k=len(pages),q=s['question']),max_new_tokens=80)
            selp=[]
            if par and isinstance(par.get('pages'),list):
                selp=[int(x) for x in par['pages'] if str(x).isdigit()]
            selp=[p for p in selp if p in pages]
            used=selp if selp else pages
            rawa,para,_=vlm.gen(s['doc_id'],used,ANSWER.format(k=len(used),q=s['question'],fmt=s['fmt']))
            rec={'key':key,'doc_id':s['doc_id'],'question':s['question'],'task':s['task'],'fmt':s['fmt'],'gold':s['gold'],'retrieved':pages,'selected':selp,'used':used,'select_raw':raw,'parsed':para,'raw':rawa}
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
            print(s['task'],pages,'->',used,(para or {}).get('answer'),flush=True)

if __name__=='__main__': main()
