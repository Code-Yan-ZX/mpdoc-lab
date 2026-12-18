"""Test per-page local counting + programmatic summation vs one global count."""
import json,sys,re
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM

ROOT=Path('research/results/T104')
LOCAL="""This is one page of a document.
Question: {q}
Count only the instances that THIS PAGE contributes to the answer. If the page contributes
none, answer 0. Do not use knowledge of other pages.
Return only JSON: {{"count": <integer>}}"""
GLOBAL="""You are reading {k} pages of a document.
Question: {q}
Count all instances across these pages.
Return only JSON: {{"answer": <integer>}}"""

def main():
    sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
    sel=[s for s in sample if s['split']=='dev' and s['task']=='count'][:16]
    vlm=VLM(); out=ROOT/'local_count.jsonl'
    with out.open('a') as f:
        for s in sel:
            pages=[p for p in s['gold'] if p<=s['n_pages']][:12]
            per=[]
            for p in pages:
                raw,par,_=vlm.gen(s['doc_id'],[p],LOCAL.format(q=s['question']),max_new_tokens=40)
                c=None
                if par and isinstance(par.get('count'),(int,float)): c=int(par['count'])
                else:
                    m=re.search(r'\d+',raw); c=int(m.group(0)) if m else None
                per.append({'page':p,'count':c,'raw':raw})
            local_sum=sum(x['count'] or 0 for x in per)
            rawg,parg,_=vlm.gen(s['doc_id'],pages,GLOBAL.format(k=len(pages),q=s['question']),max_new_tokens=40)
            g=None
            if parg and isinstance(parg.get('answer'),(int,float)): g=int(parg['answer'])
            else:
                m=re.search(r'\d+',rawg); g=int(m.group(0)) if m else None
            rec={'doc_id':s['doc_id'],'question':s['question'],'gold_pages':pages,'answer_gold':None,
                 'per_page':per,'local_sum':local_sum,'global':g,'global_raw':rawg}
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
            print(len(pages),'local',local_sum,'global',g,[x['count'] for x in per],flush=True)

if __name__=='__main__': main()
