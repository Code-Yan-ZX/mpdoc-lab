"""Ablation: same pages and same operand labels, but the VLM reads each value."""
import json,re,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.clec import VLM
from src.t104.fin_template import TEMPLATES, SYN, ground, page_for, infer_year
from src.t104.fin_statements import block_numbers, year_order
ROOT=Path('research/results/T104')
PROMPT="""One page of a 10-K financial statement.
What is the value of the line item "{label}" for fiscal year {year}?
Return only JSON: {{"value": <number or null>}}"""
def main():
    rows=json.load(open(ROOT/'fin_statements.json'))
    vlm=VLM(); out=ROOT/'fin_vlm_extract.jsonl'
    for r in rows:
        t=next((n for n,(pat,_,_) in TEMPLATES.items() if re.search(pat,r['question'].lower())),None)
        if not t: print('no template',r['kind']); continue
        _,formula,_=TEMPLATES[t]; year=infer_year(r['question']); env={}; detail={}
        for name in {x for x in re.findall(r'[a-zA-Z_]+',formula) if x in SYN or x in ('inv','ar','ap','sti') or x.endswith('_prior')}:
            base=name[:-6] if name.endswith('_prior') else name; off=-1 if name.endswith('_prior') else 0
            b={'inv':'inventory','ar':'receivables','ap':'payables'}.get(base,base)
            stmt,syns=SYN[b]
            label,page=ground(r['doc_id'],stmt,year,syns)
            v=None
            if page and label:
                raw,par,_=vlm.gen(r['doc_id'],[page],PROMPT.format(label=label,year=year+off),max_new_tokens=40)
                if par:
                    try: v=float(str(par.get('value')).replace(',','').replace('$',''))
                    except Exception: v=None
            env[name]=v; detail[name]={'label':label,'page':page,'value':v}
        val=None
        if env and all(x is not None for x in env.values()):
            try: val=eval(formula,{'__builtins__':{'abs':abs}},env)
            except Exception: val=None
        rec={'doc_id':r['doc_id'],'question':r['question'],'kind':r['kind'],'value':val,'detail':detail}
        with (ROOT/'fin_vlm_extract.jsonl').open('a') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
        print(r['kind'],val,flush=True)
if __name__=='__main__': main()
