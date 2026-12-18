"""Execute LLM-compiled obligation programs (no repair)."""
import json, re, sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.fin_statements import block_numbers, locate, year_order
from src.t104.fin_compiler import TITLES
ROOT=Path('research/results/T104')

def snake(s):
    s=re.sub(r'[^0-9a-zA-Z]+','_',s).strip('_').lower()
    return s or 'x'

def resolve_title(doc, statement, year):
    for t in TITLES.get(statement,[]):
        p=locate(doc,t,year)
        if p: return p
    return None

def run():
    rows=[json.loads(l) for l in open(ROOT/'fin_compiler.jsonl')]
    out=[]
    for r in rows:
        s=r.get('schema') or {}
        ops=s.get('operands') or []
        env={}; detail=[]
        for o in ops:
            stmt=o.get('statement'); label=o.get('label') or o.get('name')
            off=int(o.get('year_offset',0) or 0)
            year=2021 if 'Nike' in r['question'] else 2017 if 'Amazon' in r['question'] else 2015 if 'Neflix' in r['question'] or 'Netflix' in r['question'] else 2019 if 'Activision' in r['question'] else 2021
            # infer year from question if present
            m=re.search(r'(20\d{2})',r['question'])
            if m: year=int(m.group(1))
            page=resolve_title(r['doc_id'],stmt,year) if stmt else None
            nums,_=block_numbers(r['doc_id'],page,label) if page else ([],None)
            idx=year_order(r['doc_id'],page,year+off) if page else 0
            val=nums[idx] if len(nums)>idx else None
            key=snake(o.get('name') or label)
            env[key]=val; detail.append({'name':key,'label':label,'page':page,'value':val})
        formula=str(s.get('formula','')).strip()
        # replace operand display names in formula with snake keys
        f=formula
        for o in ops:
            f=f.replace(str(o.get('name')), snake(o.get('name') or o.get('label') or 'x'))
        f=re.sub(r'operands\[0\]\.value', next(iter(env),'None'), f)
        val=None
        try:
            if all(v is not None for v in env.values()):
                val=eval(f, {'__builtins__':{}}, env)
        except Exception:
            val=None
        out.append({'doc_id':r['doc_id'],'question':r['question'],'formula':formula,'env':env,'detail':detail,'value':val})
        print(r['question'][:45],'->',val,flush=True)
    (ROOT/'fin_compile_exec.json').write_text(json.dumps(out,indent=1))

if __name__=='__main__': run()
