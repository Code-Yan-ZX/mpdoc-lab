"""Fully automatic compiler: LLM template selection + LLM role grounding + execution."""
import json,re,sys
from pathlib import Path
import torch
ROOT=Path('research/results/T104'); MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
sys.path.insert(0,'.')
from src.t104.fin_template import TEMPLATES, line_items, page_for, infer_year
from src.t104.fin_select_llm import DESC
from src.t104.fin_ground_llm import PROMPT as GROUND, DESC as RDESC
from src.t104.fin_statements import block_numbers, year_order
SEL="""Choose the single financial-ratio template that answers the question. Templates:
{templates}

Question: {q}
Return only JSON: {{"template": "<name>"}}"""
STMT={'inv':'balance','ar':'balance','ap':'balance','cash':'balance','sti':'balance','ca':'balance','cl':'balance','assets':'balance','equity':'balance','ppe':'balance','ltd':'balance','cur_ltd':'balance','cfo':'cashflow','da':'cashflow','capex':'cashflow'}
def main():
    cases=json.load(open(sys.argv[1] if len(sys.argv)>1 else ROOT/'fin_template_holdout.json'))
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    tmpl="\n".join(f"- {k}: {v}" for k,v in DESC.items())
    out=[]
    for r in cases:
        q=r['question']; year=infer_year(q)
        text=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':SEL.format(templates=tmpl,q=q)}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=p(text=text,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=m.generate(**inp,max_new_tokens=40,do_sample=False)
        raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'\{.*\}',raw,re.S); sel=None
        if mm:
            try: sel=json.loads(mm.group(0)).get('template')
            except Exception: sel=None
        if sel not in TEMPLATES:
            out.append({'question':q,'selected':sel,'value':None}); print(q[:40],'bad template',sel); continue
        _,formula,_=TEMPLATES[sel]; env={}
        for name in {x for x in re.findall(r'[a-zA-Z_]+',formula) if x in RDESC or x.endswith('_prior')}:
            base=name[:-6] if name.endswith('_prior') else name; off=-1 if name.endswith('_prior') else 0
            stmt=STMT.get(base,'income'); pg=page_for(r['doc_id'],stmt,year); items=line_items(r['doc_id'],pg) if pg else []
            text=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':GROUND.format(cands=json.dumps(items,ensure_ascii=False),desc=RDESC.get(base,base))}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inp=p(text=text,return_tensors='pt').to('cuda:0')
            with torch.no_grad(): o=m.generate(**inp,max_new_tokens=60,do_sample=False)
            raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
            mm=re.search(r'\{.*\}',raw,re.S); lab=None
            if mm:
                try: lab=json.loads(mm.group(0)).get('label')
                except Exception: lab=None
            nums,_=block_numbers(r['doc_id'],pg,lab) if (pg and lab) else ([],None)
            if not nums:
                toks=[w for w in RDESC.get(base,base).replace('/',' ').replace(',',' ').split()
                      if len(w)>4 and w not in ('total','current','income','expense','other')]
                best=(0,None,None)
                for p2,t2 in __import__('src.t104.fin_statements',fromlist=['TEXT']).TEXT[r['doc_id']].items():
                    for it in line_items(r['doc_id'],p2):
                        ni=it.lower(); hits=sum(1 for w in toks if w in ni)
                        if hits>=2:
                            sc=hits*10+(50 if str(year) in t2[:1200] else 0)+min(len(re.findall(r"\d[\d,]{2,}",t2)),40)
                            if sc>best[0]: best=(sc,it,p2)
                if best[1]:
                    lab,pg=best[1],best[2]; nums,_=block_numbers(r['doc_id'],pg,lab)
            idx=year_order(r['doc_id'],pg,year+off) if pg else 0
            env[name]=nums[idx] if len(nums)>idx else None
        val=None
        if env and all(v is not None for v in env.values()):
            try: val=eval(formula,{'__builtins__':{'abs':abs}},env)
            except Exception: val=None
        out.append({'doc_id':r['doc_id'],'question':q,'selected':sel,'value':val,'env':env})
        print(q[:40],sel,val,flush=True)
    json.dump(out,open(ROOT/(sys.argv[2] if len(sys.argv)>2 else 'fin_auto.json'),'w'),indent=1)
if __name__=='__main__': main()
