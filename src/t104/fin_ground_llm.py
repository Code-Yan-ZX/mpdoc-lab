"""LLM closed-vocabulary role grounding: pick the exact line item for each template role."""
import json,re,sys
from pathlib import Path
import torch
ROOT=Path('research/results/T104'); MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
sys.path.insert(0,'.')
from src.t104.fin_template import TEMPLATES, line_items, page_for, infer_year
from src.t104.fin_statements import block_numbers, year_order
DESC={
 'revenue':'total revenue or net sales','cogs':'cost of sales or cost of revenues',
 'gross_profit':'gross profit','ebit':'operating income','interest':'interest expense',
 'pretax':'income before income taxes','tax':'income tax expense or provision for income taxes',
 'net_income':'net income or net earnings','rnd':'research and development or product development',
 'inv':'inventories','ar':'accounts receivable, net','ap':'accounts payable',
 'cash':'cash and cash equivalents','sti':'short-term investments or marketable securities',
 'ca':'total current assets','cl':'total current liabilities','assets':'total assets',
 'equity':"total stockholders' or shareholders' equity",'ppe':'property and equipment, net',
 'ltd':'long-term debt','cur_ltd':'current portion of long-term debt',
 'cfo':'net cash provided by operating activities',
 'da':'depreciation and amortization','capex':'purchases of property, plant and equipment / capital expenditures',
 'mkt':'marketing or advertising expense',
}
PROMPT="""A financial statement page contains these line items:
{cands}

Which single line item corresponds to: {desc}?
Copy it exactly. Return only JSON: {{"label": "<item>"}}"""
def main():
    rows=json.load(open(ROOT/'fin_statements.json'))
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    cache={}; out=[]
    for r in rows:
        t=next((n for n,(pat,_,_) in TEMPLATES.items() if re.search(pat,r['question'].lower())),None)
        if not t: out.append({**r,'value':None,'status':'no_template'}); continue
        _,formula,_=TEMPLATES[t]; year=infer_year(r['question'])
        env={}; detail={}
        for name in {x for x in re.findall(r'[a-zA-Z_]+',formula) if x in DESC or x.endswith('_prior')}:
            base=name[:-6] if name.endswith('_prior') else name; off=-1 if name.endswith('_prior') else 0
            stmt = {'income':'income','balance':'balance','cashflow':'cashflow'}[
                {'inv':'balance','ar':'balance','ap':'balance','cash':'balance','sti':'balance','ca':'balance','cl':'balance','assets':'balance','equity':'balance','ppe':'balance','ltd':'balance','cur_ltd':'balance','cfo':'cashflow','da':'cashflow','capex':'cashflow'}.get(base,'income')]
            pg=page_for(r['doc_id'],stmt,year)
            if not pg:
                best=(0,None)
                for p2,t2 in __import__('src.t104.fin_statements',fromlist=['TEXT']).TEXT[r['doc_id']].items():
                    if str(year) in t2[:1000]:
                        sc=(100 if any(k in t2.lower() for k in ['statement','balance','operations','income','cash flow','investing','financing','operating activities']) else 0)+min(len(re.findall(r"\d[\d,]{2,}",t2)),60)
                        if sc>best[0]: best=(sc,p2)
                pg=best[1]
            items=line_items(r['doc_id'],pg) if pg else []
            key=(r['doc_id'],stmt,base)
            if key not in cache:
                text=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':PROMPT.format(cands=json.dumps(items,ensure_ascii=False),desc=DESC.get(base,base))}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                inp=p(text=text,return_tensors='pt').to('cuda:0')
                with torch.no_grad(): o=m.generate(**inp,max_new_tokens=60,do_sample=False)
                raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
                mm=re.search(r'\{.*\}',raw,re.S); lab=None
                if mm:
                    try: lab=json.loads(mm.group(0)).get('label')
                    except Exception: lab=None
                cache[key]=lab
            lab=cache[key]
            nums,_=block_numbers(r['doc_id'],pg,lab) if (pg and lab) else ([],None)
            if not nums:
                toks=[w for w in DESC.get(base,base).replace('/',' ').replace(',',' ').split()
                      if len(w)>4 and w not in ('total','current','income','expense','other')]
                best=(0,None,None)
                for p2,t2 in __import__('src.t104.fin_statements',fromlist=['TEXT']).TEXT[r['doc_id']].items():
                    for it in line_items(r['doc_id'],p2):
                        ni=it.lower()
                        hits=sum(1 for w in toks if w in ni)
                        if hits>=2:
                            sc=hits*10+(50 if str(year) in t2[:1200] else 0)+min(len(re.findall(r"\d[\d,]{2,}",t2)),40)
                            if sc>best[0]: best=(sc,it,p2)
                if best[1]:
                    lab,pg=best[1],best[2]
                    nums,_=block_numbers(r['doc_id'],pg,lab)
                    cache[key]=lab
            idx=year_order(r['doc_id'],pg,year+off) if pg else 0
            env[name]=nums[idx] if len(nums)>idx else None
            detail[name]={'label':lab,'page':pg,'value':env[name]}
        val=None
        if env and all(v is not None for v in env.values()):
            try: val=eval(formula,{'__builtins__':{'abs':abs}},env)
            except Exception: val=None
        out.append({'doc_id':r['doc_id'],'question':r['question'],'kind':r['kind'],'template':t,'value':val,'detail':detail})
        print(r['kind'],t,val,flush=True)
    json.dump(out,open(ROOT/'fin_ground_llm.json','w'),indent=1)
if __name__=='__main__': main()
