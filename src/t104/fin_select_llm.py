"""LLM template selection from the reusable library."""
import json,re,sys
import torch
ROOT='research/results/T104'; MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
sys.path.insert(0,'.')
from src.t104.fin_template import TEMPLATES
DESC={
 'inventory_turnover':'inventory turnover ratio = COGS / average inventory',
 'receivables_turnover':'receivables turnover = revenue / average accounts receivable',
 'payables_turnover':'payables turnover = COGS / average accounts payable',
 'cash_ratio':'cash ratio = cash / current liabilities',
 'current_ratio':'current ratio = current assets / current liabilities',
 'quick_ratio':'quick ratio = (cash + short-term investments + receivables) / current liabilities',
 'working_capital':'sales to working capital = revenue / (current assets - current liabilities)',
 'equity_ratio':'sales to stockholders equity = revenue / equity',
 'asset_turnover':'asset turnover = revenue / average total assets',
 'fixed_asset_turnover':'fixed asset turnover = revenue / average net property and equipment',
 'roa':'return on assets = net income / total assets',
 'roe':'return on equity = net income / equity',
 'after_tax_roe':'after-tax return on average equity = net income / average equity',
 'effective_tax':'effective tax rate = income tax expense / pretax income',
 'gross_profit_to_assets':'gross profit to total assets',
 'roce':'return on capital employed = operating income / (assets - current liabilities)',
 'ocf_ratio':'operating cash flow ratio = CFO / current liabilities',
 'ocf_to_debt':'cash flow to total debt = CFO / total debt',
 'capex':'capital expenditure amount',
 'rnd_to_assets':'R&D to total assets',
 'ebitda_margin':'EBITDA margin = (operating income + depreciation and amortization) / revenue',
 'interest_to_debt':'interest expense to average long-term debt',
 'capitalization':'capitalization ratio = debt / (debt + equity)',
 'cash_to_liabilities':'cash balance to total liabilities',
 'advertising_to_sales':'advertising expense to sales',
}
PROMPT="""Choose the single financial-ratio template that answers the question. Templates:
{templates}

Question: {q}
Return only JSON: {{"template": "<name>"}}"""
def main():
    import_=TEMPLATES
    rows=json.load(open(ROOT+'/fin_statements.json')) if len(sys.argv)<2 else json.load(open(sys.argv[1]))
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    tmpl="\n".join(f"- {k}: {v}" for k,v in DESC.items())
    out=[]
    for r in rows:
        text=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':PROMPT.format(templates=tmpl,q=r['question'])}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=p(text=text,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=m.generate(**inp,max_new_tokens=40,do_sample=False)
        raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'\{.*\}',raw,re.S); sel=None
        if mm:
            try: sel=json.loads(mm.group(0)).get('template')
            except Exception: sel=None
        out.append({'doc_id':r['doc_id'],'question':r['question'],'kind':r.get('kind'),'selected':sel})
        print(r.get('kind'),'->',sel,flush=True)
    json.dump(out,open(ROOT+'/fin_select_llm.json','w'),indent=1)
if __name__=='__main__': main()
