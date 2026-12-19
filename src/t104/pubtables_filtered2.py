"""Filtered aggregates with explicit condition operators."""
import json,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, CONFIG, WEIGHTS, LLM, ROOT
from src.t104.pubtables_cell import pdf_path
PLAN="""Question: {q}
Column headers (index -> labels): {headers}
Return JSON: {{"filter_column": "<exact header>",
"condition": "eq"|"contains"|"ge"|"le"|"between",
"value": "<text or number>", "value2": "<second number for between or null>",
"target_column": "<exact header>", "aggregate": "sum"|"average"|"count"}}
Use ge/le/between for numeric thresholds ("10 or more", "below 60%", "between 14 and 15").
Use eq/contains for text or year filters ("whose ST is X", "published in 2016").
For count questions target_column may equal filter_column."""
def cellnum(s):
    m=re.search(r'-?\d[\d,]*(?:\.\d+)?',str(s))
    return float(m.group(0).replace(',','')) if m else None
def main():
    Q=[json.loads(l) for l in open('research/results/T097/pubtables_qa_v3_test.jsonl')]
    sel=[]
    for x in Q:
        q=x['question']
        if not re.search(r'whose .* is|published in|with .* of|have an .* of|below|above|more|less|between|at least|at most',q,re.I): continue
        if not re.fullmatch(r'-?\d+(\.\d+)?',str(x['answer']).strip()): continue
        if pdf_path(x['doc_id']) is None: continue
        sel.append(x)
    sel=sel[:40]
    print('questions',len(sel),flush=True)
    from potatr import inference
    model,margs=inference.load_model([CONFIG],WEIGHTS,'cpu')
    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm=AutoModelForImageTextToText.from_pretrained(LLM,torch_dtype=torch.bfloat16,device_map='cuda:0')
    lp=AutoProcessor.from_pretrained(LLM)
    out=[]
    for x in sel:
        pages=[p for p in (x.get('evidence_pages_printed') or []) if isinstance(p,int)]
        path=pdf_path(x['doc_id'])
        if path is None: continue
        doc=pymupdf.open(path); heads={}; grid={}
        for p in pages:
            if p<1 or p>len(doc): continue
            hp={}
            for t in infer_page(model,margs,doc,p):
                for c in t['cells']:
                    txt=(c.get('cell_text') or '').strip(); cols=c.get('column_nums') or []; rws=c.get('row_nums') or []
                    if c.get('header') and cols:
                        for ci in cols:
                            if txt: hp.setdefault(ci,[]).append(txt)
                    elif cols:
                        for ri in rws:
                            for ci in cols: grid.setdefault(ri,{}).setdefault(ci,[]).append(txt)
            for ci,v in hp.items(): heads.setdefault(ci,[]).extend(v)
        doc.close()
        hlist=[{'index':ci,'labels':list(dict.fromkeys(v))} for ci,v in sorted(heads.items())]
        msg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':PLAN.format(q=x['question'],headers=json.dumps(hlist,ensure_ascii=False))}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=lp(text=msg,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=lm.generate(**inp,max_new_tokens=100,do_sample=False)
        raw=lp.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        m=re.search(r'\{.*\}',raw,re.S); plan=None
        if m:
            try: plan=json.loads(m.group(0))
            except Exception: plan=None
        def col_index(name):
            best=(0,None)
            for ci,labels in heads.items():
                for lab in labels:
                    if name and (name.lower() in lab.lower() or lab.lower() in name.lower()):
                        sc=len(set(re.findall(r'[a-z0-9]+',name.lower())) & set(re.findall(r'[a-z0-9]+',lab.lower())))
                        if sc>best[0]: best=(sc,ci)
            return best[1]
        value=None
        if plan:
            fc=col_index(str(plan.get('filter_column',''))); tc=col_index(str(plan.get('target_column','')))
            cond=str(plan.get('condition','eq')).lower(); v1=plan.get('value'); v2=plan.get('value2')
            agg=str(plan.get('aggregate','sum')).lower(); vals=[]
            for ri,cells in grid.items():
                ftxt=' '.join(cells.get(fc,[])).strip() if fc is not None else ''
                ok=False
                if cond in ('eq','contains'):
                    a=str(v1).lower().strip(); ok=bool(a) and a in ftxt.lower()
                else:
                    fn=cellnum(ftxt)
                    try: t1=float(str(v1)); t2=float(str(v2)) if v2 not in (None,'null','') else None
                    except Exception: t1=t2=None
                    if fn is not None and t1 is not None:
                        ok = fn>=t1 if cond=='ge' else (fn<=t1 if cond=='le' else (t2 is not None and t1<=fn<=t2))
                if ok:
                    if agg=='count': vals.append(1.0)
                    elif tc is not None: vals += [num(t) for t in cells.get(tc,[]) if num(t) is not None]
            if vals: value=(sum(vals)/len(vals)) if agg=='average' else sum(vals)
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':x['question'],'answer':x['answer'],'plan':plan,'value':value})
        print(x['qid'],plan,'->',value,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_filtered2.json','w'),indent=1)
if __name__=='__main__': main()
