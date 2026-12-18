"""Extreme-value column obligations: max-min / max/min / max-second across pages."""
import json,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, COL_PROMPT, CONFIG, WEIGHTS, LLM, ROOT
ROOTS=[Path('/DataDisk2/yzx/doct/artifacts/T093/pdfs'),Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs')]
def pdf_path(d):
    for r in ROOTS:
        p=r/(d+'.pdf')
        if p.exists(): return p
    return None
def main():
    Q=[json.loads(l) for l in open('research/results/T097/pubtables_qa_v3_test.jsonl')]
    sel=[]
    for x in Q:
        ql=x['question'].lower()
        if 'largest' not in ql: continue
        if 'smallest' not in ql and 'second-largest' not in ql and 'second largest' not in ql: continue
        if not re.search(r'difference|ratio',ql): continue
        if not re.fullmatch(r'-?\d+(\.\d+)?',str(x['answer']).strip()): continue
        if pdf_path(x['doc_id']) is None: continue
        op = 'max_minus_min' if 'smallest' in ql else 'max_minus_second'
        if 'ratio' in ql: op = 'max_div_min' if 'smallest' in ql else 'max_div_second'
        sel.append((x,op))
    print('questions',len(sel),flush=True)
    from potatr import inference
    model,margs=inference.load_model([CONFIG],WEIGHTS,'cpu')
    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm=AutoModelForImageTextToText.from_pretrained(LLM,torch_dtype=torch.bfloat16,device_map='cuda:0')
    lp=AutoProcessor.from_pretrained(LLM)
    out=[]
    for x,op in sel[:60]:
        pages=[p for p in (x.get('evidence_pages_printed') or []) if isinstance(p,int)]
        doc=pymupdf.open(pdf_path(x['doc_id'])); headers={}; vals={}
        for p in pages:
            if p<1 or p>len(doc): continue
            for t in infer_page(model,margs,doc,p):
                for c in t['cells']:
                    txt=(c.get('cell_text') or '').strip(); cols=c.get('column_nums') or []
                    if c.get('header') and cols:
                        for ci in cols:
                            if txt: headers.setdefault(ci,[]).append(txt)
                    if not c.get('header') and cols:
                        v=num(txt)
                        if v is not None:
                            for ci in cols: vals.setdefault(ci,[]).append(v)
        doc.close()
        hlist=[{'index':ci,'labels':list(dict.fromkeys(v))} for ci,v in sorted(headers.items())]
        msg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':COL_PROMPT.format(headers=json.dumps(hlist,ensure_ascii=False),q=x['question'])}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=lp(text=msg,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=lm.generate(**inp,max_new_tokens=30,do_sample=False)
        raw=lp.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        m=re.search(r'\{.*\}',raw,re.S); ci=None
        if m:
            try: ci=json.loads(m.group(0)).get('column')
            except Exception: ci=None
        v=sorted(vals.get(ci,[]),reverse=True) if ci is not None else []
        value=None
        if len(v)>=2:
            if op=='max_minus_min': value=v[0]-v[-1]
            elif op=='max_minus_second': value=v[0]-v[1]
            elif op=='max_div_min': value=v[0]/v[-1] if v[-1] else None
            else: value=v[0]/v[1] if v[1] else None
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':x['question'],'answer':x['answer'],
                    'pages':pages,'column':ci,'op':op,'values':v[:6],'value':value})
        print(x['qid'],op,'col',ci,'->',value,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_extremes.json','w'),indent=1)
if __name__=='__main__': main()
