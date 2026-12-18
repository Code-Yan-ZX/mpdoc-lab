"""Top-2 cross-page column obligation on the full PubTables-QA doc set."""
import json,os,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, COL_PROMPT, CONFIG, WEIGHTS, LLM, ROOT
ROOTS=[Path('/DataDisk2/yzx/doct/artifacts/T093/pdfs'),Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs')]
def pdf_path(doc_id):
    for r in ROOTS:
        p=r/(doc_id+'.pdf')
        if p.exists(): return p
    return None
def main():
    Q=[json.loads(l) for l in open('research/results/T097/pubtables_qa_v3_test.jsonl')]
    sel=[]
    for x in Q:
        ql=x['question'].lower()
        if 'second-largest' not in ql and 'second largest' not in ql: continue
        if not re.search(r'difference|ratio',ql): continue
        if not re.fullmatch(r'-?\d+(\.\d+)?',str(x['answer']).strip()): continue
        if pdf_path(x['doc_id']) is None: continue
        sel.append(x)
    print('questions',len(sel),flush=True)
    sel=sel[:60]
    from potatr import inference
    model,margs=inference.load_model([CONFIG],WEIGHTS,'cpu')
    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm=AutoModelForImageTextToText.from_pretrained(LLM,torch_dtype=torch.bfloat16,device_map='cuda:0')
    lp=AutoProcessor.from_pretrained(LLM)
    out=[]
    for x in sel:
        pages=[p for p in (x.get('evidence_pages_printed') or []) if isinstance(p,int)]
        doc=pymupdf.open(pdf_path(x['doc_id'])); headers={}; col_vals={}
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
                            for ci in cols: col_vals.setdefault(ci,[]).append(v)
        doc.close()
        hlist=[{'index':ci,'labels':list(dict.fromkeys(v))} for ci,v in sorted(headers.items())]
        prompt=COL_PROMPT.format(headers=json.dumps(hlist,ensure_ascii=False),q=x['question'])
        msg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=lp(text=msg,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=lm.generate(**inp,max_new_tokens=30,do_sample=False)
        raw=lp.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        m=re.search(r'\{.*\}',raw,re.S); ci=None
        if m:
            try: ci=json.loads(m.group(0)).get('column')
            except Exception: ci=None
        vals=sorted(col_vals.get(ci,[]),reverse=True) if ci is not None else []
        if len(vals)<2: value=None
        elif 'ratio' in x['question'].lower(): value=vals[0]/vals[1] if vals[1] else None
        else: value=vals[0]-vals[1]
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':x['question'],'answer':x['answer'],
                    'pages':pages,'column':ci,'values':vals[:6],'value':value})
        print(x['qid'],'col',ci,'->',value,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_top2_full.json','w'),indent=1)
if __name__=='__main__': main()
