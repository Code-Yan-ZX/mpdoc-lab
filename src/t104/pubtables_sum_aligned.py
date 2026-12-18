"""Column-sum obligation with per-page header alignment and a completeness check."""
import json,os,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, COL_PROMPT, CONFIG, WEIGHTS, LLM, PDF, ROOT

def main():
    Q=[json.loads(l) for l in open('research/results/T097/pubtables_qa_v3_test.jsonl')]
    have={os.path.splitext(os.path.basename(p))[0] for p in PDF.glob('*.pdf')}
    sel=[]
    for x in Q:
        if x['doc_id'] not in have: continue
        ql=x['question'].lower()
        if not re.search(r'total|sum|add up',ql): continue
        if not re.search(r'all (numeric )?values|every value|column|under [A-Za-z]',ql): continue
        if not re.fullmatch(r'-?\d+(\.\d+)?',str(x['answer']).strip()): continue
        sel.append(x)
    sel=sel[:12]
    from potatr import inference
    model,margs=inference.load_model([CONFIG],WEIGHTS,'cpu')
    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm=AutoModelForImageTextToText.from_pretrained(LLM,torch_dtype=torch.bfloat16,device_map='cuda:0')
    lp=AutoProcessor.from_pretrained(LLM)
    out=[]
    for x in sel:
        pages=[p for p in (x.get('evidence_pages_printed') or []) if isinstance(p,int)]
        doc=pymupdf.open(PDF/(x['doc_id']+'.pdf')); per_page=[]; total=[]
        for p in pages:
            if p<1 or p>len(doc): continue
            headers={}; vals={}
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
            pv=vals.get(ci,[]) if ci is not None else []
            per_page.append({'page':p,'column':ci,'n':len(pv),'values':pv})
            total+=pv
        doc.close()
        value=sum(total) if total else None
        complete=all(pp['column'] is not None and pp['n']>0 for pp in per_page) and len(per_page)==len(pages)
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':x['question'],'answer':x['answer'],
                    'pages':pages,'per_page':per_page,'n_values':len(total),'complete':complete,'value':value})
        print(x['qid'],'per-page',[(pp['page'],pp['column'],pp['n']) for pp in per_page],'sum',value,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_sum_aligned.json','w'),indent=1)
if __name__=='__main__': main()
