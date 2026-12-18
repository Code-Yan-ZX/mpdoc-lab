"""Column sum with column-identity and row-scope verification."""
import json,os,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, CONFIG, WEIGHTS, LLM, PDF, ROOT
PROMPT="""The table on this page has these column headers (with column indices):
{headers}

Question: {q}

Choose the column the question asks about and copy its exact header text.
Return only JSON: {{"column": <index>, "name": "<exact header text>"}}"""
STOP=set("total value values n no all number column table the of in on for and or to a an is are what how many".split())

def tokens(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w)>1 and w not in STOP}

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
    sel=sel[:20]
    from potatr import inference
    model,margs=inference.load_model([CONFIG],WEIGHTS,'cpu')
    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm=AutoModelForImageTextToText.from_pretrained(LLM,torch_dtype=torch.bfloat16,device_map='cuda:0')
    lp=AutoProcessor.from_pretrained(LLM)
    out=[]
    for x in sel:
        q=x['question']; qlow=q.lower()
        scope_ok=not re.search(r'whose|where |within |section|marked|excluding|only ',qlow)
        pages=[p for p in (x.get('evidence_pages_printed') or []) if isinstance(p,int)]
        doc=pymupdf.open(PDF/(x['doc_id']+'.pdf')); per_page=[]; total=[]; identity=True; complete=True
        for p in pages:
            if p<1 or p>len(doc): complete=False; continue
            headers={}; grid={}
            for t in infer_page(model,margs,doc,p):
                for c in t['cells']:
                    txt=(c.get('cell_text') or '').strip(); cols=c.get('column_nums') or []; rows_=c.get('row_nums') or []
                    if c.get('header') and cols:
                        for ci in cols:
                            if txt: headers.setdefault(ci,[]).append(txt)
                    if not c.get('header'):
                        for ri in rows_:
                            for ci in cols: grid.setdefault(ri,{}).setdefault(ci,[]).append(txt)
            hlist=[{'index':ci,'labels':list(dict.fromkeys(v))} for ci,v in sorted(headers.items())]
            msg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':PROMPT.format(headers=json.dumps(hlist,ensure_ascii=False),q=q)}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inp=lp(text=msg,return_tensors='pt').to('cuda:0')
            with torch.no_grad(): o=lm.generate(**inp,max_new_tokens=40,do_sample=False)
            raw=lp.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
            m=re.search(r'\{.*\}',raw,re.S); ci=None; name=''
            if m:
                try:
                    d=json.loads(m.group(0)); ci=d.get('column'); name=str(d.get('name',''))
                except Exception: pass
            # identity: distinctive tokens of the chosen header must appear in the question
            labels=headers.get(ci,[]) if ci is not None else []
            cand=name if name and any(name.lower() in l.lower() or l.lower() in name.lower() for l in labels) else (labels[0] if labels else '')
            ht=tokens(cand); qt=tokens(q)
            if not ht or not (ht & qt):
                identity=False
            pv=[]
            if ci is not None:
                for ri,cells in grid.items():
                    nums=[num(t) for t in cells.get(ci,[]) if num(t) is not None]
                    pv+=nums
            per_page.append({'page':p,'column':ci,'name':cand,'n':len(pv),'header_tokens':sorted(ht)})
            total+=pv
        doc.close()
        verified=identity and scope_ok and complete and bool(total)
        value=sum(total) if verified else None
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':q,'answer':x['answer'],'pages':pages,
                    'per_page':per_page,'identity':identity,'scope_ok':scope_ok,'complete':complete,
                    'value':value})
        print(x['qid'],'id',identity,'scope',scope_ok,'sum',value,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_sum_verify.json','w'),indent=1)
if __name__=='__main__': main()
