"""Column sum with per-column bbox-restricted token/grid agreement."""
import json,os,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, COL_PROMPT, CONFIG, WEIGHTS, LLM, PDF, ROOT

def numeric_token(t):
    t=t.replace(',','').replace('$','').strip().rstrip('%')
    return re.fullmatch(r'-?\d+(?:\.\d+)?',t) is not None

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
        pages=[p for p in (x.get('evidence_pages_printed') or []) if isinstance(p,int)]
        doc=pymupdf.open(PDF/(x['doc_id']+'.pdf')); per_page=[]; total=[]; complete=True
        for p in pages:
            if p<1 or p>len(doc): complete=False; continue
            page=doc[p-1]; words=page.get_text('words')
            scale=100/72; to_img=page.rotation_matrix*pymupdf.Matrix(scale,scale); to_pdf=~to_img
            headers={}; grid={}; header_boxes={}; table_boxes=[]
            for t in infer_page(model,margs,doc,p):
                table_boxes.append(pymupdf.Rect(t['bbox']))
                for c in t['cells']:
                    txt=(c.get('cell_text') or '').strip(); cols=c.get('column_nums') or []
                    rows_=c.get('row_nums') or []
                    if c.get('header') and cols:
                        for ci in cols:
                            if txt: headers.setdefault(ci,[]).append(txt)
                            header_boxes.setdefault(ci,[]).append(pymupdf.Rect(c['bbox']))
                    if not c.get('header'):
                        for ri in rows_:
                            for ci in cols:
                                grid.setdefault(ri,{}).setdefault(ci,[]).append(txt)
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
            pv=[]; missing=0
            if ci is None:
                complete=False
            else:
                for ri,cells in grid.items():
                    texts=cells.get(ci,[]); nums=[num(t) for t in texts if num(t) is not None]
                    if nums: pv+=nums
                    else:
                        explicit_dash=any(t.strip() in ('-','–','—','NA','N/A') for t in texts)
                        any_numeric=any(num(t) is not None for cs in cells.values() for t in cs)
                        if not explicit_dash and any_numeric: missing+=1
            # per-column token count: numeric words whose center is inside the column header x-range
            tok=0
            if ci is not None and header_boxes.get(ci):
                hb=[b*to_pdf for b in header_boxes[ci]]
                x0=min(b.x0 for b in hb); x1=max(b.x1 for b in hb); ytop=max(b.y1 for b in hb)
                tb=[b*to_pdf for b in table_boxes]
                for w in words:
                    r=pymupdf.Rect(w[:4]); cx=(r.x0+r.x1)/2
                    if x0<=cx<=x1 and r.y0>=ytop and any(r.intersects(b) for b in tb) and numeric_token(w[4]):
                        tok+=1
            mismatch=tok-len(pv)
            if missing or mismatch>1: complete=False
            per_page.append({'page':p,'column':ci,'n':len(pv),'missing_rows':missing,'tokens':tok,'mismatch':mismatch})
            total+=pv
        doc.close()
        value=sum(total) if (complete and total) else None
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':x['question'],'answer':x['answer'],
                    'pages':pages,'per_page':per_page,'n_values':len(total),'complete':complete,'value':value})
        print(x['qid'],'complete',complete,'mismatch',[pp['mismatch'] for pp in per_page],'sum',value,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_sum_colcheck20.json','w'),indent=1)
if __name__=='__main__': main()
