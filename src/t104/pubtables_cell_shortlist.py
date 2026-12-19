"""Row grounding by a token-overlap shortlist instead of the full row list."""
import json,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, CONFIG, WEIGHTS, LLM, ROOT
from src.t104.pubtables_cell import pdf_path
PROMPT="""Question: {q}

Column headers (index -> labels):
{headers}
Candidate rows (id -> label):
{rows}

Choose the column (return its exact header text) and the two row ids the question compares.
Return only JSON: {{"column_name": "<exact header>", "row_a": <id>, "row_b": <id>,
"op": "diff"|"ratio"}}"""
STOP=set("the a an of in on for to and or is are was were what which how many much total all value values".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+",s.lower()) if len(w)>1 and w not in STOP}
def main():
    Q=[json.loads(l) for l in open('research/results/T097/pubtables_qa_v3_test.jsonl')]
    sel=[]
    for x in Q:
        ql=x['question'].lower()
        if 'largest' in ql or 'smallest' in ql: continue
        if not re.search(r'difference between|ratio of',ql): continue
        if not re.fullmatch(r'-?\d+(\.\d+)?',str(x['answer']).strip()): continue
        if pdf_path(x['doc_id']) is None: continue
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
        doc=pymupdf.open(pdf_path(x['doc_id'])); headers={}; row_texts={}; row_vals={}
        for p in pages:
            if p<1 or p>len(doc): continue
            grid={}; hp={}
            for t in infer_page(model,margs,doc,p):
                for c in t['cells']:
                    txt=(c.get('cell_text') or '').strip(); cols=c.get('column_nums') or []; rws=c.get('row_nums') or []
                    if c.get('header') and cols:
                        for ci in cols:
                            if txt: hp.setdefault(ci,[]).append(txt)
                    elif cols:
                        for ri in rws: grid.setdefault(ri,{}).setdefault(ci,[]).append(txt)
            for ci,v in hp.items(): headers.setdefault(ci,[]).extend(v)
            for ri,cells in grid.items():
                label=' '.join(' '.join(cells.get(c,[])) for c in sorted(cells)[:2]).strip()
                if label: row_texts.setdefault((p,ri),label)
                for ci in cells:
                    if ci not in sorted(cells)[:2]:
                        for t in cells[ci]:
                            v=num(t)
                            if v is not None: row_vals.setdefault((p,ri),{}).setdefault(ci,[]).append(v)
        doc.close()
        hlist=[{'index':ci,'labels':list(dict.fromkeys(v))} for ci,v in sorted(headers.items())]
        qt=toks(x['question'])
        scored=sorted(((len(qt&toks(lbl)),key) for key,lbl in row_texts.items()),reverse=True)
        short=[k for _,k in scored[:10]]
        row_ids={i:k for i,k in enumerate(short)}
        row_list=[{'id':i,'label':row_texts[k][:100]} for i,k in row_ids.items()]
        msg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':PROMPT.format(q=x['question'],headers=json.dumps(hlist,ensure_ascii=False),rows=json.dumps(row_list,ensure_ascii=False))}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=lp(text=msg,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=lm.generate(**inp,max_new_tokens=60,do_sample=False)
        raw=lp.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        m=re.search(r'\{.*\}',raw,re.S); sch=None
        if m:
            try: sch=json.loads(m.group(0))
            except Exception: sch=None
        def to_key(v):
            try: return row_ids.get(int(v))
            except Exception: return None
        ra=to_key(sch.get('row_a')) if sch else None; rb=to_key(sch.get('row_b')) if sch else None
        cname=str(sch.get('column_name','')) if sch else ''; op=sch.get('op') if sch else None
        def col_index(page,name):
            best=(0,None)
            for ci,labels in headers.items():
                for lab in labels:
                    if name and (name.lower() in lab.lower() or lab.lower() in name.lower()):
                        sc=len(toks(name)&toks(lab))
                        if sc>best[0]: best=(sc,ci)
            return best[1]
        def value_for(key,name):
            page,ri=key; ci=col_index(page,name)
            if ci is None: return None
            v=(row_vals.get(key) or {}).get(ci)
            return v[0] if v else None
        val=None
        if ra and rb:
            a=value_for(ra,cname); b=value_for(rb,cname)
            if a is not None and b is not None:
                val=a/b if op=='ratio' and b else (a-b if op!='ratio' else None)
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':x['question'],'answer':x['answer'],
                    'pages':pages,'schema':sch,'row_a':ra,'row_b':rb,'value':val})
        print(x['qid'],'->',val,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_cell_shortlist.json','w'),indent=1)
if __name__=='__main__': main()
