"""Two-row cell obligations: difference/ratio between named rows in a column."""
import json,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, CONFIG, WEIGHTS, LLM, ROOT
ROOTS=[Path('/DataDisk2/yzx/doct/artifacts/T093/pdfs'),Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs')]
def pdf_path(d):
    for r in ROOTS:
        p=r/(d+'.pdf')
        if p.exists(): return p
    return None
PROMPT="""A multi-page table answers this question:
{q}

Column headers (index -> labels):
{headers}
Rows (id -> label):
{rows}

Choose the column (return its exact header text) and the two row ids the question
compares. Return only JSON: {{"column_name": "<exact header>", "row_a": <id>,
"row_b": <id>, "op": "diff"|"ratio"}}"""
STOP=set("the a an of in on for to and or is are was were what which how many much according table column row value values total all".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+",s.lower()) if len(w)>1 and w not in STOP}
def match_row(target, row_texts):
    tt=toks(target); best=(0,None)
    for ri,txt in row_texts.items():
        nt=toks(txt)
        if not tt or not nt: continue
        ov=len(tt&nt)/max(1,len(tt))
        if ov>best[0]: best=(ov,ri)
    return best[1] if best[0]>=0.5 else None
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
    print('questions',len(sel),flush=True)
    sel=sel[:20]
    from potatr import inference
    model,margs=inference.load_model([CONFIG],WEIGHTS,'cpu')
    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm=AutoModelForImageTextToText.from_pretrained(LLM,torch_dtype=torch.bfloat16,device_map='cuda:0')
    lp=AutoProcessor.from_pretrained(LLM)
    out=[]
    for x in sel:
        pages=[p for p in (x.get('evidence_pages_printed') or []) if isinstance(p,int)]
        doc=pymupdf.open(pdf_path(x['doc_id']))
        per_page=[]
        headers={}; row_texts={}; row_vals={}
        for p in pages:
            if p<1 or p>len(doc): continue
            headers_p={}; grid={}
            for t in infer_page(model,margs,doc,p):
                for c in t['cells']:
                    txt=(c.get('cell_text') or '').strip(); cols=c.get('column_nums') or []; rows_=c.get('row_nums') or []
                    if c.get('header') and cols:
                        for ci in cols:
                            if txt: headers_p.setdefault(ci,[]).append(txt)
                    elif cols:
                        for ri in rows_:
                            grid.setdefault(ri,{}).setdefault(ci,[]).append(txt)
            for ci,v in headers_p.items(): headers.setdefault(ci,[]).extend(v)
            # label column = highest fraction of non-numeric cells
            stats={}
            for ri,cells in grid.items():
                for ci,texts in cells.items():
                    st=stats.setdefault(ci,[0,0])
                    for t in texts:
                        st[1]+=1
                        if num(t) is None and t.strip(): st[0]+=1
            label_col=max(stats,key=lambda c: stats[c][0]/max(1,stats[c][1])) if stats else None
            for ri,cells in grid.items():
                label=' '.join(cells.get(label_col,[])).strip() if label_col is not None else ''
                if not label:
                    label=' '.join(' '.join(cells.get(c,[])) for c in sorted(cells)[:2]).strip()
                if label: row_texts.setdefault((p,ri),label)
                for ci in cells:
                    if ci!=label_col:
                        for t in cells[ci]:
                            v=num(t)
                            if v is not None: row_vals.setdefault((p,ri),{}).setdefault(ci,[]).append(v)
            per_page.append(p)
        doc.close()
        hlist=[{'index':ci,'labels':list(dict.fromkeys(v))} for ci,v in sorted(headers.items())]
        row_ids={i:key for i,key in enumerate(row_texts)}
        row_list=[{'id':i,'label':row_texts[key][:80]} for i,key in row_ids.items()]
        msg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':PROMPT.format(q=x['question'],headers=json.dumps(hlist,ensure_ascii=False),rows=json.dumps(row_list,ensure_ascii=False))}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=lp(text=msg,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=lm.generate(**inp,max_new_tokens=80,do_sample=False)
        raw=lp.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        m=re.search(r'\{.*\}',raw,re.S); sch=None
        if m:
            try: sch=json.loads(m.group(0))
            except Exception: sch=None
        cname=str(sch.get('column_name','')) if sch else ''
        def to_key(v):
            try: return row_ids.get(int(v))
            except Exception: return None
        ra=to_key(sch.get('row_a')) if sch else None
        rb=to_key(sch.get('row_b')) if sch else None
        op=sch.get('op') if sch else None
        def col_index(page, name):
            best=(0,None)
            for ci,labels in headers.items():
                for lab in labels:
                    if name and (name.lower() in lab.lower() or lab.lower() in name.lower()):
                        sc=len(set(re.findall(r"[a-z0-9]+",name.lower())) & set(re.findall(r"[a-z0-9]+",lab.lower())))
                        if sc>best[0]: best=(sc,ci)
            return best[1]
        def value_for(key, name):
            page, ri = key
            ci = col_index(page, name)
            if ci is None: return None
            v=(row_vals.get(key) or {}).get(ci)
            if v: return v[0]
            # recover from another row with a similar label
            target=row_texts.get(key,''); tt=toks(target)
            best=(0.0,None)
            for k2,txt in row_texts.items():
                if k2==key: continue
                nt=toks(txt); ov=len(tt&nt)/max(1,len(tt)) if tt else 0
                v2=(row_vals.get(k2) or {}).get(col_index(k2[0],name) or -1)
                if ov>best[0] and v2: best=(ov,v2[0])
            return best[1] if best[0]>=0.8 else None
        value=None
        if ra and rb:
            a=value_for(ra,cname); b=value_for(rb,cname)
            if a is not None and b is not None:
                if op=='ratio': value=a/b if b else None
                else: value=a-b
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':x['question'],'answer':x['answer'],
                    'pages':pages,'schema':sch,'row_a':ra,'row_b':rb,'column':ci,'value':value})
        print(x['qid'],'col',ci,'rows',ra,rb,'->',value,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_cell_labelcol.json','w'),indent=1)
if __name__=='__main__': main()
