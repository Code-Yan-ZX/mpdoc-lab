"""Combined sum closure policy (identity+scope+per-column agreement) on 40 questions."""
import json,re,sys
from pathlib import Path
import pymupdf,torch
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import infer_page, num, CONFIG, WEIGHTS, LLM, ROOT
from src.t104.pubtables_cell import pdf_path
PROMPT="""The table on this page has these column headers (with column indices):
{headers}

Question: {q}

Choose the column the question asks about and copy its exact header text.
Return only JSON: {{"column": <index>, "name": "<exact header text>"}}"""
SCOPE_PROMPT="""A question asks for a statistic (sum, total, average, count) over a table column.
Decide whether it covers ALL rows of that column or only a SUBSET.
A SUBSET is present when the question restricts rows by:
- a property or condition ("whose", "with", "that are", "published in", "below/above", "at least");
- specific named groups/entries ("for the groups X, Y", "across the sections", "of the articles from ...");
- another column's value.
If ANY restriction is present, answer "subset". Otherwise answer "all".
Question: {q}
Return only JSON: {{"scope": "all"|"subset", "restriction": "<phrase or empty>"}}"""
STOP=set("total value values n no all number column table the of in on for and or to a an is are what how many".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+",s.lower()) if len(w)>1 and w not in STOP}
def numeric_token(t):
    t=t.replace(',','').replace('$','').strip().rstrip('%')
    return re.fullmatch(r'-?\d+(?:\.\d+)?',t) is not None
def main():
    Q=[json.loads(l) for l in open('research/results/T097/pubtables_qa_v3_test.jsonl')]
    sel=[]
    for x in Q:
        ql=x['question'].lower()
        if not re.search(r'total|sum|add up',ql): continue
        if not re.search(r'all (numeric )?values|every value|column|under [A-Za-z]',ql): continue
        if not re.fullmatch(r'-?\d+(\.\d+)?',str(x['answer']).strip()): continue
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
        q=x['question']; qlow=q.lower()
        smsg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':SCOPE_PROMPT.format(q=q)}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        sinp=lp(text=smsg,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): so=lm.generate(**sinp,max_new_tokens=16,do_sample=False)
        sraw=lp.tokenizer.decode(so[0][sinp['input_ids'].shape[1]:],skip_special_tokens=True)
        sm=re.search(r'"scope"\s*:\s*"([a-z]+)"',sraw)
        scope_llm=sm.group(1) if sm else 'all'
        if scope_llm!='all':
            out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':q,'answer':x['answer'],
                        'pages':x.get('evidence_pages_printed'),'scope_llm':scope_llm,'value':None,
                        'identity':None,'scope_ok':False,'complete':False,'per_page':[]})
            print(x['qid'],'scope',scope_llm,'-> abstain',flush=True)
            continue
        scope_ok=not re.search(r'whose|where |within |section|marked|excluding|only ',qlow)
        pages=[p for p in (x.get('evidence_pages_printed') or []) if isinstance(p,int)]
        path=pdf_path(x['doc_id'])
        if path is None: continue
        doc=pymupdf.open(path); per=[]; total=[]; complete=True; identity=True
        for p in pages:
            if p<1 or p>len(doc): complete=False; continue
            page=doc[p-1]; words=page.get_text('words')
            scale=100/72; to_pdf=~(page.rotation_matrix*pymupdf.Matrix(scale,scale))
            heads={}; grid={}; hboxes={}; tboxes=[]
            for t in infer_page(model,margs,doc,p):
                tboxes.append(pymupdf.Rect(t['bbox']))
                for c in t['cells']:
                    txt=(c.get('cell_text') or '').strip(); cols=c.get('column_nums') or []; rws=c.get('row_nums') or []
                    if c.get('header') and cols:
                        for ci in cols:
                            if txt: heads.setdefault(ci,[]).append(txt)
                            hboxes.setdefault(ci,[]).append(pymupdf.Rect(c['bbox']))
                    elif cols:
                        for ri in rws:
                            for ci in cols:
                                grid.setdefault(ri,{}).setdefault(ci,[]).append(txt)
            hlist=[{'index':ci,'labels':list(dict.fromkeys(v))} for ci,v in sorted(heads.items())]
            msg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':PROMPT.format(headers=json.dumps(hlist,ensure_ascii=False),q=q)}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inp=lp(text=msg,return_tensors='pt').to('cuda:0')
            with torch.no_grad(): o=lm.generate(**inp,max_new_tokens=40,do_sample=False)
            raw=lp.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
            m=re.search(r'\{.*\}',raw,re.S); ci=None; name=''
            if m:
                try:
                    d=json.loads(m.group(0)); ci=d.get('column'); name=str(d.get('name',''))
                except Exception: pass
            if isinstance(ci,list): ci=ci[0] if ci else None
            try: ci=int(ci)
            except Exception: ci=None
            labels=heads.get(ci,[]) if ci is not None else []
            cand=name if name and any(name.lower() in l.lower() or l.lower() in name.lower() for l in labels) else (labels[0] if labels else '')
            if not (toks(cand) & toks(q)): identity=False
            pv=[]
            if ci is not None:
                for ri,cells in grid.items():
                    pv += [num(t) for t in cells.get(ci,[]) if num(t) is not None]
            # agreement: numeric tokens inside the column header x-range
            tok=0
            if ci is not None and hboxes.get(ci):
                hb=[b*to_pdf for b in hboxes[ci]]; x0=min(b.x0 for b in hb); x1=max(b.x1 for b in hb); ytop=max(b.y1 for b in hb)
                tb=[b*to_pdf for b in tboxes]
                for w in words:
                    r=pymupdf.Rect(w[:4]); cx=(r.x0+r.x1)/2
                    if x0<=cx<=x1 and r.y0>=ytop and any(r.intersects(b) for b in tb) and numeric_token(w[4]): tok+=1
            mismatch=tok-len(pv)
            if mismatch>1: complete=False
            per.append({'page':p,'column':ci,'name':cand,'n':len(pv),'tokens':tok,'mismatch':mismatch})
            total+=pv
        doc.close()
        verified=identity and scope_ok and complete and bool(total)
        val=sum(total) if verified else None
        out.append({'qid':x['qid'],'doc_id':x['doc_id'],'question':q,'answer':x['answer'],'pages':pages,
                    'per_page':per,'identity':identity,'scope_ok':scope_ok,'complete':complete,
                    'value':val})
        print(x['qid'],'id',identity,'scope',scope_ok,'complete',complete,'sum',val,'gold',x['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_sum_policy40_scopeB.json','w'),indent=1)
if __name__=='__main__': main()
