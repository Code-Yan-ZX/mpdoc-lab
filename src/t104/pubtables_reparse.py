"""Re-parse incomplete table grids at higher resolution (active recovery test)."""
import json,re,sys
from pathlib import Path
import pymupdf,torch
from PIL import Image
sys.path.insert(0,'.')
sys.path.insert(0,'/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src')
from src.t104.pubtables_top2 import num, COL_PROMPT, CONFIG, WEIGHTS, LLM, PDF, ROOT
from potatr import inference

def infer_page_dpi(model,args,doc,page_no,dpi):
    page=doc[page_no-1]; words=page.get_text('words')
    pixels=page.get_pixmap(dpi=dpi,colorspace=pymupdf.csRGB,alpha=False)
    img=Image.frombytes('RGB',(pixels.width,pixels.height),pixels.samples)
    scale=dpi/72; to_img=page.rotation_matrix*pymupdf.Matrix(scale,scale)
    tokens=[{'bbox':list(pymupdf.Rect(w[:4])*to_img),'text':w[4],'block_num':w[5],'line_num':w[6],'span_num':w[7]} for w in words]
    parsed,_=inference.run_on_page(model,args,img,tokens)
    return parsed

def main():
    rows=json.load(open(ROOT/'pubtables_sum_colcheck20.json'))
    # focus on questions where 100-dpi closure failed
    sel=[r for r in rows if not r['complete']][:8]
    print('questions',len(sel),flush=True)
    model,margs=inference.load_model([CONFIG],WEIGHTS,'cpu')
    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm=AutoModelForImageTextToText.from_pretrained(LLM,torch_dtype=torch.bfloat16,device_map='cuda:0')
    lp=AutoProcessor.from_pretrained(LLM)
    out=[]
    for r in sel:
        pages=r['pages']; doc=pymupdf.open(PDF/(r['doc_id']+'.pdf'))
        per=[]; total=[]
        for p in pages:
            if p<1 or p>len(doc): continue
            headers={}; grid={}
            for t in infer_page_dpi(model,margs,doc,p,200):
                for c in t['cells']:
                    txt=(c.get('cell_text') or '').strip(); cols=c.get('column_nums') or []; rws=c.get('row_nums') or []
                    if c.get('header') and cols:
                        for ci in cols:
                            if txt: headers.setdefault(ci,[]).append(txt)
                    elif cols:
                        for ri in rws:
                            grid.setdefault(ri,{}).setdefault(ci,[]).append(txt)
            hlist=[{'index':ci,'labels':list(dict.fromkeys(v))} for ci,v in sorted(headers.items())]
            msg=lp.apply_chat_template([{'role':'user','content':[{'type':'text','text':COL_PROMPT.format(headers=json.dumps(hlist,ensure_ascii=False),q=r['question'])}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inp=lp(text=msg,return_tensors='pt').to('cuda:0')
            with torch.no_grad(): o=lm.generate(**inp,max_new_tokens=30,do_sample=False)
            raw=lp.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
            m=re.search(r'\{.*\}',raw,re.S); ci=None
            if m:
                try: ci=json.loads(m.group(0)).get('column')
                except Exception: ci=None
            vals=[]
            if ci is not None:
                for ri,cells in grid.items():
                    vals += [num(t) for t in cells.get(ci,[]) if num(t) is not None]
            per.append({'page':p,'column':ci,'n':len(vals)}); total+=vals
        doc.close()
        out.append({'qid':r['qid'],'doc_id':r['doc_id'],'question':r['question'],'answer':r['answer'],
                    'pages':pages,'per_page':per,'n_values':len(total),'value':sum(total) if total else None})
        print(r['qid'],'dpi200 n',len(total),'sum',sum(total) if total else None,'gold',r['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_reparse.json','w'),indent=1)
if __name__=='__main__': main()
