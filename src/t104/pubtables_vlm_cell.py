"""Row-cell obligations over VLM-transcribed table grids."""
import json,re,sys
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0,'.')
from src.t104.pubtables_cell import pdf_path
from src.t104.reader import resize
MODEL='/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct'
PNG=Path('/home/yzx/doct/artifacts/pagecache/dpi150'); ROOT=Path('research/results/T104')
TRANSCRIBE="""Transcribe the largest table on this page as JSON.
Return only JSON: {"headers": ["...", ...], "rows": [["row label", "cell", "cell", ...], ...]}
Preserve printed row labels and column headers exactly. Use one row per printed table row."""
PLAN="""Question: {q}
Table headers: {headers}
Row labels: {rows}
Return JSON: {{"column": "<exact header>", "row_a": "<exact row label>", "row_b": "<exact row label>", "op": "diff"|"ratio"}}"""
STOP=set("the a an of in on for to and or is are was were what which how many much total all value values".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+",str(s).lower()) if len(w)>1 and w not in STOP}
def main():
    rows=json.load(open(ROOT/'pubtables_cell_full.json'))[:8]
    print('questions',len(rows),flush=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    cache_path=ROOT/'vlm_table_cache.json'
    cache=json.load(open(cache_path)) if cache_path.exists() else {}
    def transcribe(doc,page):
        key=f'{doc}|{page}'
        if key in cache: return cache[key]
        path=PNG/doc/f'page_{page:04d}.png'
        if not path.exists(): return None
        img=resize(Image.open(path).convert('RGB'),1100)
        msg=p.apply_chat_template([{'role':'user','content':[{'type':'image','image':img},{'type':'text','text':TRANSCRIBE}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=p(text=[msg],images=[img],return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=m.generate(**inp,max_new_tokens=1500,do_sample=False)
        raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'\{.*\}',raw,re.S); parsed=None
        if mm:
            try: parsed=json.loads(mm.group(0))
            except Exception: parsed=None
        cache[key]=parsed; json.dump(cache,open(cache_path,'w'))
        return parsed
    out=[]
    for r in rows:
        pages=[p for p in r['pages'] if isinstance(p,int)]
        grids=[transcribe(r['doc_id'],pg) for pg in pages]
        grids=[g for g in grids if g and g.get('headers') and g.get('rows')]
        if not grids: out.append({**r,'value':None,'stage':'no_grid'}); continue
        headers=grids[0]['headers']
        allrows=[]
        for g in grids: allrows+=g['rows']
        row_labels=[str(x[0]) for x in allrows if x]
        msg=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':PLAN.format(q=r['question'],headers=json.dumps(headers,ensure_ascii=False),rows=json.dumps(row_labels[:80],ensure_ascii=False))}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=p(text=msg,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=m.generate(**inp,max_new_tokens=80,do_sample=False)
        raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'\{.*\}',raw,re.S); plan=None
        if mm:
            try: plan=json.loads(mm.group(0))
            except Exception: plan=None
        def col_idx(name):
            best=(0,None)
            for i,h in enumerate(headers):
                if name and (name.lower() in str(h).lower() or str(h).lower() in name.lower()):
                    sc=len(toks(name)&toks(h))
                    if sc>best[0]: best=(sc,i)
            return best[1]
        def row_idx(label):
            best=(0,None)
            for i,x in enumerate(allrows):
                if not x: continue
                sc=len(toks(label)&toks(x[0]))/max(1,len(toks(label)))
                if sc>best[0]: best=(sc,i)
            return best[1] if best[0]>=0.5 else None
        value=None
        if plan:
            ci=col_idx(str(plan.get('column',''))); ra=row_idx(str(plan.get('row_a',''))); rb=row_idx(str(plan.get('row_b','')))
            def numcell(i,j):
                try:
                    s=str(allrows[i][j]).replace(',','').strip()
                    return float(re.search(r'-?\d+(?:\.\d+)?',s).group(0))
                except Exception: return None
            if ci is not None and ra is not None and rb is not None:
                a=numcell(ra,ci); b=numcell(rb,ci)
                if a is not None and b is not None:
                    value=(a/b if b else None) if plan.get('op')=='ratio' else a-b
        out.append({**r,'value':value,'stage':'vlm_grid','plan':plan,'headers':headers})
        print(r['qid'],'->',value,'gold',r['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_vlm_cell8_full.json','w'),indent=1,ensure_ascii=False)
if __name__=='__main__': main()
