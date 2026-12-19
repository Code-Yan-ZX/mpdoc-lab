"""Row-cell obligations over gold annotated table cells (parsing isolated)."""
import json,re,sys
from pathlib import Path
import torch
ROOT=Path('research/results/T104')
ANN=Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl')
MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
PLAN="""Question: {q}
Column headers: {headers}
Row labels: {rows}
Return JSON: {{"column": "<exact header>", "row_a": "<exact row label>", "row_b": "<exact row label>", "op": "diff"|"ratio"}}"""
STOP=set("the a an of in on for to and or is are was were what which how many much total all value values".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+",str(s).lower()) if len(w)>1 and w not in STOP}
def main():
    ann={}
    for line in open(ANN):
        d=json.loads(line); ann[d['qid']]=d['annotation']
    rows=json.load(open(ROOT/'pubtables_cell_full.json'))
    print('questions',len(rows),flush=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    out=[]
    for r in rows:
        a=ann.get(r['qid'])
        if not a: out.append({**r,'value':None,'stage':'no_ann'}); continue
        cells=a.get('cell_values') or []
        headers=list(dict.fromkeys(str(c.get('column_header')) for c in cells if c.get('column_header')))
        labels=list(dict.fromkeys(str(c.get('row_label')) for c in cells if c.get('row_label')))
        # gold values: numeric cells keyed by (row_label, column_header)
        grid={}
        for c in cells:
            v=c.get('value'); rl=str(c.get('row_label','')); ch=str(c.get('column_header',''))
            try: fv=float(str(v).replace(',','').strip())
            except Exception: continue
            grid[(rl.lower().strip(),ch.lower().strip())]=fv
        text=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':PLAN.format(q=r['question'],headers=json.dumps(headers,ensure_ascii=False),rows=json.dumps(labels[:80],ensure_ascii=False))}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=p(text=text,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=m.generate(**inp,max_new_tokens=80,do_sample=False)
        raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'\{.*\}',raw,re.S); plan=None
        if mm:
            try: plan=json.loads(mm.group(0))
            except Exception: plan=None
        value=None
        if plan:
            def match(name, choices):
                tt=toks(name); best=(0.0,None)
                for c in choices:
                    nt=toks(c); ov=len(tt&nt)/max(1,len(tt)) if tt else 0
                    if ov>best[0]: best=(ov,c)
                return best[1] if best[0]>=0.5 else None
            col=match(plan.get('column',''), headers)
            ra=match(plan.get('row_a',''), labels); rb=match(plan.get('row_b',''), labels)
            if col and ra and rb:
                a1=grid.get((ra.lower().strip(),col.lower().strip())); b1=grid.get((rb.lower().strip(),col.lower().strip()))
                if a1 is not None and b1 is not None:
                    value=(a1/b1 if b1 else None) if plan.get('op')=='ratio' else a1-b1
        out.append({**r,'value':value,'stage':'gold_grid','plan':plan})
        print(r['qid'],'->',value,'gold',r['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_gold_cell_fuzzy.json','w'),indent=1,ensure_ascii=False)
if __name__=='__main__': main()
