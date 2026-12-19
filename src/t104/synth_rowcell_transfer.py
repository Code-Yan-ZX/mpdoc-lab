"""Zero-shot transfer of the synthetic row-cell selector to natural gold-cell questions."""
import json,re,sys
from pathlib import Path
import torch
ROOT=Path('research/results/T104'); BASE='/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct'; ADAPTER=ROOT/'synth_rowcell_lora'
ANN=Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl')
def prompt(q,columns,labels):
    return (f"Question: {q}\nColumns: {json.dumps(columns,ensure_ascii=False)}\n"
            f"Row labels: {json.dumps(labels,ensure_ascii=False)}\n"
            "Select the two rows and the column the question compares. Return only JSON "
            '{"row_a": "<label>", "row_b": "<label>", "column": "<column>", "op": "diff"|"ratio"}')
def main():
    ann={}
    for line in open(ANN):
        d=json.loads(line); ann[d['qid']]=d['annotation']
    rows=json.load(open(ROOT/'pubtables_cell_full.json'))
    from transformers import AutoProcessor,AutoModelForImageTextToText
    from peft import PeftModel
    proc=AutoProcessor.from_pretrained(ADAPTER)
    base=AutoModelForImageTextToText.from_pretrained(BASE,torch_dtype=torch.bfloat16,device_map='cuda:0')
    model=PeftModel.from_pretrained(base,ADAPTER); model.eval()
    def det(v,g):
        if v is None: return False
        try: g=float(str(g).replace(',',''))
        except: return False
        return abs(v-g)<=max(1e-6,1e-4*abs(g))
    ok=n=0; out=[]
    for r in rows:
        a=ann.get(r['qid'])
        if not a: continue
        cells=a.get('cell_values') or []
        columns=list(dict.fromkeys(str(c.get('column_header')) for c in cells if c.get('column_header')))
        labels=list(dict.fromkeys(str(c.get('row_label')) for c in cells if c.get('row_label')))
        grid={}
        for c in cells:
            try: v=float(str(c.get('value')).replace(',','').strip())
            except Exception: continue
            grid[(str(c.get('row_label','')).strip(),str(c.get('column_header','')).strip())]=v
        text=proc.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt(r['question'],columns,labels[:60])}]}],tokenize=False,add_generation_prompt=True)
        inp=proc(text=text,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=model.generate(**inp,max_new_tokens=60,do_sample=False)
        raw=proc.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'\{.*\}',raw,re.S); pred=None
        if mm:
            try: pred=json.loads(mm.group(0))
            except Exception: pred=None
        value=None
        if pred:
            ra=str(pred.get('row_a','')).strip(); rb=str(pred.get('row_b','')).strip(); col=str(pred.get('column','')).strip(); op=pred.get('op')
            a1=grid.get((ra,col)); b1=grid.get((rb,col))
            if a1 is not None and b1 is not None:
                value=(a1/b1 if b1 else None) if op=='ratio' else a1-b1
        good=det(value,r['answer']); ok+=good; n+=1
        out.append({'qid':r['qid'],'value':value,'gold':r['answer'],'pred':pred,'correct':good})
        print(r['qid'],'->',value,'gold',r['answer'],good,flush=True)
    json.dump(out,open(ROOT/'synth_rowcell_transfer.json','w'),indent=1,ensure_ascii=False)
    print('transfer',ok,'/',n,round(ok/n,3))
if __name__=='__main__': main()
