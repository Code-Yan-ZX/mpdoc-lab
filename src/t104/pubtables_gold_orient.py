"""Gold-cell row-cell operations with explicit orientation/role resolution."""
import json,re,sys
from pathlib import Path
import torch
ROOT=Path('research/results/T104')
ANN=Path('/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl')
MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
PLAN="""Question: {q}
Column headers: {headers}
Row labels: {rows}
The question compares two entities (studies, cases, groups, variables).
Decide whether those entities are arranged as ROWS or COLUMNS in this table, name the two
entity labels, and name the attribute (the header/row label whose values are compared).
Return JSON: {{"entity_axis": "row"|"col", "entity_a": "<label>", "entity_b": "<label>",
"attribute": "<label>", "op": "diff"|"ratio"}}"""
def main():
    ann={}
    for line in open(ANN):
        d=json.loads(line); ann[d['qid']]=d['annotation']
    rows=json.load(open(ROOT/'pubtables_cell_full.json'))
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
        grid={}
        for c in cells:
            try: fv=float(str(c.get('value')).replace(',','').strip())
            except Exception: continue
            grid[(str(c.get('row_label','')).lower().strip(),str(c.get('column_header','')).lower().strip())]=fv
        msg=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':PLAN.format(q=r['question'],headers=json.dumps(headers,ensure_ascii=False),rows=json.dumps(labels[:80],ensure_ascii=False))}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=p(text=msg,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=m.generate(**inp,max_new_tokens=100,do_sample=False)
        raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'\{.*\}',raw,re.S); plan=None
        if mm:
            try: plan=json.loads(mm.group(0))
            except Exception: plan=None
        value=None
        if plan:
            axis=plan.get('entity_axis'); ea=str(plan.get('entity_a','')).lower().strip(); eb=str(plan.get('entity_b','')).lower().strip(); att=str(plan.get('attribute','')).lower().strip()
            if axis=='row':
                a1=grid.get((ea,att)); b1=grid.get((eb,att))
            else:
                a1=grid.get((att,ea)); b1=grid.get((att,eb))
            if a1 is not None and b1 is not None:
                value=(a1/b1 if b1 else None) if plan.get('op')=='ratio' else a1-b1
        out.append({**r,'value':value,'stage':'gold_orient','plan':plan})
        print(r['qid'],'axis',plan.get('entity_axis') if plan else None,'->',value,'gold',r['answer'],flush=True)
    json.dump(out,open(ROOT/'pubtables_gold_orient.json','w'),indent=1,ensure_ascii=False)
if __name__=='__main__': main()
