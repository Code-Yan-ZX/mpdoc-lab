"""Second repair pass: fix undefined operand names / failed formulas."""
import json,re,sys
from pathlib import Path
import torch
ROOT=Path('research/results/T104'); MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
sys.path.insert(0,'.')
from src.t104.fin_repair import execute, page_for, candidates, infer_year
from src.t104.fin_compiler import PROMPT
REPAIR2="""The program below failed to produce a value for this question.
Question: {q}
Program: {schema}
Failure: the formula references names that are not defined, or an operand was not found.
Available line items by statement:
{candidates}
Rewrite the program. The formula must use ONLY the exact operand names you define, each
mapped to an exact line item from the lists. year_offset 0 is the question's fiscal year.
Return only the JSON schema."""
def main():
    rows=[json.loads(l) for l in open(ROOT/'fin_repair.jsonl')]
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    out=[]
    for r in rows:
        if r['value'] is not None:
            out.append(r); continue
        doc,q,schema=r['doc_id'],r['question'],r.get('schema') or {}
        year=infer_year(q); cand={}
        for stmt in {o.get('statement') for o in schema.get('operands',[])}:
            pg=page_for(doc,stmt,year)
            if pg: cand[stmt]=candidates(doc,pg)
        prompt=REPAIR2.format(q=q,schema=json.dumps(schema,ensure_ascii=False),candidates=json.dumps(cand,ensure_ascii=False))
        text=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=p(text=text,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=m.generate(**inp,max_new_tokens=260,do_sample=False)
        raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'\{.*\}',raw,re.S); rep=None
        if mm:
            try: rep=json.loads(mm.group(0))
            except Exception: rep=None
        if rep:
            val,detail,missing=execute(doc,q,rep)
            r=dict(r); r.update({'schema':rep,'detail':detail,'missing':missing,'value':val,'stage':'repaired2','raw2':raw})
        out.append(r)
        print(q[:45],r.get('value'),flush=True)
    (ROOT/'fin_repair2.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__': main()
