"""Compare scope-classifier prompts on the 40 sum questions."""
import json,re,sys
import torch
ROOT='research/results/T104'; MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
A="""A question asks for a statistic (sum, total, average, count) over a table column.
Does it refer to ALL values in that column, or only to a FILTERED SUBSET of rows?
Return "all" for "total of all values under X" or "sum of every value in the X column".
Return "subset" for "total of X for the entries whose Y is Z", "published in 2012",
"among ...", "with ...", "that are ...", "below/above ...".
Question: {q}
Return only JSON: {{"scope": "all"|"subset"}}"""
B="""A question asks for a statistic (sum, total, average, count) over a table column.
Decide whether it covers ALL rows of that column or only a SUBSET.
A SUBSET is present when the question restricts rows by:
- a property or condition ("whose", "with", "that are", "published in", "below/above", "at least");
- specific named groups/entries ("for the groups X, Y", "across the sections", "of the articles from ...");
- another column's value.
If ANY restriction is present, answer "subset". Otherwise answer "all".
Question: {q}
Return only JSON: {{"scope": "all"|"subset", "restriction": "<phrase or empty>"}}"""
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
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    out=[]
    for x in sel:
        rec={'qid':x['qid'],'question':x['question']}
        for name,tmpl in [('A',A),('B',B)]:
            text=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':tmpl.format(q=x['question'])}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inp=p(text=text,return_tensors='pt').to('cuda:0')
            with torch.no_grad(): o=m.generate(**inp,max_new_tokens=40,do_sample=False)
            raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
            mm=re.search(r'"scope"\s*:\s*"([a-z]+)"',raw)
            rec[name]=mm.group(1) if mm else None; rec[name+'_raw']=raw.strip()
        out.append(rec)
        print(rec['qid'],'A',rec['A'],'B',rec['B'],'|',x['question'][:80],flush=True)
    json.dump(out,open(ROOT+'/scope_test.json','w'),indent=1)
if __name__=='__main__': main()
