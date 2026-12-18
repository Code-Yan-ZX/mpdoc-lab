"""Full-document text QA baseline (text-only LLM, 28k-token budget)."""
import json,sys
from pathlib import Path
import torch
ROOT=Path('research/results/T104')
MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
PROMPT="""Below is the full text of a document (page markers included).
Document:
{text}

Question: {q}
Expected answer format: {fmt}
Answer using only the document. Be concise.
Return only JSON: {{"answer": <answer in the expected format>}}"""

def main():
    sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
    cap={'lookup':16,'count':16,'enumerate':8}; seen={k:0 for k in cap}; sel=[]
    for s in sample:
        if s['split']!='dev' or s['task'] not in cap: continue
        if seen[s['task']]<cap[s['task']]: sel.append(s); seen[s['task']]+=1
    text={}
    for l in open(ROOT/'page_text.jsonl'):
        r=json.loads(l); text.setdefault(r['doc_id'],{})[r['page']]=r['text']
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    out=ROOT/'fulltext_qa.jsonl'; done=set()
    if out.exists(): done={json.loads(l)['key'] for l in out.open()}
    import re
    with out.open('a') as f:
        for s in sel:
            key=f"{s['doc_id']}|{s['question']}|fulltext"
            if key in done: continue
            doc='\n'.join(f'[page {i}]\n{text[s["doc_id"]][i]}' for i in sorted(text[s['doc_id']]))
            ids=p.tokenizer(doc,add_special_tokens=False).input_ids
            trunc=False
            if len(ids)>14000:
                doc=p.tokenizer.decode(ids[:14000]); trunc=True
            prompt=PROMPT.format(text=doc,q=s['question'],fmt=s['fmt'])
            msg=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt}]}],
                                      tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inp=p(text=msg,return_tensors='pt').to('cuda:0')
            with torch.no_grad(): o=m.generate(**inp,max_new_tokens=60,do_sample=False)
            raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
            mm=re.search(r'\{.*\}',raw,re.S); par=None
            if mm:
                try: par=json.loads(mm.group(0))
                except Exception: par=None
            rec={'key':key,'doc_id':s['doc_id'],'question':s['question'],'task':s['task'],'fmt':s['fmt'],'gold':s['gold'],'truncated':trunc,'tokens':min(len(ids),14000),'raw':raw,'parsed':par}
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
            print(s['task'],trunc,(par or {}).get('answer'),flush=True)

if __name__=='__main__': main()
