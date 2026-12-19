"""Zero-shot 9B baseline on the same learned-grounding test prompts."""
import json,re,sys
import torch
ROOT='research/results/T104'; MODEL='/home/yzx/doct/artifacts/models/Qwen3.5-9B'
def prompt(r):
    cands='\n'.join(f'{i}: {c}' for i,c in enumerate(r['candidates']))
    return (f"Question: {r['question']}\n\nCandidates:\n{cands}\n\n"
            "Which candidate states the requested line item? Return only JSON {\"index\": <number>}.")
def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    ok=n=0; out=[]
    for r in (json.loads(l) for l in open(ROOT+'/learn_ground_test.jsonl')):
        text=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt(r)}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inp=p(text=text,return_tensors='pt').to('cuda:0')
        with torch.no_grad(): o=m.generate(**inp,max_new_tokens=16,do_sample=False)
        raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
        mm=re.search(r'"index"\s*:\s*(\d+)',raw); pred=int(mm.group(1)) if mm else None
        good=pred==r['target']; ok+=good; n+=1
        out.append({'doc_id':r['doc_id'],'question':r['question'],'target':r['target'],'pred':pred,'correct':good})
    json.dump(out,open(ROOT+'/learn_ground_llm_eval.json','w'),indent=1)
    print('9B zero-shot',ok,'/',n,round(ok/n,4))
if __name__=='__main__': main()
