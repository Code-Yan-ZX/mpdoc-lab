import json,sys
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0,'.')
from src.t104.clec import ANSWER
ROOT=Path('research/results/T104'); PNG=Path('/home/yzx/doct/artifacts/pagecache/dpi150')
MODEL='/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct'

def resize(img,max_w):
    w,h=img.size
    return img if w<=max_w else img.resize((max_w,round(h*max_w/w)),Image.LANCZOS)

def main():
    sample=[json.loads(l) for l in open(ROOT/'phase1_sample.jsonl')]
    sel=[s for s in sample if s['split']=='dev' and s['task']=='lookup'][:16]
    base=[r for r in map(json.loads,open(ROOT/'answer_top12.jsonl')) if r['k']==2]
    rk={(r['doc_id'],r['question']):r['pages'] for r in base}
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    p=AutoProcessor.from_pretrained(MODEL)
    out=ROOT/'res_test.jsonl'; done=set()
    if out.exists(): done={json.loads(l)['key'] for l in out.open()}
    with out.open('a') as f:
        for s in sel:
            k=(s['doc_id'],s['question'])
            if k not in rk: continue
            pages=rk[k]
            for maxw in [1280,1500]:
                key=f"{s['doc_id']}|{s['question']}|{maxw}"
                if key in done: continue
                stem=s['doc_id'][:-4]
                imgs=[resize(Image.open(PNG/stem/f"page_{x:04d}.png").convert('RGB'),maxw) for x in pages]
                content=[{'type':'image','image':i} for i in imgs]+[{'type':'text','text':ANSWER.format(k=len(imgs),q=s['question'],fmt=s['fmt'])}]
                text=p.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                inp=p(text=[text],images=imgs,return_tensors='pt').to('cuda:0')
                with torch.no_grad(): o=m.generate(**inp,max_new_tokens=80,do_sample=False)
                raw=p.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
                import re
                mm=re.search(r'\{.*\}',raw,re.S); par=None
                if mm:
                    try: par=json.loads(mm.group(0))
                    except Exception: par=None
                rec={'key':key,'doc_id':s['doc_id'],'question':s['question'],'task':s['task'],'fmt':s['fmt'],'gold':s['gold'],'pages':pages,'maxw':maxw,'raw':raw,'parsed':par}
                f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
                print(maxw,(par or {}).get('answer'),flush=True)
if __name__=='__main__': main()
