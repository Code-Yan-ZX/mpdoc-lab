"""Original evaluator, fixed gpt-6-luna, precise identity/text/prompt reuse."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from openai.types.chat import ChatCompletion
from src.t019.common import *
from src.t019.io import call
from src.t018.study import valid
from evaluation.evaluate_responses import evaluate_response,process_item,load_ground_truth
MODEL_NAME='gpt-6-luna'

def wrapper(label):
    class Wrapper:
        def create(self,**kwargs):
            assert kwargs['model']==MODEL_NAME and kwargs['max_tokens']==512 and kwargs['temperature']==0
            result=call(label,kwargs,'judge','https://llm-api.net/v1',Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key').read_text().strip())
            if not result['success']:raise RuntimeError('Judge transport failed; see safe journal')
            return ChatCompletion.model_validate(result['response'])
    return Wrapper()

def probes():
    path=OUT/'judge_probes.json'
    if path.exists():assert read(path)['passed']==9;return
    examples=[('Which city is the capital of France?','Paris','London'),('What is 2 plus 3?','5','17'),('What color is explicitly stated in the phrase red apple?','red','blue')]
    rows=[]
    for q,g,w in examples:
        for p,e in [(g,1),('',0),(w,0)]:
            for attempt in range(2):
                result=evaluate_response(wrapper(f'probe:{len(rows)}:{attempt}'),MODEL_NAME,p,g,q,512,0.)
                if valid(result):break
            rows.append(dict(question=q,ground_truth=g,predicted_answer=p,expected=e,**result))
    passed=sum(valid(r) and r['score']==r['expected'] for r in rows)
    write(path,dict(passed=passed,total=9,results=rows,model=MODEL_NAME,evaluator_sha256=sha(ROOT/'evaluation/evaluate_responses.py')))
    assert passed==9,'Judge probes failed'

def fingerprint(sid,item,pred):
    inp=item.get('input',item)
    return digest([sid,inp['doc_id'],inp['question'],sorted(set(inp['evidence_pages'])),inp.get('answer',item.get('ground_truth')),str(pred or '')])

def score(mode,workers):
    assert read(OUT/'judge_probes.json')['passed']==9
    frozen=read(OUT/'experiment_freeze.json')
    assert frozen['file_sha256']['evaluation/evaluate_responses.py']==sha(ROOT/'evaluation/evaluate_responses.py')
    assert len(read(OUT/'generated.jsonl'))==320
    generated=read(OUT/'generated.jsonl')
    # T018's source protocol/evaluator was verified in audit; current results additionally same model/prompt/max/NA.
    paths=sorted((ROOT/'research/results/T018/scores').glob('*.jsonl'))+sorted((ROOT/'research/results/T018/ablation/scores').glob('*.jsonl'))+sorted((OUT/'scores').glob('*.jsonl'))
    cache={}
    for p in paths:
        h=sha(p)
        for i,r in enumerate(read(p)):
            if not valid(r) or r.get('judge_model')!=MODEL_NAME or 'sample_id' not in r:continue
            k=fingerprint(r['sample_id'],r,r['predicted_answer']);cache.setdefault(k,[]).append((str(p.relative_to(ROOT)),i,h,r))
    path=OUT/f'scores/{mode}.jsonl';path.parent.mkdir(exist_ok=True)
    prior=read(path) if path.exists() else [];done={(r['sample_id'],r['arm']) for r in prior};assert len(done)==len(prior)
    exact,dq=load_ground_truth(str(ROOT/'data/MMLongBench/samples.json'))
    jobs=[r for r in generated if (r['sample_id'],r['arm']) not in done]
    assert count('judge')+len(jobs)<=700,'Insufficient budget for complete score column'
    def work(row):
        value=row['final_answer'] if mode=='original' else row['corrected_answer']
        text=str(value or '')
        key=fingerprint(row['sample_id'],row,value);sources=cache.get(key,[])
        meta=dict(sample_id=row['sample_id'],arm=row['arm'],mode=mode,doc_id=row['input']['doc_id'],question=row['input']['question'],ground_truth=row['input']['answer'],evidence_pages=row['input']['evidence_pages'],predicted_answer=value or '',judge_text=text,judge_model=MODEL_NAME,judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,source_generation_request_id=row['request_id'])
        scores={r[3]['score'] for r in sources}
        if len(scores)==1:
            p,i,h,s=sources[0]
            result=dict(s,**meta,reused_from=dict(path=p,row_index=i,sha256=h),new_judge_requests=0)
        else:
            item=dict(input=row['input'],final_answer=value,error=row.get('error'))
            for attempt in range(2):
                label=f'{mode}:{row["sample_id"]}:{row["arm"]}:{attempt}'
                s=process_item(item,wrapper(label),MODEL_NAME,exact,dq,512,0.,True)
                assert s is not None
                assert s.get('ground_truth')==row['input']['answer'],'GT resolution differs from frozen identity'
                assert str(s.get('predicted_answer') or '')==text,'Actual judge text differs from extraction'
                result=dict(s,**meta,new_judge_requests=attempt+1,conflicting_cache_labels=sorted(scores) if len(scores)>1 else [])
                append(OUT/'score_attempts.jsonl',result)
                if valid(result):break
        assert result['ground_truth']==row['input']['answer']
        with LOCK:append(path,result)
        return result
    # Sequential arm stages allow exact same-text reuse across four arms, no race/best-of.
    for arm in ['A','B','C','D']:
        current=[r for r in jobs if r['arm']==arm]
        with ThreadPoolExecutor(max_workers=workers) as pool:results=list(pool.map(work,current))
        for r in results:
            if valid(r):cache.setdefault(fingerprint(r['sample_id'],r,r['predicted_answer']),[]).append((str(path.relative_to(ROOT)),None,None,r))
        # Immutable arm snapshot: appending later arms must not invalidate reuse provenance.
        snapshot=OUT/f'score_cache/{mode}_{arm}.jsonl'
        write(snapshot,read(path))
        h=sha(snapshot)
        for i,r in enumerate(read(snapshot)):
            if valid(r):
                k=fingerprint(r['sample_id'],r,r['predicted_answer'])
                cache[k]=[s for s in cache.get(k,[]) if s[1] is not None]+[(str(snapshot.relative_to(ROOT)),i,h,r)]
        print(json.dumps(dict(event='scored',mode=mode,arm=arm,rows=len(read(path)),judge_requests=count('judge'))),flush=True)
    assert len(read(path))==320
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['probes','original','corrected']);p.add_argument('--model',choices=[MODEL_NAME],required=True);p.add_argument('--add_notanswerable',action='store_true',required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args()
    if a.action=='probes':probes()
    else:score(a.action,a.workers)
