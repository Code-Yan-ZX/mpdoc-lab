"""Unmodified official evaluator; versioned execution-failure zero overlay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from openai.types.chat import ChatCompletion
from src.t020.common import *
from src.t020.io import call
from src.t018.study import valid
from evaluation.evaluate_responses import evaluate_response,process_item,load_ground_truth

def wrapper(label):
 class W:
  def create(self,**kwargs):
   assert kwargs['model']=='gpt-6-luna' and kwargs['max_tokens']==512 and kwargs['temperature']==0
   r=call(label,kwargs,'judge','https://llm-api.net/v1',Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key').read_text().strip())
   if not r['success']:raise RuntimeError('Judge transport failed; preserved in ledger')
   return ChatCompletion.model_validate(r['response'])
 return W()

def probes():
 dest=OUT/'judge_probes.json'
 if dest.exists():assert read(dest)['passed']==9;return
 rows=[]
 for q,g,w in [('Which city is the capital of France?','Paris','London'),('What is 2 plus 3?','5','17'),('What color is explicitly stated in the phrase red apple?','red','blue')]:
  for p,e in [(g,1),('',0),(w,0)]:
   r=evaluate_response(wrapper(f'probe:{len(rows)}'),'gpt-6-luna',p,g,q,512,0.)
   rows.append(dict(predicted_answer=p,expected=e,**r))
 write(dest,dict(passed=sum(r['score']==r['expected'] and valid(r) for r in rows),total=9,results=rows,evaluator_sha256=sha(ROOT/'evaluation/evaluate_responses.py')))
 assert read(dest)['passed']==9

def score(source,workers):
 assert read(OUT/'judge_probes.json')['passed']==9
 assert read(OUT/'reader_freeze.json')['files']['evaluation/evaluate_responses.py']==sha(ROOT/'evaluation/evaluate_responses.py')
 cohort={r['sample_id']:r for r in read(OUT/'cohort.jsonl')};path=OUT/'scores.jsonl'
 prior=read(path) if path.exists() else [];done={(r['sample_id'],r['arm']) for r in prior}
 rows=read(OUT/source);jobs=[r for r in rows if (r['sample_id'],r['arm']) not in done]
 assert count('judge')+len(jobs)<=500
 exact,dq=load_ground_truth(str(ROOT/'data/MMLongBench/samples.json'))
 def work(r):
  inp=cohort[r['sample_id']]['input'];item=dict(input=inp,final_answer=r['final_answer'])
  for attempt in range(2):
   s=process_item(item,wrapper(f'score:{r["sample_id"]}:{r["arm"]}:{attempt}'),'gpt-6-luna',exact,dq,512,0.,True)
   assert s and s['ground_truth']==inp['answer'] and str(s['predicted_answer'] or '')==r['final_answer']
   meta=dict(sample_id=r['sample_id'],arm=r['arm'],judge_model='gpt-6-luna',judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,generation_request_id=r['request_id'],execution_failure=r['execution_failure'],answer_type=r['answer_type'],raw_judge_score=s['score'],score=0 if r['execution_failure'] else (s['score'] if valid(s) else None),unresolved_judge=not valid(s),overlay_version='execution_zero_v1',raw_result=s,attempt=attempt)
   append(OUT/'score_attempts.jsonl',meta)
   if valid(s):break
  append(path,meta)
  return meta
 with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(work,jobs))
 print('total scores',len(read(path)),'judge physical',count('judge'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['probes','score']);p.add_argument('--source',default='stage1.jsonl');p.add_argument('--model',choices=['gpt-6-luna'],required=True);p.add_argument('--add_notanswerable',action='store_true',required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args()
 probes() if a.action=='probes' else score(a.source,a.workers)
