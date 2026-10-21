import argparse,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from src.t020.common import *
from src.t020.reader import generate,CONFIG,extract,payload,public_row

def smoke():
 import httpx
 with httpx.Client(trust_env=False,timeout=5) as client:
  ready=client.get('http://127.0.0.1:8043/health');assert ready.status_code==200,'Service must be ready before generation'
 checks=[]
 for raw,answer in [('<scratchpad>x<answer>bad</answer></scratchpad><answer>good</answer>','good'),('<scratchpad>x</think><answer>good</answer>','good'),('<scratchpad>x<answer>bad</answer>',''),('<query_update>x</query_update><notes>y</notes>',''),('<answer>cut',''),('<answer>complete</answer>','complete'),('', ''),('<query_update>find <answer>example</answer></query_update>',''),('<THINK><answer>analysis only</answer></THINK>','')]:
  out=extract(raw);assert out['final_answer']==answer;checks.append(dict(raw=raw,expected=answer,result=out))
 write(OUT/'parser_checks.json',checks)
 rows=read(OUT/'smoke_cohort.jsonl');dest=OUT/'smoke_reader_v4.jsonl';done=read(dest) if dest.exists() else []
 for row in rows:
  if any(r['sample_id']==row['sample_id'] for r in done):continue
  r=generate(row,'smoke',row['initial_pages'],'smoke_v4');append(dest,r);done.append(r)
  print(row['sample_id'],r['execution_failure'],r['usage'],r['seconds'],flush=True)
 # Actual 13-image capacity check; same question, first13 physical pages, excluded from formal.
 row=rows[0]
 if row['page_count']>=13:
  path=OUT/'capacity_v4.json'
  if not path.exists():write(path,generate(row,'smoke',list(range(1,14)),'capacity_v4'))
  assert not read(path)['execution_failure'],'13-page terminal contract must pass'
 assert not any(r['execution_failure'] for r in done),'Repair interface before formal; preserve smoke version'
 freeze=dict(reader=CONFIG,smoke_sha256=sha(dest),files={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/t020/reader.py',ROOT/'src/t020/io.py',ROOT/'src/t020/common.py',ROOT/'prompts/doc_qa_prompt.txt',ROOT/'evaluation/evaluate_responses.py',ROOT/'research/protocols/T020_evidence_diagnostic.md',OUT/'cohort.jsonl',ROOT/'src/t020/run.py',OUT/'model_inventory.json',ROOT/'research/protocols/T020_interface_repair.md']},unix=time.time())
 write(OUT/'reader_freeze.json',freeze)
 mean=sum(r['seconds'] for r in done)/len(done)
 write(OUT/'resource_estimate.json',dict(generation_request_upper_plan=600,judge_upper_plan=400,estimated_reader_serial_seconds=400*mean*1.5,concurrency=4,estimated_wall_seconds=400*mean*1.5/4+2400,gpu_hard_limit=14400,smoke_mean_seconds=mean,formal_scores_used=False))

def stage1(arms,workers):
 frozen=read(OUT/'reader_freeze.json')
 for p,h in frozen['files'].items():assert sha(ROOT/p)==h,p
 cohort=read(OUT/'cohort.jsonl');oracle={r['sample_id']:r for r in read(OUT/'oracle.jsonl')} if 'O' in arms else {}
 if 'O' in arms:assert sha(OUT/'oracle.jsonl')==read(OUT/'oracle_freeze.json')['sha256']
 path=OUT/'stage1.jsonl';done=read(path) if path.exists() else [];keys={(r['sample_id'],r['arm']) for r in done}
 jobs=[]
 for r in cohort:
  for arm in arms:
   if (r['sample_id'],arm) in keys or (arm!='A' and r['group']=='NA'):continue
   pages=r['initial_pages'] if arm!='O' else sorted(set(r['initial_pages']+oracle[r['sample_id']]['oracle_pages']))
   assert len(pages)<=13 and len(set(pages)-set(r['initial_pages']))<=4
   jobs.append((r,arm,pages))
 with ThreadPoolExecutor(max_workers=workers) as pool:
  fs=[pool.submit(generate,r,a,p) for r,a,p in jobs]
  for f in as_completed(fs):
   v=f.result();append(path,v);print(v['sample_id'],v['arm'],'fail',v['execution_failure'],'seconds',round(v['seconds'],1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','stage1']);p.add_argument('--arms',nargs='+',default=['A','R','O']);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 smoke() if a.action=='smoke' else stage1(a.arms,a.workers)
