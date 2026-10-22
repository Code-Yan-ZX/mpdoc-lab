from __future__ import annotations
import json,os,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/home/yzx/doct/mpdoc-lab')
sys.path.insert(0,str(ROOT))
from src.t028.grade import ARMS,read_rows,planned_keys
OUT=ROOT/'research/results/T028'; LOGS=OUT/'logs'; LOGS.mkdir(parents=True,exist_ok=True)
PLAN=json.loads((OUT/'plan.json').read_text()); CASES={r['sample_id']:r for r in PLAN['cases']}
EXPECTED=planned_keys(CASES); SMOKE=set(PLAN['smoke_ids']); PROGRESS=OUT/'grading_watch_progress.json'
INVOKES=LOGS/'grade_invocations.jsonl'; STAGES=LOGS/'grade_stages.jsonl'
PYTHON='/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
START=time.time()
def append(path,obj):
 with path.open('a') as f: f.write(json.dumps(obj,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
def status(state,**kw):
 obj=dict(state=state,utc=datetime.now(timezone.utc).isoformat(),watcher_pid=os.getpid(),elapsed_seconds=time.time()-START,**kw)
 PROGRESS.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(obj,ensure_ascii=False),flush=True)
def snapshot():
 results={}
 for replica in (1,2):
  for arm in ARMS:
   p=OUT/'arms'/f'r{replica}'/arm/'results.jsonl'
   for r in read_rows(p):
    k=(r['sample_id'],r['replica'],r['arm'])
    if k in results: raise ValueError('duplicate generation result')
    results[k]=r
 scores=read_rows(OUT/'judgments.jsonl')
 keys={}
 for row in scores:
  k=(row['sample_id'],row['replica'],row['arm'])
  if k in keys: raise ValueError('duplicate judgment row')
  keys[k]=row
 return results,keys
def invoke(stage,mode,ids,replicas=None):
 cmd=[PYTHON,'-m','src.t028.grade',mode,'--workers','4','--sample-ids',*ids]
 if replicas: cmd+=['--replicas',*[str(r) for r in replicas]]
 log=LOGS/(stage+'_'+mode+'.log')
 start=dict(event='start',stage=stage,mode=mode,command=cmd,log_path=str(log),unix=time.time(),parent_pid=os.getpid())
 with log.open('a') as f:
  p=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  start['pid']=p.pid; append(INVOKES,start)
  code=p.wait()
 append(INVOKES,dict(event='end',stage=stage,mode=mode,pid=p.pid,exit_code=code,unix=time.time()))
 if code:
  text=log.read_text()
  if mode=='check' and 'JSONL append in flight' in text: return False
  raise RuntimeError(f'{stage} {mode} failed; inspect {log}; no automatic judge retry')
 return True
def grade_batch(stage,ids,replicas=None):
 while not invoke(stage,'check',ids,replicas): time.sleep(1)
 if not invoke(stage,'grade',ids,replicas): raise RuntimeError('unreachable')
 results,scores=snapshot()
 bad=[list(k) for k,r in scores.items() if r.get('unresolved_judge') or r.get('score') not in (0,1)]
 if bad: raise RuntimeError('Unresolved judge outcome; no automatic retry: '+json.dumps(bad))
 append(STAGES,dict(event='stage_completed',stage=stage,case_ids=ids,replicas=replicas,score_rows=len(scores),unix=time.time()))
 return results,scores
try:
 status('watching_smoke',smoke_ids=sorted(SMOKE),planned_logical_results=len(EXPECTED))
 while True:
  try: results,scores=snapshot()
  except RuntimeError as exc:
   if 'JSONL append in flight' in str(exc): time.sleep(1);continue
   raise
  smoke_keys={(s,1,a) for s in SMOKE for a in ARMS}
  if smoke_keys<=results.keys(): break
  if time.time()-START>7500: raise RuntimeError('Generation wait limit reached; no restart or expansion')
  time.sleep(5)
 if not smoke_keys<=scores.keys(): results,scores=grade_batch('smoke16',sorted(SMOKE),[1])
 status('smoke_graded',smoke_score_rows=len(smoke_keys),available_generation_rows=len(results),saved_score_rows=len(scores))
 batch=0
 while True:
  try: results,scores=snapshot()
  except RuntimeError as exc:
   if 'JSONL append in flight' in str(exc): time.sleep(1);continue
   raise
  unknown=[list(k) for k,r in scores.items() if r.get('unresolved_judge') or r.get('score') not in (0,1)]
  if unknown: raise RuntimeError('Unknown/failed judge outcomes require explicit inspection: '+json.dumps(unknown))
  if EXPECTED<=scores.keys(): break
  ready=[]
  for sid,c in CASES.items():
   keys={(sid,r,a) for r in c['replicas'] for a in ARMS}
   if keys<=results.keys() and not keys<=scores.keys(): ready.append(sid)
  if ready:
   batch+=1;results,scores=grade_batch(f'complete_cases_{batch:03d}',ready)
   status('grading_complete_cases',batch=batch,batch_ids=ready,available_generation_rows=len(results),saved_score_rows=len(scores))
  else:
   if time.time()-START>7500: raise RuntimeError('Generation wait limit reached; no restart or expansion')
   time.sleep(5)
 status('all_judged',saved_score_rows=len(scores),resolved_score_rows=sum(r.get('score') in (0,1) and not r.get('unresolved_judge') for r in scores.values()))
 command=[PYTHON,'-m','src.t028.analyze']
 with (LOGS/'analyze_final.log').open('a') as f:
  p=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  append(INVOKES,dict(event='start',stage='final_analysis',command=command,pid=p.pid,unix=time.time()))
  code=p.wait();append(INVOKES,dict(event='end',stage='final_analysis',pid=p.pid,exit_code=code,unix=time.time()))
  if code: raise RuntimeError('Final read-only analysis failed')
 status('complete',saved_score_rows=len(scores),resolved_score_rows=len(scores),metrics_path=str(OUT/'metrics.json'))
except Exception as exc:
 status('stopped_requires_inspection',error_type=type(exc).__name__,error=str(exc))
 traceback.print_exc();sys.exit(1)
