"""Launch only after the parent authorizes the first standing-judge call."""
import fcntl,json,os,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/yzx/doct/mpdoc-lab');OUT=ROOT/'research/results/T029';LOGS=OUT/'logs';LOGS.mkdir(parents=True,exist_ok=True)
PYTHON='/home/yzx/doct/artifacts/envs/mpdoc/bin/python';START=time.time()
def event(**body):
 body.update(utc=datetime.now(timezone.utc).isoformat(),driver_pid=os.getpid())
 with (LOGS/'grading_driver_events.jsonl').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps(body,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
 print(json.dumps(body,ensure_ascii=False),flush=True)
def run(stage,cmd):
 log=LOGS/(stage+'.log')
 with log.open('a') as f:
  p=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  event(event='start',stage=stage,pid=p.pid,command=cmd,log_path=str(log))
  code=p.wait();event(event='end',stage=stage,pid=p.pid,exit_code=code)
 if code:raise RuntimeError(f'{stage} failed; inspect {log}; no automatic restart or judge retry')
with (OUT/'.grading_driver.lock').open('a') as driver_lock:
 fcntl.flock(driver_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  event(event='driver_start',stage='standing_judge_watch',automatic_retry=False)
  run('grade_watch',[PYTHON,'-m','src.t029.grade','grade','--watch','--workers','4'])
  run('analyze_final',[PYTHON,'-m','src.t029.analyze'])
  m=json.loads((OUT/'metrics.json').read_text());plan=json.loads((OUT/'plan.json').read_text())
  assert m['generated_jobs']==m['scored_jobs']==m['resolved_scores']==plan['expected_jobs']
  event(event='driver_complete',stage='analysis_ready',generated=m['generated_jobs'],resolved=m['resolved_scores'],elapsed_seconds=time.time()-START)
 except BaseException as exc:
  event(event='stopped_requires_inspection',error_type=type(exc).__name__,error=str(exc));traceback.print_exc();sys.exit(1)
