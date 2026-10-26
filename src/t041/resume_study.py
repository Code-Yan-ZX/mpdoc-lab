"""Continue unissued T041 requests using the registered record-only adapter."""
from pathlib import Path
import json
import subprocess
import time

from src.t041 import runtime

OUT,ROOT,PYTHON=runtime.RUNTIME_DIR,runtime.ROOT,runtime.PYTHON
PLAN=OUT/'reader_plan.json'


def command(action,*args):
    argv=[PYTHON,'-m','src.t041.recovery',action,*map(str,args)]
    print(json.dumps(dict(unix=time.time(),event='recovery_command_start',argv=argv)),flush=True)
    subprocess.run(argv,cwd=ROOT,stdin=subprocess.DEVNULL,check=True)


def grade(split):
    for mode in ('prepare','check','grade'):
        command('grade',mode,'--reader-plan',PLAN,'--split',split,'--model','gpt-6-luna','--add_notanswerable')


def wait_ready(worker):
    import httpx
    plan,ph=runtime._basic_plan(PLAN)
    deadline=min(time.time()+900,plan['config']['deadline_unix']-60)
    with httpx.Client(trust_env=False,follow_redirects=False,timeout=3.)as client:
        while time.time()<deadline:
            if worker.poll()is not None:raise RuntimeError('New owned service wrapper exited before readiness')
            state=runtime.status(PLAN);record=state.get('record',{})
            # The archived released first-session receipt persists while the
            # new wrapper validates weights. Only its own receipt is terminal.
            if record.get('wrapper_pid')==worker.pid:
                if record.get('state')in('released','unresolved'):
                    raise RuntimeError('New owned service stopped before readiness')
                if state['live_child']and state['live_wrapper']and record.get('plan_sha256')==ph:
                    try:
                        response=client.get(plan['config']['endpoint']+'/models')
                        if response.status_code==200 and [m['id']for m in response.json()['data']]==['docmemo-model']:
                            print(json.dumps(dict(unix=time.time(),event='recovery_owned_service_ready',wrapper_pid=worker.pid)),flush=True)
                            return
                    except (httpx.HTTPError,ValueError,KeyError,TypeError):pass
            time.sleep(3)
    raise RuntimeError('New owned service did not become ready in bounded startup window')


def main():
    receipt=OUT/'recovery_start.json'
    if receipt.exists():raise RuntimeError('Recovery already started; inspect durable journals before any continuation')
    binding=json.loads((OUT/'recovery_freeze.json').read_bytes())
    for path,expected in binding['source_sha256'].items():
        if runtime.sha(path)!=expected:raise ValueError('Registered recovery code changed')
    for path,expected in binding['pre_resume_input_sha256'].items():
        if runtime.sha(path)!=expected:raise ValueError('Original settled input/raw/prefix changed')
    from src.t041.recovery import install
    from src.t041 import runner
    install()
    config,ph,manifest=runner.load_plan(PLAN)
    output=Path(config['reader']['output_dir'])
    starts,ends=runner.checked_journal(output,ph,manifest)
    rows=runner.collect_results(output,ph,manifest)
    issued=sorted(s['physical_request_id']for s in starts.values())
    remaining=sorted({j['physical_request_id']for j in manifest['jobs']}-set(issued))
    if (issued!=binding['issued_physical_request_ids']or remaining!=binding['unissued_physical_request_ids']
            or len(starts)!=23 or len(ends)!=23 or len(rows)!=27 or len(remaining)!=79):
        raise ValueError('Original23 settled requests/27 rows or remaining79 changed')
    runner.verify_completion(output,'interface',ph,manifest)
    runner.verify_completion(output,'dev',ph,manifest)
    state=runtime.status(PLAN)
    if state['live_child']or state['live_wrapper']or state['unresolved_sessions']:
        raise ValueError('Prior GPU session must be audited,settled,and released before recovery')
    runtime._save(receipt,dict(experiment='T041',started_unix=time.time(),
        recovery_freeze_sha256=runtime.sha(OUT/'recovery_freeze.json'),reader_plan_sha256=runtime.sha(PLAN)))
    logs=OUT/'logs'
    with (logs/'service_recovery.log').open('xb')as log:
        worker=subprocess.Popen([PYTHON,'-m','src.t041.runtime','serve','--plan',str(PLAN)],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    runtime._save(OUT/'recovery_service_launch.json',dict(pid=worker.pid,unix=time.time()))
    success=False
    try:
        wait_ready(worker)
        command('runner','formal','--plan',PLAN)
        deadline=time.time()+60
        while time.time()<deadline:
            state=runtime.status(PLAN)
            if not state['live_child']and not state['live_wrapper']and not state['unresolved_sessions']:break
            time.sleep(1)
        else:raise RuntimeError('GPU release must settle before final grading')
        grade('dev');grade('formal')
        success=True
    finally:
        if not success:runtime.stop(PLAN)
        runtime._save(OUT/'recovery_end.json',dict(experiment='T041',ended_unix=time.time(),
            all_remaining_generation_and_grading_complete=success,reader_plan_sha256=runtime.sha(PLAN)))


if __name__=='__main__':main()
