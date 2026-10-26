"""Run frozen T041 stages sequentially; never retry a generation or judgment."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time

from src.t041 import runtime

ROOT,OUT,ART = runtime.ROOT,runtime.RUNTIME_DIR,runtime.ARTIFACT_DIR
PLAN = OUT/'reader_plan.json'


def event(value):
    print(json.dumps(dict(unix=time.time(),**value)),flush=True)


def command(module,*args):
    argv=[runtime.PYTHON,'-m',module,*map(str,args)]
    event(dict(event='command_start',argv=argv))
    result=subprocess.run(argv,cwd=ROOT,stdin=subprocess.DEVNULL)
    event(dict(event='command_end',module=module,returncode=result.returncode))
    if result.returncode:
        raise RuntimeError(f'Frozen stage {module} failed; no automatic retry')


def wait_ready():
    import httpx
    plan,ph=runtime._basic_plan(PLAN)
    deadline=min(time.time()+900,plan['config']['deadline_unix']-60)
    with httpx.Client(trust_env=False,follow_redirects=False,timeout=3.) as client:
        while time.time()<deadline:
            status=runtime.status(PLAN)
            record=status.get('record',{})
            if record and record.get('state') in ('released','unresolved'):
                raise RuntimeError('Owned service stopped before readiness')
            if (record.get('plan_sha256')==ph and status['live_child'] and status['live_wrapper']):
                try:
                    response=client.get(plan['config']['endpoint']+'/models')
                    body=response.json()
                    if response.status_code==200 and [m['id'] for m in body['data']]==['docmemo-model']:
                        event(dict(event='owned_service_ready',plan_sha256=ph))
                        return
                except (httpx.HTTPError,ValueError,KeyError,TypeError):
                    pass
            time.sleep(3)
    raise RuntimeError('Owned service did not become ready within the bounded startup window')


def grade(split):
    args=['--reader-plan',str(PLAN),'--split',split,'--model','gpt-6-luna','--add_notanswerable']
    for mode in ('prepare','check','grade'):
        command('src.t041.grade',mode,*args)


def main():
    launch=OUT/'workflow_start.json'
    runtime._save(launch,dict(experiment='T041',started_unix=time.time(),source_sha256=runtime.sha(__file__),
        plan_sha256=runtime.sha(PLAN),automatic_generation_retry=False,automatic_judge_retry=False))
    success=False
    try:
        wait_ready()
        command('src.t041.runner','smoke','--plan',PLAN)
        grade('interface')
        command('src.t041.runner','dev','--plan',PLAN)
        command('src.t041.runner','formal','--plan',PLAN)
        deadline=time.time()+60
        while time.time()<deadline:
            state=runtime.status(PLAN)
            if not state['live_child'] and not state['live_wrapper'] and not state['unresolved_sessions']:
                break
            time.sleep(1)
        else:
            raise RuntimeError('Owned GPU service has not settled after the completion marker')
        # Preserve final grading journal identity by grading formal last.
        grade('dev')
        grade('formal')
        success=True
        event(dict(event='all_frozen_generation_and_grading_stages_complete'))
    finally:
        if not success:
            event(dict(event='workflow_incomplete_stopping_only_verified_owned_service'))
            runtime.stop(PLAN)
        runtime._save(OUT/'workflow_end.json',dict(experiment='T041',ended_unix=time.time(),
            all_generation_and_grading_stages_complete=success,plan_sha256=runtime.sha(PLAN)))


if __name__=='__main__':
    main()
