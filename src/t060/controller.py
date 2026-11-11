"""Finite T060 batch owner: shared inference, real training, grading, analysis."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import threading
import time
import traceback
from pathlib import Path

from .common import ART, OUT, PLAN, PYTHON, ROOT, TRAIN_PYTHON, load_plan, rows, save


def main():
    plan,ph=load_plan(private=True)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    lock=(OUT/'.controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_path=OUT/'controller_state.json'
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['plan_sha256']!=ph:raise ValueError('Controller plan changed')
        if state.get('status')=='complete':print('T060 already complete');return
    else:
        state={'experiment':'T060','plan_sha256':ph,'started_unix':time.time(),'stages':{},'errors':[]}
    state.update(pid=os.getpid(),status='running');save(state_path,state)
    state_lock=threading.Lock()
    def update(name,value):
        with state_lock:
            state['stages'][name]=value;save(state_path,state)
    def wait_gpu(name,gpu,minimum_free_mib):
        stable_since=None
        last_status=0
        while time.time()<plan['deadline_unix']:
            if (OUT/'STOP_BATCH').exists():
                raise RuntimeError('Explicit STOP_BATCH marker observed')
            raw=subprocess.check_output(['nvidia-smi','--id='+str(gpu),
                 '--query-gpu=memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            free,used,util=[int(v.strip()) for v in raw.strip().split(',')]
            now=time.time()
            if free>=minimum_free_mib:
                stable_since=stable_since or now
                if now-stable_since>=60:
                    update(name,{'status':'resource_ready','gpu':gpu,'free_mib':free,
                                 'required_free_mib':minimum_free_mib,'stable_seconds':now-stable_since,'unix':now})
                    return
            else:
                stable_since=None
            if now-last_status>=30:
                update(name,{'status':'waiting_for_resource','gpu':gpu,'free_mib':free,'used_mib':used,
                     'utilization':util,'required_free_mib':minimum_free_mib,'deadline_unix':plan['deadline_unix'],
                     'stable_since':stable_since,'unix':now})
                last_status=now
            time.sleep(10)
        raise RuntimeError('GPU resource queue deadline reached; no foreign process was touched')
    def command(name,args,*,training=False,inference=False,timeout=None):
        if state['stages'].get(name,{}).get('status')=='complete':return
        remaining=plan['deadline_unix']-time.time()
        if remaining<=0:raise RuntimeError('Batch deadline reached')
        env=dict(os.environ,TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        if training or inference:
            env['CUDA_VISIBLE_DEVICES']='2'
        if inference:
            env['PYTHONPATH']='/home/yzx/doct/artifacts/T030/fla_overlay'+os.pathsep+str(ROOT)
        else:
            env['PYTHONPATH']=str(ROOT)
        record={'status':'running','command':args,'started_unix':time.time()}
        update(name,record)
        process=None
        try:
            with (OUT/'logs'/f'{name}.log').open('ab',buffering=0) as log:
                process=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                                         stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                record.update(pid=process.pid);update(name,record)
                rc=process.wait(timeout=min(remaining,timeout or remaining))
            record.update(status='complete' if rc==0 else 'failed',returncode=rc,finished_unix=time.time());update(name,record)
            if rc:raise RuntimeError(name+' exited '+str(rc))
        finally:
            if process is not None and process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
    def training_branch():
        try:
            wait_gpu('training_resource_queue',2,36*1024)
            base=[TRAIN_PYTHON,'-u','-m','src.t060.train_equivariance']
            command('training_base_smoke',base+['evaluate','--condition','base','--cases',plan['public_cases_path'],
                    '--split','smoke','--out',str(ART/'vision/base_smoke_results.jsonl'),'--max-tokens','512'],
                    inference=True,timeout=1800)
            smoke=rows(ART/'vision/base_smoke_results.jsonl')
            expected={c['sample_id'] for c in rows(plan['public_cases_path']) if c['split']=='smoke'}
            if ({r['sample_id'] for r in smoke}!=expected or
                any(not r.get('valid') or r.get('vision_binding',{}).get('plan_sha256')!=ph for r in smoke)):
                raise RuntimeError('Base training/evaluation interface did not produce valid smoke answers')
            for condition in ['answer','equivariance']:
                command('train_'+condition,base+['train','--condition',condition,'--steps','64','--grad-accum','2',
                        '--manifest',str(PLAN)],training=True,timeout=plan['limits']['training_seconds'])
            command('training_eval',base+['evaluate','--condition','all','--cases',plan['public_cases_path'],
                    '--split','smoke,formal','--synthetic-limit','32','--max-tokens','512'],
                    inference=True,timeout=plan['limits']['training_seconds'])
        except Exception as exc:
            with state_lock:
                state['errors'].append({'branch':'training','type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
                save(state_path,state)
    training=threading.Thread(target=training_branch,name='t060-training',daemon=False)
    training.start()
    owner=None
    try:
        cfg=plan['services']['reader']
        total=int(subprocess.check_output(['nvidia-smi','--id='+str(cfg['gpu']),
                  '--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip())
        wait_gpu('inference_resource_queue',cfg['gpu'],int(total*cfg['memory'])+4096)
        ready=ART/'services/reader/server_ready.json'
        released=ART/'services/reader/server_released.json'
        if released.exists():
            raise RuntimeError('Inference owner already released; inspect completed stages before an explicit new service attempt')
        with (OUT/'logs/service_owner.log').open('ab',buffering=0) as log:
            owner=subprocess.Popen([PYTHON,'-u','-m','src.t060.runtime','serve','--execute'],cwd=ROOT,
                 env=dict(os.environ,VLLM_USE_FLASHINFER_SAMPLER='0'),stdin=subprocess.DEVNULL,
                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        update('service',{'status':'starting','owner_pid':owner.pid,'started_unix':time.time()})
        end=min(plan['deadline_unix'],time.time()+plan['startup_seconds']+600)
        while not ready.exists():
            if owner.poll() is not None:raise RuntimeError('Inference service owner exited before ready')
            if time.time()>=end:raise RuntimeError('Inference service readiness timeout')
            time.sleep(3)
        if json.loads(ready.read_text())['plan_sha256']!=ph:raise ValueError('Foreign service readiness')
        update('service',{'status':'ready','owner_pid':owner.pid,'ready_unix':time.time()})
        command('natural_smoke',[PYTHON,'-u','-m','src.t060.study','run','--split','smoke'])
        gate=json.loads((OUT/'smoke_gate.json').read_text())
        fatal={'ImportError','ModuleNotFoundError','FileNotFoundError','PermissionError',
               'OSError','AttributeError','TypeError','KeyError'}
        infrastructure=[{'arm':arm,'error':error} for arm,value in gate['arms'].items()
                        for error in value['errors'] if error and error.get('type') in fatal]
        if not gate['all_attempted'] or infrastructure:
            update('natural_smoke_gate',{'status':'failed','infrastructure_errors':infrastructure})
            raise RuntimeError('Natural smoke has an implementation/infrastructure error; formal expansion stopped')
        update('natural_smoke_gate',{'status':'complete','all_attempted':True})
        command('navigation_calibration',[PYTHON,'-u','-m','src.t060.study','calibrate'])
        command('natural_formal',[PYTHON,'-u','-m','src.t060.study','run','--split','formal'])
    except Exception as exc:
        with state_lock:
            state['errors'].append({'branch':'inference','type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
            save(state_path,state)
    finally:
        if owner is not None:
            (ART/'services/reader/STOP_SERVER').touch(exist_ok=True)
            try:owner.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(owner.pid,signal.SIGTERM)
                try:owner.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    with state_lock:
                        state['errors'].append({'branch':'release','message':'Owner did not exit; bounded owner still responsible for its children'})
                        save(state_path,state)
            update('service',{'status':'released' if owner.poll() is not None else 'release_pending',
                              'owner_pid':owner.pid,'exit_code':owner.poll(),'finished_unix':time.time()})
    training.join(timeout=max(1,plan['deadline_unix']-time.time()))
    try:
        command('import_training',[PYTHON,'-u','-m','src.t060.study','import-training'])
        command('standing_judge',[PYTHON,'-u','-m','src.t060.judge','--execute'])
    except Exception as exc:
        with state_lock:
            state['errors'].append({'branch':'closeout','type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
            save(state_path,state)
    try:command('analysis',[PYTHON,'-u','-m','src.t060.analyze'])
    except Exception as exc:
        with state_lock:
            state['errors'].append({'branch':'analysis','message':str(exc)});save(state_path,state)
    summary=json.loads((OUT/'summary.json').read_text()) if (OUT/'summary.json').exists() else {}
    with state_lock:
        state.update(status='complete' if summary.get('all_natural_arms_settled') and not state['errors'] else 'needs_attention',
                     finished_unix=time.time());save(state_path,state)
    print(json.dumps({'status':state['status'],'errors':len(state['errors'])}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:raise SystemExit('Controller requires --execute')
    main()
