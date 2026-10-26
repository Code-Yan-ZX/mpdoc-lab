"""Wait for sufficient GPU memory, then run the one frozen T041 study."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import time

from src.t041 import runtime

OUT, ROOT, PYTHON = runtime.RUNTIME_DIR, runtime.ROOT, runtime.PYTHON


def record(event, **values):
    row=dict(unix=time.time(),event=event,**values)
    runtime._append(OUT/'resource_wait.jsonl',row)
    print(json.dumps(row),flush=True)


def available_gpu(rows):
    eligible=[int(row[0]) for row in rows if int(row[1]) >= 32768]
    return min(eligible) if eligible else None


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.resource_wait.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'resource_wait_start.json').exists():
            raise RuntimeError('This one-shot launcher has already started; inspect its journal')
        study=json.loads((OUT/'study_start.json').read_bytes())
        runtime._save(OUT/'resource_wait_start.json',dict(
            experiment='T041',pid=os.getpid(),started_unix=time.time(),
            source_sha256=runtime.sha(__file__),study_start_sha256=runtime.sha(OUT/'study_start.json')))
        while time.time() < study['deadline_unix']-3600:
            result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free',
                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15,check=True)
            rows=[line.strip().split(',') for line in result.stdout.splitlines() if line.strip()]
            selected=available_gpu(rows)
            record('resource_check',free_mib={str(int(r[0])):int(r[1]) for r in rows},selected_gpu=selected)
            if selected is not None:
                break
            time.sleep(30)
        else:
            record('resource_wait_expired_no_inference',reason='Reserve final hour within absolute study deadline')
            return
        from src.t041.freeze import freeze
        freeze(selected)
        status_path=ROOT/'research/STATUS.md'
        lines=status_path.read_text().splitlines()
        for index,line in enumerate(lines):
            if line.startswith('| T041 |'):
                fields=line.split('|')
                fields[5]=' '+str(selected)+' '
                fields[6]=' 固定32formal/4dev/2interface三臂已准备并选卡冻结，正在启动来源绑定可执行回答真实验证；102physical无技术重试，模型格式失败单列0保留完整分母，沿原站立裁判；T040失败原样保留。 '
                lines[index]='|'.join(fields)
        status_path.write_text('\n'.join(lines)+'\n')
        # Publish the concrete immutable plan before any model generation.
        tracked=['research/results/T041/reader_plan.json','research/results/T041/reader_plan_freeze.json',
                 'research/results/T041/freeze_receipt.json','research/results/T041/resource_wait_start.json',
                 'research/STATUS.md']
        subprocess.run(['git','add',*tracked],cwd=ROOT,check=True)
        subprocess.run(['git','commit','-m','T041: freeze available GPU and exact actual QA requests'],cwd=ROOT,check=True)
        subprocess.run(['git','push'],cwd=ROOT,check=True)
        logdir=OUT/'logs';logdir.mkdir(exist_ok=True)
        plan=OUT/'reader_plan.json'
        with (logdir/'service_wrapper.log').open('xb') as log:
            worker=subprocess.Popen([PYTHON,'-m','src.t041.runtime','serve','--plan',str(plan)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        runtime._save(OUT/'service_launch.json',dict(experiment='T041',launcher_pid=worker.pid,
            started_unix=time.time(),plan_sha256=runtime.sha(plan)))
        record('service_launched',launcher_pid=worker.pid,gpu_id=selected)
        try:
            with (logdir/'workflow.log').open('xb') as log:
                workflow=subprocess.run([PYTHON,'-m','src.t041.run_study'],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            record('workflow_finished',returncode=workflow.returncode)
        finally:
            runtime.stop(OUT/'reader_plan.json')


if __name__=='__main__':
    main()
