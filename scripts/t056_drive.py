"""Finite background handoff from the owned service to frozen T056 workflow."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t053.runtime import save,sha

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:parser.error('Handoff requires --execute')
    plan_path=args.plan.resolve();plan=json.loads(plan_path.read_text());ph=sha(plan_path)
    out=plan_path.parent;art=Path('/home/yzx/doct/artifacts/T056')
    if (out/'handoff_started.json').exists():raise RuntimeError('Handoff already attempted')
    save(out/'handoff_started.json',dict(unix=time.time(),plan_sha256=ph,source_sha256=sha(__file__)))
    try:
        while not (art/'server_ready.json').exists():
            if (art/'server_released.json').exists() or (art/'STOP_SERVER').exists():
                raise RuntimeError('Owned service stopped before readiness')
            if sha(plan_path)!=ph or time.time()>=plan['service_deadline_unix']:
                raise RuntimeError('Frozen plan changed or finite service deadline reached')
            time.sleep(5)
        command=['/home/yzx/doct/artifacts/envs/mpdoc/bin/python','-u','-m','src.t056.runtime',
                 'workflow','--plan',str(plan_path),'--art',str(art),'--execute']
        result=subprocess.run(command,cwd=ROOT,timeout=max(1,plan['deadline_unix']-time.time()))
        if result.returncode:raise RuntimeError('Frozen workflow exit '+str(result.returncode))
        save(out/'handoff_complete.json',dict(unix=time.time(),plan_sha256=ph))
    except BaseException as exc:
        save(out/'handoff_failure.json',dict(unix=time.time(),plan_sha256=ph,
              error_type=type(exc).__name__,error=str(exc)))
        (art/'STOP_SERVER').touch()
        raise

if __name__=='__main__':main()
