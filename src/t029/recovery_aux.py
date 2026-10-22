"""Persistent isolated T029_r2 CPU decoding or frozen standing-judge watch.

Every subprocess receives explicit recovery paths. Neither mode retries a
failed cycle; the judge requires both real smoke gates before its first call.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.t029.runner import save

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'research/results/T029_r2'
DECODER_SHA256 = '71ab0e9021cd37559e811b7ef3ea01eb478b22ff34630a256a4012ce76478bbb'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('cache','grade')); parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if not args.run: print(json.dumps(dict(run_enabled=False,mode=args.mode))); return
    ph=sha(OUT/'plan.json'); fh=sha(OUT/'freeze.json')
    with (OUT/f'.recovery_{args.mode}_watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=dict(pid=os.getpid(),started_unix=time.time(),mode=args.mode,plan_sha256=ph,
                   freeze_sha256=fh,automatic_retry=False,parent_segment_reused=False)
        state_path=OUT/('cache_watch_state.json' if args.mode=='cache' else 'grading_driver_state.json')
        def run(stage,command):
            state.update(stage=stage,updated_unix=time.time(),command=command);save(state_path,state)
            with (OUT/'logs'/f'{stage}.log').open('ab',buffering=0) as log:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                state.update(child_pid=child.pid);save(state_path,state);code=child.wait()
            if code: raise RuntimeError(f'{stage} exited{code}; explicit inspection required, no retry')
        try:
            if args.mode=='grade':
                for name in ('smoke_wire_audit.json','smoke_actual_audit.json'):
                    gate=json.loads((OUT/name).read_text())
                    if gate.get('passed') is not True or gate.get('plan_sha256')!=ph or gate.get('freeze_sha256')!=fh:
                        raise ValueError('New real smoke gates required before first recovery judge')
                grading=json.loads((OUT/'grading_freeze.json').read_text())
                if grading['plan_sha256']!=ph:raise ValueError('New grading freeze differs')
                for name,expected in grading['sources'].items():
                    if sha(name)!=expected:raise ValueError('Grading/statistics/watch source changed: '+name)
                run('grade_watch',[sys.executable,'-m','src.t029.grade','grade','--plan',str(OUT/'plan.json'),
                    '--scores',str(OUT/'judgments.jsonl'),'--judge-requests',str(OUT/'judge_requests.jsonl'),
                    '--watch','--workers','4'])
                run('analyze_final',[sys.executable,'-m','src.t029.analyze','--plan',str(OUT/'plan.json'),
                    '--scores',str(OUT/'judgments.jsonl'),'--judge-requests',str(OUT/'judge_requests.jsonl'),
                    '--output',str(OUT/'metrics.json')])
                state.update(stage='complete',updated_unix=time.time());save(state_path,state);return
            while True:
                if sha(ROOT/'src/t029/wire_audit_cache.py')!=DECODER_SHA256:raise ValueError('Wire decoder changed')
                if (OUT/'generation_abort.json').exists():raise RuntimeError('Recovery generation aborted')
                complete=(OUT/'generation_complete.json').exists()
                command=[sys.executable,'-m','src.t029.wire_audit_cache','--output',str(OUT),'--workers','2']
                if not complete:command+=['--max-new','256']
                run('cache_decode',command)
                progress=json.loads((OUT/'wire_audit_cache_progress.json').read_text())
                if complete and (progress['in_flight'] or progress['unknown_outcomes']
                                 or progress['cached_requests']!=progress['completed_physical']):
                    raise ValueError('Completed generation has unsettled/unaudited requests')
                state.update(stage='complete' if complete else 'waiting',updated_unix=time.time(),
                             cached_requests=progress['cached_requests'],completed_physical=progress['completed_physical'])
                save(state_path,state)
                if complete:return
                time.sleep(60)
        except BaseException as exc:
            state.update(stage='stopped_requires_inspection',updated_unix=time.time(),error_type=type(exc).__name__,error=str(exc))
            save(state_path,state);raise


if __name__=='__main__':main()
