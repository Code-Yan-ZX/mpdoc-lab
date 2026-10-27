"""Wait for owned generation, then judge and audit without changing frozen inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/home/yzx/doct/mpdoc-lab')
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());out=Path(plan['output_dir'])
    while True:
        releases=sorted(out.glob('runtime_release_*.json'))
        if releases:
            latest=json.loads(releases[-1].read_text())
            if latest.get('error_type') or not latest.get('process_released'):
                raise RuntimeError('Generation failed or owned GPU release incomplete')
            if (out/'generation_complete.json').exists():break
        if time.time()>=plan['deadline_unix']:raise RuntimeError('Original study deadline reached')
        time.sleep(3)
    commands=[
        ('standing_judging',[sys.executable,'-u','-m','src.t043.grade','run','--plan',str(a.plan),'--workers','4']),
        ('wire_audit_before_analysis',[sys.executable,'-u',str(ROOT/'scripts/audit_t043_results.py'),'--plan',str(a.plan)]),
        ('analysis',[sys.executable,'-u','-m','src.t043.analysis','--plan',str(a.plan)]),
        ('wire_audit_after_analysis',[sys.executable,'-u',str(ROOT/'scripts/audit_t043_results.py'),'--plan',str(a.plan)])]
    for name,command in commands:
        print(json.dumps(dict(event='start',stage=name,unix=time.time())),flush=True)
        with (out/(name+'.log')).open('ab') as log:
            code=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
        print(json.dumps(dict(event='end',stage=name,returncode=code,unix=time.time())),flush=True)
        if code:raise SystemExit(code)
    summary=json.loads((Path(plan['public_output_dir'])/'summary.json').read_text())
    print(json.dumps(dict(event='complete',decision=summary['decision'],promotion_allowed=summary['promotion_allowed'])),flush=True)


if __name__=='__main__':main()
