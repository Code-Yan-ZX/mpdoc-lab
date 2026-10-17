"""Autonomous formal run after the separately inspected real smoke."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'research/results/T017'


def main():
    def command(args):
        print(json.dumps(dict(event='command',command=args,unix=time.time())),flush=True)
        subprocess.run([sys.executable,*args],cwd=ROOT,check=True)
    if not (DEST/'smoke/audit.json').exists():
        sys.path.insert(0,str(ROOT))
        from src.t017.runtime import proc
        record_path=DEST/'smoke_active_process.json'
        if not record_path.exists(): record_path=DEST/'smoke_v2_process.json'
        record=json.loads(record_path.read_text())
        while not (DEST/'smoke/audit.json').exists():
            live=proc(record['pid'])
            if live is None or live['start_ticks']!=record['start_ticks'] or live['command']!=record['command']:
                command(['src/t017/runtime.py','stop'])
                raise RuntimeError('Observed smoke process is terminal without a complete audit; do not restart it')
            time.sleep(5)
    smoke=json.loads((DEST/'smoke/audit.json').read_text())
    if not smoke['structural_passed']: raise RuntimeError('Smoke did not pass structural wiring')
    if not (DEST/'study/audit.json').exists():
        try:
            if not (DEST/'capacity_probe.json').exists(): command(['src/t017/capacity_probe.py'])
            probe=json.loads((DEST/'capacity_probe.json').read_text())
            if not probe['capacity_passed'] or not probe['label_check_passed']:
                raise RuntimeError('13-image capacity/label check failed')
            command(['src/t017/study.py','run','--sample-ids','mmlb-1010','mmlb-0071','mmlb-0579',
                     '--output','research/results/T017/boundary','--workers','4'])
            command(['src/t017/audit.py','--directory','research/results/T017/boundary','--rerender'])
            command(['src/t017/study.py','run','--workers','8'])
        finally:
            command(['src/t017/runtime.py','stop'])
        command(['src/t017/audit.py','--rerender'])
    reuse=['research/results/T002/full_R2_eval_gpt6luna.jsonl']
    for arm in ['A','B','C']:
        inp=DEST/'A_predictions.jsonl' if arm=='A' else DEST/'study'/f'{arm}_predictions.jsonl'
        out=DEST/f'{arm}_eval_gpt6luna.jsonl'
        command(['scripts/judge_resumable.py','--input',str(inp),'--output',str(out),
                 '--model','gpt-6-luna','--workers','48','--reuse',*reuse])
        reuse.append(str(out))
    command(['src/t017/analyze.py'])
    (DEST/'driver_completion.json').write_text(json.dumps(dict(status='complete',finished_unix=time.time()),indent=2)+'\n')


if __name__=='__main__': main()
