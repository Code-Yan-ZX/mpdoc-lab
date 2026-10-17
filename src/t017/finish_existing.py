"""Finish the same live generation, then uniformly reparse before any judging.

Never starts or restarts a model/job. The only generation process is the recorded
existing handle. All original raw trajectories remain intact in generated dirs.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t017.runtime import proc

DEST=ROOT/'research/results/T017'


def command(args):
    print(json.dumps(dict(event='command',command=args,unix=time.time())),flush=True)
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)


def main():
    record=json.loads((DEST/'formal_generation_process.json').read_text())
    while True:
        live=proc(record['pid'])
        if live is None or live['start_ticks']!=record['start_ticks']:
            break
        if live['command']!=record['command']:
            raise RuntimeError('Original process command changed; inspect the same handle')
        time.sleep(10)
    # Generation has authoritatively terminated: free our service before CPU
    # rendering, local parsing, or judging, including terminal generation errors.
    command(['src/t017/runtime.py','stop'])
    original=DEST/'study'
    generated=DEST/'study_generated'
    if not generated.exists():
        rows=[json.loads(line) for line in (original/'traces.jsonl').read_text().splitlines()]
        expected=json.loads((original/'config.json').read_text())['selected_sample_ids']
        keys={(r['sample_id'],r['policy']) for r in rows}
        if len(rows)!=2*len(expected) or len(keys)!=len(rows) or any(r.get('error') for r in rows):
            raise RuntimeError('Original generation is terminal but incomplete/errored; preserve it and inspect logs')
        original.rename(generated)
    command(['src/t017/audit.py','--directory',str(generated),'--frozen-source-dir',str(DEST/'smoke_v3_source'),'--rerender'])
    for source,target in [('smoke_v3','smoke'),('boundary_v3','boundary'),('study_generated','study')]:
        command(['src/t017/reproject.py','--source',str(DEST/source),'--output',str(DEST/target)])
        command(['src/t017/audit.py','--directory',str(DEST/target)])
    reuse=['research/results/T002/full_R2_eval_gpt6luna.jsonl']
    for arm in ['A','B','C']:
        inp=DEST/'A_predictions.jsonl' if arm=='A' else DEST/'study'/f'{arm}_predictions.jsonl'
        out=DEST/f'{arm}_eval_gpt6luna.jsonl'
        command(['scripts/judge_resumable.py','--input',str(inp),'--output',str(out),
                 '--model','gpt-6-luna','--workers','48','--reuse',*reuse])
        reuse.append(str(out))
    command(['src/t017/analyze.py'])
    (DEST/'driver_completion.json').write_text(json.dumps(dict(status='complete',
        finished_unix=time.time(),mode='same_existing_generation_then_prejudge_uniform_rounding_reprojection'),indent=2)+'\n')


if __name__=='__main__': main()
