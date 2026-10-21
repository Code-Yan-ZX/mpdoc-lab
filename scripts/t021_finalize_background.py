"""Publish only the completed T021 artifacts after its recorded driver exits.

This single-run finalizer does not run generation, change methods or retry jobs.
It refuses an occupied git index, a changed branch, or incomplete results.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'research/results/T021'
PY = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
STATE = OUT/'background_finalizer.json'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(**value):
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(STATE)


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def identity(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if stat[0]=='Z' else int(stat[19])
    except FileNotFoundError:
        return None


def main():
    record = json.loads((OUT/'driver.json').read_text())
    pid = record['pid']
    started = identity(pid)
    freeze_sha = sha(OUT/'run_freeze.json')
    branch = command('git','branch','--show-current')
    save(status='waiting_for_driver', pid=pid, start_ticks=started, freeze_sha256=freeze_sha,
         branch=branch, unix=time.time())
    if started is not None:
        while identity(pid)==started:
            time.sleep(20)
    if sha(OUT/'run_freeze.json') != freeze_sha:
        raise RuntimeError('Run freeze changed; do not publish a different run')
    completion = json.loads((OUT/'completion.json').read_text()) if (OUT/'completion.json').exists() else {}
    if not completion.get('generation_and_grading_finished') or completion.get('analyzer_exit_code'):
        raise RuntimeError('Driver did not complete all baselines and judgments')
    subprocess.run([PY,'-m','src.t021.report','--final'], cwd=ROOT, check=True)
    if (OUT/'scaling/gpu2_server.json').exists():
        subprocess.run([PY,'scripts/t021_scaling_report.py'], cwd=ROOT, check=True)
        replica = json.loads(subprocess.check_output(
            [PY,'scripts/t021_replica_runtime.py','status'], cwd=ROOT, text=True))
        if replica.get('live'):
            raise RuntimeError('GPU 2 replica is still live; do not publish before release')
    if command('git','branch','--show-current') != branch:
        raise RuntimeError('Working branch changed; results remain local')
    if subprocess.run(['git','diff','--cached','--quiet'], cwd=ROOT).returncode:
        raise RuntimeError('Git index contains other staged work; results remain local')
    files = [p for p in OUT.rglob('*') if p.is_file() and p.suffix!='.lock' and p!=STATE]
    manifest = [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p),
                     committed=p.stat().st_size < 50*1024*1024) for p in sorted(files)]
    manifest_path = OUT/'completion_artifact_manifest.json'
    manifest_path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in manifest))
    paths = [row['path'] for row in manifest if row['committed']] + [str(manifest_path.relative_to(ROOT)), 'research/reports/T021_report.md']
    # Only T021 artifacts/report enter this commit. Shared status files can
    # contain concurrent work and are deliberately left to the next review.
    for offset in range(0,len(paths),100):
        subprocess.run(['git','add','--',*paths[offset:offset+100]], cwd=ROOT, check=True)
    if subprocess.run(['git','diff','--cached','--quiet'], cwd=ROOT).returncode:
        subprocess.run(['git','commit','-m','T021: complete fresh baseline comparison and archive costs'], cwd=ROOT, check=True)
    subprocess.run(['git','push','origin',branch], cwd=ROOT, check=True)
    save(status='published', commit=command('git','rev-parse','HEAD'), branch=branch,
         freeze_sha256=freeze_sha, unix=time.time())


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        save(status='needs_attention', error=str(exc), unix=time.time())
        raise
