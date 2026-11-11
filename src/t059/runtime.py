"""T059-only, finite, ownership-checked Qwen service. No service starts without --execute."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from src.t053.runtime import ROOT, sha
from src.t057 import service as owner

ART = Path('/home/yzx/doct/artifacts/T059')
OUT = ROOT / 'research/results/T059'
PLAN = OUT / 'plan.json'


def load_plan(path=PLAN):
    path = Path(path).resolve(strict=True)
    if path != PLAN.resolve():
        raise ValueError('Service requires the T059 plan at its dedicated path')
    plan = json.loads(path.read_text())
    if plan.get('experiment') != 'T059':
        raise ValueError('Foreign experiment')
    for key in ('deadline_unix', 'judge_deadline_unix'):
        if type(plan.get(key)) not in (int, float) or not math.isfinite(plan[key]):
            raise ValueError('Missing finite ' + key)
    cfg = dict(plan['service'])
    expected = {'gpu': 1, 'port': 8059, 'model_alias': 'docmemo-model',
                'model_path': '/home/yzx/doct/artifacts/models/Qwen3.5-9B',
                'python': '/home/yzx/doct/artifacts/T057/venv/bin/python',
                'max_model_len': 131072, 'memory': 0.54, 'max_num_seqs': 8,
                'max_num_batched_tokens': 2048, 'max_images': 256,
                'cuda_home': '/usr/local/cuda-12.9'}
    for key, value in expected.items():
        if cfg.get(key) != value: raise ValueError('Unexpected service setting: ' + key)
    if cfg.get('host', '127.0.0.1') != '127.0.0.1': raise ValueError('Localhost only')
    workspace = Path(cfg['flashinfer_workspace_base']).resolve()
    if not workspace.is_relative_to(ART): raise ValueError('Workspace must belong to T059')
    if not Path(cfg['verification_path']).is_file(): raise ValueError('Missing model verification')
    for key in ('startup_seconds', 'service_seconds'):
        if type(cfg.get(key)) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError('Missing positive finite ' + key)
    for pathstr, expected_sha in plan.get('manifest', {}).items():
        if sha(pathstr) != expected_sha: raise ValueError('Frozen source changed: ' + pathstr)
    # The unchanged T057 owner expects top-level timing and a role-indexed service.
    adapted = dict(plan, services={'reader': cfg}, startup_seconds=cfg['startup_seconds'],
                   service_seconds=cfg['service_seconds'])
    return adapted, sha(path), path.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', default=str(PLAN))
    parser.add_argument('action', choices=['check', 'serve'])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan, ph, _ = load_plan(args.plan)
    if args.action == 'check':
        print(json.dumps({'plan_sha256': ph, 'service_command': owner.command(plan['services']['reader'])}))
        return
    if not args.execute: raise SystemExit('serve requires --execute')
    # All mutable owner state and child compiler workspace are T059-owned.
    owner.ART, owner.OUT, owner.load_plan = ART, OUT, load_plan
    owner.serve('reader', args.plan)

if __name__ == '__main__': main()
