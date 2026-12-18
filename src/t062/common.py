"""Passive contracts for T062 unresolved-relation exploration."""
from __future__ import annotations

import json
from pathlib import Path

from src.t060.common import (answer_result, append, digest, encoded, extract_json,
                             normalize_answer, rows, save, sha)

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T062')
OUT = ROOT / 'research/results/T062'
PLAN = OUT / 'plan.json'
MODEL = '/home/yzx/doct/artifacts/models/Qwen3.5-9B'
PYTHON = '/home/yzx/doct/artifacts/T057/venv/bin/python'
SEED = 20261118062
ARMS = ('dedup', 'static', 'dynamic')


def load_plan(path=PLAN, private=False):
    path = Path(path).resolve(strict=True)
    plan = json.loads(path.read_text())
    if plan.get('experiment') != 'T062' or plan.get('arms') != list(ARMS):
        raise ValueError('Expected a T062 dedup/static/dynamic plan')
    for field in ('manifest', 'private_manifest') if private else ('manifest',):
        manifest = plan.get(field)
        if not isinstance(manifest, dict):
            raise ValueError('Missing frozen manifest: ' + field)
        for name, expected in manifest.items():
            if not Path(name).is_absolute() or sha(name) != expected:
                raise ValueError('Frozen input changed: ' + name)
    return plan, sha(path)
