"""Passive T063 paths and serialization helpers; importing starts no model."""
from __future__ import annotations

import json
from pathlib import Path

from src.t060.common import (answer_result, append, digest, encoded, extract_json,
                             normalize_answer, rows, save, sha)

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T063')
OUT = ROOT / 'research/results/T063'
PLAN = OUT / 'plan.json'
PYTHON = '/home/yzx/doct/artifacts/T057/venv/bin/python'
BASE_MODEL = '/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct'
TRAINED_MODEL = str(ART / 'models/InSight-doc-8B')
SEED = 20261119063


def load_plan(path=PLAN, private=False):
    path = Path(path).resolve(strict=True)
    plan = json.loads(path.read_text())
    if plan.get('experiment') != 'T063':
        raise ValueError('Expected a T063 plan')
    for field in ('manifest', 'private_manifest') if private else ('manifest',):
        mapping = plan.get(field)
        if not isinstance(mapping, dict):
            raise ValueError('Missing frozen manifest: ' + field)
        for name, expected in mapping.items():
            if not Path(name).is_absolute() or sha(name) != expected:
                raise ValueError('Frozen input changed: ' + name)
    return plan, sha(path)
