"""Passive T064 paths and once-per-process frozen-manifest verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

from src.t060.common import (answer_result, append, digest, encoded, extract_json,
                             normalize_answer, rows, save, sha)

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T064')
OUT = ROOT / 'research/results/T064'
PLAN = OUT / 'plan.json'
PYTHON = '/home/yzx/doct/artifacts/T057/venv/bin/python'
BASE_MODEL = '/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct'
TRAINED_MODEL = '/home/yzx/doct/artifacts/T063/models/InSight-doc-8B'
SEED = 20261119064

_VERIFIED = set()
_VERIFY_LOCK = threading.Lock()


def load_plan(path=PLAN, private=False, verify=True):
    """Read plan identity every time; scan each frozen manifest once at startup.

    A different plan SHA or a later request for the private manifest gets its
    own verification. `verify=False` is only an explicit caller optimization;
    it never changes plan parsing or the returned raw-file SHA.
    """
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    plan, ph = json.loads(data), hashlib.sha256(data).hexdigest()
    if plan.get('experiment') != 'T064':
        raise ValueError('Expected a T064 plan')
    if type(private) is not bool or type(verify) is not bool:
        raise TypeError('private and verify must be boolean')
    if verify:
        with _VERIFY_LOCK:
            for field in ('manifest', 'private_manifest') if private else ('manifest',):
                identity = (str(path), ph, field)
                if identity in _VERIFIED:
                    continue
                mapping = plan.get(field)
                if not isinstance(mapping, dict) or not mapping:
                    raise ValueError('Missing frozen manifest: ' + field)
                for name, expected in mapping.items():
                    if not Path(name).is_absolute() or sha(name) != expected:
                        raise ValueError('Frozen input changed: ' + name)
                _VERIFIED.add(identity)
    return plan, ph
