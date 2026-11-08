"""Paths and passive provenance helpers for T057."""
import json
import math
import time
from pathlib import Path

from src.t053.runtime import ROOT, save, sha
from src.t053.judge import append, digest, encoded, rows, verify_manifest

ART = Path('/home/yzx/doct/artifacts/T057')
OUT = ROOT / 'research/results/T057'
PLAN = OUT / 'plan.json'


def load_plan(path=PLAN, *, private=False):
    path = Path(path).resolve(strict=True)
    plan = json.loads(path.read_text())
    if plan['experiment'] != 'T057' or plan['arms'] != ['A', 'B', 'L']:
        raise ValueError('Foreign experiment or arms')
    verification = dict(plan)
    if not private: verification.pop('private_manifest', None)
    verify_manifest(verification)
    if type(plan['deadline_unix']) not in (int, float) or not math.isfinite(plan['deadline_unix']):
        raise ValueError('Missing finite deadline')
    return plan, sha(path), path.parent


def public_cases(plan):
    cases = rows(plan['public_cases_path'])
    if len(cases) != 26 or len({c['sample_id'] for c in cases}) != 26:
        raise ValueError('Fixed public cohort differs')
    formal = [c for c in cases if c['split'] == 'formal']
    if len(formal) != 24 or len({c['pdf_sha256'] for c in formal}) != 24:
        raise ValueError('Formal PDF denominator differs')
    for c in cases:
        if set(c['input']) != {'doc_id', 'question'}:
            raise ValueError('Private fields in public generation input')
    return cases


def deadline(plan):
    if time.time() >= plan['deadline_unix']:
        raise RuntimeError('Absolute research deadline reached')
