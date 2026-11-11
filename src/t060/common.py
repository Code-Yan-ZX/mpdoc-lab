"""Passive shared contracts. Importing this module never starts experiments."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T060')
OUT = ROOT / 'research/results/T060'
PLAN = OUT / 'plan.json'
MODEL = '/home/yzx/doct/artifacts/models/Qwen3.5-9B'
PYTHON = '/home/yzx/doct/artifacts/T057/venv/bin/python'
TRAIN_PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_bytes(encoded(value) + b'\n')
    os.replace(temp, path)


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        raise ValueError('Incomplete JSONL: ' + str(path))
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab') as stream:
        stream.write(encoded(row) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def extract_json(response_or_text):
    if isinstance(response_or_text, dict):
        if response_or_text.get('parsed') is not None:
            return response_or_text['parsed']
        if 'text' not in response_or_text:
            return response_or_text
        response_or_text = response_or_text.get('text', '')
    text = str(response_or_text or '').strip()
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I)
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char not in '{[':
                continue
            try:
                value, _ = decoder.raw_decode(text[index:])
                return value
            except ValueError:
                continue
    return None


def normalize_answer(answer):
    return ' '.join(unicodedata.normalize('NFKC', str(answer)).strip().casefold().split())


def answer_result(response, trace=None, mechanism=None):
    parsed = extract_json(response)
    answer = parsed.get('answer') if isinstance(parsed, dict) else None
    valid = isinstance(answer, (str, int, float)) and not isinstance(answer, bool)
    if isinstance(answer, float) and not math.isfinite(answer):
        valid = False
    if isinstance(answer, str) and not answer.strip():
        valid = False
    if isinstance(response, dict) and 'finish_reason' in response:
        valid = valid and response['finish_reason'] == 'stop'
    return dict(answer=str(answer) if valid else '', valid=bool(valid),
                trace=list(trace or []), mechanism=dict(mechanism or {}))


def load_plan(path=PLAN, private=False):
    path = Path(path).resolve(strict=True)
    plan = json.loads(path.read_text())
    if plan.get('experiment') != 'T060':
        raise ValueError('Foreign experiment plan')
    for name, expected in plan['manifest'].items():
        if sha(name) != expected:
            raise ValueError('Frozen input changed: ' + name)
    if private:
        for name, expected in plan['private_manifest'].items():
            if sha(name) != expected:
                raise ValueError('Frozen private input changed: ' + name)
    return plan, sha(path)
