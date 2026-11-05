from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T054')
OUT = ROOT / 'research/results/T054'
UPSTREAM = Path('/home/yzx/doct/artifacts/DocAtlas-T054')
COMMIT = '183be5498432b0e911e6e74daa177f8b6fd2532f'
PYTHON = ART / 'venv/bin/python'


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(encoded(value) + b'\n')
    temporary.replace(path)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != encoded(value) + b'\n':
            raise ValueError(f'Immutable content changed: {path}')
    else:
        save(path, value)


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL: {path}')
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab') as handle:
        handle.write(encoded(value) + b'\n')
        handle.flush()
        os.fsync(handle.fileno())


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def import_upstream():
    import subprocess
    import sys
    revision = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != COMMIT:
        raise ValueError(f'Unexpected DocAtlas revision: {revision}')
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


def plan():
    return json.loads((OUT / 'plan.json').read_text())
