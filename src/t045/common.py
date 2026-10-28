from __future__ import annotations
import gzip
import hashlib
import json
import os
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T045')
OUT = ROOT / 'research/results/T045'
LOCK = threading.RLock()

def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL: {path}')
    return [json.loads(line) for line in data.splitlines() if line.strip()]

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encoded(value) + b'\n'
    temporary = path.with_suffix(path.suffix + '.tmp')
    with LOCK, temporary.open('wb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    temporary.replace(path)

def immutable(path, value):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != encoded(value) + b'\n':
            raise ValueError(f'Immutable artifact changed: {path}')
    else:
        save(path, value)

def append(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with LOCK, path.open('ab') as f:
        f.write(encoded(value) + b'\n'); f.flush(); os.fsync(f.fileno())

def wire(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = encoded(value)
    with gzip.open(path, 'xb') as f:
        f.write(data)
    return {'path': str(path), 'sha256': sha(path), 'decoded_sha256': hashlib.sha256(data).hexdigest()}
