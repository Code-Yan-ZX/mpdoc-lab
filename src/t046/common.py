"""Independent immutable artifacts; importing this module performs no I/O/API calls."""
from __future__ import annotations
import gzip
import hashlib
import json
import os
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T046')
OUT = ROOT / 'research/results/T046'
ARM = 'C2_zero_bm25_fallback'
LOCK = threading.RLock()
COST_FIELDS = ('calls', 'prompt_tokens', 'completion_tokens', 'unknown_usage_calls',
               'image_exposures', 'model_http_seconds', 'length_choices', 'request_ids')
OUTCOME_FIELDS = ('predicted_answer', 'execution_status', 'final_extraction',
                  'final_finish_reason', 'pages_for_qa', 'error_type', 'error')
GENERATION_IDENTITY_FIELDS = ('sample_id', 'split', 'arm', 'plan_sha256', 'pdf_sha256', 'input_sha256')
PUBLIC_GENERATION_FIELDS = GENERATION_IDENTITY_FIELDS + OUTCOME_FIELDS + COST_FIELDS
FINAL_EXTRACTION_FIELDS = ('answer', 'status', 'response_type', 'repair', 'reason')

def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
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
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with LOCK, temporary.open('wb') as stream:
        stream.write(encoded(value) + b'\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)

def immutable_bytes(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Immutable artifact changed: {path}')
        return
    with path.open('xb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())

def immutable(path, value):
    immutable_bytes(path, encoded(value) + b'\n')

def append(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with LOCK, path.open('ab') as stream:
        stream.write(encoded(value) + b'\n'); stream.flush(); os.fsync(stream.fileno())

def wire(path, value):
    path = Path(path)
    immutable_bytes(path, gzip.compress(encoded(value), mtime=0))
    return dict(path=str(path), sha256=sha(path), decoded_sha256=digest(value))

def read_wire(spec):
    if sha(spec['path']) != spec['sha256']:
        raise ValueError(f'Changed wire: {spec["path"]}')
    data = gzip.decompress(Path(spec['path']).read_bytes())
    value = json.loads(data)
    if spec.get('decoded_sha256') and hashlib.sha256(data).hexdigest() != spec['decoded_sha256']:
        raise ValueError('Changed decoded wire bytes')
    if data != encoded(value):
        raise ValueError('Noncanonical wire bytes')
    return value

def require_deadline(plan):
    if time.time() >= plan['deadline_unix']:
        raise RuntimeError('T046 deadline reached; retain incomplete records, do not send another request')

def process_identity(pid):
    """Read-only process identity, including boot/start time to reject PID reuse."""
    directory = Path('/proc') / str(pid)
    stat = (directory / 'stat').read_text()
    # Linux comm may contain spaces; field 22 is offset 19 after the closing ).
    tail = stat[stat.rfind(')') + 2:].split()
    return dict(pid=pid, pgid=os.getpgid(pid), sid=os.getsid(pid), start_ticks=int(tail[19]),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                command_sha256=hashlib.sha256((directory / 'cmdline').read_bytes()).hexdigest())

def require_server_identity(plan):
    for expected in plan['shared_server_identity']['processes']:
        if process_identity(expected['pid']) != expected:
            raise RuntimeError('Shared server identity changed; stop T046 client without service management')
    for path, expected in plan['shared_server_identity']['model_config_sha256'].items():
        if sha(path) != expected:
            raise RuntimeError('Shared server model configuration changed')

def load_frozen(directory=OUT, *, public_only=False):
    directory = Path(directory)
    plan = json.loads((directory / 'plan.json').read_text())
    ph = sha(directory / 'plan.json')
    freeze = json.loads((directory / 'freeze.json').read_text())
    if freeze['plan_sha256'] != ph:
        raise ValueError('Frozen T046 plan changed')
    private_paths = set(freeze.get('private_resource_paths', [])) if public_only else set()
    for category in ('sources', 'prepared_resources'):
        for path, expected in freeze[category].items():
            if path in private_paths:
                continue
            if sha(path) != expected:
                raise ValueError(f'Frozen T046 {category} changed: {path}')
    for path in freeze.get('absent_paths', []):
        if Path(path).exists():
            raise ValueError(f'Previously absent input appeared: {path}')
    for binding in plan.get('resolved_pdf_bindings', []):
        canonical = Path(binding['canonical_path'])
        if (canonical.resolve(strict=True) != canonical
                or Path(binding['alias_path']).resolve(strict=True) != canonical
                or binding['resolved_path'] != str(canonical)
                or binding['reference_resource_key'] != str(canonical)
                or binding['reference_resource_sha256'] != binding['pdf_sha256']
                or any(freeze['prepared_resources'].get(path) != binding['pdf_sha256']
                       for path in (str(canonical), binding['alias_path']))):
            raise ValueError('Frozen QA PDF alias/canonical binding changed')
    for spec in plan['artifacts'].values():
        if spec['path'] in private_paths:
            continue
        if sha(spec['path']) != spec['sha256']:
            raise ValueError(f'Frozen artifact changed: {spec["path"]}')
    cases = rows(plan['artifacts']['public_cases']['path'])
    if len(cases) != 166 or len({c['sample_id'] for c in cases}) != 166:
        raise ValueError('T046 frozen cohort must have all original 166 identities')
    return plan, ph, cases
