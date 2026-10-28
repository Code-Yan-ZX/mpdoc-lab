"""Independent T048 storage and immutable loading; imports perform no I/O."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T048')
OUT = ROOT / 'research/results/T048'
ARMS = ('B_doclens', 'D_docpilot')
REFERENCE_ARMS = ('A_sd', 'C_hybrid', 'E_plain', 'F_context', 'C2_zero_bm25_fallback')
EXPECTED = {'interface': 6, 'formal': 160}
LOCK = threading.RLock()
COST_FIELDS = ('calls', 'prompt_tokens', 'completion_tokens', 'unknown_usage_calls',
               'image_exposures', 'model_http_seconds', 'length_choices', 'request_ids',
               'requested_candidates', 'generated_candidates', 'image_blocks_sent')
OUTCOME_FIELDS = ('predicted_answer', 'execution_status', 'final_extraction',
                  'final_finish_reason', 'pages_for_qa', 'error_type', 'error')
FINAL_EXTRACTION_FIELDS = ('answer', 'status', 'response_type', 'repair', 'reason')
PUBLIC_REFERENCE_FIELDS = ('sample_id', 'split', 'arm', 'pdf_sha256') + OUTCOME_FIELDS + COST_FIELDS


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def usage_cost(usage):
    """Token fields are known only for nonnegative, non-Boolean integer counts.

    Zeros for absent fields are recorded subtotals; unknown_usage_calls prevents
    reporting those subtotals as a complete token total.
    """
    usage = usage if isinstance(usage, dict) else {}
    valid = {key: type(usage.get(key)) is int and usage[key] >= 0
             for key in ('prompt_tokens', 'completion_tokens')}
    return dict(prompt_tokens=usage['prompt_tokens'] if valid['prompt_tokens'] else 0,
        completion_tokens=usage['completion_tokens'] if valid['completion_tokens'] else 0,
        unknown_usage_calls=int(not all(valid.values())))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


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
    temporary = path.with_suffix(path.suffix + '.tmp')
    with LOCK, temporary.open('wb') as stream:
        stream.write(encoded(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def immutable_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Immutable artifact changed: {path}')
        return
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def immutable(path, value):
    immutable_bytes(path, encoded(value) + b'\n')


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with LOCK, path.open('ab') as stream:
        stream.write(encoded(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def wire(path, value):
    path = Path(path)
    immutable_bytes(path, gzip.compress(encoded(value), mtime=0))
    return dict(path=str(path), sha256=sha(path), decoded_sha256=digest(value))


def read_wire(spec):
    if sha(spec['path']) != spec['sha256']:
        raise ValueError('Changed wire: ' + spec['path'])
    data = gzip.decompress(Path(spec['path']).read_bytes())
    value = json.loads(data)
    if hashlib.sha256(data).hexdigest() != spec.get('decoded_sha256', hashlib.sha256(data).hexdigest()):
        raise ValueError('Changed decoded wire bytes')
    if data != encoded(value):
        raise ValueError('Noncanonical wire bytes')
    return value


def require_deadline(plan):
    if time.time() >= plan['deadline_unix']:
        raise RuntimeError('T048 deadline reached; retain incomplete records without another request')


def process_identity(pid):
    directory = Path('/proc') / str(pid)
    stat = (directory / 'stat').read_text()
    tail = stat[stat.rfind(')') + 2:].split()
    return dict(pid=pid, ppid=int(tail[1]), pgid=os.getpgid(pid), sid=os.getsid(pid), start_ticks=int(tail[19]),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        command_sha256=hashlib.sha256((directory / 'cmdline').read_bytes()).hexdigest())


def require_server_identity(plan):
    for expected in plan['shared_server_identity']['processes']:
        if process_identity(expected['pid']) != expected:
            raise RuntimeError('Shared model identity changed; stop T048 client without managing the service')
    for path, expected in plan['shared_server_identity']['model_config_sha256'].items():
        if sha(path) != expected:
            raise RuntimeError('Shared model configuration changed')


def _verify_manifest(manifest):
    for category in ('sources', 'prepared_resources'):
        for path, expected in manifest[category].items():
            if sha(path) != expected:
                raise ValueError(f'Frozen T048 {category} changed: {path}')
    for path in manifest.get('absent_paths', []):
        if Path(path).exists():
            raise ValueError('Previously absent input appeared: ' + path)


def load_frozen(directory=OUT, *, public_only=False):
    """Generation never opens a private manifest, private file, or its SHA spec.

    The public plan names only public artifacts. Private grading artifacts are
    added to the returned plan only for the private caller after full checking.
    Both paths identify the same immutable public plan bytes.
    """
    directory = Path(directory)
    plan_path = directory / 'plan.json'
    plan = json.loads(plan_path.read_text())
    ph = sha(plan_path)
    manifest_path = directory / ('public_freeze.json' if public_only else 'freeze.json')
    freeze = json.loads(manifest_path.read_text())
    if freeze['plan_sha256'] != ph:
        raise ValueError('Frozen T048 plan changed')
    _verify_manifest(freeze)
    if not public_only:
        private_spec = freeze['private_artifacts_manifest']
        if sha(private_spec['path']) != private_spec['sha256']:
            raise ValueError('Private artifact manifest changed')
        private = json.loads(Path(private_spec['path']).read_text())
        if set(plan['artifacts']) & set(private['artifacts']):
            raise ValueError('Public/private artifact identity collision')
        plan['artifacts'].update(private['artifacts'])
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
        if sha(spec['path']) != spec['sha256']:
            raise ValueError('Frozen artifact changed: ' + spec['path'])
    cases = rows(plan['artifacts']['public_cases']['path'])
    if len(cases) != 166 or len({c['sample_id'] for c in cases}) != 166:
        raise ValueError('T048 requires all original 166 identities')
    return plan, ph, cases
