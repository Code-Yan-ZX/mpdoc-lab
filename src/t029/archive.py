"""Losslessly archive large completed T029 JSONL journals for git's size rule.

Original files and all recorded paths/hashes stay unchanged. Line-aligned
parts and a byte/hash index permit exact reconstruction after cloning. Default
is read-only; archive refuses to run before generation and grading finish.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T029'
MAX_GIT_BYTES = 50_000_000
PART_BYTES = 20 * 1024 * 1024


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def confined(base, relative):
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError('Archive paths must stay inside T029')
    return path


def split_jsonl(path, destination, limit=PART_BYTES):
    """A single long line is rejected; no record is truncated or modified."""
    path, destination = Path(path), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    parts = []; whole = hashlib.sha256(); size = lines = 0
    buffer = bytearray(); count = 0

    def flush():
        nonlocal buffer, count
        target = destination / f'part-{len(parts):05d}.jsonl'
        with target.open('xb') as handle:
            handle.write(buffer); handle.flush(); os.fsync(handle.fileno())
        parts.append(dict(name=target.name, bytes=len(buffer), lines=count,
                          sha256=hashlib.sha256(buffer).hexdigest()))
        buffer = bytearray(); count = 0

    with path.open('rb') as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        before = os.fstat(handle.fileno())
        for line in handle:
            if not line.endswith(b'\n'):
                raise ValueError('Incomplete JSONL cannot be archived')
            if len(line) > limit:
                raise ValueError('A complete JSONL record exceeds the part limit')
            json.loads(line)
            if buffer and len(buffer) + len(line) > limit: flush()
            buffer.extend(line); count += 1
            whole.update(line); size += len(line); lines += 1
        if buffer: flush()
        after = os.fstat(handle.fileno())
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Original changed during archiving')
    if size != before.st_size or sha(path) != whole.hexdigest():
        raise RuntimeError('Original changed after archiving')
    return dict(bytes=size, lines=lines, sha256=whole.hexdigest(), parts=parts)


def reconstruct(base, entry):
    original = confined(base, entry['path'])
    if original.exists():
        if original.stat().st_size != entry['bytes'] or sha(original) != entry['sha256']:
            raise ValueError('Existing original differs; refusing overwrite')
        return 'already_exact'
    original.parent.mkdir(parents=True, exist_ok=True)
    temporary = original.with_name(original.name + '.' + uuid.uuid4().hex + '.tmp')
    whole = hashlib.sha256(); size = lines = 0
    with temporary.open('xb') as output:
        for part in entry['parts']:
            path = confined(base, part['path'])
            if path.stat().st_size != part['bytes'] or sha(path) != part['sha256']:
                raise ValueError('Archive part differs')
            with path.open('rb') as source:
                for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
                    output.write(block); whole.update(block)
                    size += len(block); lines += block.count(b'\n')
        output.flush(); os.fsync(output.fileno())
    if size != entry['bytes'] or lines != entry['lines'] or whole.hexdigest() != entry['sha256']:
        raise ValueError('Reconstruction does not match the original')
    if original.exists():
        raise ValueError('Original appeared during reconstruction; refusing overwrite')
    temporary.replace(original)
    return 'reconstructed_exactly'


def completed(base):
    plan = json.loads((base / 'plan.json').read_text())
    generation = json.loads((base / 'generation_complete.json').read_text())
    grading = json.loads((base / 'grading_progress.json').read_text())
    if generation.get('completed') is not True or grading.get('state') != 'complete':
        raise ValueError('Generation and grading must both be complete')
    if grading.get('scored') != plan['expected_jobs'] or grading.get('unresolved') != 0:
        raise ValueError('All frozen scores must be resolved before archiving')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=('check', 'archive', 'restore'), default='check')
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args(); base = args.output.resolve()
    index_path = base / 'large_jsonl/index.json'
    large = sorted(p for p in base.rglob('*.jsonl') if p.stat().st_size >= MAX_GIT_BYTES
                   and 'large_jsonl' not in p.relative_to(base).parts)
    if args.mode == 'check':
        print(json.dumps([dict(path=str(p.relative_to(base)), bytes=p.stat().st_size) for p in large])); return
    if args.mode == 'restore':
        index = json.loads(index_path.read_text())
        print(json.dumps({e['path']: reconstruct(base, e) for e in index['files']})); return
    completed(base)
    index = json.loads(index_path.read_text()) if index_path.exists() else dict(
        version='T029_lossless_line_aligned_archive_v1', part_limit_bytes=PART_BYTES,
        archive_source_path='src/t029/archive.py', archive_source_sha256=sha(__file__), files=[])
    existing = {entry['path']: entry for entry in index['files']}
    for path in large:
        relative = str(path.relative_to(base))
        if relative in existing:
            reconstruct(base, existing[relative]); continue
        location = base / 'large_jsonl' / relative
        entry = split_jsonl(path, location)
        for part in entry['parts']:
            part['path'] = str((location / part.pop('name')).relative_to(base))
        entry['path'] = relative; index['files'].append(entry)
        save(index_path, index)
    if index['files']:
        ignore_path = base / '.gitignore'
        ignored = ignore_path.read_text() if ignore_path.exists() else ''
        for entry in index['files']:
            rule = '/' + entry['path']
            if rule not in ignored.splitlines(): ignored += ('\n' if ignored and not ignored.endswith('\n') else '') + rule + '\n'
        ignore_path.write_text(ignored)
    print(json.dumps(dict(files=len(index['files']), index=str(index_path))))


if __name__ == '__main__':
    main()
