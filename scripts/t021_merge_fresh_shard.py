"""Append one fresh shard's raw complete JSONL rows with durable copy offsets.

The coordinator must be the sole destination writer and restore the ordinary
sample journal before calling merge. No model calls or job control occur here.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import time

NAMES = ('requests.jsonl', 'samples.jsonl', 'results.jsonl')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_regular(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return b''
    if not stat.S_ISREG(mode):
        raise RuntimeError(f'Refusing to read a nonregular journal: {path}')
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(descriptor, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise RuntimeError(f'Journal became nonregular before read: {path}')
        return stream.read()


def save(path, state):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def identities(name, existing, added):
    seen, request_samples = set(), {}
    for line in (existing + added).splitlines():
        if not line.strip():
            raise RuntimeError(f'Blank journal line in {name}')
        row = json.loads(line)
        if name == 'results.jsonl':
            identity = row['sample_id']
        elif name == 'samples.jsonl':
            identity = (row['sample_id'], row['event'])
        else:
            request_id = row['request_id']
            identity = (request_id, row['event'])
            sample = (row.get('sample_id'), row.get('method'))
            if request_id in request_samples and request_samples[request_id] != sample:
                raise RuntimeError(f'Conflicting request identity in {name}: {request_id}')
            request_samples[request_id] = sample
        if identity in seen:
            raise RuntimeError(f'Duplicate or conflicting identity in {name}: {identity}')
        seen.add(identity)


def settle_pending(source, destination, state_path, state):
    pending = state.get('pending')
    if not pending:
        return
    name = pending['file']
    metadata = state['files'][name]
    raw = read_regular(source / name)
    added = raw[pending['source_start']:pending['source_end']]
    if (sha(raw[:pending['source_start']]) != metadata['source_prefix_sha256']
            or len(added) != pending['bytes'] or sha(added) != pending['sha256']):
        raise RuntimeError('Pending source bytes changed; investigate before resuming')
    target = read_regular(destination / name)
    before, after = pending['destination_start'], pending['destination_end']
    if len(target) not in (before, after) or sha(target[:before]) != metadata['destination_sha256']:
        raise RuntimeError('Pending destination is partial or changed; refuse duplicate append')
    if len(target) == after:
        if target[before:] != added:
            raise RuntimeError('Pending destination differs from exact source bytes')
    else:
        identities(name, target, added)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
        descriptor = os.open(destination / name, flags, 0o664)
        with os.fdopen(descriptor, 'ab') as stream:
            current = os.fstat(stream.fileno())
            if not stat.S_ISREG(current.st_mode) or current.st_size != before:
                raise RuntimeError('Destination changed before append')
            stream.write(added)
            stream.flush()
            os.fsync(stream.fileno())
        target += added
    metadata.update(source_offset=pending['source_end'],
                    source_prefix_sha256=sha(raw[:pending['source_end']]),
                    destination_size=after, destination_sha256=sha(target))
    state['copies'].append(dict(pending, committed_unix=time.time(),
                                source=str(source / name), destination=str(destination / name)))
    state['pending'] = None
    save(state_path, state)


def merge(source_dir: Path, destination_dir: Path, state_path: Path) -> dict:
    source, destination, state_path = Path(source_dir).resolve(), Path(destination_dir).resolve(), Path(state_path)
    if source == destination or not source.is_dir() or not destination.is_dir():
        raise RuntimeError('Merge requires two distinct existing directories')
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.with_name(state_path.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state['source_dir'] != str(source) or state['destination_dir'] != str(destination):
                raise RuntimeError('Merge state belongs to different directories')
        else:
            state = dict(version=1, source_dir=str(source), destination_dir=str(destination),
                         files={}, pending=None, copies=[])
            for name in NAMES:
                read_regular(source / name)
                target = read_regular(destination / name)
                if target and not target.endswith(b'\n'):
                    raise RuntimeError(f'Destination has an incomplete row: {name}')
                state['files'][name] = dict(source_offset=0, source_prefix_sha256=sha(b''),
                    destination_size=len(target), destination_sha256=sha(target),
                    original_destination_size=len(target), original_destination_prefix_sha256=sha(target))
            save(state_path, state)
        # Verify every sample path before replaying even an earlier pending copy.
        read_regular(source / 'samples.jsonl')
        read_regular(destination / 'samples.jsonl')
        settle_pending(source, destination, state_path, state)
        for name in NAMES:
            metadata = state['files'][name]
            raw, target = read_regular(source / name), read_regular(destination / name)
            offset = metadata['source_offset']
            if len(raw) < offset or sha(raw[:offset]) != metadata['source_prefix_sha256']:
                raise RuntimeError(f'Source prefix changed: {name}')
            if len(target) != metadata['destination_size'] or sha(target) != metadata['destination_sha256']:
                raise RuntimeError(f'Destination changed outside merger: {name}')
            complete = raw.rfind(b'\n') + 1
            if complete <= offset:
                continue
            added = raw[offset:complete]
            identities(name, target, added)
            state['pending'] = dict(file=name, source_start=offset, source_end=complete,
                destination_start=len(target), destination_end=len(target) + len(added),
                bytes=len(added), lines=added.count(b'\n'), sha256=sha(added), prepared_unix=time.time())
            save(state_path, state)
            settle_pending(source, destination, state_path, state)
        return dict(source_dir=str(source), destination_dir=str(destination), pending=state['pending'],
                    files=state['files'], copy_count=len(state['copies']))
