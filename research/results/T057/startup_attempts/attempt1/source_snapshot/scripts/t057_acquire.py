"""Acquire the pinned author checkpoint without importing a model or using a GPU.

One process, resumable partial files, bounded deadline, and verified HF identities.
Only public unauthenticated endpoints are used; signed redirect URLs are not logged.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import threading
import time
import urllib.error
import urllib.request

REPO = 'zr-wang/AgenticOCR-4B'
REVISION = '0f747ab80ac39fb0caed02247ee609877cf949a8'
ART = Path('/home/yzx/doct/artifacts/T057')
DEST = Path('/home/yzx/doct/artifacts/models/AgenticOCR-4B')
LOCK = threading.Lock()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def event(name, **fields):
    record = dict(unix=time.time(), event=name, **fields)
    with LOCK:
        with (ART / 'logs/acquisition_events.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry['size']:
        return None
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(f"blob {entry['size']}\0".encode())
    with path.open('rb') as f:
        while chunk := f.read(8 * 1024 * 1024):
            sha256.update(chunk)
            git_sha1.update(chunk)
    expected = entry.get('lfs', {}).get('sha256')
    passed = sha256.hexdigest() == expected if expected else git_sha1.hexdigest() == entry['blobId']
    if not passed:
        raise RuntimeError(f"Hash mismatch: {path.name}")
    return dict(path=str(path), size=entry['size'], sha256=sha256.hexdigest(),
                git_blob_sha1=git_sha1.hexdigest() if not expected else None,
                verification='HF LFS SHA256' if expected else 'HF Git blob SHA1', passed=True)


def validate_tensor_headers(destination, index):
    """Check shard keys, offsets, and index without loading tensor payloads."""
    mapping = index['weight_map'] if index else None
    names = sorted(set(mapping.values())) if mapping else ['model.safetensors']
    actual, dtypes, tensor_bytes = {}, {}, 0
    for name in names:
        path = destination / name
        with path.open('rb') as f:
            header_bytes = struct.unpack('<Q', f.read(8))[0]
            if not 0 < header_bytes < 64 * 1024 * 1024:
                raise RuntimeError('Invalid safetensors header size')
            header = json.loads(f.read(header_bytes))
        payload_size = path.stat().st_size - 8 - header_bytes
        intervals = []
        for key, entry in header.items():
            if key == '__metadata__':
                continue
            if key in actual:
                raise RuntimeError('Duplicate tensor across shards')
            actual[key] = name
            low, high = entry['data_offsets']
            if not 0 <= low <= high <= payload_size:
                raise RuntimeError('Invalid tensor offsets')
            intervals.append((low, high))
            tensor_bytes += high-low
            dtypes[entry['dtype']] = dtypes.get(entry['dtype'], 0)+1
        position = 0
        for low, high in sorted(intervals):
            if low != position:
                raise RuntimeError('Noncontiguous tensor payload')
            position = high
        if position != payload_size:
            raise RuntimeError('Unindexed tensor payload')
    if mapping is not None and actual != mapping:
        raise RuntimeError('Tensor keys do not match weight_map')
    if index and index.get('metadata', {}).get('total_size', tensor_bytes) != tensor_bytes:
        raise RuntimeError('Tensor bytes do not match index metadata')
    return dict(status='PASS', tensor_count=len(actual), tensor_payload_bytes=tensor_bytes,
                tensor_dtype_counts=dtypes, shard_index_checked=mapping is not None)


def acquire(entry, deadline, allow_mirror):
    name = entry['rfilename']
    if Path(name).is_absolute() or '..' in Path(name).parts:
        raise RuntimeError('Unsafe remote path')
    path = DEST / name
    path.parent.mkdir(parents=True, exist_ok=True)
    result = verify(path, entry)
    if result:
        event('existing_verified', file=name)
        return result
    if path.exists():
        raise RuntimeError(f"Unexpected existing incomplete final file: {name}")
    part = path.with_suffix(path.suffix + '.part')
    if part.exists() and part.stat().st_size > entry['size']:
        raise RuntimeError(f"Oversized partial file: {name}")
    origins = ['https://huggingface.co']
    if allow_mirror:
        origins.append('https://hf-mirror.com')
    for attempt in range(6):
        if time.time() >= deadline:
            raise TimeoutError('Acquisition deadline reached')
        if part.exists() and part.stat().st_size == entry['size']:
            result = verify(part, entry)
            part.replace(path)
            result['path'] = str(path)
            event('file_verified', file=name, bytes=entry['size'])
            return result
        origin = origins[0 if attempt < 3 else len(origins)-1]
        offset = part.stat().st_size if part.exists() else 0
        headers = {'User-Agent': 'T057-public-checkpoint-acquisition/1', 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        request = urllib.request.Request(f'{origin}/{REPO}/resolve/{REVISION}/{name}', headers=headers)
        event('download_attempt', file=name, attempt=attempt+1, origin=origin, resume_bytes=offset)
        try:
            with urllib.request.urlopen(request, timeout=min(45, max(1, deadline-time.time()))) as response:
                if offset and response.status != 206:
                    raise RuntimeError('Server ignored resume range; preserving partial file')
                if offset and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise RuntimeError('Invalid resumed Content-Range')
                with part.open('ab' if offset else 'wb') as f:
                    last = time.time()
                    while chunk := response.read(4 * 1024 * 1024):
                        if time.time() >= deadline:
                            raise TimeoutError('Acquisition deadline reached')
                        f.write(chunk)
                        offset += len(chunk)
                        if offset > entry['size']:
                            raise RuntimeError('Response exceeds pinned file size')
                        if time.time()-last >= 30:
                            event('progress', file=name, bytes=offset, total=entry['size'])
                            last = time.time()
            if offset != entry['size']:
                raise RuntimeError('Incomplete response')
            result = verify(part, entry)
            part.replace(path)
            result['path'] = str(path)
            event('file_verified', file=name, bytes=entry['size'])
            return result
        except Exception as exc:
            # Exception strings may include signed URLs; record only type and HTTP status.
            event('download_error', file=name, error_type=type(exc).__name__, http_status=getattr(exc, 'code', None))
            if attempt == 5:
                raise RuntimeError(f'Download failed for {name}: {type(exc).__name__}') from None
    raise RuntimeError('Unreachable')


def main():
    global REPO, REVISION, DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['extractor', 'mineru'], default='extractor')
    parser.add_argument('--deadline-seconds', type=int, default=3600)
    parser.add_argument('--allow-verified-mirror', action='store_true')
    args = parser.parse_args()
    if args.model == 'mineru':
        REPO = 'opendatalab/MinerU2.5-2509-1.2B'
        REVISION = '1aa090b41282e64fadd79c10572221f91ec21924'
        DEST = Path('/home/yzx/doct/artifacts/models/MinerU2.5-2509-1.2B')
    if not 60 <= args.deadline_seconds <= 7200:
        parser.error('Deadline must be 60..7200 seconds')
    (ART / 'logs').mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    lock = (ART / 'acquisition.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start = time.time()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Hard acquisition deadline')))
    signal.alarm(args.deadline_seconds)
    receipt = dict(repo=REPO, revision=REVISION, started_unix=start,
                   deadline_unix=start+args.deadline_seconds, pid=os.getpid(), gpu_calls=0,
                   allowed_origins=['https://huggingface.co'] + (['https://hf-mirror.com'] if args.allow_verified_mirror else []))
    save(ART / f'{args.model}_acquisition_started.json', receipt)
    try:
        api = f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true'
        with urllib.request.urlopen(api, timeout=40) as response:
            metadata = json.load(response)
        if metadata['sha'] != REVISION or metadata['id'] != REPO:
            raise RuntimeError('Remote identity mismatch')
        save(ART / f'{args.model}_hf_manifest.json', metadata)
        files = metadata['siblings']
        # Small files first make configuration review possible while shards download.
        files.sort(key=lambda e: e['size'])
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            verified = list(executor.map(lambda e: acquire(e, receipt['deadline_unix'], args.allow_verified_mirror), files))
        config = json.loads((DEST / 'config.json').read_text())
        index_path = DEST / 'model.safetensors.index.json'
        index = json.loads(index_path.read_text()) if index_path.exists() else None
        shards = sorted(set(index['weight_map'].values())) if index else ['model.safetensors']
        expected_arch = 'Qwen3VLForConditionalGeneration' if args.model == 'extractor' else 'Qwen2VLForConditionalGeneration'
        expected_type = 'qwen3_vl' if args.model == 'extractor' else 'qwen2_vl'
        if config['architectures'] != [expected_arch] or config['model_type'] != expected_type:
            raise RuntimeError('Unexpected model architecture')
        if shards != sorted(e['rfilename'] for e in files if e['rfilename'].endswith('.safetensors')):
            raise RuntimeError('Shard index does not match manifest')
        tensor_validation = validate_tensor_headers(DEST, index)
        receipt.update(status='complete', finished_unix=time.time(), files=verified,
                       model_type=config['model_type'], architectures=config['architectures'],
                       indexed_tensor_count=len(index['weight_map']) if index else None,
                       shards=shards, tensor_validation=tensor_validation)
        save(ART / f'{args.model}_acquisition_receipt.json', receipt)
        save(ART / f'{args.model}_verification.json', dict(
            status='PASS', model_path=str(DEST), repo_id=REPO, revision=REVISION,
            finished_unix=receipt['finished_unix'], files=[dict(path=f['path'], bytes=f['size'],
                sha256=f['sha256'], verification=f['verification']) for f in verified],
            tensor_validation=tensor_validation,
            acquisition_receipt=str(ART / f'{args.model}_acquisition_receipt.json')))
        event('acquisition_complete', file_count=len(files), elapsed_seconds=time.time()-start)
    except BaseException as exc:
        receipt.update(status='failed', finished_unix=time.time(), error_type=type(exc).__name__)
        save(ART / f'{args.model}_acquisition_failure.json', receipt)
        event('acquisition_failed', error_type=type(exc).__name__)
        raise SystemExit(1)
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
