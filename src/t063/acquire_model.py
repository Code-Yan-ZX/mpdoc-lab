"""One bounded, resumable public checkpoint acquisition; no model execution."""
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ART = Path('/home/yzx/doct/artifacts/T063')
ROOT = ART/'models/InSight-doc-8B'
REPO = 'InSight-doc/InSight-doc-8B'
REV = '8821a721652050a1e85116939fea6f3a6215a0ea'
BEGUN = time.time()
DEADLINE = BEGUN + 3600
ROUTES = [('proxy', 'https://huggingface.co', 'http://127.0.0.1:7890'),
          ('direct', 'https://huggingface.co', None),
          ('hf-mirror', 'https://hf-mirror.com', None)]
EVENTS = ART/'model_acquisition_events.jsonl'


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True)+'\n')
    temp.replace(path)


def event(value):
    value = dict(unix=time.time(), **value)
    with EVENTS.open('a') as out:
        out.write(json.dumps(value, ensure_ascii=False, sort_keys=True)+'\n'); out.flush()
    print(json.dumps(value, ensure_ascii=False), flush=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def metadata():
    for label, host, proxy in ROUTES:
        try:
            handler = urllib.request.ProxyHandler({'http': proxy, 'https': proxy} if proxy else {})
            opener = urllib.request.build_opener(handler)
            url = host+'/api/models/'+REPO+'/revision/'+REV+'?blobs=true'
            request = urllib.request.Request(url, headers={'User-Agent': 'T063-checkpoint-audit/1'})
            data = json.loads(opener.open(request, timeout=25).read())
            if data.get('sha') != REV:
                raise ValueError('Provider returned another revision')
            save(ART/'model_metadata.json', data)
            event(dict(kind='metadata_received', route=label, revision=data['sha']))
            return data
        except Exception as exc:
            event(dict(kind='metadata_route_failed', route=label, error=type(exc).__name__+': '+str(exc)))
    raise RuntimeError('All public metadata routes failed')


def one(spec):
    name = spec['rfilename']; target = ROOT/name; partial = ROOT/(name+'.partial')
    expected_size = spec.get('size'); lfs = spec.get('lfs') or {}
    expected_sha = lfs.get('sha256') or lfs.get('oid')
    if isinstance(expected_sha, str):
        expected_sha = expected_sha.removeprefix('sha256:')
    if target.exists():
        value = digest(target)
        if target.stat().st_size == expected_size and (not expected_sha or value == expected_sha):
            event(dict(kind='verified_existing', file=name, bytes=expected_size))
            return dict(path=str(target), bytes=expected_size, sha256=value, expected_lfs_sha256=expected_sha,
                        hf_blob_id=spec.get('blobId'), acquired_route='existing')
        raise ValueError('Existing final file differs: '+name)
    for label, host, proxy in ROUTES:
        remaining = DEADLINE-time.time()
        if remaining <= 0:
            break
        url = host+'/'+REPO+'/resolve/'+REV+'/'+name+'?download=true'
        cmd = ['curl', '--location', '--fail', '--silent', '--show-error', '--retry', '0',
               '--connect-timeout', '20', '--max-time', str(max(1, int(remaining))),
               '--speed-limit', '1024', '--speed-time', '60', '--continue-at', '-', '--output', str(partial)]
        cmd += ['--proxy', proxy] if proxy else ['--noproxy', '*']
        cmd += [url]
        event(dict(kind='download_start', file=name, route=label, expected_bytes=expected_size,
                   resumed_bytes=partial.stat().st_size if partial.exists() else 0))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            event(dict(kind='download_route_failed', file=name, route=label, returncode=result.returncode,
                       error=result.stderr[-1500:], saved_bytes=partial.stat().st_size if partial.exists() else 0))
            continue
        if not partial.exists() or partial.stat().st_size != expected_size:
            event(dict(kind='download_size_failed', file=name, route=label,
                       saved_bytes=partial.stat().st_size if partial.exists() else 0, expected_bytes=expected_size))
            continue
        value = digest(partial)
        if expected_sha and value != expected_sha:
            event(dict(kind='download_sha_failed', file=name, route=label, actual_sha256=value, expected_sha256=expected_sha))
            raise ValueError('LFS SHA mismatch: '+name)
        partial.replace(target)
        event(dict(kind='download_verified', file=name, route=label, bytes=expected_size, sha256=value))
        return dict(path=str(target), bytes=expected_size, sha256=value, expected_lfs_sha256=expected_sha,
                    hf_blob_id=spec.get('blobId'), acquired_route=label)
    raise RuntimeError('Bounded acquisition exhausted for '+name)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    data = metadata()
    files = [x for x in data['siblings'] if '/' not in x['rfilename']]
    event(dict(kind='selection', repository=REPO, revision=REV, files=len(files),
               expected_bytes=sum(x.get('size', 0) for x in files), deadline_unix=DEADLINE))
    records, errors = [], []
    with ThreadPoolExecutor(max_workers=4) as executor:
        pending = {executor.submit(one, x): x['rfilename'] for x in files}
        while pending:
            done, _ = wait(pending, timeout=15)
            for future in done:
                name = pending.pop(future)
                try:
                    records.append(future.result())
                except Exception as exc:
                    errors.append(dict(file=name, error=type(exc).__name__+': '+str(exc)))
            event(dict(kind='progress', verified_files=len(records), pending_files=len(pending), failed_files=len(errors),
                       disk_bytes=sum(x.stat().st_size for x in ROOT.iterdir() if x.is_file()),
                       expected_bytes=sum(x.get('size', 0) for x in files), elapsed_seconds=time.time()-BEGUN))
    receipt = dict(experiment='T063', repository=REPO, revision=REV, started_unix=BEGUN,
                   finished_unix=time.time(), deadline_unix=DEADLINE,
                   status='PASS' if not errors and len(records) == len(files) else 'FAILED',
                   files=sorted(records, key=lambda x: x['path']), errors=errors,
                   excluded_files=[x['rfilename'] for x in data['siblings'] if '/' in x['rfilename']],
                   metadata_path=str(ART/'model_metadata.json'), metadata_sha256=digest(ART/'model_metadata.json'))
    save(ART/'model_acquisition.json', receipt)
    event(dict(kind='complete', status=receipt['status'], verified_files=len(records), errors=errors))
    return 0 if receipt['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
