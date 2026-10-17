"""Lossless T017 successful-call journals; archive only after formal PID exits.

Only immediate ``*.jsonl`` files are included. Gzip headers are deterministic;
large journals split into 8 MiB raw fragments, each well below git's 50 MB limit.
Verification reads the archive only. Restoration refuses different/extra files.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t017.runtime import proc

ART=Path(os.environ.get('ARTIFACT_ROOT','/home/yzx/doct/artifacts'))
DEFAULT_JOURNALS=ART/'t017/call_journals'
DEFAULT_ARCHIVE=ROOT/'research/results/T017/journal_archive'
DEFAULT_PROCESS=ROOT/'research/results/T017/formal_generation_process.json'
RAW_FRAGMENT_BYTES=8*1024*1024
MAX_COMPRESSED_BYTES=50_000_000
FORMAT='t017-call-journals-gzip-v1'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _gzip(raw):
    buffer=io.BytesIO()
    with gzip.GzipFile(filename='',mode='wb',fileobj=buffer,compresslevel=9,mtime=0) as handle:handle.write(raw)
    return buffer.getvalue()


def _name(name,suffix):
    if not isinstance(name,str) or Path(name).name!=name or name in {'','.','..'} or not name.endswith(suffix):
        raise ValueError('Unsafe archive filename')
    return name


def require_terminal(process_record):
    """Check the same PID/start-ticks handle; never infer terminal from a timeout."""
    raw=process_record.read_bytes();record=json.loads(raw)
    if type(record.get('pid')) is not int or type(record.get('start_ticks')) is not int:
        raise ValueError('Formal generation record has no valid process handle')
    live=proc(record['pid'])
    if live is not None and live['start_ticks']==record['start_ticks']:
        raise RuntimeError('Formal generation process is still live; do not seal its journals')
    return dict(record_sha256=_sha(raw),pid=record['pid'],start_ticks=record['start_ticks'],
        record_path=str(process_record.absolute()),terminal_observation='recorded process absent, zombie, or PID reused')


def _snapshot(directory):
    paths=sorted(directory.glob('*.jsonl'))
    if not paths:raise ValueError('No successful-call JSONL journals found')
    files=[]
    for path in paths:
        _name(path.name,'.jsonl');digest=hashlib.sha256();size=lines=0
        with path.open('rb') as handle:
            for line in handle:
                row=json.loads(line)
                if (not isinstance(row,dict) or not isinstance(row.get('raw'),str)
                        or not isinstance(row.get('usage'),dict) or not isinstance(row.get('finish_reason'),str)
                        or row.get('error')):
                    raise ValueError(f'Journal does not contain a retained successful response: {path.name}')
                digest.update(line);size+=len(line);lines+=1
        files.append(dict(filename=path.name,sha256=digest.hexdigest(),bytes=size,lines=lines))
    return files


def verify(archive_directory):
    """Read-only check of all compressed fragments and reconstructed file bytes."""
    archive_directory=Path(archive_directory).absolute()
    index=json.loads((archive_directory/'index.json').read_text())
    if index.get('format')!=FORMAT or index.get('compression')!={'codec':'gzip','level':9,'mtime':0,'filename':''}:
        raise ValueError('Unsupported journal archive format')
    if index.get('limits')!={'raw_fragment_bytes':RAW_FRAGMENT_BYTES,'max_compressed_bytes_exclusive':MAX_COMPRESSED_BYTES}:
        raise ValueError('Unexpected journal archive limits')
    filenames=[];fragments=[]
    for file in index['files']:
        filenames.append(_name(file['filename'],'.jsonl'));digest=hashlib.sha256();size=lines=0;last=b''
        if not file['fragments']:raise ValueError('A journal needs at least one fragment, including empty files')
        for fragment in file['fragments']:
            name=_name(fragment['filename'],'.gz')
            if name!=f'part-{len(fragments):05d}.gz':raise ValueError('Fragment names/order are not contiguous')
            fragments.append(name);compressed=(archive_directory/name).read_bytes()
            if (len(compressed)!=fragment['compressed_bytes'] or _sha(compressed)!=fragment['compressed_sha256']
                    or len(compressed)>=MAX_COMPRESSED_BYTES):raise ValueError(f'Compressed fragment mismatch: {name}')
            if compressed[:8]!=b'\x1f\x8b\x08\x00\x00\x00\x00\x00':raise ValueError('Nondeterministic gzip header')
            raw=gzip.decompress(compressed)
            if (len(raw)!=fragment['raw_bytes'] or _sha(raw)!=fragment['raw_sha256'] or fragment['offset']!=size
                    or len(raw)>RAW_FRAGMENT_BYTES):raise ValueError(f'Restored fragment mismatch: {name}')
            digest.update(raw);size+=len(raw);lines+=raw.count(b'\n')
            if raw:last=raw[-1:]
        if last and last!=b'\n':lines+=1
        if size!=file['bytes'] or digest.hexdigest()!=file['sha256'] or lines!=file['lines']:
            raise ValueError(f'Reconstructed journal mismatch: {file["filename"]}')
    if filenames!=sorted(set(filenames)):raise ValueError('Journal filenames must be sorted and unique')
    if sorted(path.name for path in archive_directory.glob('*.gz'))!=fragments:raise ValueError('Unexpected/missing gzip fragments')
    if index['n_files']!=len(filenames) or index['source_bytes']!=sum(file['bytes'] for file in index['files']):
        raise ValueError('Journal archive totals mismatch')
    return index


def archive(journal_directory=DEFAULT_JOURNALS,archive_directory=DEFAULT_ARCHIVE,process_record=DEFAULT_PROCESS):
    journal_directory,archive_directory,process_record=map(lambda p:Path(p).absolute(),(journal_directory,archive_directory,process_record))
    terminal=require_terminal(process_record)
    files=_snapshot(journal_directory)
    if archive_directory.exists():
        index=verify(archive_directory)
        previous=[{key:file[key] for key in ('filename','sha256','bytes','lines')} for file in index['files']]
        if previous!=files or index['formal_generation_terminal']!=terminal:
            raise FileExistsError('Existing journal archive is bound to different files/process record')
        return index
    archive_directory.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.journal-archive-',dir=archive_directory.parent))
    try:
        number=0;entries=[]
        for file in files:
            entry=dict(file,fragments=[]);offset=0
            with (journal_directory/file['filename']).open('rb') as handle:
                while True:
                    raw=handle.read(RAW_FRAGMENT_BYTES)
                    if not raw and entry['fragments']:break
                    compressed=_gzip(raw)
                    if len(compressed)>=MAX_COMPRESSED_BYTES:raise ValueError('Compressed fragment exceeds git file size bound')
                    name=f'part-{number:05d}.gz';number+=1;(staging/name).write_bytes(compressed)
                    entry['fragments'].append(dict(filename=name,offset=offset,raw_bytes=len(raw),raw_sha256=_sha(raw),
                        compressed_bytes=len(compressed),compressed_sha256=_sha(compressed)))
                    offset+=len(raw)
                    if not raw:break
            entries.append(entry)
        index=dict(format=FORMAT,source_directory=str(journal_directory),n_files=len(files),source_bytes=sum(file['bytes'] for file in files),
            formal_generation_terminal=terminal,compression=dict(codec='gzip',level=9,mtime=0,filename=''),
            limits=dict(raw_fragment_bytes=RAW_FRAGMENT_BYTES,max_compressed_bytes_exclusive=MAX_COMPRESSED_BYTES),files=entries)
        (staging/'index.json').write_text(json.dumps(index,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
        verify(staging)
        if _snapshot(journal_directory)!=files or require_terminal(process_record)!=terminal:
            raise ValueError('Journals/process binding changed while archiving')
        if archive_directory.exists():raise FileExistsError('Journal archive appeared concurrently')
        staging.rename(archive_directory)
    finally:
        if staging.exists():shutil.rmtree(staging)
    return index


def _matches(path,file):
    if path.stat().st_size!=file['bytes'] or _file_sha(path)!=file['sha256']:
        raise FileExistsError(f'Refusing to overwrite different journal: {path}')


def restore(archive_directory=DEFAULT_ARCHIVE,journal_directory=DEFAULT_JOURNALS):
    archive_directory,journal_directory=map(lambda p:Path(p).absolute(),(archive_directory,journal_directory))
    index=verify(archive_directory);expected={file['filename'] for file in index['files']}
    if journal_directory.exists():
        if {path.name for path in journal_directory.glob('*.jsonl')}-expected:
            raise FileExistsError('Extra existing JSONL journals would change reproduced cost totals')
        for file in index['files']:
            target=journal_directory/file['filename']
            if target.exists() or target.is_symlink():_matches(target,file)
    journal_directory.mkdir(parents=True,exist_ok=True)
    for file in index['files']:
        target=journal_directory/file['filename']
        if target.exists():continue
        descriptor,name=tempfile.mkstemp(prefix='.journal-restore-',dir=journal_directory);temporary=Path(name)
        try:
            with os.fdopen(descriptor,'wb') as handle:
                for fragment in file['fragments']:
                    with gzip.open(archive_directory/fragment['filename'],'rb') as data:shutil.copyfileobj(data,handle)
                handle.flush();os.fsync(handle.fileno())
            _matches(temporary,file)
            try:os.link(temporary,target)
            except FileExistsError:_matches(target,file)
        finally:
            if temporary.exists():temporary.unlink()
        _matches(target,file)
    if _snapshot(journal_directory)!=[{key:file[key] for key in ('filename','sha256','bytes','lines')} for file in index['files']]:
        raise ValueError('Restored journal set does not exactly match archive')
    return index


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal-directory',type=Path,default=DEFAULT_JOURNALS)
    parser.add_argument('--archive-directory',type=Path,default=DEFAULT_ARCHIVE)
    parser.add_argument('--process-record',type=Path,default=DEFAULT_PROCESS)
    mode=parser.add_mutually_exclusive_group();mode.add_argument('--verify',action='store_true');mode.add_argument('--restore',action='store_true')
    args=parser.parse_args()
    if args.verify:index=verify(args.archive_directory)
    elif args.restore:index=restore(args.archive_directory,args.journal_directory)
    else:index=archive(args.journal_directory,args.archive_directory,args.process_record)
    print(json.dumps(dict(mode='verify' if args.verify else 'restore' if args.restore else 'archive',files=index['n_files'],
        raw_bytes=index['source_bytes'],fragments=sum(len(file['fragments']) for file in index['files'])),ensure_ascii=False))


if __name__=='__main__':main()
