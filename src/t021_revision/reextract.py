"""Bind and re-extract all retained T021 responses into an independent revision."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path

from src.t021.judge import fingerprint
from src.t021.prepare import OUT as ORIGINAL, ROOT, digest, verify_freeze

REVISION = ORIGINAL / 'revision_v2'
METHODS = ('sd', 'sdp', 'docmemo', 'doclens')


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def file_record(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=sha_bytes(raw))


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete journal; inspect before resuming: {path}')
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def immutable_rows(path, rows):
    path = Path(path)
    raw = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'Existing revision output differs; preserve it and investigate: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def safe_revision(path, original=ORIGINAL):
    path, original = Path(path).resolve(), Path(original).resolve()
    if path == original or original / 'formal' == path or original / 'formal' in path.parents:
        raise ValueError('Revision destination must be separate from original formal results')
    return path


def trace_raw(row):
    trace_path = Path(row['trace_path'])
    stored = trace_path.read_bytes()
    record = dict(path=str(trace_path.resolve()), bytes=len(stored), sha256=sha_bytes(stored))
    if row.get('trace_sha256') and row['trace_sha256'] != record['sha256']:
        raise ValueError(f'Original trace hash differs: {trace_path}')
    trace = json.loads(gzip.decompress(stored) if trace_path.suffix == '.gz' else stored)
    if row['method'] == 'doclens':
        raw = row.get('raw_final_response') or ''
        candidates = [value for event in trace.get('stage_calls', [])
                      if event.get('stage') == 'Adjudicator' for value in event.get('responses', [])]
        official = trace.get('official_result', {}).get('adjudicator_response')
        if official:
            candidates.append(official)
        if raw and raw not in candidates:
            raise ValueError(f'DocLens final response is not bound to trace: {row["sample_id"]}')
    else:
        qa = [event.get('raw_content') or '' for event in trace.get('trace', [])
              if event.get('event') == 'qa_raw']
        raw = qa[-1] if qa else ''
    if not isinstance(raw, str):
        raise TypeError('Retained final model response must be a string')
    record.update(raw_sha256=sha_bytes(raw.encode()), raw_chars=len(raw),
                  sample_id=row['sample_id'], method=row['method'])
    return raw, record


def assert_record(record):
    if file_record(record['path']) != {key: record[key] for key in ('path', 'bytes', 'sha256')}:
        raise ValueError(f'Bound input changed: {record["path"]}')


def verify_sources(revision=REVISION):
    revision = safe_revision(revision)
    manifest = json.loads((revision / 'source_manifest.json').read_text())
    verify_freeze(Path(manifest['original_dir']))
    for record in manifest['files'].values():
        assert_record(record)
    for record in manifest['traces']:
        assert_record(record)
    return manifest


def prepare(revision=REVISION, original=ORIGINAL):
    revision, original = safe_revision(revision, original), Path(original).resolve()
    if (revision / 'source_manifest.json').exists():
        return verify_sources(revision)
    verify_freeze(original)
    cohort = {row['sample_id']: row for row in read_rows(original / 'cohort.jsonl')}
    common = {row['sample_id'] for row in read_rows(original / 'common200.jsonl')}
    paths = [original / name for name in ('freeze.json', 'run_freeze.json', 'cohort.jsonl',
                                         'common200.jsonl', 'judge_probes.json')]
    paths += [ROOT / name for name in ('src/t021_revision/response.py',
              'src/t021_revision/reextract.py', 'src/t021_revision/score_revision.py',
              'src/t021/judge.py', 'src/t021/analyze.py', 'evaluation/evaluate_responses.py')]
    traces, counts = [], {}
    for method in METHODS:
        directory = original / 'formal' / method
        paths += [directory / name for name in ('results.jsonl', 'scores.jsonl', 'requests.jsonl')]
        results = read_rows(directory / 'results.jsonl')
        ids = [row['sample_id'] for row in results]
        expected = common if method == 'doclens' else set(cohort)
        if len(ids) != len(expected) or set(ids) != expected or any(row['method'] != method for row in results):
            raise ValueError(f'Original identity set is incomplete or duplicated: {method}')
        for row in results:
            if row['input'] != cohort[row['sample_id']]['input']:
                raise ValueError(f'Original input differs from frozen identity: {method}/{row["sample_id"]}')
            _, record = trace_raw(row)
            traces.append(record)
        counts[method] = len(results)
    manifest = dict(version='T021_revision_v2_sources', original_dir=str(original), revision_dir=str(revision),
                    created_utc=datetime.now(timezone.utc).isoformat(), counts=counts,
                    files={str(path.resolve()): file_record(path) for path in paths}, traces=traces,
                    policy='Original formal outputs remain immutable; all successes and failures are re-extracted from retained raw responses.')
    write_json(revision / 'source_manifest.json', manifest)
    return manifest


def extract(revision=REVISION):
    revision = safe_revision(revision)
    manifest = verify_sources(revision)
    from src.t021_revision.response import extract_final
    original = Path(manifest['original_dir'])
    cohort = {row['sample_id']: row for row in read_rows(original / 'cohort.jsonl')}
    outputs, counts = {}, {}
    for method in METHODS:
        revised, changes = [], []
        source = original / 'formal' / method / 'results.jsonl'
        for old in read_rows(source):
            raw, record = trace_raw(old)
            parsed = extract_final(raw, finish_reason=old.get('final_finish_reason')) if raw else dict(
                answer='', status='missing_terminal', response_type='no_raw_response',
                repair=None, reason='No retained final QA response; original generation exception remains a failure.')
            if not isinstance(parsed.get('answer'), str):
                raise TypeError('Revision parser did not return a string answer')
            new = copy.deepcopy(old)
            new.update(predicted_answer=parsed['answer'], final_answer=parsed['answer'],
                       final_extraction=parsed, execution_status='success' if parsed['status'] == 'success' else 'failed')
            sid = old['sample_id']
            new['revision'] = dict(version='T021_revision_v2', source_results_file=str(source),
                source_results_sha256=manifest['files'][str(source.resolve())]['sha256'],
                old_predicted_answer=old['predicted_answer'], old_execution_status=old['execution_status'],
                old_final_extraction=old['final_extraction'], old_error=old.get('error'),
                old_generation_fingerprint=fingerprint(old, cohort[sid]), raw_source=record,
                answer_changed=old['predicted_answer'] != new['predicted_answer'],
                execution_status_changed=old['execution_status'] != new['execution_status'],
                source_manifest_sha256=file_record(revision / 'source_manifest.json')['sha256'])
            new['revision']['new_generation_fingerprint'] = fingerprint(new, cohort[sid])
            if new['revision']['answer_changed'] or new['revision']['execution_status_changed']:
                changes.append(dict(sample_id=sid, method=method, group=old['group'],
                    old_predicted_answer=old['predicted_answer'], new_predicted_answer=new['predicted_answer'],
                    old_execution_status=old['execution_status'], new_execution_status=new['execution_status'],
                    old_generation_fingerprint=new['revision']['old_generation_fingerprint'],
                    new_generation_fingerprint=new['revision']['new_generation_fingerprint'],
                    answer_changed=new['revision']['answer_changed'], execution_status_changed=new['revision']['execution_status_changed'],
                    old_final_extraction=old['final_extraction'], new_final_extraction=parsed, raw_source=record))
            revised.append(new)
        directory = revision / 'formal' / method
        for name, rows in (('results.jsonl', revised), ('changes.jsonl', changes)):
            immutable_rows(directory / name, rows)
            outputs[f'{method}/{name}'] = file_record(directory / name)
        counts[method] = dict(total=len(revised), changed_rows=len(changes),
                             changed_answers=sum(row['revision']['answer_changed'] for row in revised),
                             changed_statuses=sum(row['revision']['execution_status_changed'] for row in revised),
                             execution_failures=sum(row['execution_status'] != 'success' for row in revised))
    result = dict(version='T021_revision_v2_extraction', source_manifest_sha256=file_record(revision / 'source_manifest.json')['sha256'],
                  parser_sha256=file_record(ROOT / 'src/t021_revision/response.py')['sha256'], counts=counts, outputs=outputs)
    path = revision / 'extraction_manifest.json'
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError('Existing extraction manifest differs')
    write_json(path, result)
    return result


def verify_extraction(revision=REVISION):
    manifest = verify_sources(revision)
    extraction = json.loads((Path(revision) / 'extraction_manifest.json').read_text())
    if extraction['source_manifest_sha256'] != file_record(Path(revision) / 'source_manifest.json')['sha256']:
        raise ValueError('Extraction source manifest changed')
    for record in extraction['outputs'].values():
        assert_record(record)
    return manifest, extraction


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'extract'))
    parser.add_argument('--revision-dir', type=Path, default=REVISION)
    args = parser.parse_args()
    value = prepare(args.revision_dir) if args.phase == 'prepare' else extract(args.revision_dir)
    print(json.dumps({'phase': args.phase, 'revision_dir': str(args.revision_dir), 'counts': value['counts']}, ensure_ascii=False))
