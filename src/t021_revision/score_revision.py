"""Reuse exact old judgments and grade only changed revision answer strings.

``prepare`` is CPU-only. ``score`` is the explicit external-call entry point;
``--reuse-only`` writes reused judgments without creating an API client.
``analyze`` writes solely under the independent revision analysis directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import logging
from pathlib import Path
import threading
from types import SimpleNamespace

from src.t021.judge import Journal, MODEL, Wrapper, append, fingerprint, valid_judgment
from src.t021.prepare import ROOT, digest, verify_freeze
from src.t021_revision.reextract import (METHODS, REVISION, file_record, immutable_rows,
    read_rows, safe_revision, sha_bytes, verify_extraction, write_json)


def cohort_and_results(revision):
    source, extraction = verify_extraction(revision)
    original = Path(source['original_dir'])
    frozen = verify_freeze(original)
    cohort = {row['sample_id']: row for row in read_rows(original / 'cohort.jsonl')}
    results = {(method, row['sample_id']): row for method in METHODS
               for row in read_rows(Path(revision) / 'formal' / method / 'results.jsonl')}
    return original, frozen, cohort, results


def compatible_old(score, old, cohort_row, evaluator_sha):
    raw = score.get('raw_result')
    sample = cohort_row['input']
    return bool(score.get('method') == old['method'] and score.get('sample_id') == old['sample_id']
        and score.get('generation_fingerprint') == fingerprint(old, cohort_row)
        and score.get('predicted_answer') == old['predicted_answer']
        and score.get('unresolved_judge') is False and score.get('judge_truncated') is False
        and score.get('judge_model') == MODEL and score.get('judge_max_tokens') == 512
        and score.get('judge_temperature') == 0 and score.get('add_notanswerable') is True
        and score.get('evaluator_sha256') == evaluator_sha and valid_judgment(raw)
        and raw.get('predicted_answer') == old['predicted_answer']
        and raw.get('ground_truth') == sample['answer']
        and raw.get('doc_id') == sample['doc_id'] and raw.get('question') == sample['question']
        and raw.get('evidence_pages') == sample['evidence_pages'])


def old_judgments(original, cohort, evaluator_sha):
    candidates = {}
    originals = {(method, row['sample_id']): row for method in METHODS
                 for row in read_rows(original / 'formal' / method / 'results.jsonl')}
    for method in METHODS:
        path = original / 'formal' / method / 'scores.jsonl'
        source_hash = file_record(path)['sha256']
        for line_number, line in enumerate(path.read_bytes().splitlines(), 1):
            if not line.strip():
                continue
            score = json.loads(line)
            key = method, score['sample_id']
            old = originals.get(key)
            if old and compatible_old(score, old, cohort[key[1]], evaluator_sha):
                identity = (*key, score['predicted_answer'])
                reference = dict(path=str(path), line=line_number, file_sha256=source_hash,
                                 line_sha256=sha_bytes(line), generation_fingerprint=score['generation_fingerprint'])
                previous = candidates.get(identity)
                if not previous or score['attempt'] > previous[0]['attempt']:
                    candidates[identity] = score, reference
    return originals, candidates


def prepare(revision=REVISION):
    revision = safe_revision(revision)
    original, frozen, cohort, results = cohort_and_results(revision)
    probes_path = original / 'judge_probes.json'
    probes = json.loads(probes_path.read_text())
    expected = dict(model=MODEL, max_tokens=512, temperature=0, evaluator_sha256=frozen['evaluator_sha256'])
    if probes.get('passed') != 9 or probes.get('total') != 9 or any(probes.get(key) != value for key, value in expected.items()):
        raise ValueError('Existing nine judge probes are not valid for this unchanged evaluator')
    originals, candidates = old_judgments(original, cohort, frozen['evaluator_sha256'])
    plan = []
    for key, row in results.items():
        method, sid = key
        old = originals[key]
        changed = row['predicted_answer'] != old['predicted_answer']
        previous = candidates.get((*key, row['predicted_answer']))
        if not changed and not previous:
            raise ValueError(f'Unchanged answer lacks a compatible valid original judgment; no new call authorized: {key}')
        plan.append(dict(method=method, sample_id=sid, generation_fingerprint=fingerprint(row, cohort[sid]),
            input_sha256=cohort[sid]['input_sha256'], answer_sha256=sha_bytes(row['predicted_answer'].encode()),
            answer_changed=changed, execution_status_changed=row['execution_status'] != old['execution_status'],
            mode='reuse_original_judgment' if previous else 'judge_changed_answer',
            reuse_source=previous[1] if previous else None))
    plan_path = revision / 'score_plan.jsonl'
    immutable_rows(plan_path, plan)
    manifest = dict(version='T021_revision_v2_score_plan',
        extraction_manifest=file_record(revision / 'extraction_manifest.json'), plan=file_record(plan_path),
        probe_reuse=dict(source=file_record(probes_path), new_probe_calls=0, **expected),
        judge=dict(model=MODEL, max_tokens=512, temperature=0, add_notanswerable=True, sdk_max_retries=0),
        counts={method: dict(Counter(row['mode'] for row in plan if row['method'] == method)) for method in METHODS})
    target = revision / 'score_plan_manifest.json'
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError('Existing score plan differs')
    write_json(target, manifest)
    return manifest


def score_record(row, cohort_row, result, *, truncated, attempt, source, old_score=None):
    valid = valid_judgment(result) and not truncated
    failure = row['execution_status'] != 'success'
    return dict(sample_id=row['sample_id'], method=row['method'], group=cohort_row['group'],
        predicted_answer=row['predicted_answer'], execution_status=row['execution_status'],
        generation_fingerprint=fingerprint(row, cohort_row),
        score=0 if failure else result['score'] if valid else None,
        raw_judge_score=result.get('score'), raw_result=result, unresolved_judge=not valid,
        judge_truncated=truncated, execution_failure=failure, overlay_version='execution_failure_zero_v1',
        judge_model=MODEL, judge_max_tokens=512, judge_temperature=0, add_notanswerable=True,
        evaluator_sha256=source['evaluator_sha256'], attempt=attempt,
        revision_version='T021_revision_v2', judgment_source=source,
        judgment_reused=source['kind'] == 'original_exact_answer_judgment',
        old_generation_fingerprint=row['revision']['old_generation_fingerprint'],
        old_raw_judge_score=old_score.get('raw_judge_score') if old_score else None,
        old_report_score=old_score.get('score') if old_score else None,
        utc=datetime.now(timezone.utc).isoformat())


def ensure_evaluator_result(result, row, sample):
    if result.get('ground_truth') != sample['answer'] or result.get('predicted_answer') != row['predicted_answer']:
        raise ValueError(f'Evaluator identity/text drift: {row["method"]}/{row["sample_id"]}')


class ReplayWrapper:
    """Re-run only local evaluator plumbing for an already durable API response."""
    def __init__(self, start, end):
        self.start, self.end, self.truncated = start, end, False
        self.payload_mismatch = False

    def create(self, **kwargs):
        if kwargs != self.start['payload'] or digest(kwargs) != self.start['payload_sha256']:
            self.payload_mismatch = True
            raise ValueError('Recovered request prompt differs from the exact current answer')
        if not self.end.get('success'):
            raise RuntimeError('Judge transport failed: ' + self.end['error_type'])
        choice = self.end['response']['choices'][0]
        self.truncated = choice['finish_reason'] == 'length'
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=choice['finish_reason'],
            message=SimpleNamespace(content=choice['message']['content']))])


def score(revision=REVISION, *, reuse_only=False, workers=12, max_attempts=2,
          base_url='https://llm-api.net/v1', api_key_file=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key')):
    revision = safe_revision(revision)
    if not 1 <= workers <= 12 or max_attempts < 1:
        raise ValueError('Use 1–12 workers and a positive attempt limit')
    prepare(revision)
    original, frozen, cohort, results = cohort_and_results(revision)
    originals, candidates = old_judgments(original, cohort, frozen['evaluator_sha256'])
    original_latest = {}
    for method in METHODS:
        for old_score in read_rows(original / 'formal' / method / 'scores.jsonl'):
            original_latest[(method, old_score['sample_id'])] = old_score
    plan = read_rows(revision / 'score_plan.jsonl')
    plan_by_key = {(entry['method'], entry['sample_id']): entry for entry in plan}
    lock = threading.RLock()
    latest = {}
    with (revision / 'score_revision.lock').open('a') as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(revision / 'judge_requests.jsonl')
        for method in METHODS:
            for record in read_rows(revision / 'formal' / method / 'scores.jsonl'):
                key = method, record['sample_id']
                if key not in results or record['generation_fingerprint'] != fingerprint(results[key], cohort[key[1]]):
                    raise ValueError(f'Existing revision score has a changed generation: {key}')
                if key in latest and record['attempt'] <= latest[key]['attempt']:
                    raise ValueError('Non-increasing revision judge attempt')
                latest[key] = record

        def store(record):
            append(revision / 'formal' / record['method'] / 'scores.jsonl', record, lock)
            with lock:
                latest[(record['method'], record['sample_id'])] = record

        def completed(key):
            record = latest.get(key)
            return bool(record and record.get('unresolved_judge') is False
                        and not record.get('judge_truncated') and valid_judgment(record.get('raw_result')))

        for entry in plan:
            key = entry['method'], entry['sample_id']
            if completed(key) or entry['mode'] != 'reuse_original_judgment':
                continue
            previous, reference = candidates[(*key, results[key]['predicted_answer'])]
            if reference != entry['reuse_source']:
                raise ValueError('Planned reuse judgment changed')
            store(score_record(results[key], cohort[key[1]], previous['raw_result'], truncated=False,
                attempt=latest[key]['attempt'] + 1 if key in latest else 0,
                source=dict(kind='original_exact_answer_judgment', evaluator_sha256=frozen['evaluator_sha256'], **reference),
                old_score=previous))

        # Importing the unchanged evaluator is local; this does not create a client.
        from evaluation.evaluate_responses import load_ground_truth, process_item
        exact, by_question = load_ground_truth(str(frozen['dataset']))
        starts = {event['request_id']: event for event in journal.events if event['event'] == 'request_start'}
        for event in journal.events:
            if event['event'] != 'request_end':
                continue
            start = starts[event['request_id']]
            parts = start['label'].split(':')
            if len(parts) != 4 or parts[0] != 'revision_v2':
                raise ValueError('Unexpected request in independent revision journal')
            _, method, sid, attempt_text = parts
            key, attempt = (method, sid), int(attempt_text)
            if key not in results or plan_by_key[key]['mode'] != 'judge_changed_answer':
                raise ValueError('Unchanged/unknown answer has a new judge request')
            if completed(key) or (key in latest and latest[key]['attempt'] >= attempt):
                continue
            wrapper = ReplayWrapper(start, event)
            sample = cohort[sid]['input']
            result = process_item(dict(input=sample, final_answer=results[key]['predicted_answer'],
                processed_response=results[key]['predicted_answer']), wrapper, MODEL, exact, by_question, 512, 0., True)
            if wrapper.payload_mismatch:
                raise ValueError('Recovered request payload does not match the frozen evaluator; no retry authorized')
            ensure_evaluator_result(result, results[key], sample)
            store(score_record(results[key], cohort[sid], result, truncated=wrapper.truncated, attempt=attempt,
                source=dict(kind='recovered_durable_revision_response', request_id=event['request_id'],
                            evaluator_sha256=frozen['evaluator_sha256']), old_score=original_latest.get(key)))

        jobs = [results[key] for key, entry in plan_by_key.items()
                if entry['mode'] == 'judge_changed_answer' and not completed(key)]
        if jobs and not reuse_only:
            import httpx
            from openai import OpenAI
            logging.getLogger('httpx').setLevel(logging.WARNING)

            def work(row):
                key = row['method'], row['sample_id']
                sample = cohort[key[1]]['input']
                base_attempt = latest[key]['attempt'] + 1 if key in latest else 0
                for attempt in range(base_attempt, base_attempt + max_attempts):
                    wrapper = Wrapper(client, journal, f'revision_v2:{key[0]}:{key[1]}:{attempt}')
                    result = process_item(dict(input=sample, final_answer=row['predicted_answer'],
                        processed_response=row['predicted_answer']), wrapper, MODEL, exact, by_question, 512, 0., True)
                    ensure_evaluator_result(result, row, sample)
                    record = score_record(row, cohort[key[1]], result, truncated=wrapper.truncated,
                        attempt=attempt, source=dict(kind='new_changed_answer_judgment',
                        evaluator_sha256=frozen['evaluator_sha256']), old_score=original_latest.get(key))
                    store(record)
                    if not record['unresolved_judge']:
                        break
                return key

            with OpenAI(api_key=Path(api_key_file).read_text().strip(), base_url=base_url,
                        timeout=120, max_retries=0,
                        http_client=httpx.Client(trust_env=False, follow_redirects=False)) as client:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for future in as_completed([pool.submit(work, row) for row in jobs]):
                        method, sid = future.result()
                        print(json.dumps(dict(method=method, sample_id=sid, event='revision_judgment_saved')), flush=True)
        unresolved = [dict(method=key[0], sample_id=key[1]) for key in results if not completed(key)]
        status = dict(version='T021_revision_v2_score_status', expected=len(results),
                      resolved=len(results) - len(unresolved), unresolved=unresolved,
                      complete=not unresolved, reuse_only=reuse_only,
                      physical_judge_requests=journal.count, requested_new_answer_jobs=len(jobs))
        write_json(revision / 'scoring_status.json', status)
        return status


def analyze(revision=REVISION):
    revision = safe_revision(revision)
    original, frozen, cohort, results = cohort_and_results(revision)
    from src.t021.analyze import analyze as original_analyze
    score_index = {}
    for method in METHODS:
        for record in read_rows(revision / 'formal' / method / 'scores.jsonl'):
            score_index[(method, record['sample_id'])] = record
    if set(score_index) != set(results) or any(record.get('unresolved_judge') is not False
            or record.get('judge_truncated') or not valid_judgment(record.get('raw_result'))
            for record in score_index.values()):
        raise ValueError('Revision judgments are missing or unresolved; final analysis withheld')
    common_path, cohort_path = original / 'common200.jsonl', original / 'cohort.jsonl'
    old = original_analyze({m: original / 'formal' / m / 'results.jsonl' for m in METHODS},
        {m: original / 'formal' / m / 'scores.jsonl' for m in METHODS}, cohort_path, common_path, original)
    new = original_analyze({m: revision / 'formal' / m / 'results.jsonl' for m in METHODS},
        {m: revision / 'formal' / m / 'scores.jsonl' for m in METHODS}, cohort_path, common_path, original)
    directory = revision / 'analysis'
    write_json(directory / 'metrics_old.json', old)
    write_json(directory / 'metrics_new.json', new)
    write_json(directory / 'paired_common200.json', dict(old=old['paired_common200'], new=new['paired_common200']))
    differences = {method: {scope: dict(
        old_correct=old['methods'][method][scope]['all']['correct'],
        new_correct=new['methods'][method][scope]['all']['correct'],
        old_accuracy=old['methods'][method][scope]['all']['accuracy'],
        new_accuracy=new['methods'][method][scope]['all']['accuracy'])
        for scope in ('planned', 'common200')} for method in METHODS}
    write_json(directory / 'old_new_comparison.json', differences)
    return differences


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'score', 'analyze'))
    parser.add_argument('--revision-dir', type=Path, default=REVISION)
    parser.add_argument('--reuse-only', action='store_true')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--max-attempts', type=int, default=2)
    parser.add_argument('--base-url', default='https://llm-api.net/v1')
    parser.add_argument('--api-key-file', type=Path, default=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key'))
    args = parser.parse_args()
    if args.phase == 'prepare':
        value = prepare(args.revision_dir)
    elif args.phase == 'score':
        value = score(args.revision_dir, reuse_only=args.reuse_only, workers=args.workers,
                      max_attempts=args.max_attempts, base_url=args.base_url, api_key_file=args.api_key_file)
    else:
        value = analyze(args.revision_dir)
    print(json.dumps(value, ensure_ascii=False, indent=2))
