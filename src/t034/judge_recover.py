"""Prepare and execute the single explicitly authorized T034 judge recovery.

Prepare/check do not change the active journals or send requests. Recovery
preserves the original bytes, activates successful prior rows, and reserves one
same-payload request. An attempted recovery can never be issued a second time.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
import threading
import time
import uuid

from src.t034.runner import OUT, ROOT, digest, encoded, load_plan, save, sha
from src.t034.grade import BudgetJournal, fingerprint, judge_label
from src.t021.judge import Wrapper
from src.t024.grade import EVALUATOR, EVALUATOR_SHA256, JUDGE, ReplayWrapper, valid_raw, verified_probe

FAILED_ID = 21
COPIED_IDS = list(range(1, FAILED_ID))


def byte_rows(path):
    body = Path(path).read_bytes()
    if body and not body.endswith(b'\n'):
        raise RuntimeError('An incident JSONL has an incomplete final row')
    lines = body.splitlines(keepends=True)
    if any(not line.strip() for line in lines):
        raise ValueError('Blank incident journal rows are not permitted')
    return body, [(json.loads(line), line) for line in lines]


def write_new(path, body):
    with Path(path).open('xb') as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())


def replace_bytes(path, body):
    temporary = Path(path).with_name(Path(path).name + '.' + uuid.uuid4().hex + '.tmp')
    write_new(temporary, body)
    temporary.replace(path)


def inspect_original(journal_path, score_path, plan, ph, results=None):
    journal_body, events = byte_rows(journal_path)
    score_body, score_lines = byte_rows(score_path)
    starts, ends = {}, {}
    for row, _ in events:
        target = starts if row.get('event') == 'request_start' else ends if row.get('event') == 'request_end' else None
        rid = row.get('request_id')
        if target is None or type(rid) is not int or rid in target:
            raise ValueError('Invalid original incident journal identity')
        target[rid] = row
    if set(starts) != set(range(1, 22)) or starts.keys() != ends.keys():
        raise ValueError('Recovery is authorized only for the settled original 21-request journal')
    if any(ends[rid].get('success') is not True for rid in COPIED_IDS):
        raise ValueError('An earlier original request is not a successful response')
    if ends[FAILED_ID].get('success') is not False or ends[FAILED_ID].get('error_type') != 'APIConnectionError':
        raise ValueError('Original request21 is not the authorized APIConnectionError incident')
    for rid, start in starts.items():
        if (start.get('label') != ends[rid].get('label') or start.get('payload_sha256') != digest(start['payload'])
                or start.get('sdk_max_retries') != 0):
            raise ValueError('Original request payload/label/retry identity differs')
        if any(start['payload'].get(key) != JUDGE[key] for key in ('model', 'max_tokens', 'temperature')):
            raise ValueError('Original standing judge configuration differs')
    cases = {case['sample_id']: case for case in plan['cases']}
    if results is None:
        from src.t034.runner import collect_results
        results = collect_results(Path(journal_path).parent, plan, ph)
    pending, valid_lines = [], []
    keys = set()
    for row, line in score_lines:
        key = row['sample_id'], row['arm']
        if (key in keys or key not in results or row.get('plan_sha256') != ph
                or row.get('evaluator_sha256') != EVALUATOR_SHA256
                or row['generation_fingerprint'] != fingerprint(results[key], cases[key[0]])):
            raise ValueError('Original score generation identity differs')
        keys.add(key)
        if row.get('unresolved_judge') is True:
            if row.get('score') is not None or row.get('execution_failure'):
                raise ValueError('An original pending score is not an unresolved standing judgment')
            pending.append((row, line))
        elif not valid_raw(row, dict(sample_id=key[0], input=cases[key[0]]['analysis_input']), row['predicted_answer']):
            raise ValueError('An original completed standing score is invalid')
        else:
            valid_lines.append(line)
    if len(score_lines) != 54 or len(valid_lines) != 51 or len(pending) != 3:
        raise ValueError('Recovery is authorized only for 51 valid labels and three pending labels')
    sid, prediction = pending[0][0]['sample_id'], pending[0][0]['predicted_answer']
    if (not sid.endswith('0413') or {row['arm'] for row, _ in pending} != {'U', 'I', 'J'}
            or any(row['sample_id'] != sid or row['predicted_answer'] != prediction for row, _ in pending)
            or starts[FAILED_ID]['label'] != judge_label(ph, sid, prediction)):
        raise ValueError('Pending labels do not match the authorized same-answer mmlb0413 incident')
    if prediction != '45%':
        raise ValueError('Authorized incident prediction differs from 45%')
    active_events = b''.join(line for row, line in events if row['request_id'] in COPIED_IDS)
    return dict(journal_body=journal_body, score_body=score_body, active_events=active_events,
                active_scores=b''.join(valid_lines), pending=pending, starts=starts, ends=ends,
                sample_id=sid, prediction=prediction, cases=cases, results=results)


def prepare(args):
    plan, ph = load_plan(args.plan, verify_images=False)
    if args.incident.exists():
        raise FileExistsError('Incident directory already exists; use check without overwriting originals')
    original = inspect_original(args.plan.parent / 'judge_requests.jsonl', args.plan.parent / 'judgments.jsonl', plan, ph)
    verified_probe()
    args.incident.mkdir(parents=True)
    bodies = dict(judge_requests_original=original['journal_body'], judgments_pending=original['score_body'],
                  judge_requests_active_prepared=original['active_events'], judgments_active_prepared=original['active_scores'])
    files = {}
    for name, body in bodies.items():
        path = args.incident / (name + '.jsonl')
        write_new(path, body)
        files[str(path)] = sha(path)
    start = original['starts'][FAILED_ID]
    manifest = dict(version=1, experiment='T034', plan_path=str(args.plan), plan_sha256=ph,
                    incident_directory=str(args.incident), authorized_recovery_requests=1,
                    sample_id=original['sample_id'], prediction=original['prediction'], failed_request_id=FAILED_ID,
                    successful_copied_ids=COPIED_IDS, original_physical_requests=21,
                    valid_scores_preserved=51, pending_logical_scores=3,
                    original_failed_label=start['label'], payload_sha256=start['payload_sha256'],
                    recovery_active_request_id=21, physical_study_serial=22, sdk_max_retries=0,
                    judge=JUDGE, failed_unknown_usage=True, files=files,
                    reason='Exactly one explicitly authorized same-payload recovery of APIConnectionError request21; no evaluator, model, or payload changes.')
    save(args.incident / 'prepare_manifest.json', manifest)
    sources = {str(Path(__file__).resolve()): sha(__file__)}
    for name in ('src/t034/grade.py', 'src/t034/runner.py', 'src/t021/judge.py', 'src/t024/grade.py', 'evaluation/evaluate_responses.py'):
        sources[str(ROOT / name)] = sha(ROOT / name)
    save(args.incident / 'recovery_freeze.json', dict(plan_sha256=ph, sources=sources,
        resources={str(args.incident / 'prepare_manifest.json'): sha(args.incident / 'prepare_manifest.json'), **files},
        evaluator_sha256=EVALUATOR_SHA256, prepared_unix=time.time(), recovery_api_calls=0,
        active_journal_changed=False, active_scores_changed=False))
    return check(args)


def check(args):
    plan, ph = load_plan(args.plan, verify_images=False)
    frozen = json.loads((args.incident / 'recovery_freeze.json').read_text())
    if frozen['plan_sha256'] != ph or frozen['evaluator_sha256'] != EVALUATOR_SHA256 or sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError('Recovery plan/evaluator freeze differs')
    for category in ('sources', 'resources'):
        for name, expected in frozen[category].items():
            if sha(name) != expected:
                raise ValueError(f'Frozen recovery {category} changed: {name}')
    manifest = json.loads((args.incident / 'prepare_manifest.json').read_text())
    if manifest['plan_sha256'] != ph or manifest['judge'] != JUDGE or manifest['authorized_recovery_requests'] != 1:
        raise ValueError('Recovery authorization manifest differs')
    active_journal = args.plan.parent / 'judge_requests.jsonl'
    active_scores = args.plan.parent / 'judgments.jsonl'
    if sha(active_journal) == sha(args.incident / 'judge_requests_original.jsonl') and sha(active_scores) == sha(args.incident / 'judgments_pending.jsonl'):
        state = 'original_active_unchanged'
    elif sha(active_journal) == sha(args.incident / 'judge_requests_active_prepared.jsonl') and sha(active_scores) == sha(args.incident / 'judgments_active_prepared.jsonl'):
        state = 'activated_unattempted'
    elif (args.incident / 'recovery_attempt.json').exists():
        state = json.loads((args.incident / 'recovery_attempt.json').read_text())['status']
    else:
        raise RuntimeError('Active files match neither original nor reviewed preparation')
    return dict(prepared=True, state=state, manifest_sha256=sha(args.incident / 'prepare_manifest.json'),
                freeze_sha256=sha(args.incident / 'recovery_freeze.json'), sample_id=manifest['sample_id'],
                same_payload_sha256=manifest['payload_sha256'], authorized_new_requests=1,
                active_request_namespace=21, physical_study_serial=22, api_allowed=False)


def recover(args):
    checked = check(args)
    receipt_path = args.incident / 'recovery_attempt.json'
    if receipt_path.exists():
        raise RuntimeError('This incident recovery was already reserved or attempted; no automatic second request')
    if checked['state'] not in ('original_active_unchanged', 'activated_unattempted'):
        raise RuntimeError('Unexpected incident state before recovery')
    plan, ph = load_plan(args.plan, verify_images=False)
    manifest = json.loads((args.incident / 'prepare_manifest.json').read_text())
    from src.t034.runner import collect_results
    results = collect_results(args.plan.parent, plan, ph)
    original = inspect_original(args.incident / 'judge_requests_original.jsonl', args.incident / 'judgments_pending.jsonl', plan, ph, results)
    if original['active_events'] != (args.incident / 'judge_requests_active_prepared.jsonl').read_bytes() or original['active_scores'] != (args.incident / 'judgments_active_prepared.jsonl').read_bytes():
        raise ValueError('Prepared active files do not preserve original successful rows byte for byte')
    incident_entry = dict(directory=str(args.incident), original_requests_sha256=sha(args.incident / 'judge_requests_original.jsonl'),
        original_scores_sha256=sha(args.incident / 'judgments_pending.jsonl'), failed_request_id=21,
        successful_copied_ids=COPIED_IDS, failed_unknown_usage=True, recovery_active_request_id=21,
        physical_study_serial=22)
    incident_path = args.plan.parent / 'judging_incidents.json'
    if incident_path.exists():
        if json.loads(incident_path.read_text()) != dict(incidents=[incident_entry]):
            raise ValueError('An existing judging incident manifest differs')
    if len(original['starts']) + 1 > plan['config']['judge_hard_cap']:
        raise ValueError('The authorized recovery would exceed the study judge hard cap')
    import httpx
    from openai import OpenAI
    # Opening a client performs no request; secrets are read only in recover.
    client = OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url, max_retries=0, timeout=600,
                    http_client=httpx.Client(trust_env=False, follow_redirects=False))
    active_journal = args.plan.parent / 'judge_requests.jsonl'
    active_scores = args.plan.parent / 'judgments.jsonl'
    try:
        if checked['state'] == 'original_active_unchanged':
            replace_bytes(active_journal, original['active_events'])
            replace_bytes(active_scores, original['active_scores'])
        save(incident_path, dict(incidents=[incident_entry]))
        receipt = dict(status='attempt_reserved', plan_sha256=ph, manifest_sha256=sha(args.incident / 'prepare_manifest.json'),
                       freeze_sha256=sha(args.incident / 'recovery_freeze.json'), reserved_unix=time.time(),
                       original_failed_request_id=21, recovery_active_request_id=21, physical_study_serial=22,
                       payload_sha256=manifest['payload_sha256'], max_retries=0, authorized_new_requests=1)
        write_new(receipt_path, encoded(receipt) + b'\n')
        try:
            journal = BudgetJournal(active_journal, plan['config']['authorized_judge_limit'], threading.Event())
            if journal.count != 20:
                raise ValueError('Recovery active journal is not exactly the 20 preserved successful requests')
            start = original['starts'][21]
            wrapper = Wrapper(client, journal, start['label'])
            wrapper.create(**start['payload'])
            recovered_start, recovered_end = journal.starts[21], journal.ends[21]
            if recovered_start['payload_sha256'] != start['payload_sha256'] or recovered_start['payload'] != start['payload']:
                raise ValueError('Recovery request changed the original standing judge payload')
            from evaluation.evaluate_responses import normalize_pages, process_item
            sample = original['cases'][manifest['sample_id']]['analysis_input']
            exact, by_question = {}, defaultdict(list)
            for case in plan['cases']:
                item = case['analysis_input']
                exact[item['doc_id'], item['question'], normalize_pages(item['evidence_pages'])] = item
                by_question[item['doc_id'], item['question']].append(item)
            replay = ReplayWrapper(recovered_start, recovered_end)
            raw = process_item(dict(input=sample, final_answer=manifest['prediction'], processed_response=manifest['prediction']),
                               replay, JUDGE['model'], exact, by_question, 512, 0., True)
            replacements = []
            for pending, _ in original['pending']:
                row = dict(pending, raw_result=raw, score=raw.get('score'), raw_judge_score=raw.get('score'),
                           unresolved_judge=False, judge_truncated=replay.truncated, automatic_retry=False,
                           judgment_source=dict(kind='explicitly_authorized_incident_recovery', physical_request=True,
                               original_failed_request_id=21, active_request_id=21, physical_study_serial=22,
                               incident_manifest_sha256=sha(args.incident / 'prepare_manifest.json')))
                if not valid_raw(row, dict(sample_id=row['sample_id'], input=sample), manifest['prediction']):
                    raise RuntimeError('Authorized recovery returned an unresolved standing judgment')
                replacements.append(encoded(row) + b'\n')
            replace_bytes(active_scores, original['active_scores'] + b''.join(replacements))
            receipt.update(status='recovered_valid', completed_unix=time.time(), raw_result_sha256=digest(raw),
                           completed_logical_labels=3, new_physical_requests=1)
            save(receipt_path, receipt)
        except BaseException as exc:
            # Keep all 51 old valid labels and restore the original three nulls.
            replace_bytes(active_scores, original['score_body'])
            receipt.update(status='recovery_failed_stop_no_retry', completed_unix=time.time(),
                           error_type=type(exc).__name__, pending_logical_labels=3, new_physical_requests=1)
            save(receipt_path, receipt)
            raise
    finally:
        client.close()
    return dict(status='recovered_valid', physical_study_serial=22, active_request_id=21,
                same_payload_sha256=manifest['payload_sha256'], valid_logical_labels=54,
                new_physical_requests=1, automatic_second_attempt=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'check', 'recover'))
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    parser.add_argument('--incident', type=Path, default=OUT / 'judging_incident_01')
    parser.add_argument('--base-url', default='https://llm-api.net/v1')
    parser.add_argument('--api-key-file', type=Path, default=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key'))
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    args.incident = args.incident.resolve()
    with (args.plan.parent / '.grading.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = prepare(args) if args.mode == 'prepare' else check(args) if args.mode == 'check' else recover(args)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
