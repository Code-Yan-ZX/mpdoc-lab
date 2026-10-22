"""Independently verify the completed revision without model or API calls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from src.t021.analyze import analyze as original_analyze
from src.t021.judge import MODEL, fingerprint, valid_judgment
from src.t021.prepare import ROOT, digest, verify_freeze
from src.t021_revision.reextract import (METHODS, REVISION, file_record, immutable_rows,
    read_rows, safe_revision, sha_bytes, trace_raw, verify_extraction, write_json)
from src.t021_revision.response import extract_final


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, method, attempts=False):
    result = {}
    for row in rows:
        sid = row['sample_id']
        require(row['method'] == method, f'Method mismatch: {method}/{sid}')
        if sid in result:
            require(attempts and row['attempt'] > result[sid]['attempt'], f'Duplicate identity/attempt: {method}/{sid}')
        result[sid] = row
    return result


def expected_payload(sample, prediction):
    # The exact original evaluator f-string; its complete source hash is checked.
    prompt = f"""Question: {sample['question']}
Predicted Answer: {prediction}
Ground Truth Answer: {sample['answer']}

Please evaluate if the predicted answer is correct compared to the ground truth.
Score the answer on:
Binary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect

Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {{"binary_correctness": 1}}"""
    return dict(model=MODEL, messages=[dict(role='user', content=prompt)], max_tokens=512, temperature=0.)


def valid_score(score, row, case, evaluator_sha):
    raw = score.get('raw_result')
    require(score['generation_fingerprint'] == fingerprint(row, case), 'Score generation fingerprint mismatch')
    require(score['predicted_answer'] == row['predicted_answer'] and score['execution_status'] == row['execution_status'], 'Score answer/status mismatch')
    require(score.get('unresolved_judge') is False and score.get('judge_truncated') is False and valid_judgment(raw), 'Unresolved, truncated or invalid raw judgment')
    require(score.get('judge_model') == MODEL and score.get('judge_max_tokens') == 512
            and score.get('judge_temperature') == 0 and score.get('add_notanswerable') is True
            and score.get('evaluator_sha256') == evaluator_sha, 'Judge configuration differs')
    sample = case['input']
    require(raw['predicted_answer'] == row['predicted_answer'] and raw['ground_truth'] == sample['answer']
            and raw['doc_id'] == sample['doc_id'] and raw['question'] == sample['question']
            and raw['evidence_pages'] == sample['evidence_pages'], 'Raw judgment identity/GT/text differs')
    require(score['raw_judge_score'] == raw['score'], 'Raw judge score changed')
    failure = row['execution_status'] != 'success'
    require(score['execution_failure'] == failure and score['score'] == (0 if failure else raw['score']), 'Failure-zero overlay differs')


def audit_locked(revision):
    status = json.loads((revision / 'scoring_status.json').read_text())
    require(status.get('complete') is True and not status.get('unresolved'), 'Wait for completed, resolved scoring')
    source, extraction = verify_extraction(revision)
    original = Path(source['original_dir'])
    metadata = verify_freeze(original)
    bound_inputs = {}

    def bind(path):
        record = file_record(path)
        bound_inputs[record['path']] = record
        return record

    frozen = json.loads((revision / 'freeze.json').read_text())
    for relative, expected in frozen['files'].items():
        require(bind(ROOT / relative)['sha256'] == expected, f'Revision frozen input changed: {relative}')
    old_run = json.loads((original / 'run_freeze.json').read_text())
    for relative, expected in old_run['config']['source_sha256'].items():
        require(bind(ROOT / relative)['sha256'] == expected, f'Original frozen source changed: {relative}')
    for name in ('freeze.json', 'source_manifest.json', 'extraction_manifest.json',
                 'score_plan.jsonl', 'score_plan_manifest.json', 'scoring_status.json', 'judge_requests.jsonl'):
        bind(revision / name)
    for record in source['files'].values():
        bound_inputs[record['path']] = record
    plan_manifest = json.loads((revision / 'score_plan_manifest.json').read_text())
    for key in ('plan', 'extraction_manifest'):
        require(bind(plan_manifest[key]['path']) == plan_manifest[key], f'Score plan binding differs: {key}')
    probe = plan_manifest['probe_reuse']
    require(bind(probe['source']['path']) == probe['source'] and probe['new_probe_calls'] == 0, 'Probe reuse binding differs')
    old_probe = json.loads(Path(probe['source']['path']).read_text())
    require(old_probe['passed'] == old_probe['total'] == 9 and old_probe['evaluator_sha256'] == metadata['evaluator_sha256'], 'Old judge probes not valid')
    cohort = {row['sample_id']: row for row in read_rows(original / 'cohort.jsonl')}
    common = {row['sample_id'] for row in read_rows(original / 'common200.jsonl')}
    plans = {}
    for row in read_rows(revision / 'score_plan.jsonl'):
        key = row['method'], row['sample_id']
        require(key not in plans, 'Duplicate scoring-plan identity')
        plans[key] = row
    old_results, new_results, old_scores, new_scores = {}, {}, {}, {}
    changed, reused, recovered, retracted = set(), set(), set(), set()
    changes_by_method, all_new_score_rows = {}, {}
    generation_fields = ('calls', 'reading_pages', 'qa_reading_pages', 'image_exposures', 'prompt_tokens',
                         'completion_tokens', 'elapsed_seconds', 'model_http_seconds', 'request_ids')
    for method in METHODS:
        for base in (original, revision):
            for name in ('results.jsonl', 'scores.jsonl'):
                bind(base / 'formal' / method / name)
        old_results[method] = index(read_rows(original / 'formal' / method / 'results.jsonl'), method)
        new_results[method] = index(read_rows(revision / 'formal' / method / 'results.jsonl'), method)
        old_scores[method] = index(read_rows(original / 'formal' / method / 'scores.jsonl'), method, True)
        score_rows = read_rows(revision / 'formal' / method / 'scores.jsonl')
        all_new_score_rows[method] = score_rows
        new_scores[method] = index(score_rows, method, True)
        expected = common if method == 'doclens' else set(cohort)
        require(set(old_results[method]) == set(new_results[method]) == set(old_scores[method])
                == set(new_scores[method]) == expected, f'Final identity set differs: {method}')
        changes_by_method[method] = index(read_rows(revision / 'formal' / method / 'changes.jsonl'), method)
        bind(revision / 'formal' / method / 'changes.jsonl')
        for sid, old in old_results[method].items():
            key, new, case = (method, sid), new_results[method][sid], cohort[sid]
            require(old['input'] == new['input'] == case['input'], 'Frozen sample input changed')
            raw, record = trace_raw(old)
            parsed = extract_final(raw, finish_reason=old.get('final_finish_reason')) if raw else dict(
                answer='', status='missing_terminal', response_type='no_raw_response', repair=None,
                reason='No retained final QA response; original generation exception remains a failure.')
            require(new['final_extraction'] == parsed and new['predicted_answer'] == parsed['answer']
                    and new['execution_status'] == ('success' if parsed['status'] == 'success' else 'failed'), 'Re-extraction differs from bound raw/parser')
            history = new['revision']
            require(history['raw_source'] == record and history['old_predicted_answer'] == old['predicted_answer']
                    and history['old_execution_status'] == old['execution_status']
                    and history['old_final_extraction'] == old['final_extraction'], 'Revision original/raw provenance differs')
            require(history['source_manifest_sha256'] == bound_inputs[str((revision / 'source_manifest.json').resolve())]['sha256'], 'Row source-manifest binding differs')
            require(history['old_generation_fingerprint'] == fingerprint(old, case)
                    and history['new_generation_fingerprint'] == fingerprint(new, case), 'Stored revision fingerprints differ')
            require(all(new.get(field) == old.get(field) for field in generation_fields), 'Original generation cost/request fields changed')
            valid_score(old_scores[method][sid], old, case, metadata['evaluator_sha256'])
            valid_score(new_scores[method][sid], new, case, metadata['evaluator_sha256'])
            plan = plans[key]
            answer_changed = old['predicted_answer'] != new['predicted_answer']
            require(plan['answer_changed'] == answer_changed and plan['generation_fingerprint'] == fingerprint(new, case)
                    and plan['answer_sha256'] == sha_bytes(new['predicted_answer'].encode())
                    and plan['input_sha256'] == case['input_sha256'], 'Plan answer identity differs')
            if answer_changed:
                changed.add(key)
                require(plan['mode'] == 'judge_changed_answer' and sid in changes_by_method[method], 'Changed answer not scheduled for judge')
            else:
                reused.add(key)
                require(plan['mode'] == 'reuse_original_judgment', 'Unchanged answer scheduled for a new judge')
            if old['execution_status'] == 'failed' and new['execution_status'] == 'success':
                recovered.add(key)
            elif old['execution_status'] == 'success' and new['execution_status'] == 'failed':
                retracted.add(key)
    expected_keys = {(method, sid) for method in METHODS for sid in new_results[method]}
    require(set(plans) == expected_keys and len(expected_keys) == frozen['all_response_count'] == 3473, 'Plan/full population differs')
    require(len(changed) == 112 and len(reused) == 3361, 'Expected changed/reused population differs')

    events = read_rows(revision / 'judge_requests.jsonl')
    starts, ends, by_label = {}, {}, {}
    for event in events:
        require(event['event'] in ('request_start', 'request_end'), 'Unexpected judge journal event')
        table = starts if event['event'] == 'request_start' else ends
        request_id = event['request_id']
        require(request_id not in table, 'Duplicate physical request event')
        table[request_id] = event
    require(set(starts) == set(ends), 'Unsettled judge request IDs')
    judged_keys, request_labels = set(), set()
    costs = dict(scope='Retained-raw revision and changed-answer judging; pilot and original generation excluded',
                 new_generation_calls=0, new_gpu_service_seconds=0,
                 reused_original_judgments=len(reused), new_judged_answer_identities=len(changed),
                 physical_judge_requests=len(starts), successful_physical_responses=0,
                 known_prompt_tokens=0, known_completion_tokens=0, usage_unknown_requests=0,
                 http_seconds_sum=0., judge_truncated_responses=0, per_method={})
    method_costs = defaultdict(lambda: Counter(requests=0, known_prompt_tokens=0, known_completion_tokens=0,
                                              usage_unknown_requests=0, http_seconds_sum=0.))
    for request_id, start in starts.items():
        end = ends[request_id]
        require(start['label'] == end['label'] and start['label'] not in request_labels, 'Duplicate/mismatched judge request label')
        request_labels.add(start['label'])
        parts = start['label'].split(':')
        require(len(parts) == 4 and parts[0] == 'revision_v2', 'Unexpected independent request label')
        _, method, sid, attempt_text = parts
        key = method, sid
        require(key in changed and start['sdk_max_retries'] == 0, 'Judge request for an unchanged/unknown answer')
        sample = cohort[sid]['input']
        payload = expected_payload(sample, new_results[method][sid]['predicted_answer'])
        require(start['payload'] == payload and start['payload_sha256'] == digest(start['payload']), 'Judge payload/prompt/answer/config differs')
        judged_keys.add(key)
        by_label[start['label']] = (request_id, start, end)
        costs['http_seconds_sum'] += end['seconds']
        method_costs[method]['http_seconds_sum'] += end['seconds']
        method_costs[method]['requests'] += 1
        response = end.get('response') or {}
        costs['successful_physical_responses'] += int(end.get('success') is True)
        costs['judge_truncated_responses'] += sum(choice.get('finish_reason') == 'length' for choice in response.get('choices', []))
        usage = response.get('usage') or {}
        if not all(isinstance(usage.get(field), (int, float)) for field in ('prompt_tokens', 'completion_tokens')):
            costs['usage_unknown_requests'] += 1
            method_costs[method]['usage_unknown_requests'] += 1
        else:
            for field in ('prompt_tokens', 'completion_tokens'):
                costs['known_' + field] += usage[field]
                method_costs[method]['known_' + field] += usage[field]
    require(judged_keys == changed, 'New physical judge identities do not exactly match changed answers')
    costs['judge_wall_clock_seconds'] = max(end['unix'] for end in ends.values()) - min(start['unix'] for start in starts.values()) if starts else 0.
    costs['per_method'] = {method: dict(values) for method, values in method_costs.items()}
    costs['note'] = 'Original generation costs stay in original metrics and copied generation fields; they are not charged a second time here.'

    for method in METHODS:
        old_score_path = original / 'formal' / method / 'scores.jsonl'
        old_lines = old_score_path.read_bytes().splitlines()
        old_score_file_sha = file_record(old_score_path)['sha256']
        for score in all_new_score_rows[method]:
            sid, key = score['sample_id'], (method, score['sample_id'])
            new, old = new_results[method][sid], old_results[method][sid]
            reference = score['judgment_source']
            if reference['kind'] == 'original_exact_answer_judgment':
                require(key in reused and score['judgment_reused'] is True, 'Changed answer reused an old judgment')
                require(Path(reference['path']).resolve() == old_score_path.resolve()
                        and reference['file_sha256'] == old_score_file_sha, 'Old judge file reference changed')
                line = old_lines[reference['line'] - 1]
                previous = json.loads(line)
                require(sha_bytes(line) == reference['line_sha256']
                        and previous['method'] == method and previous['sample_id'] == sid
                        and previous['predicted_answer'] == new['predicted_answer']
                        and previous['raw_result'] == score['raw_result'], 'Reused old judge line/text/raw result differs')
                valid_score(previous, old, cohort[sid], metadata['evaluator_sha256'])
                require(score['old_raw_judge_score'] == previous['raw_judge_score']
                        and score['old_report_score'] == previous['score'], 'Reused previous score metadata changed')
            else:
                require(key in changed and score['judgment_reused'] is False, 'Unchanged answer received a new judgment')
                label = f'revision_v2:{method}:{sid}:{score["attempt"]}'
                require(label in by_label, 'New score lacks a corresponding physical request')
                request_id, start, end = by_label[label]
                if not score['unresolved_judge']:
                    require(end.get('success') is True, 'Resolved score came from a failed physical response')
                    choice = end['response']['choices'][0]
                    require(choice['finish_reason'] != 'length'
                            and choice['message']['content'].strip() == score['raw_result']['explanation'], 'New score does not match durable judge response')
                require(score['old_raw_judge_score'] == old_scores[method][sid]['raw_judge_score'], 'Original raw judge score not preserved')

    def effect(keys):
        values = [(old_scores[m][sid]['score'], new_scores[m][sid]['score']) for m, sid in sorted(keys)]
        return dict(count=len(values), old_correct=sum(old for old, new in values),
                    new_correct=sum(new for old, new in values), gained=sum(new > old for old, new in values),
                    lost=sum(new < old for old, new in values))

    effects = {method: dict(recovered=effect({key for key in recovered if key[0] == method}),
                           retracted=effect({key for key in retracted if key[0] == method}),
                           all_changes=effect({key for key in changed if key[0] == method})) for method in METHODS}
    metric_args = (original / 'cohort.jsonl', original / 'common200.jsonl', original)
    old_metrics = original_analyze({m: original / 'formal' / m / 'results.jsonl' for m in METHODS},
        {m: original / 'formal' / m / 'scores.jsonl' for m in METHODS}, *metric_args)
    new_metrics = original_analyze({m: revision / 'formal' / m / 'results.jsonl' for m in METHODS},
        {m: revision / 'formal' / m / 'scores.jsonl' for m in METHODS}, *metric_args)
    for name, metrics in (('metrics_old.json', old_metrics), ('metrics_new.json', new_metrics)):
        path = revision / 'analysis' / name
        if path.exists():
            bind(path)
            require(json.loads(path.read_text()) == metrics, 'Published revision analysis differs from independent recomputation')

    diagnostic = original / 'diagnostic'
    for name in ('freeze.json', 'cohort.jsonl', 'worksheet.jsonl'):
        bind(diagnostic / name)
    diagnostic_freeze = json.loads((diagnostic / 'freeze.json').read_text())
    diagnostic_rows = read_rows(diagnostic / 'cohort.jsonl')
    require(len(diagnostic_rows) == diagnostic_freeze['count'] == 72
            and file_record(diagnostic / 'cohort.jsonl')['sha256'] == diagnostic_freeze['cohort_sha256'], 'Old diagnostic72 cohort hash changed')
    membership = [(row['sample_id'], row['diagnostic_stratum']) for row in diagnostic_rows]
    require(digest(membership) == diagnostic_freeze['membership_sha256']
            and [sid for sid, stratum in membership] == diagnostic_freeze['selected_ids'], 'Diagnostic72 membership/order changed')
    diagnostic_changes = []
    for row in diagnostic_rows:
        sid = row['sample_id']
        require(row['input'] == cohort[sid]['input'] and row['generation_fingerprint'] == fingerprint(old_results['sdp'][sid], cohort[sid]), 'Diagnostic original identity/fingerprint differs')
        require(row['sdp_score'] == old_scores['sdp'][sid]['score'], 'Diagnostic original score differs')
        prefix = 'NA' if row['input']['answer'] == 'Not answerable' else 'answerable'
        new_stratum = prefix + ('_correct' if new_scores['sdp'][sid]['score'] == 1 else '_wrong')
        diagnostic_changes.append(dict(sample_id=sid, old_diagnostic_stratum=row['diagnostic_stratum'],
            new_diagnostic_stratum=new_stratum, old_score=row['sdp_score'], new_score=new_scores['sdp'][sid]['score'],
            old_execution_status=row['execution_status'], new_execution_status=new_results['sdp'][sid]['execution_status'],
            answer_changed=('sdp', sid) in changed, membership_unchanged=True,
            old_generation_fingerprint=row['generation_fingerprint'], new_generation_fingerprint=fingerprint(new_results['sdp'][sid], cohort[sid])))
    diagnostic_summary = dict(count=72, membership_unchanged=True, original_membership_sha256=diagnostic_freeze['membership_sha256'],
        old_strata=dict(Counter(row['old_diagnostic_stratum'] for row in diagnostic_changes)),
        new_strata=dict(Counter(row['new_diagnostic_stratum'] for row in diagnostic_changes)),
        stratum_changed_ids=[row['sample_id'] for row in diagnostic_changes if row['old_diagnostic_stratum'] != row['new_diagnostic_stratum']],
        note='Same frozen 72 members and order; no reselection and no original diagnostic file edits. Causal evidence review remains pending.')
    immutable_rows(revision / 'diagnostic72_revision.jsonl', diagnostic_changes)
    write_json(revision / 'diagnostic72_summary.json', diagnostic_summary)
    result = dict(version='T021_revision_v2_independent_audit', passed=True,
        checked_utc=datetime.now(timezone.utc).isoformat(), total_responses=len(expected_keys),
        changed_answers=len(changed), reused_original_judgments=len(reused),
        recovered_count=len(recovered), retracted_count=len(retracted), physical_judge_requests=len(starts),
        unresolved_physical_requests=0, unchanged_answers_with_new_requests=0,
        original_sources_and_all_trace_hashes_verified=True, original_generation_fields_unchanged=True,
        new_extraction_and_score_fingerprints_verified=True, exact_original_judge_line_reuse_verified=True,
        complete_new_judge_payloads_verified=True, correctness_effects=effects,
        metrics=dict(old=old_metrics, new=new_metrics), diagnostic72=diagnostic_summary,
        caveat='Extraction-only revision of the same model outputs; it does not resolve missing evidence, chat-round exhaustion, length failures or timeouts.')
    write_json(revision / 'audit.json', result)
    write_json(revision / 'costs.json', costs)
    for name in ('audit.json', 'costs.json', 'diagnostic72_revision.jsonl', 'diagnostic72_summary.json'):
        bind(revision / name)
    bind(Path(__file__))
    write_json(revision / 'report_inputs.json', dict(version='T021_revision_v2_audit_inputs',
        files=bound_inputs, source_manifest_trace_count=len(source['traces']),
        all_transitive_trace_hashes_verified=True, no_new_model_calls_in_audit=True))
    return result, costs


def audit(revision=REVISION):
    revision = safe_revision(revision)
    with (revision / 'score_revision.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Scoring is active; wait before auditing append journals') from exc
        return audit_locked(revision)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision-dir', type=Path, default=REVISION)
    args = parser.parse_args()
    result, costs = audit(args.revision_dir)
    print(json.dumps({key: result[key] for key in ('passed', 'total_responses', 'changed_answers',
        'reused_original_judgments', 'recovered_count', 'retracted_count', 'physical_judge_requests')}, ensure_ascii=False))
    print(json.dumps(costs, ensure_ascii=False))
