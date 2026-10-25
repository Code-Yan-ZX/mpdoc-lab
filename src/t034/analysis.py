"""Paired T034 statistics, physical cost accounting, and source-review queue.

Run only after the complete frozen plan has durable generations and valid
standing judgments. This module never sends requests or supplies new labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from src.t034.runner import (ARMS, OUT, ROOT, collect_results, digest, load_plan,
                             read_wire, rows, save, sha, study_root)
from src.t034.grade import fingerprint, journal_entries, study_judge_count
from src.t034.runtime import session_totals
from src.t024.grade import EVALUATOR, EVALUATOR_SHA256, valid_raw

SEED = 20261025
PROTOCOL = ROOT / 'research/protocols/T034_compositional_binding.md'
NATURAL_DEV_IDS = ('0120', '0214', '0547')
TOKEN_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')
REGISTERED_GATE = dict(confirm_n=48, historical_correct_n=24, min_J_I_net=3,
                       min_J_I_cluster_ci95_lower_exclusive=0, min_J_U_net=2,
                       max_historical_correct_J_losses=1,
                       historical_correct_J_losses_not_above_each_control=True,
                       min_source_verified_natural_repair_pdf_clusters=2,
                       benefits_not_only_final_format=True)


def pdf_identity(case):
    value = case.get('pdf_sha256')
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('A physical PDF SHA256 is required for clustered uncertainty')
    return value


def usage_summary(usages):
    usages = list(usages)
    known = {key: 0 for key in TOKEN_KEYS}
    unknown = 0
    for usage in usages:
        complete = isinstance(usage, dict) and all(type(usage.get(key)) in (int, float)
                    and math.isfinite(usage[key]) and usage[key] >= 0 for key in TOKEN_KEYS)
        unknown += not complete
        for key in TOKEN_KEYS:
            value = usage.get(key) if isinstance(usage, dict) else None
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                known[key] += value
    return dict(requests=len(usages), usage_complete=unknown == 0, unknown_usage_requests=unknown,
                token_sums=known if unknown == 0 else None, known_token_sums_lower_bound=known)


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.


def selection_mask(selection):
    return dict(selected_ids=selection['selected_ids'], fallback_ids=selection['fallback_ids'],
                operands=[{key: operand[key] for key in ('operand_id', 'selected_ids', 'fallback_ids')}
                          for operand in selection['operands']])


def summarize(cases, results, scores, repetitions=10000):
    ids = [case['sample_id'] for case in cases]
    if not ids:
        return dict(n=0, physical_pdf_clusters=0, arms={}, contrasts={})
    clusters = defaultdict(list)
    for case in cases:
        clusters[pdf_identity(case)].append(case['sample_id'])
    arms = {}
    for arm in ARMS:
        arm_results = [results[sid, arm] for sid in ids]
        correct = sum(scores[sid, arm]['score'] for sid in ids)
        arms[arm] = dict(correct=correct, n=len(ids), accuracy=correct / len(ids),
                         execution_failures=sum(row['execution_status'] == 'failed' for row in arm_results),
                         execution_failure_ids=[sid for sid in ids if results[sid, arm]['execution_status'] == 'failed'],
                         final_length_n=sum(bool(row.get('final_truncated')) for row in arm_results),
                         final_length_ids=[sid for sid in ids if results[sid, arm].get('final_truncated')],
                         final_extraction_status_counts=dict(Counter((row.get('final_extraction') or {}).get('status', 'missing')
                                                                    for row in arm_results)),
                         logical_final_usage=usage_summary(row.get('usage') for row in arm_results),
                         logical_reader_plus_final_usage=usage_summary(
                             [row.get('reader_usage') for row in arm_results] + [row.get('usage') for row in arm_results]))
    contrasts = {}
    for one, zero in (('J', 'I'), ('J', 'U'), ('I', 'U')):
        delta = [scores[sid, one]['score'] - scores[sid, zero]['score'] for sid in ids]
        wins = [sid for sid, value in zip(ids, delta) if value == 1]
        losses = [sid for sid, value in zip(ids, delta) if value == -1]
        sums = np.array([(sum(scores[sid, one]['score'] - scores[sid, zero]['score'] for sid in group), len(group))
                         for group in clusters.values()], dtype=float)
        # Resample complete PDF clusters; each draw preserves all questions in
        # every sampled PDF and uses its resulting question count denominator.
        sampled = np.random.default_rng(SEED).integers(0, len(sums), size=(repetitions, len(sums)))
        draws = sums[sampled, 0].sum(axis=1) / sums[sampled, 1].sum(axis=1)
        decomposition = {'wins': defaultdict(list), 'losses': defaultdict(list)}
        both_success_ids = []
        for sid, value in zip(ids, delta):
            one_ok = results[sid, one]['execution_status'] == 'success'
            zero_ok = results[sid, zero]['execution_status'] == 'success'
            if one_ok and zero_ok:
                both_success_ids.append(sid)
            if value:
                kind = ('both_execution_success' if one_ok and zero_ok else 'first_success_other_failed'
                        if one_ok else 'first_failed_other_success' if zero_ok else 'both_failed')
                decomposition['wins' if value > 0 else 'losses'][kind].append(sid)
        same_payload = [sid for sid in ids if results[sid, one]['request_sha256'] == results[sid, zero]['request_sha256']]
        contrasts[one + '-' + zero] = dict(wins=len(wins), losses=len(losses), ties=len(ids) - len(wins) - len(losses),
            win_ids=wins, loss_ids=losses, net_correct=len(wins) - len(losses),
            accuracy_difference=float(np.mean(delta)),
            physical_pdf_cluster_ci95=np.quantile(draws, [.025, .975]).tolist(),
            bootstrap_repetitions=repetitions, bootstrap_seed=SEED,
            question_level_exact_mcnemar_reference_p=exact_mcnemar(len(wins), len(losses)),
            both_execution_success_n=len(both_success_ids),
            both_execution_success_net_correct=sum(scores[sid, one]['score'] - scores[sid, zero]['score'] for sid in both_success_ids),
            all_score_disagreements_involve_execution_failure=bool(wins or losses) and not any(
                scores[sid, one]['score'] != scores[sid, zero]['score'] for sid in both_success_ids),
            all_wins_involve_control_execution_failure=bool(wins) and all(
                results[sid, zero]['execution_status'] == 'failed' for sid in wins),
            execution_decomposition={direction: {kind: dict(n=len(values), sample_ids=values)
                                                 for kind, values in groups.items()}
                                     for direction, groups in decomposition.items()},
            identical_final_payload_n=len(same_payload),
            identical_final_payload_ids=same_payload,
            identical_payload_answer_disagreements=[sid for sid in same_payload
                if results[sid, one]['predicted_answer'] != results[sid, zero]['predicted_answer']],
            identical_payload_score_disagreements=[sid for sid in same_payload
                if scores[sid, one]['score'] != scores[sid, zero]['score']])
    return dict(n=len(ids), doc_id_count=len({case['input']['doc_id'] for case in cases}),
                physical_pdf_clusters=len(clusters), arms=arms, contrasts=contrasts)


def validate_scores(plan, ph, results, path):
    cases = {case['sample_id']: case for case in plan['cases']}
    expected = {(sid, arm) for sid in cases for arm in ARMS}
    if set(results) != expected:
        raise RuntimeError('The complete frozen plan must have all logical generations before analysis')
    scores = {}
    for row in rows(path):
        key = row['sample_id'], row['arm']
        if (key in scores or key not in expected or row.get('plan_sha256') != ph
                or row.get('generation_fingerprint') != fingerprint(results[key], cases[key[0]])):
            raise ValueError('Duplicate judgment or mismatched generation binding')
        if row.get('evaluator_sha256') != EVALUATOR_SHA256 or row.get('unresolved_judge') is not False:
            raise RuntimeError('Analysis requires valid standing judgments without unresolved labels')
        if type(row.get('score')) not in (int, float) or row['score'] not in (0, 1):
            raise ValueError('Standing judgment is not binary')
        if row.get('predicted_answer') != results[key]['predicted_answer']:
            raise ValueError('Judgment prediction differs from generation')
        if row.get('execution_failure'):
            if (results[key]['execution_status'] != 'failed' or row['score'] != 0
                    or row.get('raw_result') is not None):
                raise ValueError('Invalid execution-failure zero overlay')
        elif not valid_raw(row, dict(sample_id=key[0], input=cases[key[0]]['analysis_input']), results[key]['predicted_answer']):
            raise ValueError('Raw standing evaluator evidence differs')
        scores[key] = row
    if set(scores) != expected:
        raise RuntimeError('The complete frozen plan must have all standing judgments before analysis')
    return scores


def load_traces(plan, ph, results, output):
    readers, traces = {}, {}
    for case in plan['cases']:
        sid = case['sample_id']
        reader = json.loads((output / 'readers' / (sid + '.json')).read_text())
        if reader['sample_id'] != sid or reader['plan_sha256'] != ph:
            raise ValueError('Reader identity differs')
        readers[sid] = reader
        candidate_pools = set()
        for arm in ARMS:
            result = results[sid, arm]
            trace = json.loads(Path(result['trace_path']).read_text())
            if (trace['sample_id'] != sid or trace['arm'] != arm or trace['plan_sha256'] != ph
                    or trace['reader'] != reader or digest(reader) != result['reader_sha256']
                    or digest(trace['selection']) != result['selection_sha256'] or trace['images'] != case['images']):
                raise ValueError('Shared-reader/selection/image binding differs')
            if result.get('reader_usage') != reader.get('usage') or result.get('usage') != trace['raw_response'].get('usage'):
                raise ValueError('Logical usage differs from the shared reader or final raw response')
            candidate_pools.add(trace['selection']['candidate_pool_sha256'])
            traces[sid, arm] = trace
        if len(candidate_pools) != 1:
            raise ValueError('The three arms did not receive an identical candidate pool')
    return readers, traces


def prior_generation_costs(output):
    """Account for archived development attempts without adding score rows.

    The archived freeze intentionally refers to the pre-repair source, so the
    current generation loader must not be used to validate an archived plan.
    Its separate manifest hash and durable request/response bindings establish
    the cost identity instead. Root service sessions already cover all attempts.
    """
    manifest_path = output / 'prior_attempts.json'
    if not manifest_path.exists():
        return dict(manifest=None, attempts=[], physical_requests=[], input_sha256={})
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest.get('attempts'), list):
        raise ValueError('Invalid prior development attempt manifest')
    attempts, physical, seen_directories, seen_requests = [], [], set(), set()
    sources = {str(manifest_path): sha(manifest_path)}
    for entry in manifest['attempts']:
        directory = Path(entry['directory'])
        if not directory.is_absolute() or directory.resolve() in seen_directories:
            raise ValueError('Prior attempt directory must be absolute and unique')
        directory = directory.resolve()
        seen_directories.add(directory)
        plan_path = directory / 'plan.json'
        if sha(plan_path) != entry['plan_sha256']:
            raise ValueError('Archived development plan hash differs from its manifest')
        plan = json.loads(plan_path.read_text())
        reason = entry.get('reason')
        if (plan.get('experiment') != 'T034' or not isinstance(reason, str) or
                not (reason == 'pre-confirmation interface repair' or reason.startswith('pre-confirmation interface repair: '))):
            raise ValueError('Unexpected archived attempt identity or authorization reason')
        cases = {case['sample_id']: case for case in plan['cases']}
        starts, ends = {}, {}
        request_path = directory / 'requests.jsonl'
        for event in rows(request_path):
            target = starts if event.get('event') == 'start' else ends if event.get('event') == 'end' else None
            job = event.get('job_id')
            if target is None or job in target or event.get('plan_sha256') != entry['plan_sha256']:
                raise ValueError('Invalid archived physical generation journal identity')
            target[job] = event
        if starts.keys() != ends.keys():
            raise RuntimeError('Archived development requests are not fully settled')
        expected_count = entry.get('physical_generation_requests')
        if type(expected_count) is not int or expected_count < 0 or len(starts) != expected_count:
            raise ValueError('Archived physical request count differs from the prior-attempt manifest')
        if rows(directory / 'judge_requests.jsonl'):
            raise ValueError('Pre-confirmation interface repair must precede all formal judging')
        attempt_physical = []
        for job, end in ends.items():
            start = starts[job]
            if any(start[key] != end[key] for key in ('request_id', 'request_sha256', 'sample_id', 'stage')):
                raise ValueError('Archived generation start/end identity differs')
            sid = end['sample_id']
            if sid not in cases or cases[sid]['split'] != 'dev' or end['stage'] not in ('reader', *ARMS):
                raise ValueError('Archived interface attempt contains unauthorized confirmation requests')
            if end['request_id'] in seen_requests:
                raise ValueError('The same archived physical generation request was counted more than once')
            seen_requests.add(end['request_id'])
            if (end.get('outcome') != 'response_received' or end.get('status_code') != 200
                    or end.get('automatic_retries') != 0):
                raise RuntimeError('Archived generation has an unknown, failed or retried HTTP outcome')
            raw = json.loads(read_wire(end['response_wire']))
            attempt_physical.append(dict(request_id=end['request_id'], job_id=job, sample_id=sid,
                stage=end['stage'], split='dev', seconds=end['seconds'], usage=raw.get('usage'),
                request_sha256=end['request_sha256'], visual_tokens=cases[sid]['visual_tokens'],
                attempt_directory=str(directory), plan_sha256=entry['plan_sha256']))
        physical.extend(attempt_physical)
        attempts.append(dict(directory=str(directory), plan_sha256=entry['plan_sha256'], reason=entry['reason'],
            included_in_formal_denominator=False, physical_generation_requests=len(attempt_physical),
            physical_shared_readers=sum(row['stage'] == 'reader' for row in attempt_physical),
            physical_finals=sum(row['stage'] != 'reader' for row in attempt_physical),
            physical_generation_usage=usage_summary(row['usage'] for row in attempt_physical),
            summed_generation_request_seconds=sum(row['seconds'] for row in attempt_physical),
            physical_visual_tokens=sum(row['visual_tokens'] for row in attempt_physical)))
        sources[str(plan_path)] = sha(plan_path)
        sources[str(request_path)] = sha(request_path)
    if len(physical) > 32:
        raise ValueError('Archived pre-confirmation development exceeds its 32-request allowance')
    return dict(manifest=str(manifest_path), attempts=attempts, physical_requests=physical, input_sha256=sources)


def judging_incident_costs(output, active_journal):
    """Count archived failed physical requests once; copied successes stay active.

    Original archived basenames intentionally differ from judge_requests.jsonl,
    so the ordinary settled-active-journal scanner must not count them again.
    """
    path = output / 'judging_incidents.json'
    if not path.exists():
        return dict(incidents=[], extra_failed_requests=0, extra_unknown_usages=[], input_sha256={})
    manifest = json.loads(path.read_text())
    if not isinstance(manifest.get('incidents'), list):
        raise ValueError('Invalid judging-incident manifest')
    active_body = Path(active_journal).read_bytes()
    active = {json.loads(line)['event'] + ':' + str(json.loads(line)['request_id']): line
              for line in active_body.splitlines(keepends=True) if line.strip()}
    details, sources, seen = [], {str(path): sha(path)}, set()
    for incident in manifest['incidents']:
        directory = Path(incident['directory'])
        if not directory.is_absolute() or directory.resolve() in seen:
            raise ValueError('Judging incident directories must be absolute and unique')
        directory = directory.resolve()
        seen.add(directory)
        original_requests = directory / 'judge_requests_original.jsonl'
        original_scores = directory / 'judgments_pending.jsonl'
        if (sha(original_requests) != incident['original_requests_sha256']
                or sha(original_scores) != incident['original_scores_sha256']):
            raise ValueError('Original incident journal/score bytes differ')
        starts, ends = {}, {}
        for line in original_requests.read_bytes().splitlines(keepends=True):
            row = json.loads(line)
            target = starts if row['event'] == 'request_start' else ends if row['event'] == 'request_end' else None
            if target is None or row['request_id'] in target:
                raise ValueError('Invalid archived judging incident journal')
            target[row['request_id']] = row
            if row['request_id'] in incident['successful_copied_ids']:
                key = row['event'] + ':' + str(row['request_id'])
                if active.get(key) != line:
                    raise ValueError('Copied successful judge rows were not preserved byte for byte')
        failed_id = incident['failed_request_id']
        if (starts.keys() != ends.keys() or set(starts) != set(incident['successful_copied_ids']) | {failed_id}
                or ends[failed_id].get('success') is not False or incident.get('failed_unknown_usage') is not True
                or any(ends[rid].get('success') is not True for rid in incident['successful_copied_ids'])):
            raise ValueError('Archived judging incident failed/successful identities differ')
        recovered_key = 'request_start:' + str(incident['recovery_active_request_id'])
        if recovered_key not in active:
            raise RuntimeError('The authorized recovery has not produced a settled active physical request')
        recovered = json.loads(active[recovered_key])
        if recovered['payload_sha256'] != starts[failed_id]['payload_sha256'] or recovered['payload'] != starts[failed_id]['payload']:
            raise ValueError('Recovery payload differs from the archived original failed request')
        details.append(dict(directory=str(directory), failed_original_request_id=failed_id,
                            recovery_active_request_id=incident['recovery_active_request_id'],
                            recovery_physical_study_serial=incident['physical_study_serial'],
                            extra_failed_physical_requests=1, extra_unknown_usage_requests=1,
                            copied_successes_counted_only_in_active=len(incident['successful_copied_ids']),
                            failed_elapsed_seconds=ends[failed_id].get('seconds'), automatic_retry=False))
        sources.update({str(original_requests): sha(original_requests), str(original_scores): sha(original_scores)})
    return dict(incidents=details, extra_failed_requests=len(details), extra_unknown_usages=[None] * len(details),
                input_sha256=sources)


def physical_costs(plan, ph, output, results, readers):
    cases = {case['sample_id']: case for case in plan['cases']}
    starts, ends = {}, {}
    for event in rows(output / 'requests.jsonl'):
        target = starts if event.get('event') == 'start' else ends if event.get('event') == 'end' else None
        job = event.get('job_id')
        if target is None or job in target or event.get('plan_sha256') != ph:
            raise ValueError('Invalid, duplicate or foreign physical generation event')
        target[job] = event
    if starts.keys() != ends.keys() or len({row['request_id'] for row in starts.values()}) != len(starts):
        raise RuntimeError('Unsettled or duplicate physical generation identity')
    request_ids = {row['request_id']: row for row in ends.values()}
    aliases, duplicate_alias_events = {}, 0
    for event in rows(output / 'logical_aliases.jsonl'):
        job = event['job_id']
        if event.get('plan_sha256') != ph or event['sample_id'] not in cases or event['stage'] not in ARMS:
            raise ValueError('Foreign logical alias')
        if job in aliases:
            if aliases[job] != event:
                raise ValueError('Conflicting logical alias')
            duplicate_alias_events += 1
        aliases[job] = event
    physical = []
    for job, event in ends.items():
        start = starts[job]
        if any(start[key] != event[key] for key in ('request_id', 'request_sha256', 'sample_id', 'stage')):
            raise ValueError('Generation start/end identity differs')
        if event.get('outcome') != 'response_received' or event.get('status_code') != 200:
            raise RuntimeError('Physical generation has an unknown or failed HTTP outcome')
        if event.get('automatic_retries') != 0 or event['sample_id'] not in cases:
            raise ValueError('Unexpected generation retry or case identity')
        raw = json.loads(read_wire(event['response_wire']))
        physical.append(dict(request_id=event['request_id'], job_id=job, sample_id=event['sample_id'],
                             stage=event['stage'], split=cases[event['sample_id']]['split'],
                             seconds=event['seconds'], usage=raw.get('usage'),
                             request_sha256=event['request_sha256'], visual_tokens=cases[event['sample_id']]['visual_tokens']))
    physical_readers = [row for row in physical if row['stage'] == 'reader']
    if {row['sample_id'] for row in physical_readers} != set(cases) or len(physical_readers) != len(cases):
        raise ValueError('Every planned case must have exactly one physical shared reader')
    usage_by_request = {row['request_id']: row['usage'] for row in physical}
    for row in physical_readers:
        reader = readers[row['sample_id']]
        if reader['request_id'] != row['request_id'] or reader.get('usage') != row['usage']:
            raise ValueError('Reader usage/request identity differs from the durable physical response')
    alias_result_count = 0
    for (sid, arm), result in results.items():
        source = request_ids.get(result['request_id'])
        if (not source or source['sample_id'] != sid or source['request_sha256'] != result['request_sha256']
                or source['job_id'] != result['source_job_id']):
            raise ValueError('Logical result has no matching durable physical response')
        if result['reader_request_id'] != readers[sid]['request_id']:
            raise ValueError('Shared reader request identity differs')
        if result.get('usage') != usage_by_request[result['request_id']]:
            raise ValueError('Final usage differs from the durable physical response')
        job = f'{arm}:{sid}'
        if result['physical_request'] is True:
            if source['job_id'] != job:
                raise ValueError('Physical result has the wrong source job')
        elif result['physical_request'] is False:
            alias_result_count += 1
            alias = aliases.get(job)
            if not alias or any(alias[key] != source[key] for key in ('request_id', 'request_sha256', 'sample_id')):
                raise ValueError('Logical alias has no matching physical request')
            if alias['source_job_id'] != source['job_id']:
                raise ValueError('Logical alias source-job identity differs')
        else:
            raise ValueError('Logical result has no physical/alias indicator')
    if len(physical) + alias_result_count != len(cases) * 4:
        raise ValueError('Physical reader/final requests plus logical aliases do not cover the planned jobs')
    prior = prior_generation_costs(output)
    current_request_ids = {row['request_id'] for row in physical}
    if current_request_ids & {row['request_id'] for row in prior['physical_requests']}:
        raise ValueError('A physical generation request occurs in both formal and archived attempts')
    study_physical = prior['physical_requests'] + physical
    formal_generation_cap = len(cases) * 4
    study_generation_cap = plan['config'].get('study_generation_hard_cap', 256 if prior['attempts'] else formal_generation_cap)
    if type(study_generation_cap) is not int or not formal_generation_cap <= study_generation_cap <= 256:
        raise ValueError('T034 study generation cap must cover formal jobs and remain at most 256')
    judge_starts, judge_ends = journal_entries(output / 'judge_requests.jsonl')
    judge_incidents = judging_incident_costs(output, output / 'judge_requests.jsonl')
    active_total_judge = study_judge_count(output)
    total_judge = active_total_judge + judge_incidents['extra_failed_requests']
    occupied, unknown_sessions = session_totals(study_root(output) / 'service_sessions.jsonl')
    if unknown_sessions:
        raise RuntimeError('GPU service sessions must be settled before cost analysis')
    service_rows = rows(study_root(output) / 'service_sessions.jsonl')
    settled = [row for row in service_rows if row['event'] == 'end']
    limits = dict(generation_requests=len(physical) <= formal_generation_cap,
                  archived_development_requests=len(prior['physical_requests']) <= 32,
                  study_generation_requests=len(study_physical) <= study_generation_cap,
                  judge_requests=total_judge <= plan['config']['judge_hard_cap'],
                  formal_logical_judgments=len(results) <= plan['config']['authorized_judge_limit'],
                  gpu_occupied_seconds=occupied <= plan['config']['gpu_limit_seconds'])
    by_stage = {}
    for stage in ('reader', *ARMS):
        selected = [row for row in physical if row['stage'] == stage]
        by_stage[stage] = dict(physical_requests=len(selected), usage=usage_summary(row['usage'] for row in selected),
                              summed_request_seconds=sum(row['seconds'] for row in selected))
    return dict(physical_generation_requests=len(physical), physical_shared_readers=len(physical_readers),
                formal_physical_generation_requests=len(physical),
                prior_attempts=prior['attempts'], prior_attempt_input_sha256=prior['input_sha256'],
                prior_physical_generation_requests=len(prior['physical_requests']),
                study_physical_generation_requests=len(study_physical),
                formal_generation_hard_cap=formal_generation_cap, study_generation_hard_cap=study_generation_cap,
                physical_finals=len(physical) - len(physical_readers),
                logical_final_results=len(results), logical_final_aliases=alias_result_count,
                unique_logical_jobs=len(cases)*4, logical_arm_reader_plus_final_exposures=len(cases)*6,
                logical_alias_journal_unique=len(aliases), duplicate_alias_journal_events=duplicate_alias_events,
                physical_generation_usage=usage_summary(row['usage'] for row in physical),
                study_physical_generation_usage=usage_summary(row['usage'] for row in study_physical),
                study_summed_generation_request_seconds=sum(row['seconds'] for row in study_physical),
                study_physical_visual_tokens=sum(row['visual_tokens'] for row in study_physical),
                physical_visual_tokens=sum(row['visual_tokens'] for row in physical),
                summed_generation_request_seconds=sum(row['seconds'] for row in physical),
                by_physical_stage=by_stage,
                physical_judge_requests=len(judge_starts), study_physical_judge_requests=total_judge,
                active_study_physical_judge_requests=active_total_judge,
                archived_failed_physical_judge_requests=judge_incidents['extra_failed_requests'],
                judging_incidents=judge_incidents['incidents'],
                judging_incident_input_sha256=judge_incidents['input_sha256'],
                judge_usage=usage_summary(row['response'].get('usage') for row in judge_ends.values()),
                study_judge_usage=usage_summary([row['response'].get('usage') for row in judge_ends.values()]
                                                + judge_incidents['extra_unknown_usages']),
                summed_judge_request_seconds=sum(row['seconds'] for row in judge_ends.values()),
                study_summed_judge_request_seconds=sum(row['seconds'] for row in judge_ends.values())
                    + sum(row['failed_elapsed_seconds'] or 0 for row in judge_incidents['incidents']),
                gpu=dict(occupied_seconds=occupied, occupied_hours=occupied/3600, settled_session_count=len(settled),
                         sessions=settled, hard_limit_seconds=plan['config']['gpu_limit_seconds']),
                budget_checks=limits, all_budgets_respected=all(limits.values()), physical_request_audit=physical,
                prior_physical_request_audit=prior['physical_requests'],
                accounting_note='Unqualified generation counts/usage describe the formal plan. Study totals additionally include every archived development physical request once; archived answers never enter the formal denominator. Shared readers and aliases are not counted again. Root service-session wall time already covers all attempts and is not summed from archives. Request-seconds can overlap.')


def mechanism_queue(plan, ph, results, scores, traces, output):
    queue = []
    for case in plan['cases']:
        sid = case['sample_id']
        reasons = []
        for control in ('I', 'U'):
            if results[sid, 'J']['predicted_answer'] != results[sid, control]['predicted_answer']:
                reasons.append(f'J_{control}_answer_disagreement')
            if scores[sid, 'J']['score'] != scores[sid, control]['score']:
                reasons.append(f'J_{control}_score_disagreement')
        if case['split'] == 'dev' and any(sid.endswith(core) for core in NATURAL_DEV_IDS):
            reasons.append('predefined_natural_binding_development_case')
        if not reasons:
            continue
        queue.append(dict(sample_id=sid, split=case['split'], doc_id=case['input']['doc_id'],
                          question=case['input']['question'], pdf_path=case['pdf_path'], pdf_sha256=pdf_identity(case),
                          historical_score=case['historical_score'], ground_truth=case['analysis_input'],
                          reasons=reasons, images=case['images'], pages_for_qa=case['pages_for_qa'],
                          reader_path=str(output / 'readers' / (sid + '.json')),
                          arms={arm: dict(predicted_answer=results[sid, arm]['predicted_answer'], score=scores[sid, arm]['score'],
                               execution_status=results[sid, arm]['execution_status'], trace_path=results[sid, arm]['trace_path'],
                               trace_sha256=results[sid, arm]['trace_sha256'], selection_mask=selection_mask(traces[sid, arm]['selection']))
                                for arm in ARMS},
                          source_images_reviewed=False, verified_natural_binding_repair=None,
                          solely_format_change=None, evidence_note='', reviewed_pages=[]))
    return dict(experiment='T034', plan_sha256=ph, scope='All J versus I/U answer or score disagreements, plus predefined development cases.',
                review_instructions='Inspect the original page pixels and both traces. A model true assessment is not verified binding. Establish the erroneous control condition/source and the corrected J fact; identify physical pages. Keep formal standing scores unchanged.',
                completion_schema=dict(plan_sha256=ph, reviews=[dict(sample_id='...', source_images_reviewed=True,
                    verified_natural_binding_repair=True, solely_format_change=False,
                    evidence_note='Source-backed before/after explanation.', reviewed_pages=[1])]),
                cases=queue)


def review_summary(path, ph, cases, results, scores):
    if path is None:
        return dict(provided=False, verified_natural_repair_ids=[], verified_natural_repair_pdf_clusters=0,
                    source_mechanism_gate_resolved=False)
    data = json.loads(Path(path).read_text())
    if data.get('plan_sha256') != ph or not isinstance(data.get('reviews'), list):
        raise ValueError('Mechanism review identity/schema differs')
    by_id = {case['sample_id']: case for case in cases}
    seen, accepted = set(), []
    for review in data['reviews']:
        sid = review['sample_id']
        if sid in seen:
            raise ValueError('Duplicate source mechanism review')
        seen.add(sid)
        if sid not in by_id:
            continue  # A shared review file may also include the development split.
        case = by_id[sid]
        if review.get('verified_natural_binding_repair') is not True:
            continue
        if (review.get('source_images_reviewed') is not True or review.get('solely_format_change') is not False
                or not isinstance(review.get('evidence_note'), str) or not review['evidence_note'].strip()
                or not review.get('reviewed_pages') or set(review['reviewed_pages']) - set(case['pages_for_qa'])):
            raise ValueError('A claimed source-verified repair lacks explicit source review evidence')
        controls = [arm for arm in ('I', 'U') if scores[sid, arm]['score'] == 0
                    and results[sid, arm]['execution_status'] == 'success']
        if scores[sid, 'J']['score'] != 1 or results[sid, 'J']['execution_status'] != 'success' or not controls:
            raise ValueError('Source-verified repair is unsupported by an executed paired standing-score rescue')
        accepted.append(sid)
    return dict(provided=True, path=str(Path(path).resolve()), sha256=sha(path), reviews=len(data['reviews']),
                verified_natural_repair_ids=accepted,
                verified_natural_repair_pdf_clusters=len({pdf_identity(by_id[sid]) for sid in accepted}),
                source_mechanism_gate_resolved=True)


def analyze(plan_path, split='confirm', repetitions=10000, mechanism_review=None):
    plan_path = Path(plan_path).resolve()
    plan, ph = load_plan(plan_path, verify_images=True)
    output = plan_path.parent
    grading_freeze = json.loads(plan_path.with_name('grading_freeze.json').read_text())
    if grading_freeze['plan_sha256'] != ph or sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError('Standing evaluator/grading freeze identity differs')
    for name, expected in grading_freeze['sources'].items():
        path = Path(name)
        path = path if path.is_absolute() else ROOT / path
        if sha(path) != (expected.get('sha256') if isinstance(expected, dict) else expected):
            raise ValueError(f'Frozen grading source changed: {path}')
    results = collect_results(output, plan, ph)
    scores = validate_scores(plan, ph, results, output / 'judgments.jsonl')
    readers, traces = load_traces(plan, ph, results, output)
    cases = [case for case in plan['cases'] if split in ('all', case['split'])]
    if not cases:
        raise ValueError('Requested split is empty')
    aggregate = summarize(cases, results, scores, repetitions)
    costs = physical_costs(plan, ph, output, results, readers)
    old_correct = [case for case in cases if case['historical_score'] == 1]
    old_wrong = [case for case in cases if case['historical_score'] == 0]
    if len(old_correct) + len(old_wrong) != len(cases):
        raise ValueError('Historical score stratum is not binary')
    old_losses = {arm: [case['sample_id'] for case in old_correct if scores[case['sample_id'], arm]['score'] == 0]
                  for arm in ARMS}
    strata = dict(historical_wrong=summarize(old_wrong, results, scores, repetitions),
                  historical_correct=summarize(old_correct, results, scores, repetitions))
    for group in ('NA', 'single', 'multi'):
        strata[group] = summarize([case for case in cases if case.get('group') == group], results, scores, repetitions)
    masks_differ = [case['sample_id'] for case in cases if selection_mask(traces[case['sample_id'], 'I']['selection'])
                    != selection_mask(traces[case['sample_id'], 'J']['selection'])]
    payload_all_same = [case['sample_id'] for case in cases if len({results[case['sample_id'], arm]['request_sha256'] for arm in ARMS}) == 1]
    reader_invalid = [case['sample_id'] for case in cases if readers[case['sample_id']]['status'] != 'valid']
    review = review_summary(mechanism_review, ph, cases, results, scores)
    numerical = dict(complete_plan_without_unresolved=True,
                     confirm_n=len(cases) == REGISTERED_GATE['confirm_n'],
                     historical_correct_n=len(old_correct) == REGISTERED_GATE['historical_correct_n'],
                     J_I_net_at_least_3=aggregate['contrasts']['J-I']['net_correct'] >= 3,
                     J_I_cluster_ci95_lower_above_0=aggregate['contrasts']['J-I']['physical_pdf_cluster_ci95'][0] > 0,
                     J_U_net_at_least_2=aggregate['contrasts']['J-U']['net_correct'] >= 2,
                     historical_correct_J_losses_at_most_1=len(old_losses['J']) <= 1,
                     historical_correct_J_losses_not_above_I=len(old_losses['J']) <= len(old_losses['I']),
                     historical_correct_J_losses_not_above_U=len(old_losses['J']) <= len(old_losses['U']),
                     budgets_respected=costs['all_budgets_respected'])
    source_gate = (review['verified_natural_repair_pdf_clusters'] >= 2) if review['provided'] else None
    numerical_pass = all(numerical.values()) if split == 'confirm' else None
    continue_gate = (None if split != 'confirm' else False if numerical_pass is False or source_gate is False
                     else None if source_gate is None else True)
    decision = ('not_applicable_to_this_split' if split != 'confirm' else
                'stop_this_version_no_expansion' if numerical_pass is False or source_gate is False else
                'source_review_required_before_decision' if source_gate is None else
                'eligible_for_separate_independent_confirmation_no_automatic_expansion')
    report = dict(experiment='T034', plan_sha256=ph, split=split, primary_contrast='J-I', secondary_contrast='J-U',
                  selector_kind=plan['selector_kind'], aggregate=aggregate, strata=strata,
                  historical_correct_retention={arm: dict(n=len(old_correct), retained=len(old_correct)-len(old_losses[arm]),
                       lost=len(old_losses[arm]), lost_ids=old_losses[arm]) for arm in ARMS},
                  historical_correct_current_control_harms={control: [case['sample_id'] for case in old_correct
                       if scores[case['sample_id'], control]['score'] == 1 and scores[case['sample_id'], 'J']['score'] == 0]
                       for control in ('I', 'U')},
                  intervention_audit=dict(reader_invalid_n=len(reader_invalid), reader_invalid_ids=reader_invalid,
                       all_three_identical_final_payload_n=len(payload_all_same), all_three_identical_final_payload_ids=payload_all_same,
                       I_J_selection_masks_differ_n=len(masks_differ), I_J_selection_masks_differ_ids=masks_differ,
                       I_J_selection_masks_same_n=len(cases)-len(masks_differ),
                       score_differences_are_not_source_binding_certification=True),
                  generation_and_judging_cost=costs, source_mechanism_review=review,
                  registered_continue_gate=REGISTERED_GATE, numerical_gate_checks=numerical,
                  numerical_gate_passed=numerical_pass, source_mechanism_gate_passed=source_gate,
                  continued_gate_passed=continue_gate, continued_decision=decision,
                  inference_notes=['The selected cohort enriches historical errors and correct controls; this is not a natural-prevalence estimate for all 1091 questions.',
                    'Primary inference uses physical PDF SHA256 clusters. Question-level exact McNemar p-values are descriptive references and do not account for clustered questions.',
                    'Old standing-score errors are not automatically verified natural binding errors. Source-image review is required for mechanism attribution.',
                    'All NA items and execution failures remain in the frozen paired denominator. Unknown standing labels prevent analysis.',
                    'All arms have the same reader/final output ceilings, images, model and seeds. Their actual input/output token counts can differ.',
                    'The selector is deterministic constraint matching, not a trained matching model. The final model can override candidate priorities from page evidence.'])
    manifest_paths = [plan_path, plan_path.with_name('freeze.json'), plan_path.with_name('grading_freeze.json'),
                      output / 'judgments.jsonl', output / 'requests.jsonl', output / 'logical_aliases.jsonl',
                      output / 'judge_requests.jsonl', study_root(output) / 'service_sessions.jsonl', PROTOCOL,
                      Path(__file__).resolve()]
    manifest_paths += [output / 'arms' / arm / 'results.jsonl' for arm in ARMS]
    manifest_paths += [output / 'readers' / (case['sample_id'] + '.json') for case in plan['cases']]
    manifest_paths += [Path(row['trace_path']) for row in results.values()]
    report['input_sha256'] = {str(path): sha(path) if path.exists() else None for path in manifest_paths}
    report['input_sha256'].update(costs['prior_attempt_input_sha256'])
    report['input_sha256'].update(costs['judging_incident_input_sha256'])
    if mechanism_review:
        report['input_sha256'][str(Path(mechanism_review).resolve())] = sha(mechanism_review)
    paired = []
    for case in cases:
        sid = case['sample_id']
        row = dict(sample_id=sid, split=case['split'], doc_id=case['input']['doc_id'], pdf_sha256=pdf_identity(case),
                   group=case.get('group'), historical_score=case['historical_score'], reader_status=readers[sid]['status'],
                   I_J_selection_masks_differ=sid in masks_differ, all_final_payloads_identical=sid in payload_all_same)
        for arm in ARMS:
            row.update({f'{arm}_score': scores[sid, arm]['score'], f'{arm}_answer': results[sid, arm]['predicted_answer'],
                        f'{arm}_execution_status': results[sid, arm]['execution_status'],
                        f'{arm}_trace_path': results[sid, arm]['trace_path']})
        row.update(J_minus_I=row['J_score']-row['I_score'], J_minus_U=row['J_score']-row['U_score'])
        paired.append(row)
    queue = mechanism_queue(plan, ph, results, scores, traces, output)
    return report, paired, queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    parser.add_argument('--split', choices=('dev', 'confirm', 'all'), default='confirm')
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--mechanism-review', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.bootstrap <= 0:
        raise ValueError('Bootstrap repetitions must be positive')
    report, paired, queue = analyze(args.plan, args.split, args.bootstrap, args.mechanism_review)
    output = args.output or args.plan.parent / f'analysis_{args.split}.json'
    csv_path = output.parent / f'paired_{args.split}.csv'
    queue_path = output.parent / 'mechanism_review_queue.json'
    if not args.overwrite and any(path.exists() for path in (output, csv_path, queue_path)):
        raise FileExistsError('Analysis artifacts already exist; review inputs before explicit --overwrite')
    save(output, report)
    save(queue_path, queue)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(paired[0]))
    writer.writeheader()
    writer.writerows(paired)
    csv_path.write_text(text.getvalue())
    print(json.dumps(dict(analysis=str(output), paired_csv=str(csv_path), mechanism_queue=str(queue_path),
                         primary=report['aggregate']['contrasts']['J-I'], decision=report['continued_decision']), ensure_ascii=False))


if __name__ == '__main__':
    main()
