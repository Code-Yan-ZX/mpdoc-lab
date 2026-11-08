"""Offline T057 standing-label replay, paired statistics, and cost closeout.

No generation, grading, service, or network method is called. The completion
audit is written last, only after all 78 results/labels and owned releases exist.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t021_revision.response import extract_final
from src.t053 import judge as standing
from src.t056.runtime import SingleAttemptJournal
from src.t057.common import ART, PLAN, digest, load_plan, public_cases, rows, save, sha

BOOTSTRAP_SEED = 20261108
BOOTSTRAP_DRAWS = 20000
TOKEN_FIELDS = ('prompt_tokens', 'completion_tokens', 'total_tokens')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return standing.strict_json(Path(path).read_bytes())


def indexed(values, key, message):
    result = {key(v): v for v in values}
    require(len(result) == len(values), message)
    return result


def merged_intervals(intervals):
    """Union intervals; parallel model owners on one GPU must not double count."""
    merged = []
    for start, end in sorted(intervals):
        require(all(isinstance(v, (float, int)) and math.isfinite(v) for v in (start, end))
                and end >= start, 'Invalid owner interval')
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def usage_leaves(value, prefix=''):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from usage_leaves(item, prefix + '.' + key if prefix else key)
    else:
        yield prefix, value


def cost_group(records):
    fields = defaultdict(lambda: dict(present_requests=0, numeric_requests=0,
                                      known_numeric_sum=0, value_types=Counter()))
    for record in records:
        for key, value in usage_leaves(record.get('usage') or {}):
            row = fields[key]
            row['present_requests'] += 1
            row['value_types'][type(value).__name__] += 1
            if type(value) in (int, float) and math.isfinite(value):
                row['numeric_requests'] += 1
                row['known_numeric_sum'] += value
    count = len(records)
    token_counts = {key: sum(type((r.get('usage') or {}).get(key)) is int
                             and r['usage'][key] >= 0 for r in records) for key in TOKEN_FIELDS}
    known = {key: sum(r['usage'][key] for r in records
                      if type((r.get('usage') or {}).get(key)) is int and r['usage'][key] >= 0)
             for key in TOKEN_FIELDS}
    return dict(physical_requests=count, requested_candidates=sum(r.get('n', 1) for r in records),
                returned_candidates=sum(r.get('choice_count', 0) for r in records),
                image_instances=sum(r.get('image_count', 0) for r in records),
                candidate_weighted_image_exposures=sum(r.get('image_count', 0) * r.get('n', 1) for r in records),
                http_seconds=sum(r['seconds'] for r in records),
                http_status_counts=dict(Counter(str(r['status_code']) for r in records)),
                known_usage_sum=known, usage_complete_counts=token_counts,
                total_usage={key: known[key] if token_counts[key] == count else None for key in TOKEN_FIELDS},
                all_usage_fields={key: dict(value, value_types=dict(value['value_types']),
                                             total_requests=count) for key, value in sorted(fields.items())},
                unknown_usage_requests=sum(any(type((r.get('usage') or {}).get(k)) is not int
                                               or r['usage'][k] < 0 for k in TOKEN_FIELDS) for r in records))


def physical_phase(record):
    if record['role'] == 'mineru':
        return 'mineru_final_bbox_' + ('layout' if '/layout/' in record['stage'] else 'content') \
            if record['stage'].startswith('evidence_context/') else \
            'mineru_tool_' + ('layout' if '/layout/' in record['stage'] else 'content')
    if record['role'] == 'extractor':
        return 'extractor_agent'
    if record['arm'] != 'L':
        return record['arm'] + '_reader'
    return 'doclens_' + next((name for name in ('PageNavigator', 'AnswerSampler', 'Adjudicator')
                             if '/' + name + '/' in record['stage']), 'other')


def paired_statistics(paired):
    import numpy as np
    formal = [r for r in paired if r['split'] == 'formal']
    require(len(formal) == 24 and len({r['pdf_sha256'] for r in formal}) == 24,
            'Expected 24 formal cases from distinct PDFs')
    require(len(paired) == 26 and sum(r['split'] == 'interface' for r in paired) == 2,
            'Interface/formal denominator changed')
    comparisons = {}
    for a, b in [('B', 'A'), ('B', 'L'), ('L', 'A')]:
        delta = np.array([r['scores'][a] - r['scores'][b] for r in formal], dtype=int)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        boot = delta[rng.integers(0, 24, (BOOTSTRAP_DRAWS, 24))].mean(axis=1) * 100
        comparisons[a + '-' + b] = dict(
            n=24, independent_pdf_clusters=24, net_correct=int(delta.sum()),
            delta_percentage_points=float(delta.mean() * 100),
            pdf_paired_bootstrap_95ci_pp=np.quantile(boot, [.025, .975]).tolist(),
            wins=[r['sample_id'] for r, d in zip(formal, delta) if d == 1],
            losses=[r['sample_id'] for r, d in zip(formal, delta) if d == -1],
            ties=int((delta == 0).sum()),
            comparison_scope='same fixed top5; extra extractor compute' if b == 'A' and a == 'B'
            else 'different page pool and compute; method comparison only')
    return dict(n=24, interface_excluded=2, formal_distinct_pdfs=24,
                bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS, unit='physical PDF', paired=True),
                formal_correct={a: sum(r['scores'][a] for r in formal) for a in ('A', 'B', 'L')},
                formal_accuracy={a: sum(r['scores'][a] for r in formal) / 24 for a in ('A', 'B', 'L')},
                execution_failures={a: sum(r['execution_status'][a] != 'success' for r in formal)
                                    for a in ('A', 'B', 'L')}, comparisons=comparisons,
                further_investment_signal_only=comparisons['B-A']['net_correct'] >= 2,
                historically_exposed_development_cohort=True, independent_confirmation=False,
                trained_new_module=False, sota_claim=False)


def owned_process_alive(pid, ticks):
    from src.t053.runtime import process_start_ticks
    try:
        if process_start_ticks(int(pid)) != ticks:
            return False
        state = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return state != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def owner_cost(owners, scope):
    intervals = defaultdict(list)
    for owner in owners.values():
        intervals[str(owner['gpu'])].append((owner['started_unix'], owner['ended_unix']))
    unions = {gpu: merged_intervals(value) for gpu, value in intervals.items()}
    seconds = {gpu: sum(b - a for a, b in value) for gpu, value in unions.items()}
    return dict(scope=scope, owners=owners, gpu_owner_interval_unions=unions,
                gpu_owner_union_seconds=seconds, summed_gpu_owner_union_seconds=sum(seconds.values()),
                summed_model_owner_seconds=sum(r['owner_seconds'] for r in owners.values()),
                interpretation='Owner wall intervals include startup/checks and release. Union avoids same-GPU double counting; this is not measured GPU utilization or kernel time.')


def startup_recovery_audit(plan, out, art, *, additional=None):
    """Verify an archived zero-question startup failure, without old-input replay."""
    recovery = plan.get('recovery') if additional is None else additional
    if recovery is None:
        return None
    anchor = plan['recovery']
    require(anchor['kind'] == 'explicit_one_startup_environment_recovery', 'Unknown recovery kind')
    archive_path, initial_path = Path(recovery['archive_path']), Path(recovery['initial_plan_path'])
    require(sha(archive_path) == recovery['archive_sha256'], 'Startup archive SHA differs')
    require(sha(initial_path) == recovery['initial_plan_sha256'], 'Initial plan SHA differs')
    archive, initial = read_json(archive_path), read_json(initial_path)
    require(archive['experiment'] == initial['experiment'] == 'T057'
            and archive['initial_plan_sha256'] == recovery['initial_plan_sha256'], 'Initial recovery identity differs')
    if additional is None:
        require(initial.get('recovery') is None, 'Original plan must precede every recovery')
    else:
        require(recovery['kind'] == 'explicit_zero_question_profile_recovery'
                and recovery['scientific_requests_before_recovery'] == 0
                and recovery['judge_requests_before_recovery'] == 0
                and recovery['original_extraction_phase_deadline_unix'] == anchor['original_extraction_phase_deadline_unix'],
                'Additional recovery kind, zero-question status, or deadline differs')
        previous = initial.get('recovery', {})
        anchor_keys = ('kind', 'initial_plan_path', 'initial_plan_sha256', 'archive_path', 'archive_sha256',
                       'initial_services_path', 'original_extraction_phase_deadline_unix',
                       'absolute_research_deadline_not_reset')
        require(all(previous.get(k) == anchor[k] for k in anchor_keys)
                and not previous.get('additional_startup_failures'), 'Additional startup lost original recovery anchor')
    directory = Path(recovery['initial_services_path'])
    require(str(directory) == archive['initial_services_path'] and initial_path.parent == archive_path.parent,
            'Startup archive paths differ')
    require(archive.get('zero_scientific_requests') is True and archive.get('zero_judge_requests') is True
            and anchor['scientific_requests_before_recovery'] == 0
            and anchor['judge_requests_before_recovery'] == 0, 'Recovery was not zero-question startup')
    forbidden = ('generation_requests.jsonl', 'generation_budget.json', 'extractions.jsonl',
                 'judgments.jsonl', 'judge_requests.jsonl', 'judge_budget.json', 'arms')
    require(not any((initial_path.parent / name).exists() for name in forbidden),
            'Initial startup contains scientific or judge artifacts')
    redirects = archive['redirects']
    verified = {}
    for original, record in redirects.items():
        archived = Path(record['path'])
        require(archived.is_absolute() and (archived.is_relative_to(archive_path.parent)
                                           or archived.is_relative_to(directory)), 'Archive target escapes storage')
        require(sha(archived) == record['sha256'], 'Archived startup bytes differ: ' + original)
        verified[str(archived)] = record['sha256']
    require(redirects[str(out / 'plan.json')] == dict(path=str(initial_path), sha256=recovery['initial_plan_sha256']),
            'Archived plan redirect differs')
    # Only environment, provenance, and explicitly declared source changes may differ.
    exempt = {'created_unix', 'services', 'manifest', 'recovery'}
    require({k: v for k, v in plan.items() if k not in exempt}
            == {k: v for k, v in initial.items() if k not in exempt}, 'Recovery changed scientific plan or deadline')
    if additional is None:
        changes = recovery['source_changes']
        require(set(changes) <= initial['manifest'].keys(), 'Recovery source delta adds an unregistered original')
        for path, before in initial['manifest'].items():
            change = changes.get(path, dict(before=before, after=before))
            require(change['before'] == before and plan['manifest'].get(path) == change['after'],
                    'Recovery source delta does not match frozen manifests')
    require(plan['deadline_unix'] == archive['original_deadline_unix'] == initial['deadline_unix']
            and anchor['absolute_research_deadline_not_reset'] is True, 'Research deadline was reset')
    phase_end = anchor['original_extraction_phase_deadline_unix']
    require(phase_end == archive['extraction_phase_deadline_unix'], 'Extraction phase deadline was reset')
    require(set(plan['services']) == set(initial['services']) == {'extractor', 'mineru', 'reader'},
            'Recovery changed service roles')
    for role, cfg in plan['services'].items():
        comparison = cfg if additional is not None else {k: v for k, v in cfg.items() if k not in
                     ('cuda_home', 'flashinfer_workspace_base', 'phase_deadline_unix')}
        require(comparison == initial['services'][role],
                'Recovery changed model/service parameters')
        if role in ('extractor', 'mineru'):
            require(cfg.get('phase_deadline_unix') == phase_end, 'Recovery service deadline was reset')
    require(set(p.name for p in directory.iterdir() if p.is_dir()) == {'extractor', 'mineru'},
            'Initial startup role inventory differs')
    owners, processes = {}, set()
    for role in ('extractor', 'mineru'):
        role_dir = directory / role
        require(not (role_dir / 'server_ready.json').exists()
                and not (initial_path.parent / 'services' / role / 'bound.json').exists(),
                'Initial startup reached readiness')
        release_path, launch_path = role_dir / 'server_released.json', role_dir / 'server.json'
        for path in (release_path, launch_path):
            original = str(art / 'services' / role / path.name)
            require(redirects.get(original) == dict(path=str(path), sha256=sha(path)),
                    'Initial owner missing from archive redirects')
        released, launched = read_json(release_path), read_json(launch_path)
        for record in (released, launched):
            require(record['plan_sha256'] == recovery['initial_plan_sha256'] and record['role'] == role
                    and record['config'] == initial['services'][role], 'Initial owner identity/config differs')
        require(all(released[k] == launched[k] for k in ('pid', 'proc_start_ticks', 'started_unix')),
                'Initial release differs from launched owner')
        require(released.get('launched') is True and released.get('released') is True
                and not released.get('cleanup_pending_pids'), 'Initial owner cleanup not confirmed')
        observed = released['observed_owned_processes']
        require(observed.get(str(released['pid'])) == released['proc_start_ticks'],
                'Initial released leader missing from process inventory')
        require(not any(owned_process_alive(pid, ticks) for pid, ticks in observed.items()),
                'Initial startup owned process/worker still alive')
        processes.update((int(pid), ticks) for pid, ticks in observed.items())
        require(released['started_unix'] <= released['ended_unix'] <= archive['archived_unix'],
                'Initial startup interval inconsistent')
        owners[role] = dict(started_unix=released['started_unix'], ended_unix=released['ended_unix'],
                            gpu=released['config']['gpu'], ready_unix=None,
                            owner_seconds=released['ended_unix'] - released['started_unix'],
                            release_reason=released['release_reason'], release_sha256=sha(release_path),
                            pid=released['pid'], proc_start_ticks=released['proc_start_ticks'],
                            inactive_observed_processes=len(observed))
    expected_processes = 13 if additional is None else 10
    require(len(processes) == expected_processes,
            f'Initial startup must account for all {expected_processes} observed process identities')
    if additional is None:
        require(min(r['started_unix'] for r in owners.values()) + initial['service_seconds'] == phase_end,
                'Extraction phase deadline no longer derives from initial startup')
    else:
        require(recovery['inactive_observed_processes'] == archive['inactive_observed_processes'] == 10,
                'Additional startup process inventory differs')
    cost = owner_cost(owners, ('Initial' if additional is None else 'Additional')
                      + ' failed startup only: two owners; zero ready/scientific/judge requests')
    cost.update(status='PASS', failure_class=archive.get('failure_class', 'startup_environment_failure'), method_failure=False,
                prediction_rows=0, scientific_requests=0, judge_requests=0, ready_services=0,
                inactive_observed_processes=len(processes), initial_plan_sha256=recovery['initial_plan_sha256'],
                archive_sha256=recovery['archive_sha256'], archived_unix=archive['archived_unix'],
                original_deadline_unix=initial['deadline_unix'], extraction_phase_deadline_unix=phase_end,
                verified_archive_files_sha256=verified)
    return cost


def additional_startup_audits(plan, out, art):
    failures = plan.get('recovery', {}).get('additional_startup_failures', [])
    require(isinstance(failures, list) and len(failures) <= 1, 'Unregistered additional startup attempts')
    if failures:
        require(failures[0]['initial_plan_sha256'] != plan['recovery']['initial_plan_sha256']
                and failures[0]['archive_path'] != plan['recovery']['archive_path'], 'Duplicate startup archive')
    return [startup_recovery_audit(plan, out, art, additional=record) for record in failures]


def overall_service_cost(primary, initial, additional=()):
    owners = {'primary/' + role: owner for role, owner in primary['owners'].items()}
    failures = ([] if initial is None else [initial]) + list(additional)
    for i, failure in enumerate(failures):
        require(min(r['started_unix'] for r in primary['owners'].values()) >= failure['archived_unix'],
                'Recovered owner predates initial startup archive/release')
        if i:
            require(min(r['started_unix'] for r in failure['owners'].values()) >= failures[i-1]['archived_unix'],
                    'Additional startup predates previous archive/release')
        prefix = 'initial_failed_startup/' if i == 0 else f'additional_failed_startup_{i}/'
        owners.update({prefix + role: owner for role, owner in failure['owners'].items()})
    return owner_cost(owners, 'All registered service owners, including initial failed startup if present')


def service_audit(plan, ph, out, art):
    identities, owners, intervals = {}, {}, defaultdict(list)
    for role, cfg in plan['services'].items():
        directory = art / 'services' / role
        ready_path = directory / 'server_ready.json'
        ready, released = read_json(ready_path), read_json(directory / 'server_released.json')
        for record in (ready, released):
            require(record['plan_sha256'] == ph and record['config'] == cfg and record['role'] == role,
                    'Service owner configuration differs')
        require(released['launched'] is True and released['pid'] == ready['pid']
                and released['proc_start_ticks'] == ready['proc_start_ticks'], 'Owner release identity differs')
        require(ready['started_unix'] <= ready['ready_checked_unix'] <= released['ended_unix'],
                'Service interval inconsistent')
        require(released.get('released') is True and not released.get('cleanup_pending_pids'),
                'Owned worker cleanup not confirmed')
        observed = released['observed_owned_processes']
        require(str(released['pid']) in observed and observed[str(released['pid'])] == released['proc_start_ticks'],
                'Released leader missing from owned process inventory')
        require(not any(owned_process_alive(pid, ticks) for pid, ticks in observed.items()),
                'Released owner process/worker still alive')
        identity = dict(role=role, service_ready_sha256=sha(ready_path), pid=ready['pid'],
                        proc_start_ticks=ready['proc_start_ticks'])
        bound = read_json(out / 'services' / role / 'bound.json')
        require(bound['plan_sha256'] == ph and bound['service_identity'] == identity, 'Bound owner differs')
        verification_path = directory / 'model_verification.json'
        verification = read_json(verification_path)
        require(verification['status'] == 'PASS'
                and verification['acquired_verification_sha256'] == sha(cfg['verification_path']),
                'Model acquisition receipt differs')
        owners[role] = dict(started_unix=ready['started_unix'], ready_unix=ready['ready_checked_unix'],
                            ended_unix=released['ended_unix'], gpu=cfg['gpu'],
                            owner_seconds=released['ended_unix'] - ready['started_unix'],
                            release_reason=released['release_reason'],
                            release_sha256=sha(directory / 'server_released.json'),
                            model_verification_sha256=sha(verification_path))
        intervals[str(cfg['gpu'])].append((ready['started_unix'], released['ended_unix']))
        identities[role] = identity
    require(set(owners) == {'extractor', 'mineru', 'reader'}, 'Expected three owned model roles')
    if plan.get('recovery', {}).get('additional_startup_failures'):
        require(owners['mineru']['ready_unix'] <= owners['extractor']['started_unix'],
                'Recovered extractor started before MinerU readiness')
    require(owners['reader']['started_unix'] >= max(owners[r]['ended_unix'] for r in ('extractor', 'mineru')),
            'Reader owner overlaps extraction phase release')
    unions = {gpu: merged_intervals(value) for gpu, value in intervals.items()}
    union_seconds = {gpu: sum(b - a for a, b in value) for gpu, value in unions.items()}
    return identities, dict(scope='Current plan primary services only: extractor, MinerU, and reader',
                            owners=owners, gpu_owner_interval_unions=unions,
                            gpu_owner_union_seconds=union_seconds,
                            summed_gpu_owner_union_seconds=sum(union_seconds.values()),
                            summed_model_owner_seconds=sum(r['owner_seconds'] for r in owners.values()),
                            interpretation='Owner wall intervals include startup/checks and release. Union avoids same-GPU double counting; this is not measured GPU utilization or kernel time.')


def image_inventory(payload):
    result = []
    for message in payload['messages']:
        content = message.get('content')
        if isinstance(content, list):
            for part in content:
                if part.get('type') == 'image_url':
                    url = part['image_url']['url']
                    require(url.startswith('data:image/'), 'External wire image')
                    data = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
                    result.append(dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
    return result


def generation_audit(plan, ph, cases, out, identities, owners):
    from src.t057.transport import Abort, KnownFailure, checked_response
    starts, ends = {}, {}
    for event in rows(out / 'generation_requests.jsonl'):
        require(event.get('plan_sha256') == ph, 'Foreign generation journal')
        target = starts if event['event'] == 'start' else ends if event['event'] == 'end' else None
        require(target is not None and event['request_id'] not in target, 'Duplicate/unknown journal event')
        target[event['request_id']] = event
    require(starts.keys() == ends.keys(), 'Unsettled physical generation request')
    records, stages = {}, set()
    for rid, start in starts.items():
        end = ends[rid]
        require(end.get('outcome') == 'received', 'Unknown generation outcome cannot be completed')
        require(all(end.get(k) == v for k, v in start.items() if k not in ('event', 'unix')),
                'Generation start/end identity differs')
        sid, arm, role = start['sample_id'], start['arm'], start['role']
        require(sid in cases and start['split'] == cases[sid]['split'] and arm in ('X', 'A', 'B', 'L'),
                'Foreign generation case/arm')
        require(role in (('extractor', 'mineru') if arm == 'X' else ('reader',)), 'Model role/arm differs')
        require(start['service_identity'] == identities[role], 'Request service owner differs')
        owner = owners['owners'][role]
        require(owner['ready_unix'] <= start['unix'] <= end['unix'] <= owner['ended_unix'],
                'HTTP outside owned ready/release interval')
        key = sid, arm, role, start['stage']
        require(key not in stages, 'Repeated physical generation stage')
        stages.add(key)
        payload = standing.strict_json(gzip.decompress(standing.read_bytes(start['request'])))
        require(digest(payload) == start['payload_sha256'], 'Original generation payload changed')
        require(payload['model'] == plan['services'][role]['model_alias'], 'Actual wire model differs')
        require(start['n'] == payload.get('n', 1) and start['max_tokens'] == payload.get('max_tokens'),
                'Wire multiplicity/output limit differs')
        require(image_inventory(payload) == start['images'], 'Image exposure inventory differs')
        raw = standing.read_bytes(end['response'])
        try:
            body = standing.strict_json(raw)
        except (TypeError, ValueError):
            body = None
        usage = body.get('usage') if isinstance(body, dict) else None
        require(usage == end.get('usage'), 'Recorded usage differs from original response')
        raw_choices = body.get('choices', []) if isinstance(body, dict) else []
        choices = raw_choices if isinstance(raw_choices, list) else []
        known_wire_failure = None
        try:
            checked_response(body, end['status_code'], start['n'])
        except KnownFailure as exc:
            known_wire_failure = str(exc)
        except Abort as exc:
            raise ValueError('Physical request violates global stop contract: ' + str(exc)) from exc
        records[rid] = dict(start=start, end=end, sample_id=sid, arm=arm, role=role, split=start['split'],
                            stage=start['stage'], usage=usage, n=start['n'], image_count=len(start['images']),
                            choice_count=len(choices), choices=choices, status_code=end['status_code'],
                            seconds=end['seconds'], known_wire_failure=known_wire_failure,
                            response_digest=digest(body) if body is not None else None)
    budget = read_json(out / 'generation_budget.json')
    counts = dict(Counter(r['sample_id'] + '/' + r['arm'] for r in records.values()))
    require(budget['plan_sha256'] == ph and budget['reserved'] == len(records)
            and budget['per_sample'] == counts and len(records) <= plan['max_generation_requests'],
            'Generation budget reconciliation differs')
    for key, count in counts.items():
        cap = plan['max_extraction_http_per_case'] if key.rsplit('/', 1)[1] == 'X' else plan['max_reader_http_per_case']
        require(count <= cap, 'Per-case physical generation budget exceeded')
    return records


def references(cost, records, sid, arm):
    ids = cost['request_ids']
    require(len(ids) == len(set(ids)), 'Duplicate referenced physical request')
    expected = {rid for rid, r in records.items() if r['sample_id'] == sid and r['arm'] == arm}
    require(set(ids) == expected and cost['physical_requests'] == len(ids), 'Result omits/adds physical requests')
    selected = [records[rid] for rid in ids]
    for key in TOKEN_FIELDS:
        require(cost['known_usage'][key] == sum((r['usage'] or {}).get(key, 0) for r in selected),
                'Result token subtotal differs')
    require(math.isclose(cost['http_seconds'], sum(r['seconds'] for r in selected), abs_tol=1e-6),
            'Result HTTP time differs')
    require(cost['unknown_usage_requests'] == sum(r['end']['unknown_usage'] for r in selected),
            'Result unknown-usage count differs')
    return selected


def known_extraction_failure_proof(reason, physical, cap, undispatched):
    """A missing context is not evidence of a known method failure."""
    failures = [r for r in physical if r['known_wire_failure']]
    if failures:
        require(len(failures) == 1 and failures[0] is physical[-1]
                and failures[0]['known_wire_failure'] == reason and not undispatched,
                'Extraction failure does not match last original received response')
        return 'original_received_method_failure'
    require(reason == 'Per-case method call budget exhausted' and len(physical) == cap
            and len(undispatched) == 1, 'Missing context lacks received failure or exhausted-cap dispatch proof')
    return 'exhausted_per_case_cap_with_undispatched_attempt'


def extraction_audit(plan, ph, cases, out, art, records):
    from src.t057.extractor import source_inventory
    from src.t057.study import extraction_config
    cfg = extraction_config(plan)
    provenance = source_inventory(cfg)
    extractions = indexed(rows(out / 'extractions.jsonl'), lambda r: r['sample_id'], 'Duplicate extraction')
    require(extractions.keys() == cases.keys(), 'Incomplete/foreign extraction cohort')
    contexts, statuses = {}, Counter()
    for sid, row in extractions.items():
        case = cases[sid]
        require(row['plan_sha256'] == ph and row['split'] == case['split'] and row['pdf_sha256'] == case['pdf_sha256'],
                'Extraction case identity differs')
        physical = references(row['cost'], records, sid, 'X')
        by_stage = {(r['role'], r['stage']): r for r in physical}
        referenced, pages = set(), []
        packet = read_json(case['packet_path'])
        require(sha(case['packet_path']) == case['packet_sha256'], 'Source packet changed')
        completed_pages = [p['page'] for p in row['page_results']]
        all_pages = [p['page'] for p in packet['pages']]
        require(completed_pages == all_pages[:len(completed_pages)]
                and row['unrun_pages'] == all_pages[len(completed_pages):], 'Completed/unrun extraction prefix differs')
        attempted = [p for p in row['unrun_pages']
                     if (art/'extracted'/sid/f'page{p:04d}'/'started.json').exists()]
        require(row['uncompleted_pages'] == row['unrun_pages']
                and row['attempted_failed_pages'] == attempted
                and row['never_started_pages'] == [p for p in row['unrun_pages'] if p not in attempted],
                'Attempted/never-started extraction metadata differs from durable markers')
        failed = row['execution_status'] == 'failed'
        require(row['execution_status'] in ('success', 'failed') and bool(row.get('known_failure')) == failed,
                'Extraction terminal failure status inconsistent')
        for pg in packet['pages'][:len(completed_pages)]:
            page = read_json(art / 'extracted' / sid / f"page{pg['page']:04d}" / 'result.json')
            identity = page['identity']
            require(page['sample_id'] == sid and page['page_id'] == pg['page']
                    and identity['question'] == case['input']['question']
                    and identity['image_sha256'] == pg['image_sha256']
                    and identity['image_path'] == str(Path(pg['image']).resolve()), 'Page extraction input differs')
            pages.append(page)
            statuses[page.get('parse_status', 'missing')] += 1
        context = None
        if not failed:
            require(not row['unrun_pages'], 'Successful extraction omitted input pages')
            context = standing.strict_json(standing.read_bytes(row['context']))
            require(context['sample_id'] == sid and context['status'] == 'success'
                    and digest(context['content']) == context['content_sha256'], 'Derived context changed')
            require(context['identity']['page_result_sha256'] == [digest(p) for p in pages if p['status'] == 'success'],
                    'Context not bound to original page results')
        else:
            require(row['context'] is None and row['evidence_pages'] == []
                    and row['element_count'] == row['image_count'] == 0, 'Failed extraction has fabricated usable context')
        for result in pages + ([context] if context else []):
            require(result['identity']['config'] == asdict(cfg) and result['provenance'] == provenance
                    and result['identity']['source_inventory_sha256'] == digest(provenance),
                    'Extractor algorithm/source configuration differs')
            for asset in result['assets']:
                standing.read_bytes(asset)
            for req in result['requests']:
                key = req['role'], req['stage']
                require(key in by_stage and key not in referenced, 'Missing/duplicate extractor request reference')
                wire = by_stage[key]
                require(req['usage'] == wire['usage'] and req['response_sha256'] == wire['response_digest'],
                        'Extractor derived response differs from original HTTP')
                referenced.add(key)
        if failed:
            directory = art / 'extracted' / sid / (f"page{row['unrun_pages'][0]:04d}" if row['unrun_pages'] else 'context')
            require(not (directory/'result.json').exists(), 'Failed operation unexpectedly has a completed result')
            identity = read_json(directory/'started.json')['identity']
            require(identity['sample_id'] == sid and identity['config'] == asdict(cfg)
                    and identity['source_inventory_sha256'] == digest(provenance), 'Interrupted operation identity differs')
            if row['unrun_pages']:
                pg = packet['pages'][len(completed_pages)]
                require(identity['page_id'] == pg['page'] and identity['image_sha256'] == pg['image_sha256']
                        and identity['question'] == case['input']['question'], 'Interrupted page identity differs')
            else:
                require(identity['page_result_sha256'] == [digest(p) for p in pages if p['status'] == 'success'],
                        'Interrupted context differs from completed pages')
            events = rows(directory/'events.jsonl')
            dispatched = indexed([e for e in events if e['event'] == 'http_dispatch'],
                                 lambda e: (e['role'], e['stage']), 'Repeated interrupted dispatch')
            received = indexed([e for e in events if e['event'] == 'http_received'],
                               lambda e: (e['role'], e['stage']), 'Repeated interrupted response')
            require(set(received) <= set(dispatched), 'Interrupted response has no dispatch')
            for key, event in received.items():
                require(key in by_stage and event['usage'] == by_stage[key]['usage']
                        and event['response_sha256'] == by_stage[key]['response_digest'],
                        'Interrupted operation response differs from original wire')
            remaining = set(by_stage) - referenced
            require(remaining <= set(dispatched) and not (referenced & set(dispatched)),
                    'Interrupted physical request lacks durable operation dispatch')
            require(all(key in received or by_stage[key]['known_wire_failure'] for key in remaining),
                    'Successful interrupted HTTP lacks durable response reference')
            known_extraction_failure_proof(row['known_failure'], physical, plan['max_extraction_http_per_case'],
                                           set(dispatched) - set(by_stage))
            referenced |= remaining
        require(referenced == by_stage.keys(), 'Unreferenced extraction physical request')
        require(row['failed_pages'] == [p['page_id'] for p in pages if p['status'] != 'success'],
                'Extraction failed-page summary differs')
        require(row['page_results'] == [dict(page=p['page_id'], status=p['status'], empty=p['empty_evidence'],
                    elements=len(p['elements']), episodes=p['episodes'], parse_status=p.get('parse_status'),
                    parse_defaulted_empty=p.get('parse_defaulted_empty', False)) for p in pages],
                'Extraction completed-page summary differs')
        require(context is None or (row['evidence_pages'] == context['evidence_pages']
                and row['element_count'] == context['element_count'] and row['image_count'] == context['image_count']),
                'Extraction summary differs from page/context artifacts')
        contexts[sid] = context or dict(status='failed', evidence_pages=[],
            parse_defaulted_empty_pages=[p['page_id'] for p in pages if p.get('parse_defaulted_empty')])
    return extractions, contexts, dict(statuses)


def normalized_reader_payload(payload, case, arm):
    payload = dict(payload)
    extra = payload.pop('extra_body', {}) or {}
    require(not set(extra).intersection(payload), 'Duplicate wire overrides')
    payload.update(extra)
    payload.update(seed=case['seed'], stream=False, chat_template_kwargs={'enable_thinking': False})
    payload.pop('max_completion_tokens', None)
    payload['max_tokens'] = 16384 if arm == 'L' else 4096
    return payload


def result_audit(plan, ph, cases, out, records, extractions):
    from src.t057 import study
    from src.t045.doclens_adapter import _normal_content, _settings
    from src.t021.doclens import _source_manifest
    generated = {}
    old_out = study.OUT
    study.OUT = out
    try:
        for arm in plan['arms']:
            results = indexed(rows(out / 'arms' / arm / 'results.jsonl'), lambda r: r['sample_id'], 'Duplicate arm result')
            require(results.keys() == cases.keys(), 'Incomplete/foreign generation cohort')
            events = rows(out / 'arms' / arm / 'samples.jsonl')
            starts = indexed([e for e in events if e['event'] == 'start'], lambda e: e['sample_id'], 'Repeated sample start')
            ends = indexed([e for e in events if e['event'] == 'end'], lambda e: e['sample_id'], 'Repeated sample end')
            require(len(events) == 52 and starts.keys() == ends.keys() == cases.keys(), 'Unsettled/invalid sample journal')
            for sid, result in results.items():
                case = cases[sid]
                require(all(result.get(k) == v for k, v in dict(sample_id=sid, arm=arm, plan_sha256=ph,
                    split=case['split'], input=case['input'], pdf_sha256=case['pdf_sha256'], seed=case['seed'],
                    outcome_known=True).items()), 'Generation result case/configuration differs')
                require(starts[sid]['plan_sha256'] == ends[sid]['plan_sha256'] == ph
                        and ends[sid]['result_sha256'] == digest(result), 'Sample result journal changed')
                physical = references(result['cost'], records, sid, arm)
                if 'known_failure' not in result:
                    require(not any(r['known_wire_failure'] for r in physical),
                            'Known HTTP/schema failure was silently dropped')
                    if arm in ('A', 'B'):
                        expected, info = study.reader_payload(case, arm, plan)
                        original = standing.strict_json(gzip.decompress(standing.read_bytes(result['frozen_derived_input'])))
                        require(original == expected and digest(original) == result['payload_sha256']
                                and info == result['info'], 'Derived reader input differs from source context')
                        require(len(physical) == 1 and digest(normalized_reader_payload(original, case, arm))
                                == physical[0]['start']['payload_sha256'], 'A/B actual request differs from derived input')
                        choice = physical[0]['choices'][0]
                    else:
                        require(result['effective_doclens_config'] == _settings(dict(doclens=plan['doclens'], seed=case['seed'])),
                                'DocLens effective configuration differs')
                        require(result['source_manifest'] == _source_manifest(Path(result['effective_doclens_config']['official_root'])),
                                'DocLens source changed')
                        choices = [c for r in physical if '/Adjudicator/' in r['stage'] for c in r['choices']
                                   if _normal_content(c['message'].get('content')) == result['raw_final_response']]
                        require(choices, 'DocLens final answer lacks original adjudicator response')
                        choice = choices[-1]
                    raw = _normal_content(choice['message'].get('content'))
                    parsed = extract_final(raw, finish_reason=choice.get('finish_reason'))
                    require(result['raw_final_response'] == raw and result['final_finish_reason'] == choice.get('finish_reason')
                            and result['final_extraction'] == parsed, 'Terminal parser replay differs')
                    status = 'success' if parsed['status'] == 'success' else 'failed'
                    require(result['execution_status'] == status and result['predicted_answer'] == (parsed['answer'] if status == 'success' else ''),
                            'Terminal result does not follow frozen parser')
                else:
                    require(result['execution_status'] == 'failed' and result['predicted_answer'] == ''
                            and result['final_extraction']['status'] == 'known_method_failure', 'Invalid known-failure overlay')
                    upstream_failure = arm == 'B' and extractions[sid]['execution_status'] == 'failed'
                    if upstream_failure:
                        require(not physical and result['known_failure'] == 'Known upstream extraction failure: '
                                + extractions[sid]['known_failure'], 'B failure is not exactly bound to the audited X failure')
                    require(upstream_failure or any(r['known_wire_failure'] for r in physical)
                            or result['known_failure'] in ('Image capacity exceeded before dispatch',
                                                           'Per-case method call budget exhausted'),
                            'Known method failure lacks an original response or declared predispatch boundary')
                generated[arm, sid] = result
    finally:
        study.OUT = old_out
    return generated


def analyze(plan_path=PLAN, art=ART):
    plan, ph, out = load_plan(plan_path)
    art = Path(art)
    complete = read_json(out / 'workflow_complete.json')
    require(complete.get('plan_sha256') == ph and complete.get('logical_results') == 78
            and complete.get('logical_labels') == 78, 'Workflow not fully complete')
    cases = indexed(public_cases(plan), lambda c: c['sample_id'], 'Duplicate public case')
    identities, services = service_audit(plan, ph, out, art)
    initial_services = startup_recovery_audit(plan, out, art)
    additional_services = additional_startup_audits(plan, out, art)
    overall_services = overall_service_cost(services, initial_services, additional_services)
    records = generation_audit(plan, ph, cases, out, identities, services)
    extractions, contexts, parse_status = extraction_audit(plan, ph, cases, out, art, records)
    generated = result_audit(plan, ph, cases, out, records, extractions)
    # Private truth is opened only here, after all generation and releases;
    # no custom semantic scoring is performed.
    _, judge_ph, truth, judge_results = standing.load_inputs(out)
    require(judge_ph == ph and len(judge_results) == 78, 'Standing inputs incomplete')
    journal = SingleAttemptJournal(plan, ph, art=art, out=out)
    require(all(len(v) == 1 for v in journal.by_label.values()), 'Unexpected physical judge retry')
    require(all(e['attempt'] == 1 and e.get('sdk_max_retries') == 0 for e in journal.starts.values()),
            'Standing judge single-attempt configuration differs')
    labels = indexed(rows(out / 'judgments.jsonl'), lambda r: (r['arm'], r['sample_id']), 'Duplicate label')
    require(labels.keys() == generated.keys(), 'Incomplete/foreign standing labels')
    for key, label in labels.items():
        standing.validate_label(label, generated[key], truth[key[1]], ph, journal)
        if generated[key]['execution_status'] == 'failed':
            require(not label.get('judge_request_ids'), 'Execution-failure overlay cannot claim a judge call')
    require({rid for label in labels.values() for rid in label.get('judge_request_ids', [])} == journal.starts.keys(),
            'Unreferenced physical standing request')
    paired = [dict(sample_id=sid, split=c['split'], pdf_sha256=c['pdf_sha256'],
                   scores={a: labels[a, sid]['score'] for a in plan['arms']},
                   predictions={a: generated[a, sid]['predicted_answer'] for a in plan['arms']},
                   execution_status={a: generated[a, sid]['execution_status'] for a in plan['arms']},
                   evidence_pages=contexts[sid]['evidence_pages'],
                   parse_defaulted_empty_pages=contexts[sid].get('parse_defaulted_empty_pages', []))
              for sid, c in cases.items()]
    summary = dict(experiment='T057', plan_sha256=ph, **paired_statistics(paired),
                   extractor_page_parse_status=parse_status,
                   standing_judgment_sources=dict(Counter(l['judgment_source'] for l in labels.values())))
    all_records = list(records.values())
    judge_records = [dict(usage=e.get('usage'), n=1, choice_count=1, image_count=0,
                          seconds=e['seconds'], status_code=e['status_code']) for e in journal.ends.values()]
    preparation = []
    for path in sorted(art.glob('*receipt*.json')):
        value = read_json(path)
        times = {k: value[k] for k in ('started_unix', 'finished_unix', 'completed_unix', 'elapsed_seconds') if k in value}
        preparation.append(dict(path=str(path), sha256=sha(path), recorded_timing=times))
    cost = dict(experiment='T057', plan_sha256=ph, generation=cost_group(all_records),
                by_split={s: cost_group([r for r in all_records if r['split'] == s]) for s in ('interface', 'formal')},
                by_arm={a: cost_group([r for r in all_records if r['arm'] == a]) for a in ('X', 'A', 'B', 'L')},
                by_split_and_arm={s: {a: cost_group([r for r in all_records if r['split'] == s and r['arm'] == a])
                                     for a in ('X', 'A', 'B', 'L')} for s in ('interface', 'formal')},
                by_role={role: cost_group([r for r in all_records if r['role'] == role]) for role in plan['services']},
                by_phase={phase: cost_group([r for r in all_records if physical_phase(r) == phase])
                          for phase in sorted({physical_phase(r) for r in all_records})},
                B_end_to_end=cost_group([r for r in all_records if r['arm'] in ('X', 'B')]),
                B_end_to_end_by_split={s: cost_group([r for r in all_records if r['split'] == s and r['arm'] in ('X', 'B')])
                                       for s in ('interface', 'formal')},
                judge=cost_group(judge_records), services=services,
                initial_failed_startup_services=initial_services, additional_failed_startup_services=additional_services,
                overall_services=overall_services,
                preparation_receipts=preparation,
                preparation_timing_note='Recorded component timing only. Parallel downloads and source preparation are not summed as GPU time; unrecorded total preparation duration is unknown.',
                extraction=dict(pages=sum(len(r['page_results']) for r in extractions.values()),
                    episodes=sum(p['episodes'] for r in extractions.values() for p in r['page_results']),
                    final_evidence_elements=sum(r['element_count'] for r in extractions.values()),
                    parse_status=parse_status),
                unknown_costs=['historical cached OCR production', 'historical document summary/retrieval production',
                               'research agent tokens', 'monetary API charges and local electricity'],
                image_exposure_note='Candidate-weighted exposures count image instances times n; shared prefill means this is not actual GPU work.')
    proof_paths = [Path(plan_path), out/'workflow_complete.json', out/'generation_requests.jsonl',
                   out/'generation_budget.json', out/'extractions.jsonl', out/'judgments.jsonl',
                   out/'judge_requests.jsonl', out/'judge_budget.json', Path(__file__)]
    proof_paths += [out/'arms'/a/name for a in plan['arms'] for name in ('results.jsonl', 'samples.jsonl')]
    if initial_services is not None:
        for recovery in [plan['recovery']] + plan['recovery'].get('additional_startup_failures', []):
            proof_paths += [Path(recovery[name]) for name in ('archive_path', 'initial_plan_path')]
    proof = {str(p.resolve()): sha(p) for p in proof_paths}
    save(out/'paired.json', dict(experiment='T057', plan_sha256=ph, cases=paired))
    save(out/'summary.json', summary)
    save(out/'cost_closeout.json', cost)
    save(out/'completed_cpu_audit.json', dict(status='PASS', experiment='T057', plan_sha256=ph,
         completed_unix=time.time(), logical_results=78, logical_labels=78,
         physical_generation_requests=len(records), physical_judge_requests=len(journal.starts),
         unknown_generation_outcomes=0, released_owned_services=3, source_manifest_verified=True,
         released_owned_services_scope='Current plan primary services',
         released_initial_startup_services=2 if initial_services is not None else 0,
         released_additional_startup_services=2 * len(additional_services),
         released_owned_services_all_attempts=(5 if initial_services is not None else 3) + 2 * len(additional_services),
         zero_question_startup_recovery_verified=initial_services is not None,
         derived_inputs_contexts_assets_verified=True, every_result_request_referenced=True,
         standing_label_replay='Exact frozen evaluator + validate_label + SingleAttemptJournal; original HTTP response replay only',
         model_calls_in_audit=0, standing_calls_in_audit=0, private_truth_used_only_for_standing_replay=True,
         generation_usage_complete=cost['generation']['unknown_usage_requests'] == 0,
         judge_usage_complete=cost['judge']['unknown_usage_requests'] == 0,
         audit_inputs_sha256=proof, output_sha256={name: sha(out/name)
             for name in ('paired.json', 'summary.json', 'cost_closeout.json')}))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['analyze'])
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--art', type=Path, default=ART)
    args = parser.parse_args()
    print(json.dumps(analyze(args.plan, args.art), ensure_ascii=False))
