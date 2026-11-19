"""Offline T063 fixed-cohort scoring and native-token cost accounting.

Missing executions, missing labels and unknown outcomes remain distinct. Formal
effect estimates are emitted only after the interface gate and all fixed formal
pairs are settled. This module starts no model, network client, or GPU work.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import random
import time

from .common import ART, OUT, PLAN, digest, load_plan, rows, save, sha
from . import judge

ARMS = ('base', 'insight')
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 63019


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def totals(values):
    """An incomplete subtotal is never relabelled as a complete measured total."""
    good = [v for v in values if numeric(v)]
    return dict(total=sum(good) if len(good) == len(values) else None,
                known_subtotal=sum(good), known=len(good), unknown=len(values) - len(good))


def unique(records, key, description):
    result = {}
    for record in records:
        identity = key(record)
        if identity in result:
            raise ValueError('Duplicate ' + description + ': ' + repr(identity))
        result[identity] = record
    return result


def read_spec(spec):
    """Read immutable author/native artifacts without importing their runtime."""
    if not isinstance(spec, dict) or not isinstance(spec.get('path'), str) or not isinstance(spec.get('sha256'), str):
        raise ValueError('Expected immutable artifact path and SHA256')
    path = Path(spec['path'])
    if sha(path) != spec['sha256']:
        raise ValueError('Artifact identity changed: ' + str(path))
    data = path.read_bytes()
    if 'bytes' in spec and len(data) != spec['bytes']:
        raise ValueError('Artifact byte count changed: ' + str(path))
    return json.loads(gzip.decompress(data) if data.startswith(b'\x1f\x8b') else data)


def request_ledger(events, ph, *, native=False):
    starts, ends = {}, {}
    for event in events:
        if event.get('plan_sha256') != ph:
            raise ValueError('Foreign physical-request journal')
        kind = event.get('event')
        target = starts if kind in ('start', 'journal_start') else ends if kind in ('end', 'journal_end') else None
        rid = event.get('request_id')
        if target is None or type(rid) is not int or rid < 1 or rid in target:
            raise ValueError('Invalid or duplicate request event')
        target[rid] = event
    if set(starts) != set(range(1, len(starts) + 1)) or not set(ends) <= set(starts):
        raise ValueError('Invalid request start/end sequence')
    if native:
        for start in starts.values():
            payload = read_spec(start['request'])
            prompt_ids, images = payload.get('prompt_token_ids'), payload.get('images')
            if (digest(payload) != start.get('payload_sha256') or not isinstance(prompt_ids, list)
                    or not isinstance(images, list) or any(type(t) is not int or t < 0 for t in prompt_ids)
                    or type(start.get('prompt_tokens')) is not int or start['prompt_tokens'] != len(prompt_ids)
                    or type(start.get('images')) is not int or start['images'] != len(images)):
                raise ValueError('Native request prompt/image counts differ from saved actual input')
    for rid, end in ends.items():
        start = starts[rid]
        if any(key in end and end[key] != start.get(key) for key in ('arm', 'sample_id', 'split')):
            raise ValueError('Physical request start/end identity differs')
        if native and end.get('outcome') == 'received':
            raw = read_spec(end['response'])
            if not isinstance(raw.get('prompt_token_ids'), list) or not isinstance(raw.get('output', {}).get('token_ids'), list):
                raise ValueError('Received native response lacks saved actual token IDs')
            if raw.get('request_id') != rid or any(type(t) is not int or t < 0 for t in raw['prompt_token_ids'] + raw['output']['token_ids']):
                raise ValueError('Native response request/token identity differs')
            expected = dict(prompt_tokens=len(raw['prompt_token_ids']),
                            completion_tokens=len(raw['output']['token_ids']))
            usage = end.get('usage') or {}
            if any(type(usage.get(k)) is not int or usage[k] != value for k, value in expected.items()):
                raise ValueError('Native usage differs from saved actual token IDs')
    return starts, ends


def generation_cost(starts, ends):
    order = sorted(starts)
    result = dict(physical_requests=len(order),
                  received=sum(ends.get(rid, {}).get('outcome') == 'received' for rid in order),
                  pending_request_ids=sorted(set(starts) - set(ends)),
                  unknown_or_failed_request_ids=[rid for rid in order if rid in ends and ends[rid].get('outcome') != 'received'])
    usages = [ends.get(rid, {}).get('usage') or {} for rid in order]
    for field in ('prompt_tokens', 'completion_tokens'):
        result[field] = totals([u.get(field) if type(u.get(field)) is int else None for u in usages])
    result['total_tokens'] = totals([u['prompt_tokens'] + u['completion_tokens']
        if type(u.get('prompt_tokens')) is int and type(u.get('completion_tokens')) is int
        and u['prompt_tokens'] >= 0 and u['completion_tokens'] >= 0 else None for u in usages])
    result['image_exposures'] = totals([s.get('images') if type(s.get('images')) is int else
        len(s['images']) if isinstance(s.get('images'), list) else None for s in starts.values()])
    result['submitted_prompt_token_ids'] = totals([s.get('prompt_tokens') for s in starts.values()])
    result['request_seconds_sum'] = totals([ends.get(rid, {}).get('seconds') for rid in order])
    result['token_source'] = 'Native end.usage independently checked against saved prompt_token_ids and output.token_ids; no character-count estimates.'
    result['time_note'] = 'Request seconds sum is not workflow wall time or GPU-owner time.'
    return result


def case_mechanism(result, case):
    extra = result.get('extra_fields') if isinstance(result.get('extra_fields'), dict) else {}
    metrics = result.get('metrics') if isinstance(result.get('metrics'), dict) else {}
    artifact = read_spec(result['author_artifact']) if result.get('author_artifact') else {}
    if isinstance(artifact, dict) and isinstance(artifact.get('result'), dict):
        artifact = artifact['result']
    if not extra and isinstance(artifact, dict):
        extra = artifact.get('extra_fields') or {}
    if not metrics and isinstance(artifact, dict):
        metrics = artifact.get('metrics') or {}
    trace = extra.get('turn_trace')
    tool_traces = ([tool for turn in trace if isinstance(turn, dict) for tool in turn.get('tool_call_traces', [])
                    if isinstance(tool, dict)] if isinstance(trace, list) else None)
    zooms = [tool for tool in tool_traces if tool.get('name') == 'image_zoom_in_tool'] if tool_traces is not None else None
    refs = result.get('presented_image_refs', extra.get('insight_presented_image_refs'))
    payload = artifact.get('export_payload', {}) if isinstance(artifact, dict) else {}
    if refs is None and isinstance(payload, dict):
        refs = payload.get('presented_image_refs')
    crops = [ref for ref in refs if isinstance(ref, dict) and ref.get('kind') == 'region_crop'] if isinstance(refs, list) else None
    pages, exact, repeats, recursive, invalid = [], set(), 0, 0, 0
    if crops is not None:
        n = case['n_pages']
        for crop in crops:
            idx, box = crop.get('source_original_img_idx'), crop.get('bbox_on_original')
            if (type(idx) is not int or not 0 <= idx < n or not isinstance(box, (list, tuple))
                    or len(box) != 4 or any(not numeric(v) for v in box) or box[0] >= box[2] or box[1] >= box[3]):
                invalid += 1
                continue
            source = case.get('pages', [])[idx] if len(case.get('pages', [])) == n else {}
            if ((numeric(source.get('width')) and box[2] > source['width'])
                    or (numeric(source.get('height')) and box[3] > source['height'])):
                invalid += 1
                continue
            page = case.get('selected_pages', list(range(1, n + 1)))[idx]
            key = (page, tuple(box))
            repeats += key in exact
            exact.add(key)
            pages.append(page)
            parent = crop.get('parent_presented_img_idx')
            recursive += type(parent) is int and parent >= n
    def value(key):
        return metrics[key] if key in metrics else extra.get(key)
    return dict(
        seconds=result.get('seconds'), conversation_wall_seconds=value('conversation_wall_time'),
        generation_seconds=value('generate_sequences'), tool_seconds=value('tool_calls'),
        parsing_seconds=value('tool_parsing'), core_inference_seconds=value('core_inference_time'),
        tool_call_attempts=len(tool_traces) if tool_traces is not None else None,
        zoom_attempts=len(zooms) if zooms is not None else None,
        zoom_exceptions=sum(t.get('ok') is False for t in zooms) if zooms is not None else None,
        executed_crop_images=(sum(t.get('new_presented_images', 0) if t.get('ok') is not False else 0 for t in zooms)
            if zooms is not None and all(t.get('ok') is False or type(t.get('new_presented_images')) is int for t in zooms) else None),
        presented_crops=len(crops) if crops is not None else None,
        crop_source_pages=pages if crops is not None else None,
        distinct_crop_source_pages=len(set(pages)) if crops is not None else None,
        repeated_source_crops=len(pages) - len(set(pages)) if crops is not None else None,
        exact_repeat_crops=repeats if crops is not None else None,
        recursive_crops=recursive if crops is not None else None,
        cross_page_crop_transitions=sum(a != b for a, b in zip(pages, pages[1:])) if crops is not None else None,
        invalid_crop_mappings=invalid if crops is not None else None,
        initial_prompt_tokens_before_shrink=extra.get('initial_prompt_tokens_before_shrink'),
        initial_prompt_tokens_after_shrink=extra.get('initial_prompt_tokens_after_shrink'),
        initial_prompt_shrink_count=extra.get('initial_prompt_shrink_count'),
        initial_prompt_fit_succeeded=extra.get('initial_prompt_fit_succeeded'),
        actual_initial_rescale=result.get('actual_initial_rescale', payload.get('actual_initial_rescale') if isinstance(payload, dict) else None),
        response_truncated=extra.get('response_truncated'), failure_reasons=extra.get('failure_reasons'),
        note='Crop provenance checks are structural; they do not certify semantic evidence or answer correctness.')


def mechanism_totals(records):
    scalar_fields = ('seconds', 'conversation_wall_seconds', 'generation_seconds', 'tool_seconds', 'parsing_seconds',
        'core_inference_seconds', 'tool_call_attempts', 'zoom_attempts', 'zoom_exceptions', 'executed_crop_images',
        'presented_crops', 'repeated_source_crops', 'exact_repeat_crops', 'recursive_crops',
        'cross_page_crop_transitions', 'invalid_crop_mappings', 'initial_prompt_shrink_count')
    result = {key: totals([r.get(key) for r in records]) for key in scalar_fields}
    result.update(cases_with_executed_crops=sum(numeric(r.get('executed_crop_images')) and r['executed_crop_images'] > 0 for r in records),
                  cases_with_initial_shrink=sum(numeric(r.get('initial_prompt_shrink_count')) and r['initial_prompt_shrink_count'] > 0 for r in records),
                  cases_with_failed_initial_fit=sum(r.get('initial_prompt_fit_succeeded') is False for r in records),
                  cases_with_response_truncation=sum(r.get('response_truncated') is True for r in records),
                  missing_tool_trace_cases=sum(r.get('tool_call_attempts') is None for r in records))
    return result


def quantile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lower, upper = math.floor(pos), math.ceil(pos)
    return values[lower] + (values[upper] - values[lower]) * (pos - lower)


def comparison(pairs, *, report_interval):
    known = [p for p in pairs if all(type(p[arm + '_score']) is int for arm in ARMS)]
    deltas = [p['insight_score'] - p['base_score'] for p in known]
    complete = bool(pairs) and len(known) == len(pairs)
    result = dict(complete=complete, expected_pairs=len(pairs), settled_pairs=len(known),
                  unsettled_pairs=len(pairs) - len(known),
                  wins=sum(d == 1 for d in deltas) if complete else None,
                  losses=sum(d == -1 for d in deltas) if complete else None,
                  ties=sum(d == 0 for d in deltas) if complete else None,
                  net_correct=sum(deltas) if complete else None,
                  delta_pp=100 * sum(deltas) / len(deltas) if complete else None,
                  known_pair_subtotal=dict(wins=sum(d == 1 for d in deltas), losses=sum(d == -1 for d in deltas),
                                           ties=sum(d == 0 for d in deltas), net_correct=sum(deltas)),
                  pdf_paired_bootstrap_95ci_pp=None, descriptive_only=True)
    if complete and report_interval:
        groups = defaultdict(list)
        for pair in known:
            groups[pair['pdf_sha256']].append(pair['insight_score'] - pair['base_score'])
        clusters = list(groups.values())
        rng = random.Random(BOOTSTRAP_SEED)
        boot = []
        for _ in range(BOOTSTRAP_DRAWS):
            sample = [rng.choice(clusters) for _ in clusters]
            boot.append(100 * sum(sum(cluster) for cluster in sample) / sum(map(len, sample)))
        result['pdf_paired_bootstrap_95ci_pp'] = [quantile(boot, .025), quantile(boot, .975)]
        result['bootstrap'] = dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, unit='physical PDF', method='paired percentile')
    return result


def validate_label(label, result, ph):
    expected = {key: result[key] for key in ('sample_id', 'arm', 'split', 'doc_id', 'pdf_sha256', 'case_sha256', 'predicted_answer')}
    expected.update(plan_sha256=ph, generation_sha256=digest(result), contract=judge.standing.CONTRACT)
    if any(label.get(key) != val for key, val in expected.items()):
        raise ValueError('Judgment/result identity or standing contract differs')
    if label.get('unresolved_judge') is True:
        if label.get('score') is not None:
            raise ValueError('Unknown label must retain null score')
        return
    if (label.get('unresolved_judge') is not False or result['outcome_known'] is not True
            or type(label.get('score')) is not int or label['score'] not in (0, 1)):
        raise ValueError('Invalid settled standing score')
    if result['execution_status'] == 'failed':
        if label['score'] != 0 or label.get('judgment_source') != 'known_execution_failure_zero' or label.get('execution_failure') is not True:
            raise ValueError('Known execution failure overlay differs')
    elif not judge.cacheable(label):
        raise ValueError('Successful generation lacks a valid standing judgment')


def _gate_status(out, ph):
    path = out / 'interface_gate.json'
    gate = json.loads(path.read_text()) if path.exists() else {}
    if gate and gate.get('plan_sha256') != ph:
        raise ValueError('Foreign interface gate')
    passed = gate.get('pass', gate.get('passed'))
    return gate, passed if type(passed) is bool else None


def analyze(plan_path=PLAN, *, out=OUT, art=ART):
    analyzed_unix = time.time()
    out, art = Path(out), Path(art)
    plan, ph = load_plan(plan_path)
    if plan.get('arms') != list(ARMS):
        raise ValueError('Expected T063 base/insight arms')
    judge.standing.evaluator_functions()
    public = unique(rows(plan['public_cases_path']), lambda r: r['sample_id'], 'public case')
    if Counter(c['split'] for c in public.values()) != Counter(smoke=2, formal=12):
        raise ValueError('T063 expects the fixed 2 smoke and 12 formal public cases')
    if len({c['pdf_sha256'] for c in public.values()}) != len(public):
        raise ValueError('T063 expected one question per physical PDF')
    generated = unique(rows(out / 'results.jsonl'), lambda r: (r['sample_id'], r['arm']), 'generation')
    labels = unique(rows(out / 'judgments.jsonl'), lambda r: (r['sample_id'], r['arm']), 'judgment')
    for result in generated.values():
        judge.validate_result(result, public, ph)
    judge_journal = judge.Journal(ph, plan, out=out, art=art)
    for key, label in labels.items():
        if key not in generated:
            raise ValueError('Judgment has no generation')
        validate_label(label, generated[key], ph)
        judge.verify_provenance(label, judge_journal)
    starts, ends = request_ledger(rows(out / 'generation_requests.jsonl'), ph, native=True)
    for start in starts.values():
        case = public.get(start.get('sample_id'))
        if (case is None or start.get('arm') not in ARMS or start.get('split') != case['split']
                or start.get('case_sha256') != digest(case)):
            raise ValueError('Native request/public case identity differs')
    for key, result in generated.items():
        request_ids = result.get('physical_request_ids', [])
        if not isinstance(request_ids, list) or len(set(request_ids)) != len(request_ids):
            raise ValueError('Invalid result physical request IDs')
        if any(rid not in starts or (starts[rid]['sample_id'], starts[rid]['arm']) != key for rid in request_ids):
            raise ValueError('Result cites a foreign physical request')
        actual_ids = [rid for rid, s in starts.items() if (s['sample_id'], s['arm']) == key]
        if set(request_ids) != set(actual_ids):
            raise ValueError('Result omitted physical work from its request list')
        physically_known = all(ends.get(rid, {}).get('outcome') == 'received' for rid in actual_ids)
        if result['outcome_known'] is True and not physically_known:
            raise ValueError('Known generation cites an unresolved physical request')
    mechanisms = {key: case_mechanism(result, public[key[0]]) for key, result in generated.items()}
    pairs, split_stats = [], {}
    gate, gate_passed = _gate_status(out, ph)
    formal_observed = any(r['split'] == 'formal' for r in generated.values()) or any(s['split'] == 'formal' for s in starts.values())
    if gate_passed is False and formal_observed:
        raise ValueError('Formal generation exists despite failed interface gate')
    if gate_passed is None and formal_observed:
        raise ValueError('Formal generation lacks the frozen interface gate')
    formal_entered = gate_passed is True
    for split in ('smoke', 'formal'):
        cases = [c for c in public.values() if c['split'] == split]
        part = []
        for case in cases:
            sid = case['sample_id']
            row = {key: case[key] for key in ('sample_id', 'split', 'doc_id', 'pdf_sha256')}
            row['evaluation_entered'] = split == 'smoke' or formal_entered
            for arm in ARMS:
                result, label = generated.get((sid, arm)), labels.get((sid, arm))
                row.update({arm + '_score': label.get('score') if label else None,
                    arm + '_prediction': result['predicted_answer'] if result else None,
                    arm + '_execution_status': result['execution_status'] if result else 'missing',
                    arm + '_outcome_known': result['outcome_known'] if result else None,
                    arm + '_judgment_source': label.get('judgment_source') if label else None,
                    arm + '_physical_requests': len(result.get('physical_request_ids', [])) if result else None,
                    arm + '_presented_crops': mechanisms.get((sid, arm), {}).get('presented_crops'),
                    arm + '_initial_shrink_count': mechanisms.get((sid, arm), {}).get('initial_prompt_shrink_count')})
            if not row['evaluation_entered']:
                row['paired_outcome'] = 'not_evaluated'
            elif all(type(row[a + '_score']) is int for a in ARMS):
                delta = row['insight_score'] - row['base_score']
                row['paired_outcome'] = 'insight_win' if delta > 0 else 'insight_loss' if delta < 0 else 'tie'
            else:
                row['paired_outcome'] = 'unsettled'
            part.append(row)
        arms = {}
        for arm in ARMS:
            keys = [(c['sample_id'], arm) for c in cases]
            results = [generated[key] for key in keys if key in generated]
            settled = [labels[key] for key in keys if key in labels and labels[key].get('unresolved_judge') is False]
            complete = bool(cases) and len(settled) == len(cases)
            subtotal = sum(label['score'] for label in settled)
            selected_starts = {rid: event for rid, event in starts.items() if event['arm'] == arm and event['split'] == split}
            arms[arm] = dict(planned_cases=len(cases), expected_cases=len(cases) if split == 'smoke' or formal_entered else 0,
                generated=len(results), settled=len(settled), complete=complete,
                correct=subtotal if complete else None, accuracy=subtotal / len(cases) if complete else None,
                known_correct_subtotal=subtotal, settled_accuracy=subtotal / len(settled) if settled else None,
                known_execution_failures=sum(r['outcome_known'] and r['execution_status'] == 'failed' for r in results),
                unknown_generations=sum(r['outcome_known'] is False for r in results),
                missing_generation_ids=[key[0] for key in keys if key not in generated]
                    if split == 'smoke' or formal_entered else [],
                unexecuted_planned_ids=[key[0] for key in keys if key not in generated],
                missing_judgment_ids=[key[0] for key in keys if key in generated and key not in labels],
                unknown_judgment_ids=[key[0] for key in keys if key in labels and labels[key].get('unresolved_judge') is True
                    and generated[key]['outcome_known'] is True],
                generation_cost=generation_cost(selected_starts, ends),
                mechanism=mechanism_totals([mechanisms[key] for key in keys if key in mechanisms]))
        pair_summary = comparison(part if split == 'smoke' or formal_entered else [], report_interval=split == 'formal' and formal_entered)
        pair_summary['planned_pairs'] = len(part)
        split_stats[split] = dict(planned_cases=len(cases), entered=split == 'smoke' or formal_entered,
            evaluation_status=('NOT_EVALUATED' if gate_passed is False else 'NOT_STARTED')
                if split == 'formal' and not formal_entered else 'COMPLETE' if all(a['complete'] for a in arms.values()) else 'INCOMPLETE',
            arms=arms, insight_minus_base=pair_summary)
        pairs.extend(part)
    attempts = rows(out / 'case_attempts.jsonl')
    for event in attempts:
        if event.get('plan_sha256') != ph or event.get('sample_id') not in public or event.get('arm') not in ARMS:
            raise ValueError('Foreign case attempt')
    attempt_counts = Counter((e['sample_id'], e['arm']) for e in attempts if e.get('event', 'start') == 'start')
    phases = rows(out / 'phase_receipts.jsonl')
    for phase in phases:
        if (phase.get('plan_sha256') != ph or phase.get('arm') not in ARMS
                or phase.get('split') not in ('smoke', 'formal') or type(phase.get('released')) is not bool):
            raise ValueError('Foreign phase receipt')
    phase_map = unique(phases, lambda p: (p['arm'], p['split']), 'phase receipt')
    expected_phases = [(arm, split) for split in ('smoke', 'formal') if split == 'smoke' or formal_entered for arm in ARMS]
    if any(split == 'formal' for _, split in phase_map) and not formal_entered:
        raise ValueError('Formal owner phase lacks passed interface gate')
    phase_seconds = []
    for phase in phases:
        value = phase.get('seconds')
        begin = phase.get('started_unix', phase.get('start'))
        finish = phase.get('finished_unix', phase.get('end'))
        if not numeric(value) and numeric(begin) and numeric(finish) and finish >= begin:
            value = finish - begin
        phase_seconds.append(value)
    workflow_path = out / 'workflow_started.json'
    workflow = json.loads(workflow_path.read_text()) if workflow_path.exists() else {}
    completed_path = out / 'workflow_complete.json'
    completed = json.loads(completed_path.read_text()) if completed_path.exists() else {}
    workflow_seconds = None
    if numeric(workflow.get('unix')) and numeric(completed.get('unix')) and completed['unix'] >= workflow['unix']:
        workflow_seconds = completed['unix'] - workflow['unix']
    workflow_observed_elapsed = analyzed_unix - workflow['unix'] if numeric(workflow.get('unix')) and analyzed_unix >= workflow['unix'] else None
    cost = generation_cost(starts, ends)
    judge_pending = sorted(set(judge_journal.starts) - set(judge_journal.ends))
    judge_bad = sorted(rid for rid, end in judge_journal.ends.items() if end.get('outcome') != 'received')
    all_executed_settled = all(key in labels and labels[key].get('unresolved_judge') is False for key in generated)
    outstanding = bool(cost['pending_request_ids'] or cost['unknown_or_failed_request_ids'] or judge_pending or judge_bad)
    formal_complete = formal_entered and split_stats['formal']['evaluation_status'] == 'COMPLETE'
    smoke_complete = split_stats['smoke']['evaluation_status'] == 'COMPLETE'
    released = bool(phases) and all(p.get('released') is True for p in phases)
    phase_coverage_complete = set(phase_map) == set(expected_phases)
    status = ('STOPPED_AT_INTERFACE' if gate_passed is False and not formal_observed and smoke_complete and all_executed_settled and not outstanding and released and phase_coverage_complete
              else 'COMPLETE' if formal_complete and smoke_complete and not outstanding and released and phase_coverage_complete else 'INCOMPLETE')
    phase_summary = dict(receipts=phases, owned_phase_wall_seconds=totals(phase_seconds),
                         all_recorded_phases_released=released,
                         expected_phases=[dict(arm=arm, split=split) for arm, split in expected_phases],
                         missing_phase_receipts=[dict(arm=arm, split=split) for arm, split in expected_phases if (arm, split) not in phase_map],
                         complete_expected_phase_receipts=phase_coverage_complete,
                         nonzero_or_unknown_exit_phases=[dict(arm=p['arm'], split=p['split'], exit_code=p.get('exit_code')) for p in phases if p.get('exit_code') != 0],
                         workflow_wall_seconds=workflow_seconds,
                         workflow_observed_elapsed_seconds=workflow_observed_elapsed, observed_unix=analyzed_unix,
                         note='Owned phase time includes model loading; it is reported separately from generation-request seconds and workflow wall time.')
    summary = dict(experiment='T063', plan_sha256=ph, status=status, smoke_gate=gate, analyzed_unix=analyzed_unix,
        formal_effects_reported=formal_complete, formal=split_stats['formal'], smoke=split_stats['smoke'],
        generated_results=len(generated), judgments=len(labels), executed_outputs_settled=all_executed_settled,
        physical_generation=cost,
        judge_cost=dict(physical_requests=len(judge_journal.starts), pending_request_ids=judge_pending,
            unknown_or_failed_request_ids=judge_bad,
            prompt_tokens=totals([(judge_journal.ends.get(rid, {}).get('usage') or {}).get('prompt_tokens') for rid in judge_journal.starts]),
            completion_tokens=totals([(judge_journal.ends.get(rid, {}).get('usage') or {}).get('completion_tokens') for rid in judge_journal.starts])),
        case_attempts=dict(records=len(attempts), starts=sum(attempt_counts.values()),
            attempted_case_pairs=len(attempt_counts),
            attempts_without_result=[{'sample_id': sid, 'arm': arm} for sid, arm in attempt_counts if (sid, arm) not in generated],
            repeated_attempts=[{'sample_id': sid, 'arm': arm, 'count': n} for (sid, arm), n in attempt_counts.items() if n > 1]),
        runtime=phase_summary,
        case_mechanisms=[dict(sample_id=key[0], arm=key[1], **value) for key, value in mechanisms.items()],
        historical_exposure=True, descriptive_only=True, independent_confirmation=False,
        estimand='Released InSight-doc checkpoint versus original backbone inside the same author zoom agent core; not zoom-versus-no-zoom or a new exploration-policy test.',
        no_automatic_expansion=True)
    positive = formal_complete and split_stats['formal']['insight_minus_base']['net_correct'] > 0
    decision = dict(experiment='T063', plan_sha256=ph, status=status, formal_evaluation_entered=formal_entered,
        formal_effectiveness='EVALUATED' if formal_complete else 'NOT_EVALUATED',
        positive_checkpoint_pilot_signal=positive if formal_complete else None,
        all_recorded_phases_released=released,
        tool_coverage={arm: dict(executed_crops=split_stats['formal']['arms'][arm]['mechanism']['executed_crop_images'],
                                 cases_with_crops=split_stats['formal']['arms'][arm]['mechanism']['cases_with_executed_crops']) for arm in ARMS},
        smoke_tool_coverage={arm: dict(executed_crops=split_stats['smoke']['arms'][arm]['mechanism']['executed_crop_images'],
                                 cases_with_crops=split_stats['smoke']['arms'][arm]['mechanism']['cases_with_executed_crops']) for arm in ARMS},
        automatic_expansion_authorized=False,
        interpretation='A complete small-sample checkpoint difference is descriptive. No result here identifies zoom benefit, complementary exploration, or independent generalization.')
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'summary.json', summary)
    save(out / 'decision.json', decision)
    with (out / 'paired.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]) if pairs else ['sample_id', 'split'])
        writer.writeheader()
        writer.writerows(pairs)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default=str(PLAN))
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--art', default=str(ART))
    args = p.parse_args()
    result = analyze(args.plan, out=args.out, art=args.art)
    print(json.dumps({'status': result['status'], 'formal_effects_reported': result['formal_effects_reported'],
                      'summary': str(Path(args.out) / 'summary.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
