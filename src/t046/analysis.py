"""Independent, complete-denominator T046 regular-control reporting.

This module makes no model calls. C2 minus the frozen T045 C is the only
comparison. Reused responses retain their attributed historical method cost.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from src.t045.analysis import (
    PAIR_FIELDS, _accounting, audit_generation_requests, generation_fingerprint,
    paired_comparisons,
)
from src.t046.common import digest, load_frozen, rows, save, sha

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T046')
OUT = ROOT / 'research/results/T046'
CONTROL = 'C_hybrid'
TREATMENT = 'C2_zero_bm25_fallback'
EXPECTED_COUNTS = {'interface': 6, 'formal': 160}
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20261028046
EVALUATOR_SHA256 = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
METHOD_FIELDS = (
    'calls', 'request_ids', 'prompt_tokens', 'completion_tokens',
    'unknown_usage_calls', 'image_exposures', 'length_choices',
    'model_http_seconds',
)
OUTCOME_FIELDS = (
    'predicted_answer', 'execution_status', 'final_extraction',
    'final_finish_reason', 'pages_for_qa',
)


def _hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _index(values: list[dict], label: str, errors: list[str]) -> dict[str, dict]:
    result = {}
    for row in values:
        sid = row.get('sample_id')
        if not isinstance(sid, str) or not sid:
            errors.append(f'{label}: missing sample_id')
        elif sid in result:
            errors.append(f'{label}: duplicate sample_id {sid}')
        else:
            result[sid] = row
    return result


def _decision(summary: dict) -> dict:
    result = dict(scope='research_only_regular_control', innovation_claim=False,
                  sota_claim=False, automatic_actions=[],
                  backbone='Qwen3.5-9B for both methods',
                  reference='Frozen original T045 C; no reference rerun',
                  reuse_policy='Identical frozen payloads reuse observed C responses and labels; historical method cost remains attributed.')
    if summary['status'] != 'complete':
        result.update(status='withheld_incomplete_or_invalid',
                      recommendation='Resolve missing records and provenance problems before comparing effects.')
        return result
    effect = summary.get('effects', {}).get('formal')
    if effect is None:
        result.update(status='interface_only_no_method_selection',
                      recommendation='Use the interface results to check implementation and receipts, not to select a method.')
        return result
    pair = effect['paired'][0]
    delta = pair['net_percentage_points']
    low = pair['cluster_bootstrap_ci95_low_pp']
    result.update(status='manual_research_review',
                  assessment=('no_positive_observed_net_gain' if delta <= 0 else
                              'positive_exploratory_signal' if low > 0 else
                              'positive_point_estimate_uncertain'),
                  recommendation=('Do not adopt this fallback on the basis of these accuracy results.' if delta <= 0 else
                                  'Review discordant cases and full attributed method costs before deciding whether to retain this regular-control correction.'),
                  inference_limits=[
                      'This is an internal development comparison, not evidence of novelty or SOTA.',
                      'Reused identical-payload cases are identical by construction; this estimates the frozen-payload intervention, not independent rerun variability.',
                      'Exact McNemar assumes independent discordant questions; the PDF-cluster bootstrap preserves within-PDF dependence.',
                      'Subgroups are descriptive exploratory comparisons; no multiplicity correction or automatic expansion/training is authorized.',
                  ])
    return result


def _grade_errors(result: dict, grade: dict, case: dict, plan_hash: str, arm: str) -> list[str]:
    errors = []
    expected = dict(sample_id=case['sample_id'], arm=arm, split=case['split'],
                    pdf_sha256=case['pdf_sha256'], plan_sha256=plan_hash,
                    predicted_answer=result.get('predicted_answer'),
                    generation_fingerprint=generation_fingerprint(result, case),
                    judge_model='gpt-6-luna', judge_max_tokens=512,
                    judge_temperature=0, add_notanswerable=True,
                    evaluator_sha256=EVALUATOR_SHA256,
                    execution_failure=result.get('execution_status') != 'success')
    for key, value in expected.items():
        if grade.get(key) != value:
            errors.append(f'judgment.{key}')
    if arm == TREATMENT:
        for key, value in dict(input_sha256=digest(case['input']),
                               result_sha256=digest(result), group=case.get('group'),
                               target_payload_sha256=result.get('target_payload_sha256'),
                               generation_source=result.get('generation_source'),
                               execution_status=result.get('execution_status')).items():
            if grade.get(key) != value:
                errors.append(f'judgment.{key}')
        if grade.get('judgment_source') not in ('standing_evaluator', 'reference_judgment_reuse', 'execution_failure_zero'):
            errors.append('judgment.judgment_source')
    score = grade.get('score')
    if grade.get('unresolved_judge') is False:
        if type(score) is not int or score not in (0, 1):
            errors.append('judgment.score_must_be_binary_integer')
        elif result.get('execution_status') != 'success' and score != 0:
            errors.append('execution_failure_must_score_zero')
    return errors


def _result_errors(result: dict, case: dict, plan_hash: str, arm: str) -> list[str]:
    expected = dict(sample_id=case['sample_id'], arm=arm, split=case['split'],
                    pdf_sha256=case['pdf_sha256'], input_sha256=digest(case['input']),
                    plan_sha256=plan_hash)
    errors = [f'generation.{k}' for k, value in expected.items() if result.get(k) != value]
    if result.get('execution_status') not in ('success', 'failed'):
        errors.append('generation.execution_status')
    if not isinstance(result.get('predicted_answer'), str):
        errors.append('generation.predicted_answer')
    if arm == TREATMENT and result.get('outcome_known') is not True:
        errors.append('generation.outcome_known')
    extracted = result.get('final_extraction')
    if result.get('execution_status') == 'success':
        if not isinstance(extracted, dict) or extracted.get('status') != 'success' or extracted.get('answer') != result.get('predicted_answer'):
            errors.append('generation.final_extraction.answer')
    return errors


def _cost(rows_: list[dict], n: int) -> dict:
    """Partition attributable method usage without calling reuse free compute."""
    new = [r for r in rows_ if r.get('generation_source') == 'new_http']
    reused = [r for r in rows_ if r.get('generation_source') == 'reference_reuse']
    return dict(
        new_generation_samples=len(new), reused_generation_samples=len(reused),
        new_physical_generation=_accounting(new, n),
        reused_reference_attributed_generation=_accounting(reused, n),
        full_method_attributed_generation=_accounting(rows_, n),
        note='Historical usage is attributed to reused responses. New physical execution and full method cost are different quantities; tokens are counted once per response, never multiplied by candidate n. elapsed_seconds records current execution/bookkeeping and is not an attributed method latency; model_http_seconds preserves recorded historical service time and does not establish throughput.',
    )


def analyze_data(
    plan: dict, public_cases: list[dict], truth_cases: list[dict],
    references: list[dict], generations: list[dict], judgments: list[dict],
    *, plan_sha256: str, splits: tuple[str, ...] = ('interface', 'formal'),
    expected_counts: dict[str, int] | None = None,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    force_progress: bool = False,
) -> dict:
    """Pure analysis. Smaller expected counts are reserved for CPU fixtures."""
    if not splits or len(set(splits)) != len(splits) or any(s not in EXPECTED_COUNTS for s in splits):
        raise ValueError('Choose unique interface/formal splits')
    expected_counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    summary = dict(
        experiment='T046', status='progress_only', research_only=True,
        protocol_backbone='Qwen3.5-9B', protocol_judge='gpt-6-luna',
        plan_sha256=plan_sha256, requested_splits=list(splits),
        expected_counts={s: expected_counts[s] for s in splits},
        comparison_direction=f'{TREATMENT} - {CONTROL}',
        denominator_policy='All frozen samples including execution failures; any missing result, label, unresolved judge or invalid binding withholds every selected-split effect.',
        bootstrap=dict(unit='physical_pdf_sha256', replicates=bootstrap_replicates,
                       seed=BOOTSTRAP_SEED, estimand='question-weighted paired accuracy difference'),
        progress={}, validation_errors=[],
    )
    errors = summary['validation_errors']
    public = _index(public_cases, 'public_cases', errors)
    truth = _index(truth_cases, 'truth_cases', errors)
    reference = _index(references, 'reference_cases', errors)
    generated = _index(generations, 'generations', errors)
    graded = _index(judgments, 'judgments', errors)
    ids = list(public)
    if ids != list(truth) or ids != list(reference):
        errors.append('Public/truth/reference identities or order differ')
    for label, index in (('generation', generated), ('judgment', graded)):
        if set(index) - set(public):
            errors.append(f'{label} contains unknown samples: {sorted(set(index)-set(public))}')
    original_plan_hash = plan.get('reference_plan_sha256')
    if not _hash(original_plan_hash):
        errors.append('Missing frozen reference_plan_sha256')
    for key, expected in (('model', 'Qwen3.5-9B'), ('arm', TREATMENT), ('reference_arm', CONTROL)):
        if plan.get(key) != expected:
            errors.append(f'Frozen plan {key} differs')
    for case in public_cases:
        sid = case.get('sample_id')
        if sid not in truth or sid not in reference:
            continue
        true, ref = truth[sid], reference[sid]
        mismatch = []
        if not _hash(case.get('pdf_sha256')):
            mismatch.append('physical_pdf_sha256')
        if case.get('split') not in EXPECTED_COUNTS:
            mismatch.append('split')
        for record in (true, ref):
            if record.get('split') != case.get('split') or record.get('pdf_sha256') != case.get('pdf_sha256'):
                mismatch.append('identity')
        original = true.get('input')
        if not isinstance(original, dict) or ref.get('input') != original:
            mismatch.append('original_input')
        else:
            if case.get('input_sha256') != digest(original):
                mismatch.append('input_sha256')
            for key in ('doc_id', 'question'):
                if case.get(key) != original.get(key):
                    mismatch.append(key)
        if true.get('group') != ref.get('group'):
            mismatch.append('group')
        pages = case.get('selected_reader_pages')
        if (not isinstance(pages, list) or not pages or len(pages) > 8 or
                any(type(p) is not int or p < 1 for p in pages) or pages != sorted(set(pages))):
            mismatch.append('selected_reader_pages')
        if type(case.get('reuse_generation')) is not bool:
            mismatch.append('reuse_generation')
        for field in ('bm25_all_zero', 'pages_changed'):
            if type(case.get(field)) is not bool:
                mismatch.append(field)
        if case.get('pages_changed') is case.get('reuse_generation'):
            mismatch.append('pages_changed/reuse_generation')
        if case.get('pages_changed') is True and case.get('bm25_all_zero') is not True:
            mismatch.append('pages_changed_without_all_zero_BM25')
        if not _hash(case.get('target_payload_sha256')):
            mismatch.append('target_payload_sha256')
        reference_payload_hash = ref.get('reference_payload_sha256', ref.get('reference_provenance', {}).get('request', {}).get('decoded_sha256'))
        if not _hash(case.get('reference_payload_sha256')) or case.get('reference_payload_sha256') != reference_payload_hash:
            mismatch.append('reference_payload_sha256')
        if (case.get('target_payload_sha256') == case.get('reference_payload_sha256')) is not case.get('reuse_generation'):
            mismatch.append('full_payload_equality/reuse_generation')
        if mismatch:
            errors.append(f'Case binding mismatch {sid}: {", ".join(mismatch)}')
    source_counts = Counter('reference_reuse' if c.get('reuse_generation') else 'new_http' for c in public_cases)
    for field, source in (('expected_new_generations', 'new_http'), ('expected_reused_generations', 'reference_reuse')):
        if plan.get(field) != source_counts[source]:
            errors.append(f'Frozen {field} count mismatch')
    summary['frozen_source_counts'] = dict(source_counts)

    scores: dict[str, dict[str, int]] = {CONTROL: {}, TREATMENT: {}}
    originals = {}
    complete = True
    for split in splits:
        selected = [c for c in public_cases if c.get('split') == split]
        if len(selected) != expected_counts[split]:
            errors.append(f'{split} case denominator {len(selected)} != expected {expected_counts[split]}')
        progress = dict(expected_samples=expected_counts[split], generation_records=0,
                        settled_valid_labels=0, settled_valid_reference_labels=0,
                        missing_generation_ids=[], missing_judgment_ids=[],
                        unresolved_judge_ids=[], invalid_record_ids=[])
        available = []
        for public_case in selected:
            sid = public_case['sample_id']
            true, ref = truth.get(sid), reference.get(sid)
            if not true or not ref or not isinstance(true.get('input'), dict):
                progress['invalid_record_ids'].append(sid)
                continue
            original, original_grade = ref.get('generation'), ref.get('judgment')
            mismatch = []
            if not isinstance(original, dict) or not isinstance(original_grade, dict):
                mismatch.append('reference_generation_or_judgment_missing')
            else:
                originals[sid] = original
                if (original.get('pages_for_qa') != public_case.get('selected_reader_pages')) is not public_case.get('pages_changed'):
                    mismatch.append('source.pages_changed')
                mismatch.extend('reference.'+s for s in _result_errors(original, true, original_plan_hash, CONTROL))
                mismatch.extend('reference.'+s for s in _grade_errors(original, original_grade, true, original_plan_hash, CONTROL))
                if original_grade.get('unresolved_judge') is not False:
                    mismatch.append('reference.unresolved_judge')
                if not mismatch:
                    scores[CONTROL][sid] = original_grade['score']
                    progress['settled_valid_reference_labels'] += 1
            result, grade = generated.get(sid), graded.get(sid)
            if result is None:
                progress['missing_generation_ids'].append(sid)
            else:
                available.append(result)
                progress['generation_records'] += 1
                mismatch.extend(_result_errors(result, true, plan_sha256, TREATMENT))
                for key in ('target_payload_sha256',):
                    if result.get(key) != public_case.get(key):
                        mismatch.append('generation.'+key)
                if result.get('pages_for_qa') != public_case.get('selected_reader_pages'):
                    mismatch.append('generation.pages_for_qa')
                source = 'reference_reuse' if public_case.get('reuse_generation') else 'new_http'
                if result.get('generation_source') != source:
                    mismatch.append('generation.generation_source')
                if source == 'reference_reuse' and isinstance(original, dict):
                    if result.get('reference_generation_sha256') != digest(original):
                        mismatch.append('reuse_changed.original_full_generation_sha256')
                    for key in (*METHOD_FIELDS, *OUTCOME_FIELDS):
                        if result.get(key) != original.get(key):
                            mismatch.append('reuse_changed.'+key)
                if grade is None:
                    progress['missing_judgment_ids'].append(sid)
                else:
                    mismatch.extend(_grade_errors(result, grade, true, plan_sha256, TREATMENT))
                    judge_source = grade.get('judgment_source')
                    if judge_source == 'reference_judgment_reuse':
                        if (not isinstance(original, dict) or not isinstance(original_grade, dict) or
                                grade.get('reference_generation_sha256') != digest(original) or
                                grade.get('reference_judgment_sha256') != digest(original_grade) or
                                grade.get('score') != original_grade.get('score') or
                                result.get('predicted_answer') != original.get('predicted_answer') or
                                result.get('execution_status') != original.get('execution_status')):
                            mismatch.append('judgment.reference_reuse_binding')
                    elif source == 'reference_reuse':
                        mismatch.append('judgment.reused_generation_requires_reference_label')
                    if judge_source == 'execution_failure_zero' and result.get('execution_status') != 'failed':
                        mismatch.append('judgment.failure_zero_on_success')
                    if grade.get('unresolved_judge') is not False:
                        progress['unresolved_judge_ids'].append(sid)
                    elif source == 'reference_reuse' and isinstance(original_grade, dict) and grade.get('score') != original_grade.get('score'):
                        mismatch.append('reuse_changed.judgment_score')
                    elif not mismatch:
                        scores[TREATMENT][sid] = grade['score']
                        progress['settled_valid_labels'] += 1
            if result is None and grade is None:
                progress['missing_judgment_ids'].append(sid)
            if mismatch:
                progress['invalid_record_ids'].append(sid)
                errors.append(f'Binding/configuration mismatch {sid}: {", ".join(mismatch)}')
        progress['complete'] = (progress['settled_valid_labels'] == expected_counts[split] and
                                progress['settled_valid_reference_labels'] == expected_counts[split] and
                                not progress['invalid_record_ids'])
        progress['accounting_on_available_generations'] = _cost(available, expected_counts[split])
        complete = complete and progress['complete']
        summary['progress'][split] = progress

    if errors:
        summary['status'] = 'invalid_progress_only'
    elif complete and not force_progress:
        summary['status'] = 'complete'
        summary['effects'] = {}
        for split in splits:
            selected = [truth[c['sample_id']] for c in public_cases if c['split'] == split]
            def describe(group_cases: list[dict]) -> dict:
                sids = [c['sample_id'] for c in group_cases]
                result = dict(n=len(sids), physical_pdf_clusters=len({c['pdf_sha256'] for c in group_cases}), arms={})
                for arm, index in ((CONTROL, originals), (TREATMENT, generated)):
                    correct = sum(scores[arm][sid] for sid in sids)
                    result['arms'][arm] = dict(n=len(sids), correct=correct, incorrect=len(sids)-correct,
                                              accuracy_percent=100*correct/len(sids),
                                              **_accounting([index[sid] for sid in sids], len(sids)))
                result['paired'] = paired_comparisons(group_cases, scores, [CONTROL, TREATMENT], split,
                                                     replicates=bootstrap_replicates, seed=BOOTSTRAP_SEED)
                result['cost'] = _cost([generated[sid] for sid in sids], len(sids))
                result['c2_win_ids'] = [sid for sid in sids if scores[TREATMENT][sid] > scores[CONTROL][sid]]
                result['c2_loss_ids'] = [sid for sid in sids if scores[TREATMENT][sid] < scores[CONTROL][sid]]
                return result
            effect = describe(selected)
            effect['by_group'] = {group: describe([c for c in selected if c.get('group', 'unspecified') == group])
                                  for group in sorted({c.get('group', 'unspecified') for c in selected})}
            effect['by_generation_source'] = {
                source: describe(group) for source in ('new_http', 'reference_reuse')
                if (group := [c for c in selected if generated[c['sample_id']]['generation_source'] == source])
            }
            effect['by_bm25_all_zero'] = {
                name: describe(group) for name, flag in (('all_zero', True), ('has_nonzero_score', False))
                if (group := [c for c in selected if public[c['sample_id']]['bm25_all_zero'] is flag])
            }
            # Disjoint source strata must exactly reconstruct the primary paired effect.
            for key in ('n', 'b_wins', 'b_losses', 'net_correct'):
                if sum(g['paired'][0][key] for g in effect['by_generation_source'].values()) != effect['paired'][0][key]:
                    raise AssertionError('Source strata do not reconstruct primary paired comparison')
            summary['effects'][split] = effect
    summary['decision'] = _decision(summary)
    return summary


def write_report(directory: Path, summary: dict, suffix: str = '') -> None:
    """Overwrite stale effect tables even when a new audit is incomplete."""
    directory = Path(directory)
    save(directory / f'summary{suffix}.json', summary)
    save(directory / f'decision{suffix}.json', summary['decision'])
    for filename, grouped in (('paired', False), ('groups_paired', True)):
        fields = ('stratum_type', 'stratum', *PAIR_FIELDS) if grouped else PAIR_FIELDS
        content = io.StringIO(newline='')
        writer = csv.DictWriter(content, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for effect in summary.get('effects', {}).values():
            if not grouped:
                writer.writerows(effect['paired'])
            else:
                for kind in ('by_group', 'by_generation_source', 'by_bm25_all_zero'):
                    for name, group in effect[kind].items():
                        writer.writerows(dict(stratum_type=kind, stratum=name, **pair) for pair in group['paired'])
        path = directory / f'{filename}{suffix}.csv'
        temporary = path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(content.getvalue())
        temporary.replace(path)


def _withhold(summary: dict, errors: list[str], *, changed: bool = False) -> None:
    summary['validation_errors'].extend(errors)
    summary['status'] = 'invalid_progress_only' if summary['validation_errors'] else 'progress_only'
    if changed:
        summary['snapshot_changed_during_read'] = True
    summary.pop('effects', None)
    summary['decision'] = _decision(summary)


def _merge_receipt_costs(first: dict, second: dict) -> dict:
    """Add actual new receipts and attributed old receipts without inventing usage."""
    result = {}
    scalar_keys = ('physical_http_calls', 'physical_http_responses', 'pending_http_calls',
                   'unknown_outcome_http_calls', 'requested_candidates', 'generated_candidates',
                   'returned_candidates_observed', 'image_blocks_sent',
                   'candidate_image_exposures_requested', 'prompt_tokens', 'completion_tokens',
                   'prompt_tokens_recorded_subtotal', 'completion_tokens_recorded_subtotal')
    for key in scalar_keys:
        result[key] = None if first.get(key) is None or second.get(key) is None else first[key]+second[key]
    for key in ('requested_multiplicity_counts', 'choice_finish_counts', 'http_status_counts'):
        result[key] = dict(sorted((Counter(first.get(key, {}))+Counter(second.get(key, {}))).items()))
    return result


def attach_request_accounting(summary: dict, public_cases: list[dict], truth_cases: list[dict],
                              references: list[dict], generations: list[dict],
                              new_events: list[dict], reference_events: list[dict],
                              reference_plan_sha256: str) -> None:
    """Validate original/new physical calls; preserve historical attribution."""
    splits = summary['requested_splits']
    original = [r['generation'] for r in references if isinstance(r.get('generation'), dict)]
    new_rows = [r for r in generations if r.get('generation_source') == 'new_http']
    reused_ids = {r['sample_id'] for r in generations if r.get('generation_source') == 'reference_reuse'}
    reference_used = [r for r in original if r['sample_id'] in reused_ids]
    included = {s: [TREATMENT] for s in splits}
    old_included = {s: [CONTROL] for s in splits}
    new = audit_generation_requests(new_events, {TREATMENT: new_rows}, truth_cases,
                                    summary['plan_sha256'], included)
    old = audit_generation_requests(reference_events, {CONTROL: original}, truth_cases,
                                    reference_plan_sha256, old_included)
    reused = audit_generation_requests([r for r in reference_events if r.get('sample_id') in reused_ids],
                                       {CONTROL: reference_used}, truth_cases,
                                       reference_plan_sha256, old_included)
    errors = []
    for label, audit in (('new_generation', new), ('original_reference', old), ('attributed_reuse', reused)):
        errors.extend(f'{label}: {message}' for message in audit['validation_errors'])
    public = {r['sample_id']: r for r in public_cases}
    new_ids = {r.get('request_id') for r in new_events}
    old_ids = {r.get('request_id') for r in reference_events}
    if new_ids & old_ids:
        errors.append('T046 new physical request IDs overlap original T045 requests')
    starts_by_sample = Counter()
    for event in new_events:
        if event.get('split') not in splits:
            continue
        sid = event.get('sample_id')
        if sid not in public or event.get('arm') != TREATMENT:
            errors.append('Foreign T046 generation event identity')
            continue
        case = public[sid]
        if (case.get('reuse_generation') is not False or event.get('payload_sha256') != case.get('target_payload_sha256') or
                event.get('n') != 1 or event.get('seed') != case.get('seed')):
            errors.append(f'New generation request/payload/seed/reuse mismatch: {sid}')
        if event.get('event') == 'start':
            starts_by_sample[sid] += 1
    if any(n > 1 for n in starts_by_sample.values()):
        errors.append('T046 exceeds the frozen one-new-request-per-sample limit')
    for event in reference_events:
        if event.get('split') not in splits:
            continue
        sid = event.get('sample_id')
        if sid not in public:
            errors.append('Reference event has no frozen public case')
        elif (event.get('payload_sha256') != public[sid].get('reference_payload_sha256') or
                event.get('seed') != public[sid].get('seed') or event.get('n') != 1):
            errors.append(f'Reference physical payload/seed differs: {sid}')
    by_split = {}
    for split in splits:
        actual, historical = new['by_split'][split][TREATMENT], reused['by_split'][split][CONTROL]
        by_split[split] = dict(
            genuinely_new_physical_generation=actual,
            reused_reference_attributed_generation=historical,
            full_c2_method_attributed_generation=_merge_receipt_costs(actual, historical),
            original_c_full_reference_generation=old['by_split'][split][CONTROL],
        )
    summary['request_accounting'] = dict(
        by_split=by_split, validation_errors=errors,
        new_journal_complete=new['complete'], reference_journal_complete=old['complete'],
        reused_reference_journal_complete=reused['complete'],
        definitions=new['definitions'],
        attribution_note='Full C2 method cost is new physical C2 usage plus original C usage attributed to reused samples. This does not claim the T046 process repeated old calls or that reuse is free inference.',
        timing_note='Shared-service elapsed times are execution records, not an independent throughput comparison.',
    )
    if errors or not (new['complete'] and old['complete'] and reused['complete']):
        _withhold(summary, errors)


def _wire_json(spec: dict) -> dict:
    path = Path(spec['path'])
    if sha(path) != spec.get('sha256'):
        raise ValueError(f'Wire SHA256 mismatch: {path}')
    content = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    if 'decoded_sha256' in spec and hashlib.sha256(content).hexdigest() != spec['decoded_sha256']:
        raise ValueError(f'Decoded wire SHA256 mismatch: {path}')
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError('Wire payload is not an object')
    return value


def _audit_generation_wires(events: list[dict], splits: tuple[str, ...]) -> list[str]:
    errors = []
    for event in events:
        if event.get('split') not in splits:
            continue
        try:
            request = _wire_json(event['request'])
            if digest(request) != event.get('payload_sha256'):
                raise ValueError('Actual request differs from recorded payload SHA256')
            if 'image_count' in event:
                from src.t046.runner import inspect_images
                images = inspect_images(request)
                if len(images) != event['image_count'] or images != event.get('images') or request.get('n', 1) != event.get('n'):
                    raise ValueError('Actual image blocks or candidate multiplicity differs from ledger')
            if event.get('event') == 'end' and event.get('outcome') == 'received':
                response = _wire_json(event['response'])
                choices = response.get('choices', [])
                if (event.get('usage') != response.get('usage') or
                        event.get('choices_count') != len(choices) or
                        event.get('finish_reasons') != [c.get('finish_reason') for c in choices]):
                    raise ValueError('Actual response usage/choices differs from ledger')
        except (OSError, KeyError, TypeError, ValueError) as exc:
            errors.append(f'Generation wire {event.get("request_id")}: {exc}')
    return errors


def _audit_generation_outcomes(events: list[dict], generations: list[dict], splits: tuple[str, ...]) -> list[str]:
    """Bind each new answer to the observed HTTP body and frozen final parser."""
    from src.t046.runner import known_result
    ends = {event['request_id']: event for event in events if event.get('event') == 'end'}
    errors = []
    for result in generations:
        if result.get('split') not in splits or result.get('generation_source') != 'new_http':
            continue
        try:
            ids = result['request_ids']
            if len(ids) != 1:
                raise ValueError('Expected exactly one physical QA response')
            event = ends[ids[0]]
            if event.get('outcome') != 'received':
                raise ValueError('Unknown HTTP outcome cannot produce a scored result')
            replay = known_result(_wire_json(event['response']), event['status_code'], result['pages_for_qa'])
            if any(result.get(key) != value for key, value in replay.items()):
                raise ValueError('Recorded result differs from original parser/HTTP response replay')
        except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
            errors.append(f'Generation answer provenance {result.get("sample_id")}: {exc}')
    return errors


def analyze_directory(directory: Path = OUT, *, split: str = 'all', force_progress: bool = False) -> dict:
    """Audit frozen inputs and a stable append-only snapshot, without any API."""
    directory = Path(directory)
    splits = ('interface', 'formal') if split == 'all' else (split,)
    plan, ph, _ = load_frozen(directory)
    input_errors = []
    artifacts = plan['artifacts']
    loaded = {}
    for name in ('public_cases', 'truth_cases', 'reference_cases', 'reference_generation_requests'):
        spec = artifacts[name]
        if sha(spec['path']) != spec['sha256']:
            input_errors.append(f'Changed frozen artifact: {name}')
        loaded[name] = rows(spec['path'])
    watched = [directory/name for name in ('results.jsonl', 'judgments.jsonl', 'generation_requests.jsonl', 'judge_requests.jsonl',
                                          'generation_budget.json', 'judge_budget.json')]
    def signatures() -> dict:
        return {str(path): sha(path) if path.exists() else None for path in watched}
    before = signatures()
    # Read results before labels and journals, so later finalized rows are never
    # matched against an earlier receipt snapshot. Any changing file withholds effects.
    generations, judgments = rows(watched[0]), rows(watched[1])
    events, judge_events = rows(watched[2]), rows(watched[3])
    for journal_path, anchor_path, journal_events, cap in ((watched[2], watched[4], events, 166),
                                                          (watched[3], watched[5], judge_events, 220)):
        count = sum(e.get('event') == 'start' for e in journal_events)
        if count > cap:
            input_errors.append(f'Physical request cap exceeded: {journal_path.name}')
        if journal_events and not anchor_path.exists():
            input_errors.append(f'Durable request budget anchor missing: {anchor_path.name}')
        if anchor_path.exists():
            anchor = json.loads(anchor_path.read_text())
            if (anchor.get('plan_sha256') != ph or anchor.get('reserved') != count or
                    not journal_path.exists() or anchor.get('journal_sha256') != sha(journal_path)):
                input_errors.append(f'Durable request budget anchor differs: {anchor_path.name}')
    summary = analyze_data(plan, loaded['public_cases'], loaded['truth_cases'],
                           loaded['reference_cases'], generations, judgments,
                           plan_sha256=ph, splits=splits, force_progress=force_progress or bool(input_errors))
    attach_request_accounting(summary, loaded['public_cases'], loaded['truth_cases'], loaded['reference_cases'],
                              generations, events, loaded['reference_generation_requests'], plan['reference_plan_sha256'])
    input_errors.extend(_audit_generation_wires(events, splits))
    input_errors.extend(_audit_generation_wires(loaded['reference_generation_requests'], splits))
    input_errors.extend(_audit_generation_outcomes(events, generations, splits))
    # Pure validator calls replay identity/raw-evaluator checks without constructing a client.
    from src.t046.grade import validate_result, validate_prior, reusable_reference
    public = {r['sample_id']: r for r in loaded['public_cases']}
    truth = {r['sample_id']: r for r in loaded['truth_cases']}
    references = {r['sample_id']: r for r in loaded['reference_cases']}
    graded = {r['sample_id']: r for r in judgments}
    for result in generations:
        sid = result['sample_id']
        if result.get('split') not in splits:
            continue
        try:
            validate_result(result, public[sid], truth[sid], ph)
            reusable_reference(result, truth[sid], references[sid])
            if sid in graded and graded[sid].get('judgment_source') != 'standing_evaluator':
                validate_prior(graded[sid], result, truth[sid], ph, reference=references[sid])
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            input_errors.append(f'Raw judgment provenance {sid}: {exc}')
    summary['judge_physical_accounting'] = _judge_accounting(judge_events, judgments, ph, splits)
    input_errors.extend(summary['judge_physical_accounting']['validation_errors'])
    input_errors.extend(_audit_judge_wires(judge_events, judgments, generations, truth, splits))
    after = signatures()
    summary['input_snapshot_sha256'] = before
    if input_errors:
        _withhold(summary, input_errors)
    elif summary['judge_physical_accounting']['pending_http_calls']:
        _withhold(summary, [])
    elif split == 'all' and summary['judge_physical_accounting']['unattributed_request_ids']:
        _withhold(summary, [])
    if before != after:
        _withhold(summary, [], changed=True)
    return summary


def _judge_accounting(events: list[dict], judgments: list[dict], ph: str, splits: tuple[str, ...]) -> dict:
    """Judge cost is execution overhead, kept separate from generation cost."""
    starts, ends, errors = {}, {}, []
    for event in events:
        rid = event.get('request_id')
        target = starts if event.get('event') == 'start' else ends if event.get('event') == 'end' else None
        if target is None or type(rid) is not int or rid < 1 or rid in target:
            errors.append('Duplicate or malformed physical judge event')
            continue
        target[rid] = event
        if event.get('plan_sha256') != ph:
            errors.append(f'Judge request plan differs: {rid}')
    if set(ends)-set(starts):
        errors.append('Judge response has no recorded request')
    if set(starts) != set(range(1, len(starts)+1)):
        errors.append('Judge physical request sequence is not contiguous')
    for rid in set(starts) & set(ends):
        start, end = starts[rid], ends[rid]
        if any(start.get(k) != end.get(k) for k in ('label', 'attempt', 'plan_sha256')):
            errors.append(f'Judge start/end identity differs: {rid}')
    included = [j for j in judgments if j.get('split') in splits]
    linked = set()
    for grade in included:
        ids = grade.get('judge_request_ids')
        if not isinstance(ids, list) or any(type(rid) is not int or rid < 1 for rid in ids) or len(set(ids)) != len(ids):
            errors.append(f'Invalid judgment request IDs: {grade.get("sample_id")}')
            continue
        expected_label = f'grade:{TREATMENT}:{grade["sample_id"]}:{grade["generation_fingerprint"]}'
        for rid in ids:
            if rid in linked or rid not in starts or starts[rid].get('label') != expected_label:
                errors.append(f'Judgment/physical request binding differs: {rid}')
            linked.add(rid)
        if grade.get('judgment_source') == 'standing_evaluator' and not ids:
            errors.append(f'Standing judgment has no physical receipt: {grade.get("sample_id")}')
        if grade.get('judgment_source') != 'standing_evaluator' and ids:
            errors.append(f'Nonstanding judgment has new physical receipts: {grade.get("sample_id")}')
        if grade.get('new_judge_physical_requests') != len(ids):
            errors.append(f'Judgment attributed physical request count differs: {grade.get("sample_id")}')
        if ids:
            attempts = [starts[rid] for rid in ids if rid in starts]
            if [r.get('attempt') for r in attempts] != list(range(1, len(ids)+1)) or len(ids) > 2:
                errors.append(f'Judge retry order/bound differs: {grade.get("sample_id")}')
            for i, rid in enumerate(ids):
                end = ends.get(rid)
                if end is None:
                    continue
                if i == len(ids)-1:
                    if end.get('outcome') != 'received' or end.get('valid_response') is not True:
                        errors.append(f'Judgment lacks a valid final physical response: {rid}')
                elif end.get('outcome') != 'transport_error' or end.get('error_type') not in ('APIConnectionError', 'APITimeoutError'):
                    errors.append(f'Unauthorized judge retry: {rid}')
    known = [r.get('usage') for r in ends.values() if isinstance(r.get('usage'), dict)]
    usage_complete = len(known) == len(starts) == len(ends)
    result = dict(physical_http_calls=len(starts), received_http_responses=sum(r.get('outcome') == 'received' for r in ends.values()),
                  pending_http_calls=len(set(starts)-set(ends)), unknown_usage_calls=len(starts)-len(known),
                  reference_judgment_reuse_samples=sum(j.get('judgment_source') == 'reference_judgment_reuse' for j in included),
                  failure_zero_samples=sum(j.get('judgment_source') == 'execution_failure_zero' for j in included),
                  unattributed_request_ids=sorted(set(starts)-{rid for j in judgments for rid in j.get('judge_request_ids', [])}),
                  scope='All T046 judge HTTP attempts; not included in reader inference cost.',
                  validation_errors=errors)
    for field in ('prompt_tokens', 'completion_tokens'):
        values = [u.get(field) for u in known]
        valid = [v for v in values if type(v) in (int, float) and v >= 0]
        result[field] = sum(valid) if usage_complete and len(valid) == len(values) else None
        result[field+'_recorded_subtotal'] = sum(valid)
    return result


def _audit_judge_wires(events: list[dict], judgments: list[dict], generations: list[dict],
                       truth: dict[str, dict], splits: tuple[str, ...]) -> list[str]:
    """Replay the unchanged evaluator against stored bytes, never a client."""
    from src.t046.grade import evaluate, inspect_response, objectify
    starts = {r['request_id']: r for r in events if r.get('event') == 'start'}
    ends = {r['request_id']: r for r in events if r.get('event') == 'end'}
    generated = {r['sample_id']: r for r in generations}
    errors = []
    for grade in judgments:
        if grade.get('split') not in splits or grade.get('judgment_source') != 'standing_evaluator':
            continue
        sid = grade['sample_id']
        try:
            ids = grade['judge_request_ids']
            payloads = [_wire_json(starts[rid]['request']) for rid in ids]
            if not payloads or any(digest(p) != starts[rid].get('payload_sha256') for rid, p in zip(ids, payloads)):
                raise ValueError('Judge request/payload hash differs')
            if any(payload != payloads[0] for payload in payloads):
                raise ValueError('Judge retry payload changed')
            end = ends[ids[-1]]
            spec = end['response']
            if sha(spec['path']) != spec['sha256']:
                raise ValueError('Judge response SHA256 differs')
            parsed = inspect_response(Path(spec['path']).read_bytes(), end['status_code'])
            if (not parsed['valid'] or parsed['score'] != grade.get('score') or
                    parsed.get('usage') != end.get('usage') or parsed.get('finish_reason') != end.get('finish_reason')):
                raise ValueError('Judge response/score/usage differs')
            class Replay:
                calls = 0
                def create(self, **payload):
                    if self.calls or payload != payloads[0]:
                        raise ValueError('Replayed standing evaluator payload differs')
                    self.calls += 1
                    return objectify(parsed['body'])
            replay = Replay()
            with redirect_stdout(io.StringIO()):
                raw = evaluate(truth[sid], generated[sid]['predicted_answer'], replay)
            if replay.calls != 1 or digest(raw) != digest(grade.get('raw_judgment')):
                raise ValueError('Stored judgment is not the unchanged evaluator replay')
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError) as exc:
            errors.append(f'Judge wire provenance {sid}: {exc}')
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--split', choices=('all', 'interface', 'formal'), default='all')
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    suffix = '' if args.split == 'all' else '_'+args.split
    try:
        summary = analyze_directory(args.out, split=args.split, force_progress=args.progress)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        summary = dict(experiment='T046', status='invalid_progress_only', research_only=True,
                       validation_errors=[f'{type(exc).__name__}: {exc}'])
        summary['decision'] = _decision(summary)
    write_report(args.out, summary, suffix)
    print(json.dumps(dict(status=summary['status'], summary_path=str(args.out/f'summary{suffix}.json'),
                          validation_errors=summary.get('validation_errors', [])), ensure_ascii=False))


if __name__ == '__main__':
    main()

