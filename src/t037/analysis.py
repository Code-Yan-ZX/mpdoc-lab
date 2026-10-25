"""All-or-nothing T037 paired analysis and a separate source-repair review gate.

No model requests and no new correctness labels. Public outputs contain
identities, paired scores and aggregate cost; questions, official answers,
source text, raw predictions and source review prose remain artifact-side.
An evidence-page hit alone can never certify a necessary-evidence repair.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
import math
from pathlib import Path
import random
import time

from src.t037.common import ART, OUT, ROOT, digest, rows, save, sha
from src.t037.runner import (ARMS, checked_journal, collect_results, load_plan,
                            parse_navigation, prior_request_count, read_wire,
                            study_directory, study_request_count)
from src.t037.grade import (DEFAULT_LABELS, DEFAULT_PLAN, EVALUATOR,
                           EVALUATOR_SHA256, fingerprint, journal_entries,
                           load_evaluation_cases, require_complete_generation,
                           study_judge_count, valid_raw, verify_grading_freeze)


SEED = 20261025
BOOTSTRAP_REPETITIONS = 10000
REGISTERED_GATES = dict(n=48, min_d_minus_c_net=4, max_c_correct_losses=1,
                        min_verified_evidence_repairs=4, min_verified_pdf_clusters=3,
                        min_d_minus_b_net_exclusive=0, min_d_minus_a_net=0)
TOKEN_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')


def _binary(value):
    return type(value) in (int, float) and value in (0, 1)


def validate_scores(plan, plan_hash, results, path, cases):
    expected = require_complete_generation(plan, results)
    scores, reused = {}, {}
    for row in rows(path):
        key = row.get('sample_id'), row.get('arm')
        if (key not in expected or key in scores or row.get('plan_sha256') != plan_hash
                or row.get('generation_fingerprint') != fingerprint(results[key], cases[key[0]])):
            raise ValueError('T037 judgment generation/plan/label identity differs')
        if row.get('evaluator_sha256') != EVALUATOR_SHA256 or row.get('unresolved_judge') is not False:
            raise RuntimeError('T037 analysis forbids unknown or non-standing judgments')
        if not _binary(row.get('score')):
            raise ValueError('T037 standing judgment must be an explicit binary score')
        if row.get('predicted_answer') != results[key]['predicted_answer']:
            raise ValueError('T037 judgment prediction differs from generation')
        if type(row.get('execution_failure')) is not bool:
            raise ValueError('T037 judgment requires explicit execution-failure status')
        failed = results[key]['execution_status'] == 'failed'
        if row['execution_failure']:
            if (not failed or row['score'] != 0 or row.get('raw_result') is not None
                    or row.get('execution_status') != 'failed'):
                raise ValueError('Invalid T037 generation-failure zero overlay')
        elif failed or not valid_raw(row, dict(sample_id=key[0], input=cases[key[0]]['analysis_input']),
                                     results[key]['predicted_answer']):
            raise ValueError('Raw T037 standing evaluator evidence differs')
        else:
            identity = (key[0], row['predicted_answer'])
            if identity in reused and reused[identity] != row['score']:
                raise ValueError('Exact same-case prediction has inconsistent standing judgments')
            reused[identity] = row['score']
        scores[key] = row
    if set(scores) != expected:
        raise RuntimeError('All192 valid T037 scores are required; no interim accuracy is allowed')
    return scores


def _percentile(values, proportion):
    values = sorted(values)
    position = (len(values)-1) * proportion
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper]-values[lower])*(position-lower)


def paired_contrast(cases, results, scores, first, control, repetitions=BOOTSTRAP_REPETITIONS):
    ids = [case['sample_id'] for case in cases]
    if not ids:
        return dict(n=0, first_arm=first, control_arm=control, wins=0, losses=0, ties=0,
                    net_correct=0, accuracy_difference=None, paired_bootstrap_ci95=None,
                    win_ids=[], loss_ids=[])
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError('Paired bootstrap requires a positive fixed repetition count')
    if len({case['pdf_sha256'] for case in cases}) != len(cases):
        raise ValueError('T037 paired bootstrap expects one question per physical PDF')
    delta = [scores[sid, first]['score']-scores[sid, control]['score'] for sid in ids]
    wins = [sid for sid, value in zip(ids, delta) if value == 1]
    losses = [sid for sid, value in zip(ids, delta) if value == -1]
    generator = random.Random(SEED)
    draws = [sum(delta[generator.randrange(len(delta))] for _ in delta)/len(delta)
             for _ in range(repetitions)]
    discordant = len(wins)+len(losses)
    exact_p = (min(1.0, 2*sum(math.comb(discordant, k) for k in range(min(len(wins), len(losses))+1))
                       / 2**discordant) if discordant else 1.0)
    return dict(n=len(ids), first_arm=first, control_arm=control,
                wins=len(wins), losses=len(losses), ties=len(ids)-discordant,
                win_ids=wins, loss_ids=losses, net_correct=len(wins)-len(losses),
                accuracy_difference=sum(delta)/len(delta),
                paired_bootstrap_ci95=[_percentile(draws, .025), _percentile(draws, .975)],
                bootstrap_repetitions=repetitions, bootstrap_seed=SEED,
                question_level_exact_mcnemar_reference_p=exact_p,
                wins_with_control_execution_failure=[sid for sid in wins
                    if results[sid, control]['execution_status'] == 'failed'],
                losses_with_d_execution_failure=[sid for sid in losses
                    if results[sid, first]['execution_status'] == 'failed'])


def summarize(cases, results, scores, repetitions=BOOTSTRAP_REPETITIONS):
    ids = [case['sample_id'] for case in cases]
    return dict(n=len(ids), arms={arm: dict(n=len(ids),
                correct=sum(scores[sid, arm]['score'] for sid in ids),
                accuracy=sum(scores[sid, arm]['score'] for sid in ids)/len(ids) if ids else None,
                execution_failure_ids=[sid for sid in ids if results[sid, arm]['execution_status'] == 'failed'])
                for arm in ARMS},
                contrasts={f'D-{control}': paired_contrast(cases, results, scores, 'D', control, repetitions)
                           for control in ('C', 'B', 'A')})


def divergence_ids(plan, results, scores):
    divergent = []
    for case in plan['cases']:
        sid = case['sample_id']
        outcome = lambda arm: (results[sid, arm]['predicted_answer'],
                              results[sid, arm]['execution_status'], scores[sid, arm]['score'])
        if outcome('C') != outcome('D'):
            divergent.append(sid)
    return sorted(divergent)


def mechanism_queue(plan, plan_hash, results, scores):
    cases = {case['sample_id']: case for case in plan['cases']}
    targets = []
    for sid in divergence_ids(plan, results, scores):
        c, d = results[sid, 'C'], results[sid, 'D']
        targets.append(dict(sample_id=sid, pdf_sha256=cases[sid]['pdf_sha256'],
            c_score=scores[sid, 'C']['score'], d_score=scores[sid, 'D']['score'],
            c_execution_status=c['execution_status'], d_execution_status=d['execution_status'],
            c_pages=c.get('pages_for_qa', []), d_pages=d.get('pages_for_qa', []),
            d_only_pages=sorted(set(d.get('pages_for_qa', []))-set(c.get('pages_for_qa', []))),
            c_trace_path=c.get('trace_path'), c_trace_sha256=c.get('trace_sha256'),
            d_trace_path=d.get('trace_path'), d_trace_sha256=d.get('trace_sha256')))
    return dict(plan_sha256=plan_hash, review_targets=targets,
                required_review='Review every D/C answer, correctness or execution divergence against original PDF images. '
                                'Certification requires a necessary fact on a newly read D page, normal C final, '
                                'and correct use by D. Coverage alone does not certify a repair.',
                review_schema=dict(sample_id='string', source_images_reviewed='boolean',
                    reviewed_pages='one-based page list', reviewed_image_sha256='page-string -> image SHA256',
                    new_evidence_pages='subset of D-only pages', new_necessary_source_fact='boolean',
                    d_used_fact_correctly='boolean', same_question_scope='boolean',
                    solely_format_change='boolean', summary_answer_leakage='boolean',
                    refusal_change_only='boolean', question_or_annotation_conflict='boolean',
                    judge_contract_change='boolean', verified_new_evidence_repair='boolean',
                    evidence_note='specific source/necessity explanation; keep artifact-side'))


def source_mechanism_gate(plan, plan_hash, results, scores, review):
    required = set(divergence_ids(plan, results, scores))
    if review is None:
        return dict(status='pending_source_review', review_complete=not required,
                    required_case_ids=sorted(required), reviewed_case_ids=[], certified_case_ids=[],
                    certified_repairs=0, certified_pdf_clusters=0,
                    source_gate_passed=False if not required else None)
    if review.get('plan_sha256') != plan_hash or not isinstance(review.get('reviews'), list):
        raise ValueError('Source mechanism review needs the exact frozen T037 plan identity')
    cases = {case['sample_id']: case for case in plan['cases']}
    seen, certified = set(), []
    flags = ('source_images_reviewed', 'new_necessary_source_fact', 'd_used_fact_correctly',
             'same_question_scope', 'solely_format_change', 'summary_answer_leakage',
             'refusal_change_only', 'question_or_annotation_conflict', 'judge_contract_change',
             'verified_new_evidence_repair')
    for entry in review['reviews']:
        sid = entry.get('sample_id')
        if sid not in required or sid in seen:
            raise ValueError('Duplicate or non-divergent T037 source review identity')
        seen.add(sid)
        if any(type(entry.get(flag)) is not bool for flag in flags):
            raise ValueError('Source review flags must be explicit Booleans')
        if not isinstance(entry.get('evidence_note'), str) or not entry['evidence_note'].strip():
            raise ValueError('Source review needs a concrete fact/necessity explanation')
        pages = entry.get('reviewed_pages')
        case_pages = {p['page']: p['image']['sha256'] for p in cases[sid]['pages']}
        if (not isinstance(pages, list) or len(set(pages)) != len(pages)
                or any(type(p) is not int or p not in case_pages for p in pages)
                or not entry['source_images_reviewed'] or not pages
                or entry.get('reviewed_image_sha256') != {str(p): case_pages[p] for p in pages}):
            raise ValueError('Every source review must bind inspected original-page image identities')
        new_pages = entry.get('new_evidence_pages')
        actual_new = set(results[sid, 'D'].get('pages_for_qa', []))-set(results[sid, 'C'].get('pages_for_qa', []))
        if (not isinstance(new_pages, list) or len(set(new_pages)) != len(new_pages)
                or any(type(p) is not int or p not in actual_new or p not in pages for p in new_pages)):
            raise ValueError('Certified new evidence must be actually read by D and unavailable to C')
        if entry['verified_new_evidence_repair']:
            invalid = (scores[sid, 'C']['score'] != 0 or scores[sid, 'D']['score'] != 1
                       or any(results[sid, arm]['execution_status'] != 'success' for arm in ('C', 'D'))
                       or not new_pages or not entry['new_necessary_source_fact']
                       or not entry['d_used_fact_correctly'] or not entry['same_question_scope']
                       or any(entry[flag] for flag in ('solely_format_change', 'summary_answer_leakage',
                              'refusal_change_only', 'question_or_annotation_conflict', 'judge_contract_change')))
            if invalid:
                raise ValueError('Certified T037 repair must be a clean necessary-source-fact rescue with normal C final')
            certified.append(sid)
    pdfs = {cases[sid]['pdf_sha256'] for sid in certified}
    complete = seen == required
    return dict(status='source_review_complete' if complete else 'pending_source_review',
                review_complete=complete, required_case_ids=sorted(required),
                reviewed_case_ids=sorted(seen), certified_case_ids=sorted(certified),
                certified_repairs=len(certified), certified_pdf_clusters=len(pdfs),
                certified_pdf_sha256=sorted(pdfs),
                source_gate_passed=(len(certified) >= 4 and len(pdfs) >= 3) if complete else None)


def build_analysis(plan, plan_hash, results, scores, cost_summary, mechanism_review=None,
                   repetitions=BOOTSTRAP_REPETITIONS):
    require_complete_generation(plan, results)
    if plan.get('registered_gates') != REGISTERED_GATES:
        raise ValueError('T037 registered one-shot continuation rule differs')
    expected = {(c['sample_id'], arm) for c in plan['cases'] for arm in ARMS}
    if set(scores) != expected or any(not _binary(row.get('score')) for row in scores.values()):
        raise RuntimeError('All192 binary T037 outcomes are required before analysis')
    aggregate = summarize(plan['cases'], results, scores, repetitions)
    contrasts = aggregate['contrasts']
    checks = dict(d_minus_c_net_at_least4=contrasts['D-C']['net_correct'] >= 4,
                  c_correct_losses_at_most1=contrasts['D-C']['losses'] <= 1,
                  d_minus_b_positive=contrasts['D-B']['net_correct'] > 0,
                  d_minus_a_nonnegative=contrasts['D-A']['net_correct'] >= 0,
                  complete_common_resources_and_budgets=cost_summary.get('all_checks_passed') is True)
    numerical = all(checks.values())
    source = source_mechanism_gate(plan, plan_hash, results, scores, mechanism_review)
    passed = False if not numerical else source['source_gate_passed']
    strata = {}
    for field in ('stratum', 'question_type', 'task_tag'):
        groups = defaultdict(list)
        for case in plan['cases']:
            groups[str(case.get(field, 'unknown'))].append(case)
        strata[field] = {name: summarize(group, results, scores, repetitions)
                         for name, group in sorted(groups.items())}
    return dict(experiment='T037', plan_sha256=plan_hash, status='complete_paired_analysis',
                complete_logical_outcomes=192, complete_binary_scores=192, primary_contrast='D-C',
                aggregate=aggregate, strata=strata, registered_gates=REGISTERED_GATES,
                numerical_gate_checks=checks, numerical_gate_passed=numerical,
                source_mechanism_review=source, continuation_gate_passed=passed,
                decision=('eligible_for_larger_independent_confirmation' if passed is True else
                          'source_review_required' if passed is None else 'stop_this_recipe'),
                training_authorized=False, sota_evidence=False,
                generation_and_judging_cost=cost_summary,
                inference_notes=['48 new documents provide an internal investment screen, not a SOTA comparison.',
                    'D-C identifies the omission factor; D-A alone does not.',
                    'Bootstrap and exact paired references are descriptive; the continuation gate is preregistered.',
                    'No natural-NA protection or full-task improvement is established.',
                    'A passed gate permits independent confirmation before considering training.'])


def usage_summary(usages):
    known = dict.fromkeys(TOKEN_KEYS, 0)
    usages = list(usages)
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


def integrity_checks(plan, results):
    checks = dict(common_public_input=True, original_page_identity=True,
                  common_bcd_navigation=True, deterministic_frozen_selection=True)
    for case in plan['cases']:
        sid = case['sample_id']
        traces = {arm: json.loads(Path(results[sid, arm]['trace_path']).read_text()) for arm in ARMS}
        shared = traces['B']['navigation']
        for arm in ARMS:
            row = results[sid, arm]
            pages = row.get('pages_for_qa', [])
            checks['common_public_input'] &= row.get('input') == case['input']
            checks['original_page_identity'] &= (row.get('pdf_sha256') == case['pdf_sha256']
                and pages == sorted(set(pages)) and set(pages) <= set(case['candidate_pages'])
                and len(pages) <= plan['config']['page_budget'])
            stage = 'A_navigation' if arm == 'A' else 'shared_navigation'
            actual = traces[arm]['navigation_record']['raw_response']
            try:
                recomputed = parse_navigation(case, stage, actual, plan['config'])
            except (ValueError, TypeError, KeyError) as exc:
                recomputed = dict(status='failed', overview='', selections={},
                                  error_type=type(exc).__name__, error=str(exc))
            checks['deterministic_frozen_selection'] &= recomputed == traces[arm]['navigation']
            if recomputed['status'] == 'success':
                expected = sorted(recomputed['selections'][arm]['selected_page_ids'])
                checks['deterministic_frozen_selection'] &= pages == expected
        checks['common_bcd_navigation'] &= (all(traces[arm]['navigation'] == shared for arm in ('C', 'D'))
            and len({results[sid, arm]['navigation_request_id'] for arm in ('B', 'C', 'D')}) == 1)
    return checks


def costs(plan, plan_hash, output, public_output, results, study_root=ART):
    """Report physical calls and per-arm logical costs, keeping absent usage unknown."""
    from src.t037.runtime import session_totals
    from src.t037.scorer_probe import completed_probe
    starts, ends = checked_journal(output, plan_hash, plan)
    study_calls = study_request_count(output, plan['config'], verify_outcomes=True)
    prior = prior_request_count(output)
    judge_starts, judge_ends = journal_entries(output / 'judge_requests.jsonl')
    root = study_directory(output, plan['config'])
    all_judges = study_judge_count(study_root, (output, root))
    occupied, unsettled = session_totals(root / 'service_sessions.jsonl')
    prep_path = root / 'prep_gpu_sessions.jsonl'
    service_path = root / 'service_sessions.jsonl'
    summary_path = root / 'summary_requests.jsonl'
    probe_paths=[root/name for name in ('scorer_probe_requests.jsonl','scorer_probe_freeze.json','scorer_probe.json')]
    probe=completed_probe(root) if all(path.exists() for path in probe_paths) else None
    prep_events = rows(prep_path)
    prep_seconds, prep_unsettled = session_totals(prep_path)
    summaries = rows(summary_path)
    summary_starts = {r['job_id']: r for r in summaries if r['event'] == 'start'}
    summary_ends = {r['job_id']: r for r in summaries if r['event'] == 'end'}
    if len(summary_starts)+len(summary_ends) != len(summaries) or summary_starts.keys() != summary_ends.keys():
        raise RuntimeError('Unknown T037 offline summary outcome')
    receipt_paths = {name: root / name for name in
                     ('source_index.json', 'candidate_index.json', 'summary_job_index.json')}
    receipt_paths_complete = all(path.exists() for path in receipt_paths.values())
    receipts = {name: json.loads(path.read_text()) for name, path in receipt_paths.items() if path.exists()}
    expected_summaries = receipts.get('summary_job_index.json', {}).get('jobs')
    deadline = plan['config']['deadline_unix']
    deadline_events = [*starts.values(), *ends.values(), *judge_starts.values(), *judge_ends.values(),
                       *prep_events, *summaries, *(probe['journal_events'] if probe else [])]
    checks = dict(generation_cap=len(starts) <= 288,
                  study_generation_cap=study_calls+prior <= 300,
                  formal_judge_cap=len(judge_starts) <= 192, study_judge_cap=all_judges <= 200,
                  gpu_cap=prep_path.exists() and service_path.exists() and occupied+prep_seconds <= 28800,
                  required_producer_ledgers_present=all(path.exists() for path in
                       (prep_path, service_path, summary_path)),
                  settled_gpu=prep_path.exists() and service_path.exists() and not unsettled and not prep_unsettled,
                  summary_transport=all(row.get('outcome') == 'response_received' and row.get('status_code') == 200
                       for row in summary_ends.values()),
                  summary_cap=len(summary_starts) <= 1500,
                  synthetic_scorer_probe_passed=probe is not None and probe['passed']
                       and probe['physical_requests']==2 and probe['prior_physical_requests']==3
                       and probe['study_physical_requests']==5 and probe['historical_controls_passed'],
                  study_qwen_cap=probe is not None and summary_path.exists()
                       and study_calls+prior+len(summary_starts)+probe['study_physical_requests']<=1805,
                  offline_receipts_complete=receipt_paths_complete and type(expected_summaries) is int
                       and expected_summaries >= 50 and len(summary_starts) == expected_summaries,
                  absolute_deadline=all(type(event.get('unix')) in (int, float)
                       and event['unix'] <= deadline for event in deadline_events))
    checks.update(integrity_checks(plan, results))
    raw_responses = [json.loads(read_wire(event['response_wire'])) for event in ends.values()]
    study_dirs=plan['config'].get('study_run_dirs',[str(output)])
    study_generation_usages=[]
    for directory in sorted(set(study_dirs+[str(output)])):
        for event in rows(Path(directory)/'requests.jsonl'):
            if event.get('event')=='end':
                study_generation_usages.append(json.loads(read_wire(event['response_wire'])).get('usage'))
    study_generation_usages.extend([None]*prior)
    logical = {arm: dict(navigation=usage_summary(results[case['sample_id'], arm].get('navigation_usage')
                                for case in plan['cases']),
                        final=usage_summary(results[case['sample_id'], arm].get('usage')
                                for case in plan['cases'] if results[case['sample_id'], arm].get('request_id') is not None),
                        final_calls_not_issued=sum(results[case['sample_id'], arm].get('request_id') is None
                                for case in plan['cases'])) for arm in ARMS}
    return dict(checks=checks, all_checks_passed=all(checks.values()),
                physical_generation_requests=len(starts), study_physical_generation_requests=study_calls+prior,
                physical_generation_usage=usage_summary(raw.get('usage') for raw in raw_responses),
                study_physical_generation_usage=usage_summary(study_generation_usages),
                logical_per_arm_usage=logical, physical_judge_requests=len(judge_starts),
                study_physical_judge_requests=all_judges,
                physical_judge_usage=usage_summary(row.get('response', {}).get('usage') for row in judge_ends.values()),
                offline_summary_requests=len(summary_starts) if summary_path.exists() else None,
                offline_summary_usage=(usage_summary(row.get('usage') for row in summary_ends.values())
                                       if summary_path.exists() else None),
                offline_scorer_probe_requests=probe['study_physical_requests'] if probe else None,
                current_scorer_probe_requests=probe['physical_requests'] if probe else None,
                prior_scorer_probe_requests=probe['prior_physical_requests'] if probe else None,
                prior_scorer_probe_attempts=probe['prior_attempts'] if probe else None,
                offline_scorer_probe_usage=usage_summary(probe['usage']) if probe else None,
                offline_scorer_probe_seconds=probe['request_seconds'] if probe else None,
                offline_scorer_probe_receipt_sha256=probe['receipt_sha256'] if probe else None,
                study_physical_qwen_requests=(study_calls+prior+len(summary_starts)+probe['study_physical_requests']
                     if summary_path.exists() and probe else None),
                study_physical_qwen_usage=(usage_summary(study_generation_usages+
                     [row.get('usage') for row in summary_ends.values()]+probe['usage'])
                     if summary_path.exists() and probe else None),
                offline_encoder_gpu_seconds=prep_seconds if prep_path.exists() else None,
                owned_service_gpu_seconds=occupied if service_path.exists() else None,
                total_owned_gpu_seconds=prep_seconds+occupied if prep_path.exists() and service_path.exists() else None,
                known_owned_gpu_seconds_lower_bound=prep_seconds+occupied,
                offline_source_parsing_seconds=receipts.get('source_index.json', {}).get('seconds'),
                offline_receipt_sha256={str(path): sha(path) for path in receipt_paths.values() if path.exists()},
                producer_ledger_root=str(root),
                missing_producer_ledgers=[str(path) for path in (prep_path,service_path,summary_path)
                                         if not path.exists()]+[str(path) for path in probe_paths if not path.exists()],
                cost_note='B/C/D each pay one full shared navigation logically. Actual physical tokens/time differ. '
                          'Unknown usage remains unknown. Source parsing, encoder and summaries are included separately.')


def paired_csv(plan, results, scores):
    buffer = io.StringIO()
    columns = ['sample_id', 'doc_id', 'pdf_sha256', 'stratum', 'question_type', 'task_tag']
    columns += [arm+suffix for arm in ARMS for suffix in ('_score', '_execution_status', '_pages', '_prediction_sha256')]
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for case in plan['cases']:
        sid = case['sample_id']
        row = {key: case.get(key) for key in ('sample_id', 'pdf_sha256', 'stratum', 'question_type', 'task_tag')}
        row['doc_id'] = case['input']['doc_id']
        for arm in ARMS:
            row[arm+'_score'] = scores[sid, arm]['score']
            row[arm+'_execution_status'] = results[sid, arm]['execution_status']
            row[arm+'_pages'] = json.dumps(results[sid, arm].get('pages_for_qa', []))
            row[arm+'_prediction_sha256'] = digest(results[sid, arm]['predicted_answer'])
        writer.writerow(row)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--labels', type=Path, default=DEFAULT_LABELS)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--study-root', type=Path, default=ART)
    parser.add_argument('--mechanism-review', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    plan, plan_hash = load_plan(args.plan, verify_images=False)
    if sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError('Standing evaluator source changed')
    verify_grading_freeze(args.plan, plan_hash, args.labels)
    results = collect_results(args.plan.parent, plan, plan_hash)
    cases = load_evaluation_cases(plan, args.labels)
    scores = validate_scores(plan, plan_hash, results, args.plan.parent / 'judgments.jsonl', cases)
    review = json.loads(args.mechanism_review.read_text()) if args.mechanism_review else None
    cost_summary = costs(plan, plan_hash, args.plan.parent, args.output, results, args.study_root)
    report = build_analysis(plan, plan_hash, results, scores, cost_summary, review)
    report['created_unix'] = time.time()
    report['input_sha256'] = {str(path): sha(path) for path in
        (args.plan, args.labels, args.plan.parent / 'judgments.jsonl', args.plan.parent / 'requests.jsonl')}
    if args.mechanism_review:
        report['input_sha256'][str(args.mechanism_review)] = sha(args.mechanism_review)
    destinations = [args.output / name for name in ('analysis.json', 'paired.csv', 'mechanism_review_queue.json')]
    if not args.overwrite and any(path.exists() for path in destinations):
        raise FileExistsError('T037 analysis exists; explicit --overwrite required')
    save(destinations[0], report)
    destinations[1].write_text(paired_csv(plan, results, scores))
    save(destinations[2], mechanism_queue(plan, plan_hash, results, scores))
    print(json.dumps(dict(analysis=str(destinations[0]), decision=report['decision'],
                         aggregate=report['aggregate'], gate=report['continuation_gate_passed']), indent=2))


if __name__ == '__main__':
    main()
