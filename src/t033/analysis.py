"""T033 paired descriptive analysis; oracle layout is not an automatic method."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from src.t033.runner import OUT, ROOT, ARMS, load_plan, collect_results, rows, sha
from src.t033.grade import fingerprint
from src.t024.grade import EVALUATOR_SHA256, valid_raw


def pdf_identity(case):
    value = case.get('pdf_sha256') or case['visuals']['A'].get('pdf_sha256')
    if not value and case.get('pdf_path'):
        value = sha(case['pdf_path'])
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Physical PDF identity is required for clustered uncertainty')
    return value


def summarize(cases, results, scores, repetitions=10000):
    ids = [c['sample_id'] for c in cases]
    if not ids:
        raise ValueError('No selected cases')
    clusters = defaultdict(list)
    for case in cases:
        clusters[pdf_identity(case)].append(case['sample_id'])
    metrics = {}
    for arm in ARMS:
        rr = [results[sid, arm] for sid in ids]
        unknown_usage_cases = sum(not (isinstance(r.get('usage'), dict) and all(
            isinstance(r['usage'].get(k), (int, float)) and np.isfinite(r['usage'][k])
            for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))) for r in rr)
        usage_complete = unknown_usage_cases == 0
        known_usage = {}
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            values = [(r.get('usage') or {}).get(key) for r in rr]
            known_usage[key] = sum(value for value in values if isinstance(value, (int, float)) and np.isfinite(value))
        metrics[arm] = dict(correct=sum(scores[sid, arm]['score'] for sid in ids), n=len(ids),
                            accuracy=sum(scores[sid, arm]['score'] for sid in ids) / len(ids),
                            execution_failures=sum(r['execution_status'] == 'failed' for r in rr),
                            length_finishes=sum(r['final_truncated'] for r in rr), usage_complete=usage_complete,
                            mean_visual_tokens=float(np.mean([r['visual_tokens'] for r in rr])),
                            mean_images=float(np.mean([len(c['visuals'][arm]['images']) for c in cases])),
                            mean_qa_seconds=float(np.mean([r['elapsed_seconds'] for r in rr])),
                            logical_usage_sums=known_usage if usage_complete else None,
                            known_logical_usage_lower_bound=known_usage,
                            unknown_usage_cases=unknown_usage_cases)
    contrasts = {}
    for one, zero in [('X', 'P'), ('X', 'R'), ('X', 'A'), ('P', 'A'), ('R', 'P')]:
        diff = [scores[sid, one]['score'] - scores[sid, zero]['score'] for sid in ids]
        wins, losses = diff.count(1), diff.count(-1)
        cs = np.array([(sum(scores[s, one]['score'] - scores[s, zero]['score'] for s in group), len(group))
                       for group in clusters.values()])
        selected = np.random.default_rng(20261025).integers(0, len(cs), size=(repetitions, len(cs)))
        draws = cs[selected, 0].sum(axis=1) / cs[selected, 1].sum(axis=1)
        n = wins + losses
        p = min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.
        decomposition = {'wins': Counter(), 'losses': Counter()}
        for sid, change in zip(ids, diff):
            if not change:
                continue
            one_ok = results[sid, one]['execution_status'] == 'success'
            zero_ok = results[sid, zero]['execution_status'] == 'success'
            kind = ('both_execution_success' if one_ok and zero_ok else
                    'first_success_other_failed' if one_ok else 'first_failed_other_success' if zero_ok else 'both_failed')
            decomposition['wins' if change > 0 else 'losses'][kind] += 1
        identical = [sid for sid in ids if results[sid, one]['request_sha256'] == results[sid, zero]['request_sha256']]
        contrasts[one + '-' + zero] = dict(wins=wins, losses=losses, ties=len(ids) - wins - losses,
            net_correct=wins - losses, accuracy_difference=float(np.mean(diff)),
            physical_pdf_cluster_ci95=np.quantile(draws, [.025, .975]).tolist(),
            bootstrap_repetitions=repetitions, seed=20261025, question_level_exact_mcnemar_reference_p=p,
            execution_decomposition={k: dict(v) for k, v in decomposition.items()},
            identical_payload_cases=len(identical),
            score_differences_on_identical_payload=sum(scores[sid, one]['score'] != scores[sid, zero]['score'] for sid in identical))
    return dict(n=len(ids), doc_id_count=len({c['input']['doc_id'] for c in cases}),
                physical_pdf_clusters=len(clusters), arms=metrics, contrasts=contrasts)


def oracle_gate_checks(cases, scores, aggregate, gate):
    checks = {}
    for key, contrast in [('min_X_P_net', 'X-P'), ('min_X_R_net', 'X-R'), ('min_X_A_net', 'X-A')]:
        if key in gate:
            checks[key] = aggregate['contrasts'][contrast]['net_correct'] >= gate[key]
    if 'max_X_execution_failures' in gate:
        checks['max_X_execution_failures'] = aggregate['arms']['X']['execution_failures'] <= gate['max_X_execution_failures']
    historical_rescues = []
    if 'min_old_wrong_A_wrong_X_correct' in gate:
        source_tables = {}
        for case in cases:
            annotation = case['historical_diagnostic_only']
            source = annotation['historical_score_source']
            source_path = Path(source['path'])
            source_path = source_path if source_path.is_absolute() else ROOT / source_path
            if sha(source_path) != source['sha256'] or source['sample_id'] != case['sample_id']:
                raise ValueError('Historical diagnostic score source differs')
            if source_path not in source_tables:
                with source_path.open(newline='') as handle:
                    source_tables[source_path] = {r['sample_id']: r for r in csv.DictReader(handle)}
            value = float(source_tables[source_path][case['sample_id']][source['column']])
            if value not in (0, 1) or annotation['historical_standing_score'] != value:
                raise ValueError('Historical diagnostic score is not the preserved standing label')
            sid = case['sample_id']
            if value == 0 and annotation.get('verified_natural_alignment_error') is True and scores[sid, 'A']['score'] == 0 and scores[sid, 'X']['score'] == 1:
                historical_rescues.append(sid)
        checks['min_old_wrong_A_wrong_X_correct'] = len(historical_rescues) >= gate['min_old_wrong_A_wrong_X_correct']
    harmed_current_correct = [c['sample_id'] for c in cases if scores[c['sample_id'], 'A']['score'] == 1 and scores[c['sample_id'], 'X']['score'] == 0]
    if 'max_A_correct_X_wrong' in gate:
        checks['max_A_correct_X_wrong'] = len(harmed_current_correct) <= gate['max_A_correct_X_wrong']
    return checks, historical_rescues, harmed_current_correct


def analyze(plan_path, split='dev', repetitions=10000):
    plan, ph = load_plan(plan_path, verify_images=False)
    results = collect_results(plan_path.parent, plan, ph)
    by_id = {c['sample_id']: c for c in plan['cases']}
    scores = {}
    for row in rows(plan_path.parent / 'judgments.jsonl'):
        key = row['sample_id'], row['arm']
        if key in scores or key not in results or row['plan_sha256'] != ph or row['generation_fingerprint'] != fingerprint(results[key], by_id[key[0]]):
            raise ValueError('Duplicate judgment or generation binding differs')
        if row['evaluator_sha256'] != EVALUATOR_SHA256 or row['unresolved_judge'] or row['score'] not in (0, 1):
            raise ValueError('Wrong evaluator or unresolved standing judgment')
        if row['execution_failure']:
            if results[key]['execution_status'] != 'failed' or row['score'] != 0:
                raise ValueError('Execution-failure zero overlay differs')
        elif not valid_raw(row, dict(sample_id=key[0], input=by_id[key[0]]['analysis_input']), results[key]['predicted_answer']):
            raise ValueError('Raw standing judgment differs')
        scores[key] = row
    cases = [c for c in plan['cases'] if split in ('all', c['split'])]
    expected = {(c['sample_id'], arm) for c in cases for arm in ARMS}
    if expected - results.keys() or expected - scores.keys():
        raise RuntimeError('Complete paired generations and standing judgments are required')
    aggregate = summarize(cases, results, scores, repetitions)
    physical = {r['request_id']: r for r in results.values() if r.get('physical_request') is True}
    events = rows(plan_path.parent / 'requests.jsonl')
    starts = [r for r in events if r['event'] == 'start']
    ends = [r for r in events if r['event'] == 'end']
    if {r['request_id'] for r in starts} != {r['request_id'] for r in ends}:
        raise RuntimeError('Unknown physical QA cost remains')
    gate = plan['config'].get('oracle_gate', {})
    checks, historical_rescues, harmed_current_correct = oracle_gate_checks(cases, scores, aggregate, gate)
    return dict(experiment='T033', plan_sha256=ph, split=split, phase=plan.get('phase'),
        scope=plan.get('scope', 'Oracle layout development diagnostic; no automatic matching or generalization claim.'),
        primary_contrast='X-P', semantic_layout_control='X-R', baseline_reference='X-A',
        aggregate=aggregate,
        strata={g: summarize([c for c in cases if c.get('group', 'unspecified') == g], results, scores, repetitions)
                for g in sorted({c.get('group', 'unspecified') for c in cases})},
        registered_oracle_gate=gate, numerical_checks=checks,
        historical_wrong_verified_alignment_rescues=historical_rescues,
        current_A_correct_X_wrong_sample_ids=harmed_current_correct,
        numerical_checks_passed=all(checks.values()) if checks else None,
        source_mechanism_review_still_required=True,
        generation_cost=dict(physical_starts=len(starts), physical_returns=len(ends),
            logical_results=len(results), aliases=sum(r.get('physical_request') is False for r in results.values()),
            unknown_usage_requests=sum(not isinstance(r.get('usage'), dict) for r in physical.values()),
            known_physical_usage_sums={k: sum((r.get('usage') or {}).get(k, 0) for r in physical.values())
                                      for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}),
        inference_note='All cases, NA and execution failures remain in the paired denominator. Bootstrap samples physical PDFs with all their questions. Question-level McNemar values require independent questions and are descriptive references for this diagnostic. Oracle positioning/matching is not a deployable method; P-A does not isolate alignment.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    parser.add_argument('--split', choices=('dev', 'confirm', 'all'), default='dev')
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.bootstrap <= 0:
        raise ValueError('Bootstrap repetitions must be positive')
    report = analyze(args.plan, args.split, args.bootstrap)
    text = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as handle:
            handle.write(text)
    print(text)


if __name__ == '__main__':
    main()
