"""Paired descriptive statistics with document-cluster bootstrap for T032."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from src.t032.runner import OUT, ARMS, rows, save, sha, load_plan, collect_results
from src.t032.prior_costs import verify_prior_attempts


def _mean_known(values):
    known = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(known)) if known else None


def physical_pdf_identity(case):
    """Prefer frozen content identity; disclose any compatibility fallback."""
    value = case.get('visuals', {}).get('J', {}).get('pdf_sha256')
    source = 'frozen_pdf_sha256'
    if value is None:
        path = Path(case['pdf_path']) if case.get('pdf_path') else None
        if path is not None and path.exists():
            value, source = sha(path), 'computed_pdf_sha256_fallback'
        else:
            return 'doc_id:' + case['input']['doc_id'], None, 'doc_id_fallback'
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Invalid physical PDF hash')
    return 'sha256:' + value, value, source


def cluster_metadata(cases):
    identities = {c['sample_id']: physical_pdf_identity(c) for c in cases}
    return dict(doc_id_count=len({c['input']['doc_id'] for c in cases}),
                physical_pdf_clusters=len({value[1] for value in identities.values() if value[1] is not None}),
                cluster_key='physical_pdf_sha256',
                cluster_source_counts=dict(Counter(value[2] for value in identities.values())),
                doc_id_fallback_sample_ids=[sid for sid, value in identities.items() if value[2] == 'doc_id_fallback'],
                computed_hash_fallback_sample_ids=[sid for sid, value in identities.items() if value[2] == 'computed_pdf_sha256_fallback'])


def summarize(plan, cases, results, judgments, repetitions=10000, seed=20261024):
    scored = {}
    for r in judgments:
        key = r['sample_id'], r['arm']
        if key in scored:
            raise ValueError('Duplicate paired judgment')
        scored[key] = r
    ids = [c['sample_id'] for c in cases]
    expected = {(sid, arm) for sid in ids for arm in ARMS}
    if expected - scored.keys():
        raise ValueError('Missing paired judgments')
    if any(scored[k]['score'] not in (0, 1) or scored[k]['unresolved_judge'] for k in expected):
        raise ValueError('Unresolved judgments cannot become binary scores')
    metrics = {}
    for arm in ARMS:
        rs = [results[sid, arm] for sid in ids]
        n = len(ids)
        metrics[arm] = dict(correct=sum(scored[sid, arm]['score'] for sid in ids), n=n,
                            accuracy=sum(scored[sid, arm]['score'] for sid in ids) / n,
                            execution_failures=sum(r['execution_status'] == 'failed' for r in rs),
                            length_finishes=sum(r['final_truncated'] for r in rs),
                            mean_qa_seconds=float(np.mean([r['elapsed_seconds'] for r in rs])),
                            sum_qa_seconds=sum(r['elapsed_seconds'] for r in rs),
                            mean_visual_tokens=float(np.mean([r['visual_tokens'] for r in rs])),
                            mean_prompt_tokens=_mean_known([(r.get('usage') or {}).get('prompt_tokens', np.nan) for r in rs]),
                            mean_completion_tokens=_mean_known([(r.get('usage') or {}).get('completion_tokens', np.nan) for r in rs]),
                            mean_total_tokens=_mean_known([(r.get('usage') or {}).get('total_tokens', np.nan) for r in rs]),
                            unknown_usage_cases=sum(not isinstance(r.get('usage'), dict) for r in rs),
                            mean_prompt_tokens_less_visual=_mean_known([(r.get('usage') or {}).get('prompt_tokens', np.nan) - r['visual_tokens'] for r in rs]),
                            mean_images=float(np.mean([len(c['visuals'][arm]['images']) for c in cases])),
                            mean_crops=float(np.mean([sum(im.get('kind') == 'crop' for im in c['visuals'][arm]['images']) for c in cases])),
                            preparation_status=dict(Counter(r['preparation_status'] for r in rs)))
    docs = defaultdict(list)
    for c in cases:
        docs[physical_pdf_identity(c)[0]].append(c['sample_id'])
    contrasts = {}
    for arm1, arm0 in [('J', 'I'), ('J', 'G'), ('J', 'A'), ('I', 'A'), ('G', 'A')]:
        differences = [scored[sid, arm1]['score'] - scored[sid, arm0]['score'] for sid in ids]
        clusters = [(sum(scored[sid, arm1]['score'] - scored[sid, arm0]['score'] for sid in ds), len(ds)) for ds in docs.values()]
        rng = np.random.default_rng(seed)
        indexes = rng.integers(0, len(clusters), size=(repetitions, len(clusters)))
        sums, sizes = np.array(clusters).T
        draws = sums[indexes].sum(axis=1) / sizes[indexes].sum(axis=1)
        wins = sum(d == 1 for d in differences)
        losses = sum(d == -1 for d in differences)
        discordant = wins + losses
        pvalue = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / (2 ** discordant)) if discordant else 1.
        contrasts[f'{arm1}-{arm0}'] = dict(wins=wins, losses=losses, ties=len(ids)-wins-losses,
                                                net_correct=wins-losses, accuracy_difference=float(np.mean(differences)),
                                                document_cluster_bootstrap_ci95=[float(x) for x in np.quantile(draws, [.025, .975])],
                                                document_clusters=len(clusters), bootstrap_repetitions=repetitions)
        contrasts[f'{arm1}-{arm0}']['mcnemar_exact_two_sided_p'] = pvalue
        contrasts[f'{arm1}-{arm0}']['mcnemar_unit'] = 'question'
        contrasts[f'{arm1}-{arm0}']['mcnemar_cluster_adjusted'] = False
        contrasts[f'{arm1}-{arm0}']['mean_visual_token_difference'] = float(np.mean([results[sid, arm1]['visual_tokens'] - results[sid, arm0]['visual_tokens'] for sid in ids]))
        contrasts[f'{arm1}-{arm0}']['mean_prompt_token_difference'] = _mean_known([(results[sid, arm1].get('usage') or {}).get('prompt_tokens', np.nan) - (results[sid, arm0].get('usage') or {}).get('prompt_tokens', np.nan) for sid in ids])
        identical = [sid for sid in ids if results[sid, arm1].get('request_sha256') == results[sid, arm0].get('request_sha256')]
        contrasts[f'{arm1}-{arm0}']['identical_payload_cases'] = len(identical)
        contrasts[f'{arm1}-{arm0}']['score_differences_on_identical_payload'] = sum(scored[sid,arm1]['score'] != scored[sid,arm0]['score'] for sid in identical)
    running = 0.
    for rank, name in enumerate(sorted(['J-I', 'J-G'], key=lambda k: contrasts[k]['mcnemar_exact_two_sided_p'])):
        running = max(running, min(1., (2 - rank) * contrasts[name]['mcnemar_exact_two_sided_p']))
        contrasts[name]['holm_two_primary_adjusted_p'] = running
    return dict(n=len(ids), documents=len(docs), **cluster_metadata(cases),
                metadata_groups=dict(Counter(c['group'] for c in cases)),
                inference_note='Bootstrap resamples physical PDFs with all their questions and keeps question-weighted accuracy. McNemar/Holm are question-level reference tests requiring independent discordant questions; questions from the same PDF can be dependent.',
                arms=metrics, contrasts=contrasts,
                budget_residual={a: dict(min=min(c['budget_tokens'] - c['visuals'][a]['actual_visual_tokens'] for c in cases),
                                         max=max(c['budget_tokens'] - c['visuals'][a]['actual_visual_tokens'] for c in cases),
                                         mean=float(np.mean([c['budget_tokens'] - c['visuals'][a]['actual_visual_tokens'] for c in cases]))) for a in ARMS[1:]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    p.add_argument('--split', choices=('dev', 'confirm', 'all'), default='confirm')
    p.add_argument('--bootstrap', type=int, default=10000)
    a = p.parse_args()
    plan, ph = load_plan(a.plan, verify_images=False)
    results = collect_results(a.plan.parent, plan, ph)
    judgments = rows(a.plan.parent / 'judgments.jsonl')
    from src.t032.grade import fingerprint
    from src.t024.grade import EVALUATOR_SHA256, valid_raw
    by_id = {c['sample_id']: c for c in plan['cases']}
    for score in judgments:
        key = score['sample_id'], score['arm']
        if key not in results or score['plan_sha256'] != ph or score['generation_fingerprint'] != fingerprint(results[key], by_id[key[0]]):
            raise ValueError('Analysis judgment generation binding differs')
        if score['evaluator_sha256'] != EVALUATOR_SHA256:
            raise ValueError('Analysis standing evaluator identity differs')
        if score['execution_failure']:
            if score['score'] != 0 or results[key]['execution_status'] != 'failed':
                raise ValueError('Analysis failure overlay differs')
        elif not score['unresolved_judge'] and not valid_raw(score, dict(sample_id=key[0], input=by_id[key[0]]['analysis_input']), results[key]['predicted_answer']):
            raise ValueError('Analysis raw judgment evidence differs')
    cases = [c for c in plan['cases'] if a.split in ('all', c['split'])]
    report = dict(plan_sha256=ph, split=a.split, primary_contrasts=['J-I', 'J-G'],
                  aggregate=summarize(plan, cases, results, judgments, a.bootstrap), strata={})
    dev = [c for c in plan['cases'] if c['split'] == 'dev']
    confirm = [c for c in plan['cases'] if c['split'] == 'confirm']
    dev_hashes = {physical_pdf_identity(c)[1] for c in dev} - {None}
    confirm_hashes = {physical_pdf_identity(c)[1] for c in confirm} - {None}
    if dev_hashes & confirm_hashes:
        raise ValueError('Development and confirmation share physical PDF content')
    report['physical_pdf_split_audit'] = dict(dev=cluster_metadata(dev), confirm=cluster_metadata(confirm),
                                               overlapping_pdf_sha256=sorted(dev_hashes & confirm_hashes))
    for group in sorted({c['group'] for c in cases}):
        subset = [c for c in cases if c['group'] == group]
        report['strata'][group] = summarize(plan, subset, results, judgments, a.bootstrap)
    calibration, cal_requests, calibration_sources = [], [], []
    seen_cal = set()
    calibration_paths = sorted(path for root in a.plan.parent.glob('calibration*') if root.is_dir() for path in root.rglob('*.jsonl'))
    for path in calibration_paths:
        entries = rows(path)
        selected_rows = [r for r in entries if 'response_raw' in r and 'request_sha256' in r and 'elapsed_seconds' in r]
        request_rows = [r for r in entries if r.get('event') in ('request_start', 'request_end')]
        if selected_rows or request_rows:
            calibration_sources.append(dict(path=str(path), sha256=sha(path)))
        for r in selected_rows:
            identity = r.get('id'), r['request_sha256']
            if identity not in seen_cal:
                calibration.append(r)
                seen_cal.add(identity)
        cal_requests.extend(request_rows)
    qa_requests = rows(a.plan.parent / 'requests.jsonl')
    judge_requests = rows(a.plan.parent / 'judge_requests.jsonl')
    cal_starts = len({(r.get('id'), r.get('request_sha256')) for r in cal_requests if r.get('event') == 'request_start'})
    qa_starts = sum(r.get('event') == 'start' for r in qa_requests)
    prior = verify_prior_attempts(a.plan.parent, required=int(plan.get('version', 1)) >= 3)
    total_starts = prior['physical_qa_starts'] + qa_starts + cal_starts
    if total_starts > prior['total_generation_cap']:
        raise ValueError('Cumulative study generation cap exceeded')
    report['physical_calls_all_splits'] = dict(qa_generation=qa_starts, calibration_generation=cal_starts,
                                               prior_attempt_qa_generation=prior['physical_qa_starts'], total_generation=total_starts,
                                               judge=sum(r.get('event') == 'request_start' for r in judge_requests),
                                               qa_logical_results=len(results),
                                               qa_logical_aliases=sum(r.get('physical_request') is False for r in results.values()))
    report['calibration_cost'] = dict(sources=calibration_sources,
                                      rows=len(calibration), returned_binary_labels=sum(r.get('label') in (0,1) for r in calibration),
                                      positive_labels=sum(r.get('label') == 1 for r in calibration),
                                      source_documents=len({r['doc_id'] for r in calibration}),
                                      seconds=sum(r.get('elapsed_seconds', 0.) for r in calibration),
                                      visual_tokens=sum(r.get('image_tokens', 0) for r in calibration),
                                      unknown_usage_rows=sum(not isinstance(r.get('usage'),dict) for r in calibration),
                                      usage_sums={k: sum((r.get('usage') or {}).get(k, 0) for r in calibration) for k in ('prompt_tokens','completion_tokens','total_tokens')})
    model_path = plan['config'].get('readability_model_path')
    if model_path:
        descriptor = json.loads(Path(model_path).read_text())
        fitted = descriptor.get('base_model', descriptor)
        metadata = fitted.get('metadata', {})
        report['calibration_cost']['fitted_model'] = dict(path=model_path, sha256=sha(model_path),
                                                         kind=descriptor.get('kind'), training_rows=metadata.get('n'),
                                                         training_documents=metadata.get('documents'),
                                                         training_data_sha256=metadata.get('training_data_sha256'),
                                                         training_label_counts=metadata.get('label_counts'),
                                                         leave_one_document_out=metadata.get('leave_one_document_out'))
    physical_results = {r['request_id']: r for r in results.values() if r.get('physical_request') is True}
    report['qa_logical_usage_sums_all_splits'] = {k: sum((r.get('usage') or {}).get(k,0) for r in results.values()) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    report['qa_physical_usage_sums_all_splits'] = {k: sum((r.get('usage') or {}).get(k,0) for r in physical_results.values()) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    report['qa_physical_seconds_all_splits'] = sum(r['physical_elapsed_seconds'] for r in physical_results.values())
    report['prior_attempt_costs'] = prior
    unknown = prior['unknown_usage_requests'] + sum(not isinstance(r.get('usage'), dict) for r in physical_results.values()) + report['calibration_cost']['unknown_usage_rows']
    report['study_generation_cost'] = dict(
        generation_hard_cap=prior['total_generation_cap'], physical_generation_requests=total_starts,
        remaining_generation_requests=prior['total_generation_cap'] - total_starts,
        projected_worst_case_generation_requests=prior['physical_qa_starts'] + cal_starts + len(plan['cases']) * len(ARMS),
        unknown_usage_requests=unknown, generation_usage_complete=unknown == 0,
        known_usage_lower_bound={k: prior['qa_usage_known_sums'][k] + report['calibration_cost']['usage_sums'][k] + report['qa_physical_usage_sums_all_splits'][k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
        prior_service_occupied_seconds=prior['service_occupied_seconds'],
        accuracy_scope='Current repaired attempt only; archived logical results never enter scores or denominators.')
    if report['study_generation_cost']['projected_worst_case_generation_requests'] > prior['total_generation_cap']:
        raise ValueError('Current plan can exceed the cumulative generation cap')
    save(a.plan.parent / f'analysis_{a.split}.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
