"""Paired descriptive statistics with document-cluster bootstrap for T032."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from src.t032.runner import OUT, ARMS, rows, save, load_plan, collect_results


def _mean_known(values):
    known = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(known)) if known else None


def summarize(plan, cases, results, judgments, repetitions=10000, seed=20261024):
    scored = {(r['sample_id'], r['arm']): r for r in judgments}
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
        docs[c['input']['doc_id']].append(c['sample_id'])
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
        contrasts[f'{arm1}-{arm0}']['mean_visual_token_difference'] = float(np.mean([results[sid, arm1]['visual_tokens'] - results[sid, arm0]['visual_tokens'] for sid in ids]))
        contrasts[f'{arm1}-{arm0}']['mean_prompt_token_difference'] = _mean_known([(results[sid, arm1].get('usage') or {}).get('prompt_tokens', np.nan) - (results[sid, arm0].get('usage') or {}).get('prompt_tokens', np.nan) for sid in ids])
    running = 0.
    for rank, name in enumerate(sorted(['J-I', 'J-G'], key=lambda k: contrasts[k]['mcnemar_exact_two_sided_p'])):
        running = max(running, min(1., (2 - rank) * contrasts[name]['mcnemar_exact_two_sided_p']))
        contrasts[name]['holm_two_primary_adjusted_p'] = running
    return dict(n=len(ids), documents=len(docs), metadata_groups=dict(Counter(c['group'] for c in cases)),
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
    cases = [c for c in plan['cases'] if a.split in ('all', c['split'])]
    report = dict(plan_sha256=ph, split=a.split, primary_contrasts=['J-I', 'J-G'],
                  aggregate=summarize(plan, cases, results, judgments, a.bootstrap), strata={})
    for group in sorted({c['group'] for c in cases}):
        subset = [c for c in cases if c['group'] == group]
        report['strata'][group] = summarize(plan, subset, results, judgments, a.bootstrap)
    save(a.plan.parent / f'analysis_{a.split}.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
