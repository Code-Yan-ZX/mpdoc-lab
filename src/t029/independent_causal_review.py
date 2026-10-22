"""Read-only review of the frozen T029 design and analysis machinery.

No active result, logical/physical request, judgment, progress, or cache file is
read. Only frozen metadata, sources, old baseline hashes, and the completed
smoke audit are consumed. Small synthetic fixtures exercise the statistics and
page-selection boundary. Passing does not validate any T029 accuracy result.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import socket

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T029'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_coefficients(plan):
    """Finite differences from subset enumeration, independent of bit masks."""
    terms = {}
    def put(name, items):
        weights = defaultdict(float)
        for arm, weight in items:
            weights[arm] += weight
        terms[name] = [weights[arm] for arm in plan['arms']]
    for arm in plan['arms']:
        put('accuracy:' + arm, [(arm, 1)])
    for name, spec in plan['cubes'].items():
        factors, cells = spec['factors'], spec['cells']
        n = len(factors)
        put(name + ':endpoint', [(cells['1' * n], 1), (cells['0' * n], -1)])
        for count in range(1, n + 1):
            for active in itertools.combinations(range(n), count):
                items = []
                for bits in itertools.product((0, 1), repeat=count):
                    levels = ['0'] * n
                    for index, bit in zip(active, bits):
                        levels[index] = str(bit)
                    items.append((cells[''.join(levels)], (-1) ** bits.count(0)))
                put(name + ':anchor:' + ''.join(factors[i] for i in active), items)
        for index, factor in enumerate(factors):
            others = [i for i in range(n) if i != index]
            marginal = []
            for bits in itertools.product((0, 1), repeat=n - 1):
                low = ['0'] * n
                for j, bit in zip(others, bits):
                    low[j] = str(bit)
                high = list(low)
                high[index] = '1'
                items = [(cells[''.join(high)], 1), (cells[''.join(low)], -1)]
                suffix = ','.join(factors[j] + str(bit) for j, bit in zip(others, bits))
                put(name + ':simple:' + factor + '|' + suffix, items)
                marginal.extend((arm, weight / (2 ** (n - 1))) for arm, weight in items)
            put(name + ':marginal:' + factor, marginal)
    for family in ('primary_pairs', 'secondary_pairs'):
        for name, (first, second) in plan['analysis'][family].items():
            put('pair:' + name, [(first, 1), (second, -1)])
    return terms


def review():
    # Enforce the no-network scope even if a future dependency gains a client.
    def forbidden(*args, **kwargs):
        raise RuntimeError('Network is forbidden during independent causal review')
    socket.socket.connect = forbidden
    socket.socket.connect_ex = forbidden
    socket.create_connection = forbidden
    import numpy as np
    from scipy.stats import binomtest
    from evaluation.evaluate_responses import normalize_pages, resolve_ground_truth_row
    from src.t024.grade import verified_probe, JUDGE
    from src.t029 import bridge, analyze

    plan_path = OUT / 'plan.json'
    plan = json.loads(plan_path.read_text())
    freeze = json.loads((OUT / 'freeze.json').read_text())
    grading = json.loads((OUT / 'grading_freeze.json').read_text())
    checks, errors = [], []
    def check(ok, label):
        checks.append(dict(name=label, passed=bool(ok)))
        if not ok:
            errors.append(label)
    check(sha(plan_path) == freeze['plan_sha256'] == grading['plan_sha256'], 'plan bound to both freezes')
    check(sha(OUT / 'cohort.jsonl') == plan['cohort_sha256'] == freeze['cohort_sha256'], 'cohort hash bound')
    cohort = [json.loads(line) for line in (OUT / 'cohort.jsonl').read_text().splitlines()]
    check(cohort == plan['cases'], 'cohort content equals plan')
    checked_sources = {}
    for bindings in (freeze['sources'], grading['sources']):
        for name, expected in bindings.items():
            path = Path(name)
            path = path if path.is_absolute() else ROOT / path
            checked_sources[str(path)] = sha(path)
            check(checked_sources[str(path)] == expected, 'frozen source: ' + str(path))
    old_paths = [ROOT / f'research/results/T021/revision_v2/formal/{method}/{name}.jsonl'
                 for method in ('sd', 'sdp', 'docmemo') for name in ('results', 'scores')]
    for path in old_paths:
        check(sha(path) == freeze['resources'][str(path)], 'protected old artifact: ' + str(path))
    cases = {c['sample_id']: c for c in plan['cases']}
    expected = {(sid, int(rep), arm) for sid, c in cases.items()
                for rep, arms in c['replica_arms'].items() for arm in arms}
    check(len(cases) == 1091 and len(plan['arms']) == 29, '1091 cases and 29 unique arms')
    check(len(expected) == plan['expected_jobs'] == 31831, '31831 planned logical jobs')
    check(sum(len(c['replica_arms']['1']) for c in cases.values()) == 31639, '31639 primary jobs')
    check(len(plan['cross_gpu_repeat_ids']) == 32 and len(plan['same_gpu_repeat_ids']) == 16
          and not set(plan['cross_gpu_repeat_ids']) & set(plan['same_gpu_repeat_ids']), '32 cross/16 same disjoint repeat cohorts')

    vectors, meta, cubes, identities = analyze.contrasts(plan)
    check(vectors == independent_coefficients(plan) and len(vectors) == 133, 'all 133 contrast coefficients independently match')
    check({name: len(spec['anchor_terms']) for name, spec in cubes.items()} == {'SCP': 7, 'CNOQ': 15, 'TIA': 7}, '7/15/7 anchored terms')
    check(plan['cubes']['CNOQ']['cells']['0000'] == 's1c0p1'
          and plan['cubes']['CNOQ']['cells']['1000'] == 's1c1p1'
          and plan['cubes']['TIA']['cells']['000'] == 'c0n1o1q0'
          and plan['cubes']['TIA']['cells']['111'] == 'c0n1o1q1', 'four declared cube aliases')

    # The evaluator deliberately preserves evidence-page order and duplicates.
    check(normalize_pages('[3, 1, 3]') == (3, 1, 3)
          and normalize_pages(['3', 'bad', 1, 3]) == (3, 1, 3), 'GT normalizer coercion/order/duplicate semantics')
    exact, by_question = {}, defaultdict(list)
    for c in cases.values():
        sample = c['analysis_input']
        key = sample['doc_id'], sample['question'], normalize_pages(sample['evidence_pages'])
        check(key not in exact, 'unique exact GT: ' + c['sample_id'])
        exact[key] = sample
        by_question[sample['doc_id'], sample['question']].append(sample)
    check(all(list(normalize_pages(c['analysis_input']['evidence_pages'])) == c['analysis_input']['evidence_pages']
              for c in cases.values()), 'all 1091 current GT page lists already normalized')
    check(all(resolve_ground_truth_row(s['doc_id'], s['question'], normalize_pages(s['evidence_pages']), exact, by_question) == s
              for s in exact.values()), 'all 1091 evaluator GT resolutions equal frozen private case')
    duplicate_groups = [[c['sample_id'] for c in cases.values() if c['analysis_input'] in group]
                        for group in by_question.values() if len(group) > 1]
    check(duplicate_groups == [['mmlb-0504', 'mmlb-0505']], 'distinct duplicate-question identities retained')

    # Unequal document sizes make this sensitive to a mistaken unweighted mean.
    fixture = {'a': dict(input=dict(doc_id='A')), 'b': dict(input=dict(doc_id='B')),
               'c': dict(input=dict(doc_id='B')), 'd': dict(input=dict(doc_id='C')),
               'e': dict(input=dict(doc_id='C')), 'f': dict(input=dict(doc_id='C'))}
    rows = [(1, 0), (0, 1), (1, 0), (0, 1), (0, 1), (1, 1)]
    values = {(sid, 1, arm): row[j] for (sid, row) in zip(fixture, rows) for j, arm in enumerate(('x', 'y'))}
    test_vectors = {'pair:test': [1., -1.], 'accuracy:x': [1., 0.]}
    result = analyze.analyze_view(list(fixture), fixture, values, ['x', 'y'], test_vectors, 257, 41, ['pair:test'])
    weights = np.random.default_rng(41).multinomial(3, [1 / 3] * 3, size=257)
    manual = (weights @ np.array([1., 0., -2.])) / (weights @ np.array([1, 2, 3]))
    e = result['effects']['pair:test']
    quantiles = np.quantile(manual, [.025, .975, .0125, .9875])
    check(abs(e['estimate'] - (-1 / 6)) < 1e-12, 'question-weighted paired point estimate')
    check(np.allclose(e['document_cluster_bootstrap95'], quantiles[:2], atol=1e-12, rtol=0)
          and np.allclose(e['document_cluster_bootstrap97_5'], quantiles[2:], atol=1e-12, rtol=0), 'unequal-size document ratio bootstrap95/97.5')
    incomplete = dict(values)
    del incomplete['a', 1, 'y']
    partial = analyze.analyze_view(list(fixture), fixture, incomplete, ['x', 'y'], test_vectors, 17, 41)
    check(partial['effects']['pair:test']['estimate'] is None
          and partial['effects']['pair:test']['estimate_bounds'] == [-1 / 3, -1 / 6]
          and partial['effects']['accuracy:x']['complete'], 'unknown score remains unknown only in affected contrasts')
    check(all(abs(analyze.exact_mcnemar(w, l) - (binomtest(w, w + l).pvalue if w + l else 1.)) < 1e-12
              for w, l in [(0, 0), (10, 2), (124, 104), (600, 491)]), 'exact McNemar matches independent SciPy binomial tests')
    check(analyze.holm({'a': .01, 'b': .04}) == {'a': .02, 'b': .04}, 'two-comparison Holm step-down')

    # O determines the page sequence before T/I/A; no PDF/model call is needed.
    case = dict(docmemo_colqwen_scores=[.1, .8, .4])
    selected = [3, 2, 2, 1, 0, 99]
    check(bridge.selected_for_qa(selected, 'c0n0o0q0', case, []) == selected,
          'O0 preserves selected order until cap then PDF-alignment filtering')
    check(bridge.selected_for_qa(selected, 'c0n0o1q0', case, []) == [1, 2, 2, 3],
          'O1 prior-sort/cap/physical-sort preserves repeated pages')
    smoke_path = OUT / 'smoke_actual_audit.json'
    smoke = json.loads(smoke_path.read_text())
    check(smoke['passed'] and smoke['plan_sha256'] == sha(plan_path)
          and smoke['bridge_sha256'] == sha(ROOT / 'src/t029/bridge.py')
          and smoke['new_API_calls'] == smoke['new_judge_calls'] == 0,
          'completed smoke audit matches current plan and bridge')
    check(len(smoke['TIA_fixed_pages']) == 4 and all(len(row['arms']) == 8
              and row['common_navigation_request_id'] for row in smoke['TIA_fixed_pages']),
          'completed smoke supplies four actual TIA navigation/page controls')
    probe = verified_probe()
    check(plan['config']['judge'] == grading['judge'] == JUDGE and probe['passed'] == probe['total'] == 9,
          'standing judge request contract and historical quality probe')
    native_set_mismatches = sum(set(c['docmemo_candidate_pages']) != set(c['candidate_pages_by_level']['0']) for c in cases.values())
    native_rank_differences = sum(c['docmemo_candidate_pages'] != c['candidate_pages_by_level']['0'] for c in cases.values())
    check(native_set_mismatches == 0 and native_rank_differences == 30, 'native/C0 identical candidate sets with 30 rank differences')
    report_source = (ROOT / 'src/t029/report.py').read_text()
    check('The report requires every frozen job and score' in report_source
          and 'Status: PARTIAL' in report_source
          and 'Unsettled physical requests cannot be reported as complete' in report_source,
          'report refuses incomplete outcomes and unsettled cost snapshots')
    return dict(version='T029_independent_causal_design_review_v1', created_utc=datetime.now(timezone.utc).isoformat(),
        passed=not errors, passed_meaning='Frozen design/source/tool review and targeted CPU fixtures passed; no T029 effect, full-run fidelity, completion, or model ranking is validated.',
        plan_sha256=sha(plan_path), generation_freeze_sha256=sha(OUT / 'freeze.json'), grading_freeze_sha256=sha(OUT / 'grading_freeze.json'),
        source_sha256=sha(Path(__file__)), checked_source_sha256=checked_sources,
        report_source_sha256=sha(ROOT / 'src/t029/report.py'), completed_smoke_audit_sha256=sha(smoke_path),
        assertions=len(checks), failed_checks=errors, check_groups=dict(frozen_source_bindings=len(checked_sources),
            protected_old_artifacts=6, independently_constructed_contrasts=133, unique_GT_identities=len(exact),
            documents=len({c['input']['doc_id'] for c in cases.values()}), smoke_actual_cases=4, synthetic_bootstrap_draws=257),
        design=dict(cube_cells={k: len(v['cells']) for k, v in cubes.items()}, cube_anchor_terms={k: len(v['anchor_terms']) for k, v in cubes.items()},
            aliases={k: plan['cubes'][k]['cells'] for k in ('CNOQ', 'TIA')}, exact_coefficient_paths=identities,
            duplicate_question_case_groups=duplicate_groups, native_C0_rank_differences=native_rank_differences),
        no_current_effect_estimates_read=True, active_ledgers_read=False, current_results_or_scores_read=False,
        new_API_calls=0, new_generation_calls=0, new_judge_calls=0, frozen_files_modified=False,
        verified_interpretation=[
            '8 SCP/16 CNOQ/8 TIA cover complete declared binary cubes through 29 unique arms; aliases are reused outcomes, not additional independent observations.',
            'work-SD=S+C+SC at P0; work-DocMemo follows the exact signed CNOQ/native/cap path. Anchor terms are background-dependent finite differences, not uniquely allocated module shares.',
            'O0 includes take9 before PDF validity/unique filtering; O1 includes score-prior ranking/cap/physical order and preserves repeats. T/I/A consume that chosen sequence; geometry I must not repair page labels.',
            'S changes historical summary production resources. Effects of summary length, thinking, source extraction, and other internal production settings remain bundled.',
            'TIA identifies text/image/prompt settings only at C0N1O1 with common actual navigation. N includes static document-summary override; Q remains an input-construction bundle.',
            'GT normalization coerces valid list members to int and preserves order/repeats. All current GT lists are already canonical; 0504/0505 resolve to distinct exact keys.',
            'The bootstrap samples 135 document clusters with paired arms and divides resampled question sums by resampled question counts. It does not average document accuracies equally.',
            'Two primary pairs use 97.5% pointwise Bonferroni intervals for a nominal 95% family and Holm two-sided McNemar p. Other factor intervals are exploratory pointwise 95%.',
            'Old 628/664/644 and historical net 36/20 are fixed observations, not a denominator for proportionally allocating new effects or evidence that the contemporaneous ranking must recur.'
        ],
        limitations_and_report_requirements=[
            'This review does not read active generation/judge ledgers. In-flight requests are not classified as unknown or failed; whole-plan wire/result/score audits remain separate.',
            'gpt-6-luna is verified as the requested/frozen judge identifier with a historical 9/9 behavior probe. Wrapper checks the outgoing identifier and temperature; neither the probe nor response.model proves the third-party backend weights identity.',
            'Exact McNemar is the conventional unclustered discordance test; it assumes independent discordant question pairs and is not a document-cluster-adjusted exact p. Document dependence is addressed by the reported cluster-bootstrap intervals.',
            'Document bootstrap uncertainty is conditional on this realized set of model outputs/seeds and reused exact-answer judgments. It does not include new-seed generation or judge stochasticity.',
            'The 32 cross-GPU and 16 same-GPU repeat cohorts differ and use the same seed. They diagnose execution/GPU reproducibility descriptively; their flip-rate difference is not an isolated GPU effect or a new-seed variance estimate.',
            'Equal generation budgets and per-case GPU pairing do not imply equal actual token/page/GPU or historical preprocessing cost; report measured costs separately.',
            'report.render checks numerical completion and settled cost snapshots and now emits Status:PARTIAL pending causal/mechanism interpretation. Successful rendering alone is not final review completion. Fill the placeholders and require independent final audits before marking the research complete; the root changed this draft-status guard after the initial independent review without changing generation, grading, or statistics.',
            'A nonzero anchor term or positive fixed-benchmark contrast is not a background-invariant module benefit. A CI spanning 0 does not prove no effect. Do not call Q a new reading algorithm or assert cross-dataset superiority.'
        ], actual_bugs_demonstrated=[], uncertainty_not_mislabeled_as_bug=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT / 'independent_causal_review.json')
    args = parser.parse_args()
    result = review()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('passed', 'assertions', 'failed_checks', 'new_API_calls', 'active_ledgers_read')}, ensure_ascii=False))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
