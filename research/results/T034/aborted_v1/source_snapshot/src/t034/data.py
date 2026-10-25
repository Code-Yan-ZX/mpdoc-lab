"""Freeze a small, historical-score-stratified T034 mechanism pilot on CPU.

Questions, identities and actual QA pages come from the frozen T029 baseline.
Only its score CSV is read for error/control stratification. Answers, predictions
and annotated evidence pages are never used by eligibility or materialization.
The selected model input is exposed separately from evaluation-only metadata.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T034'
IDENTITIES = Path('/home/yzx/doct/artifacts/T033/inventory_v1/identity_selected_pages.jsonl')
PRIOR_INDEX = Path('/home/yzx/doct/artifacts/T033/inventory_v1/prior_and_anomaly_source_indices.json')
BASELINE = ROOT / 'research/results/T029_r2/arms/r1/s1c0p0/results.jsonl'
SCORES = ROOT / 'research/results/T029_r2/judging_final/per_case_contributions.csv'
REGIONS = ROOT / 'research/results/T032/inventory_regions.json'
BASELINE_CONTRACT = ROOT / 'research/baselines/sd_docmemo_summary_v1.json'
T031_PLAN = ROOT / 'research/results/T031/plan.json'
CORE_DEV = ('mmlb-0120', 'mmlb-0214', 'mmlb-0547')
SEED = 20261025

# These rules are fixed before any T034 generation. They screen for a quantity
# plus multiple question-side scope cues; they do not certify a genuine misbind.
METRIC_PATTERN = (
    r'\b(?:percent(?:age)?|ratio|average|mean|accuracy|score|rate|increase|decrease|'
    r'revenue|income|expense|cost|profit|amount|growth|sales|ap50|fps|precision|'
    r'recall|f1|salary|liabilities|debt|cash|dividend|shares|session duration|capex|'
    r'EBITDA|margin|voltage|power|frequency|capacity|hours|duration|tweets|likes|'
    r'dislikes|satellites|profiles|InMails|QA pairs|entities)\b|%')
CONDITION_PATTERN = r'\b(?:among|for|with|without|when|who|whose|under|over|between|than|compared|in|on|at|from|to|during|of)\b'
NUMERIC_PATTERN = r'\b(?:FY\s*)?\d+(?:[.,:/-]\d+)*(?:%|[A-Za-z]+)?\b'
METRIC_RE = re.compile(METRIC_PATTERN, re.I)
CONDITION_RE = re.compile(CONDITION_PATTERN, re.I)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def save_new(path, value):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Refusing to change an existing freeze: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def question_cues(question):
    return dict(metrics=[m.group() for m in METRIC_RE.finditer(question)],
                conditions=[m.group() for m in CONDITION_RE.finditer(question)],
                numeric_literals=re.findall(NUMERIC_PATTERN, question, re.I))


def population(cases):
    return dict(cases=len(cases), physical_pdfs=len({c['pdf_sha256'] for c in cases}),
                historical_scores=dict(Counter(str(c['historical_score']) for c in cases)),
                groups=dict(Counter(c['group'] for c in cases)),
                group_by_score=dict(Counter(f"{c['historical_score']}:{c['group']}" for c in cases)))


def inventory():
    contract = json.loads(BASELINE_CONTRACT.read_text())
    assets = {a['path']: a['sha256'] for a in contract['assets']}
    for path in (BASELINE, SCORES):
        if sha(path) != assets[str(path.relative_to(ROOT))]:
            raise ValueError(f'Baseline asset hash changed: {path}')
    if sha(IDENTITIES) != '5edeb000e6417049d464ee19f85fd9a76264786fdb0dea57443f1e1ffeb9f30d':
        raise ValueError('Frozen T033 identity projection changed')
    if sha(PRIOR_INDEX) != '9a8ad0c93c6d4099e1155ab1825c001a23c109fbae39cacb1cb7789ae0c9305b':
        raise ValueError('Frozen T033 prior/anomaly projection changed')
    identities = list(rows(IDENTITIES))
    index = {r['sample_id']: r for r in identities}
    with SCORES.open() as stream:
        scores = {r['sample_id']: int(float(r['score:s1c0p0'])) for r in csv.DictReader(stream)}
    if set(scores) != set(index) or len(index) != 1091:
        raise ValueError('Expected exactly 1091 frozen baseline identities/scores')
    region_inventory = json.loads(REGIONS.read_text())
    stats = {r['sample_id']: dict(trigger=r.get('trigger', False), region_stats=r['region_stats'])
             for r in region_inventory['cases']}
    prior = json.loads(PRIOR_INDEX.read_text())
    prior31_ids = json.loads(T031_PLAN.read_text())['cases']
    prior31_sha = {index[sid]['pdf_sha256'] for sid in prior31_ids}
    anomaly_ids = {r['sample_id'] for r in prior['anomalies']}
    if len(anomaly_ids) != 19:
        raise ValueError('Expected 19 known anomalous sample identities')
    excluded = Counter()
    eligible = []
    layout_eligible = []
    for r in identities:
        sid = r['sample_id']
        reason = None
        if r['known_pdf_identity_anomaly'] or r['known_anomaly_pdf_sha']:
            reason = 'known_pdf_identity_anomaly_entire_pdf'
        elif r['group'] == 'unannotated':
            reason = 'unannotated'
        elif not r['selected_pages']:
            reason = 'no_actual_qa_pages'
        elif len(r['selected_pages']) > 8:
            reason = 'more_than_8_actual_qa_pages'
        elif sid not in stats:
            reason = 'no_valid_nonrotated_cached_layout'
        elif not stats[sid]['trigger']:
            reason = 'no_nontrivial_table_or_figure_group'
        if reason:
            excluded[reason] += 1
            continue
        cues = question_cues(r['question'])
        c = dict(sample_id=sid, dataset_index=r['dataset_index'], group=r['group'],
                 input=dict(doc_id=r['doc_id'], question=r['question']),
                 pages_for_qa=r['selected_pages'], pdf_path=r['pdf_path'],
                 pdf_sha256=r['pdf_sha256'], region_cache_path=r['region_cache_path'],
                 region_stats=stats[sid]['region_stats'], question_cues=cues,
                 prior_T030_pdf=r['prior_T030_pdf'], prior_T031_pdf=r['pdf_sha256'] in prior31_sha,
                 prior_T032_pdf=r['prior_T032_pdf'], historical_score=scores[sid])
        layout_eligible.append(c)
        if not cues['metrics'] or len(cues['conditions']) < 2:
            excluded['question_missing_metric_or_two_scope_cues'] += 1
            continue
        eligible.append(c)
    confirm_pool = [r for r in eligible if not r['prior_T030_pdf'] and not r['prior_T031_pdf']]
    source_paths = dict(baseline_contract=BASELINE_CONTRACT, identities=IDENTITIES,
                        prior_index=PRIOR_INDEX, baseline=BASELINE, scores=SCORES,
                        region_inventory=REGIONS, T031_plan=T031_PLAN,
                        inventory_code=Path(__file__).resolve())
    return dict(experiment='T034', schema_version=1,
                baseline=dict(experiment='T029', arm='s1c0p0', replica=1,
                              id='sd_docmemo_summary_v1'),
                source_files={k: dict(path=str(v), sha256=sha(v)) for k, v in source_paths.items()},
                rule=dict(metric_pattern=METRIC_PATTERN, condition_pattern=CONDITION_PATTERN,
                          min_scope_cue_occurrences=2, max_actual_qa_pages=8,
                          requires_nontrivial_table_or_figure_group=True,
                          score_used_only_for_stratification=True,
                          answers_predictions_or_annotated_evidence_used=False),
                exclusions=dict(excluded), layout_eligible=population(layout_eligible),
                multi_condition_eligible=population(eligible),
                confirmation_pool=population(confirm_pool),
                confirmation_pool_without_T032=population([r for r in confirm_pool if not r['prior_T032_pdf']]),
                prior_T030_T031_physical_pdf_sha256=sorted({r['pdf_sha256'] for r in eligible
                                                         if r['prior_T030_pdf'] or r['prior_T031_pdf']}),
                interpretation=['Question-side static cues indicate eligibility, not certified binding errors.',
                                'Historical score zero is not a certified source-binding error.',
                                'T032-exposed PDFs are allowed and disclosed; this is an internal mechanism pilot.',
                                'Use PDF-cluster paired statistics; this is not a population-accuracy sample.'],
                cases=eligible)


def choose(pool, quotas, seed, initial=(), max_per_pdf=2, prefer_unexposed=True):
    selected = list(initial)
    by_pdf = Counter(c['pdf_sha256'] for c in selected)
    by_score = Counter(c['historical_score'] for c in selected)
    rank = lambda c: digest(dict(seed=seed, sample_id=c['sample_id']))
    # Round-robin strata avoid giving one stratum first claim on a shared PDF.
    while any(by_score[score] < n for score, n in quotas.items()):
        progress = False
        for score, target in quotas.items():
            if by_score[score] >= target:
                continue
            available = [c for c in pool if c['historical_score'] == score
                         and c not in selected and by_pdf[c['pdf_sha256']] < max_per_pdf]
            if not available:
                raise ValueError(f'Cannot fill historical-score quota {score}:{target}')
            c = min(available, key=lambda c: (int(c['prior_T032_pdf']) if prefer_unexposed else 0,
                                            by_pdf[c['pdf_sha256']], rank(c)))
            selected.append(c)
            by_pdf[c['pdf_sha256']] += 1
            by_score[score] += 1
            progress = True
        if not progress:
            raise ValueError('Unable to fill selection')
    return selected


def model_case(case):
    """The explicit allowlist supplied to generation, with no stratification data."""
    keys = ('sample_id', 'dataset_index', 'group', 'input', 'pages_for_qa', 'pdf_path',
            'pdf_sha256', 'region_cache_path', 'region_cache_sha256', 'source_trace_path',
            'source_trace_sha256', 'seed')
    return {key: case[key] for key in keys if key in case}


def prepare(output=OUT, seed=SEED):
    output = Path(output)
    report = inventory()
    pool = report['cases']
    by_id = {c['sample_id']: c for c in pool}
    core = [by_id[sid] for sid in CORE_DEV]
    if any(c['historical_score'] != 0 for c in core):
        raise ValueError('Core historical error identity changed')
    # Previously exposed PDFs provide development cases and are entirely barred
    # from confirmation. This keeps all confirmation cases new to T030/T031.
    dev_pool = [c for c in pool if c['prior_T030_pdf'] or c['prior_T031_pdf']]
    dev = choose(dev_pool, {0: 4, 1: 4}, seed, core, max_per_pdf=2,
                 prefer_unexposed=False)
    dev_pdfs = {c['pdf_sha256'] for c in dev}
    confirm_pool = [c for c in pool if not c['prior_T030_pdf'] and not c['prior_T031_pdf']
                    and c['pdf_sha256'] not in dev_pdfs]
    confirm = choose(confirm_pool, {0: 24, 1: 24}, seed, max_per_pdf=2)
    baseline_meta = {}
    for r in rows(BASELINE):
        # Deliberate projection: no old answer is available to the new method.
        baseline_meta[r['sample_id']] = dict(source_trace_path=r['trace_path'],
                                            source_trace_sha256=r['trace_sha256'], seed=r['seed'])
    selected = []
    for split, cases in (('dev', dev), ('confirm', confirm)):
        for c in cases:
            case = {k: v for k, v in c.items() if k not in ('historical_score', 'prior_T030_pdf',
                                                          'prior_T031_pdf', 'prior_T032_pdf')}
            case.update(split=split, **baseline_meta[c['sample_id']])
            cache_path = Path(case['region_cache_path'])
            cache = json.loads(cache_path.read_text())
            if (cache['pdf_sha256'] != case['pdf_sha256']
                    or {p['page'] for p in cache['pages']} != set(case['pages_for_qa'])
                    or any(p.get('rotation', 0) for p in cache['pages'])):
                raise ValueError(f'Cache identity, pages, or rotation mismatch: {case["sample_id"]}')
            if any(r['page'] not in case['pages_for_qa'] for r in cache['regions']):
                raise ValueError('Candidate source outside actual QA pages')
            case['region_cache_sha256'] = sha(cache_path)
            if sha(case['source_trace_path']) != case['source_trace_sha256']:
                raise ValueError('Frozen source trace changed')
            case['evaluation_only'] = dict(historical_score=c['historical_score'],
                                           historical_score_source='T029:s1c0p0:r1',
                                           prior_T030_pdf=c['prior_T030_pdf'],
                                           prior_T031_pdf=c['prior_T031_pdf'],
                                           prior_T032_pdf=c['prior_T032_pdf'],
                                           genuine_binding_error='unassessed')
            selected.append(case)
    dev_sha = {c['pdf_sha256'] for c in selected if c['split'] == 'dev'}
    conf_sha = {c['pdf_sha256'] for c in selected if c['split'] == 'confirm'}
    if dev_sha & conf_sha or len(selected) != 56:
        raise ValueError('Development/confirmation PDF isolation or count failed')
    counts = {}
    for split in ('dev', 'confirm'):
        cs = [c for c in selected if c['split'] == split]
        counts[split] = dict(cases=len(cs), physical_pdfs=len({c['pdf_sha256'] for c in cs}),
                            historical_scores=dict(Counter(str(c['evaluation_only']['historical_score']) for c in cs)),
                            groups=dict(Counter(c['group'] for c in cs)),
                            prior_T032_cases=sum(c['evaluation_only']['prior_T032_pdf'] for c in cs),
                            prior_T032_physical_pdfs=len({c['pdf_sha256'] for c in cs if c['evaluation_only']['prior_T032_pdf']}),
                            max_cases_per_pdf=max(Counter(c['pdf_sha256'] for c in cs).values()))
    selection = dict(experiment='T034', schema_version=1, selection_seed=seed,
                     status='FROZEN_INTERNAL_MECHANISM_PILOT_NOT_POPULATION_GENERALIZATION',
                     requested_historical_score_quotas=dict(dev={'0': 4, '1': 4}, confirm={'0': 24, '1': 24}),
                     selection_policy='Round-robin old-score strata; prefer T032-unexposed PDFs, then fewer cases per PDF, then seeded SHA256 rank; maximum 2 cases/PDF.',
                     core_dev_sample_ids=list(CORE_DEV), counts=counts,
                     dev_confirm_pdf_overlap=0,
                     confirmation_T030_T031_pdf_overlap=sum(c['evaluation_only']['prior_T030_pdf'] or c['evaluation_only']['prior_T031_pdf']
                                                          for c in selected if c['split'] == 'confirm'),
                     algorithm_input_allowlist=list(model_case(selected[0])),
                     limitations=report['interpretation'],
                     inventory_sha256=digest(report), cases=selected)
    save_new(output / 'inventory.json', report)
    save_new(output / 'selection.json', selection)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    result = prepare(args.output, args.seed)
    print(json.dumps(dict(status=result['status'], counts=result['counts']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
