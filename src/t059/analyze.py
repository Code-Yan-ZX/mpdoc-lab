"""T059 offline closeout. No scores are reported until every formal case settles.

Run: python3 -m src.t059.analyze
The standing evaluation labels are inputs; this program never judges answers.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T059'
OLD = ROOT / 'research/results/T057'
PUBLIC = Path('/home/yzx/doct/artifacts/T057/public_cases.jsonl')
ARMS = ('A', 'B', 'C', 'D')
NEW = ('B', 'C', 'D')
BOOT_SEED = 20261111
BOOT_DRAWS = 20000
EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'


def rows(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def index(items, key):
    out = {}
    for item in items:
        k = key(item)
        if k in out:
            raise ValueError(f'duplicate identity {k!r}')
        out[k] = item
    return out


def read_cost(events):
    """Known totals or null; partial usage is explicitly labelled, never imputed."""
    starts = [a for a, _ in events]
    ends = [b for _, b in events]
    result = {'physical_requests': len(starts)}
    for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        vals = [(e.get('usage') or {}).get(field) for e in ends]
        valid = [v for v in vals if type(v) is int and v >= 0]
        result[field] = sum(valid) if len(valid) == len(vals) else None
        result[field + '_known_subtotal'] = sum(valid)
        result[field + '_unknown_requests'] = len(vals) - len(valid)
    vals = [e.get('seconds') for e in ends]
    valid = [v for v in vals if type(v) in (int, float) and v >= 0]
    result['http_seconds'] = sum(valid) if len(valid) == len(vals) else None
    result['http_seconds_known_subtotal'] = sum(valid)
    pixel_values = []
    for s in starts:
        images = s.get('images')
        if not isinstance(images, list):
            pixel_values.append(None)
        elif all(type(x.get('pixels')) is int and x['pixels'] >= 0 for x in images):
            pixel_values.append(sum(x['pixels'] for x in images))
        else:
            pixel_values.append(None)
    result['image_pixels'] = sum(pixel_values) if all(x is not None for x in pixel_values) else None
    result['image_instances'] = sum(len(x['images']) for x in starts) if all(isinstance(x.get('images'), list) for x in starts) else None
    return result


def ledger(path):
    events = rows(path)
    starts, ends = {}, {}
    for e in events:
        if e.get('event') not in ('start', 'end') or 'request_id' not in e:
            raise ValueError(f'invalid journal event in {path}')
        target = starts if e['event'] == 'start' else ends
        rid = e['request_id']
        if rid in target:
            raise ValueError(f'duplicate journal event {rid}')
        target[rid] = e
    issues = []
    for rid in set(starts) | set(ends):
        if rid not in starts or rid not in ends:
            issues.append(f'unpaired request {rid}')
        elif ends[rid].get('outcome') != 'received':
            issues.append(f'unknown outcome {rid}')
        elif any(starts[rid].get(k) != ends[rid].get(k) for k in ('plan_sha256', 'sample_id', 'arm', 'stage')
                 if k in starts[rid] or k in ends[rid]):
            issues.append(f'request identity changed {rid}')
    return [(starts[r], ends[r]) for r in starts if r in ends], issues


def cost_old(formal):
    sid_set = {r['sample_id'] for r in formal}
    pairs, issues = ledger(OLD / 'generation_requests.jsonl')
    if issues:
        return {'status': 'unknown', 'issues': issues}
    selected = [(a, b) for a, b in pairs if a.get('arm') == 'L' and a.get('sample_id') in sid_set]
    out = {}
    for key, terms in [('navigator_and_sampler', ('/PageNavigator/', '/AnswerSampler/')),
                       ('old_adjudicator', ('/Adjudicator/',)),
                       ('old_complete_doclens', ('/PageNavigator/', '/AnswerSampler/', '/Adjudicator/'))]:
        subset = [(a, b) for a, b in selected if any(t in a.get('stage', '') for t in terms)]
        out[key] = read_cost(subset)
        # Older journal did not record image dimensions in every event.
    return out


def comparison(records, lhs, rhs):
    delta = np.array([r['scores'][lhs] - r['scores'][rhs] for r in records], dtype=int)
    rng = np.random.default_rng(BOOT_SEED)
    boot = delta[rng.integers(0, len(delta), (BOOT_DRAWS, len(delta)))].mean(axis=1) * 100
    wins = [r['sample_id'] for r, d in zip(records, delta) if d == 1]
    losses = [r['sample_id'] for r, d in zip(records, delta) if d == -1]
    return {'n': len(delta), 'wins': wins, 'losses': losses, 'ties': int((delta == 0).sum()),
            'net_correct': len(wins) - len(losses), 'delta_percentage_points': float(delta.mean() * 100),
            'pdf_paired_bootstrap_95ci_pp': np.quantile(boot, [.025, .975]).tolist()}


def write_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    tmp.replace(path)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = rows(PUBLIC)
    formal = [r for r in cases if r.get('split') == 'formal']
    interface = [r for r in cases if r.get('split') == 'interface']
    if (len(formal), len(interface), len({r['pdf_sha256'] for r in formal})) != (24, 2, 24):
        raise ValueError('Unexpected fixed cohort')
    if {r['pdf_sha256'] for r in formal} & {r['pdf_sha256'] for r in interface}:
        raise ValueError('Interface and formal PDF overlap')
    public = index(cases, lambda r: r['sample_id'])
    old_results = index(rows(OLD / 'arms/L/results.jsonl'), lambda r: r['sample_id'])
    old_labels = index((r for r in rows(OLD / 'judgments.jsonl') if r.get('arm') == 'L'), lambda r: r['sample_id'])
    new_results = index(rows(OUT / 'results.jsonl'), lambda r: (r.get('arm'), r.get('sample_id')))
    new_labels = index(rows(OUT / 'judgments.jsonl'), lambda r: (r.get('arm'), r.get('sample_id')))
    requests, journal_issues = ledger(OUT / 'generation_requests.jsonl')
    judge_events, judge_issues = ledger(OUT / 'judge_requests.jsonl')
    judge_issues += [f'non-200 judge response {s["request_id"]}' for s, e in judge_events
                     if e.get('status_code') != 200]
    req_idx = index(requests, lambda pair: (pair[0].get('arm'), pair[0].get('sample_id'), pair[0].get('stage')))
    issues = list(journal_issues) + list(judge_issues)
    plan_path = OUT / 'plan.json'
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest() if plan_path.is_file() else None
    if plan_sha is None:
        issues.append('missing frozen T059 plan')
    else:
        for start, end in requests + judge_events:
            if start.get('plan_sha256') != plan_sha or end.get('plan_sha256') != plan_sha:
                issues.append(f'foreign plan in request {start.get("request_id")}')
    for arm, sid in set(new_results) | set(new_labels):
        if arm not in NEW or sid not in public:
            issues.append(f'unexpected new data identity {arm}/{sid}')
    progress = {a: {'formal_results': 0, 'formal_settled_labels': 0} for a in ARMS}
    for c in formal:
        sid = c['sample_id']
        for arm in ARMS:
            r = old_results.get(sid) if arm == 'A' else new_results.get((arm, sid))
            j = old_labels.get(sid) if arm == 'A' else new_labels.get((arm, sid))
            if r is None:
                issues.append(f'{arm}/{sid}: missing result')
                continue
            progress[arm]['formal_results'] += 1
            if r.get('split') != 'formal' or (arm != 'A' and r.get('pdf_sha256') != c['pdf_sha256']):
                issues.append(f'{arm}/{sid}: result identity mismatch')
            if arm == 'A' and r.get('input') != c['input']:
                issues.append(f'{arm}/{sid}: historical input mismatch')
            if arm != 'A':
                if r.get('plan_sha256') != plan_sha:
                    issues.append(f'{arm}/{sid}: foreign generation plan')
                if r.get('outcome_known') is not True or r.get('execution_status') not in ('success', 'failed'):
                    issues.append(f'{arm}/{sid}: generation outcome unknown')
                elif r.get('known_execution_failure') is not (r.get('execution_status') == 'failed'):
                    issues.append(f'{arm}/{sid}: inconsistent known failure state')
                for stage in (('final',) if arm == 'B' else ('plan', 'final')):
                    event = req_idx.get((arm, sid, stage))
                    if not event:
                        issues.append(f'{arm}/{sid}: missing {stage} request')
                    elif event[1].get('outcome') != 'received':
                        issues.append(f'{arm}/{sid}: unknown {stage} request')
                    elif stage == 'final' and r.get('final_request_id') != event[0].get('request_id'):
                        issues.append(f'{arm}/{sid}: wrong final request')
            if j is None:
                issues.append(f'{arm}/{sid}: missing label')
                continue
            contract = j.get('contract') or {}
            settled = (j.get('unresolved_judge') is False and type(j.get('score')) is int
                       and j['score'] in (0, 1) and j.get('split') == 'formal'
                       and contract.get('model') == 'gpt-6-luna' and contract.get('add_notanswerable') is True
                       and contract.get('evaluator_sha256') == EVALUATOR_SHA)
            if arm != 'A':
                settled = (settled and j.get('generation_sha256') == digest(r)
                           and j.get('pdf_sha256') == c['pdf_sha256'] and j.get('plan_sha256') == plan_sha)
                if r.get('execution_status') == 'failed':
                    settled = settled and j.get('execution_failure') is True and j.get('score') == 0
                elif r.get('execution_status') == 'success':
                    settled = settled and j.get('execution_failure') is False
            if settled:
                progress[arm]['formal_settled_labels'] += 1
            else:
                issues.append(f'{arm}/{sid}: unresolved or mismatched standing label')
    if issues:
        incomplete = {'experiment': 'T059', 'status': 'INCOMPLETE', 'formal_effects_reported': False,
                      'progress': progress, 'issues': issues, 'interface_cases': len(interface)}
        write_json(OUT / 'summary.json', incomplete)
        write_json(OUT / 'paired.json', {'experiment': 'T059', 'status': 'INCOMPLETE', 'cases': []})
        (OUT / 'formal.csv').write_text('sample_id,pdf_sha256\n')
        print(json.dumps(incomplete, ensure_ascii=False))
        return False

    paired = []
    for c in formal:
        sid = c['sample_id']
        results = {'A': old_results[sid], **{a: new_results[(a, sid)] for a in NEW}}
        labels = {'A': old_labels[sid], **{a: new_labels[(a, sid)] for a in NEW}}
        statuses = {}
        for a in NEW:
            statuses[a] = {stage: {'outcome': req_idx[(a, sid, stage)][1].get('outcome'),
                                  'http_status': req_idx[(a, sid, stage)][1].get('status_code'),
                                  'finish_reasons': req_idx[(a, sid, stage)][1].get('finish_reasons')}
                           for stage in (('final',) if a == 'B' else ('plan', 'final'))}
        paired.append({'sample_id': sid, 'split': 'formal', 'pdf_sha256': c['pdf_sha256'],
                       'predictions': {a: results[a].get('predicted_answer') for a in ARMS},
                       'pages': {'A': results['A'].get('candidate_pages'),
                                 **{a: results[a].get('source_pages') for a in NEW}},
                       'scores': {a: labels[a]['score'] for a in ARMS},
                       'execution_status': {a: results[a].get('execution_status') for a in ARMS},
                       'two_step_status': statuses,
                       'selection': {a: results[a].get('selection') for a in NEW}})
    comparisons = {f'{l}-{r}': comparison(paired, l, r)
                   for l, r in [('C', 'B'), ('D', 'C'), ('D', 'B'), ('D', 'A'), ('C', 'A')]}
    correct = {a: sum(r['scores'][a] for r in paired) for a in ARMS}
    signal = comparisons['D-C']['net_correct'] >= 2 and correct['D'] >= correct['B'] and correct['D'] >= correct['A']
    costs = {a: read_cost([(s, e) for s, e in requests if s.get('split') == 'formal' and s.get('arm') == a]) for a in NEW}
    interface_records = []
    for c in interface:
        sid = c['sample_id']
        r = {'A': old_results.get(sid), **{a: new_results.get((a, sid)) for a in NEW}}
        j = {'A': old_labels.get(sid), **{a: new_labels.get((a, sid)) for a in NEW}}
        interface_records.append({'sample_id': sid, 'pdf_sha256': c['pdf_sha256'],
                                  'execution_status': {a: r[a].get('execution_status') if r[a] else None for a in ARMS},
                                  'settled_score': {a: j[a].get('score') if j[a] and j[a].get('unresolved_judge') is False else None for a in ARMS}})
    summary = {'experiment': 'T059', 'status': 'COMPLETE', 'plan_sha256': plan_sha, 'n_formal': 24, 'interface_excluded': 2,
               'formal_correct': correct, 'formal_accuracy': {a: n / 24 for a, n in correct.items()},
               'comparisons': comparisons, 'bootstrap': {'draws': BOOT_DRAWS, 'seed': BOOT_SEED,
                   'unit': 'physical PDF', 'paired': True},
               'investment_signal': signal, 'investment_gate': 'D-C net >= 2; D >= B; D >= A; all formal outcomes settled',
               'gate_interpretation': 'Exploratory decision signal only; if not met stop this implementation, not the entire research direction.',
               'historically_exposed_development_cohort': True, 'independent_confirmation': False, 'sota_claim': False,
               'cost': {'new_generation_formal': costs, 'inherited_t057_formal': cost_old(formal),
                        'note': 'Inherited navigation and candidate sampling are shared prerequisites, not free; add them to each new arm. A is the historical full DocLens execution. New arms have different visual inputs; D-B is not equal-visual-budget.'},
               'interface': {'cases': interface_records, 'selection_based_on_correctness': False}}
    write_json(OUT / 'summary.json', summary)
    write_json(OUT / 'paired.json', {'experiment': 'T059', 'status': 'COMPLETE', 'cases': paired})
    with (OUT / 'formal.csv').open('w', newline='') as stream:
        fields = (['sample_id', 'pdf_sha256'] + [f'{a}_{field}' for a in ARMS for field in ('prediction', 'pages', 'score', 'execution_status')]
                  + [f'{a}_two_step_status' for a in NEW])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in paired:
            row = {'sample_id': r['sample_id'], 'pdf_sha256': r['pdf_sha256']}
            for a in ARMS:
                for suffix, key in [('prediction', 'predictions'), ('pages', 'pages'), ('score', 'scores'), ('execution_status', 'execution_status')]:
                    row[f'{a}_{suffix}'] = json.dumps(r[key][a], ensure_ascii=False)
            for a in NEW:
                row[f'{a}_two_step_status'] = json.dumps(r['two_step_status'][a], ensure_ascii=False)
            writer.writerow(row)
    print(json.dumps(summary, ensure_ascii=False))
    return True


if __name__ == '__main__':
    run()
