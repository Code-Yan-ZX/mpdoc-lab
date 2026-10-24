"""Read-only final audit. Refuses incomplete generation, judgments, or analysis.

Run only after the frozen driver finishes:
  /home/yzx/doct/artifacts/envs/mpdoc/bin/python3.10 -m src.t032.audit_completed

No API client is imported and no files are written. Statistics are recomputed
with SciPy and an independent question bootstrap, valid here because every
confirmation question belongs to a different PDF.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
ARMS = ('A', 'I', 'G', 'J')
TOKEN_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    data = Path(path).read_bytes()
    need(not data or data.endswith(b'\n'), f'Incomplete JSONL: {path}')
    return [json.loads(s) for s in data.decode().splitlines() if s.strip()]


def wire(spec):
    need(sha(spec['path']) == spec['stored_sha256'], 'Stored wire hash differs')
    data = gzip.decompress(Path(spec['path']).read_bytes())
    need(hashlib.sha256(data).hexdigest() == spec['sha256'], 'Decoded wire hash differs')
    return data


def usage(value):
    need(isinstance(value, dict) and all(type(value.get(k)) is int and value[k] >= 0 for k in TOKEN_KEYS), 'Missing/incomplete token usage')
    need(value['total_tokens'] == value['prompt_tokens'] + value['completion_tokens'], 'Token usage sum differs')
    return value


def sum_usage(values):
    values = [usage(v) for v in values]
    return {k: sum(v[k] for v in values) for k in TOKEN_KEYS}


def indexed(entries, key):
    result = {}
    for row in entries:
        identity = key(row)
        need(identity not in result, f'Duplicate record: {identity}')
        result[identity] = row
    return result


def failure_type(result, trace):
    if result.get('final_truncated'):
        return 'length:accepted_terminal' if result['execution_status'] == 'success' else 'length:missing_terminal'
    if result['execution_status'] == 'success':
        return 'success'
    if trace.get('status_code') != 200:
        return f"http_{trace.get('status_code')}"
    extraction = result.get('final_extraction') or {}
    return f"terminal:{extraction.get('response_type')}:{extraction.get('reason')}"


def audit(directory):
    directory = Path(directory)
    plan = load(directory / 'plan.json')
    ph = sha(directory / 'plan.json')
    expected = {(c['sample_id'], a) for c in plan['cases'] for a in ARMS}
    # Count rows before parsing any score. This prevents accidental review of
    # intermediate judgments while the task is still being evaluated.
    complete = load(directory / 'generation_complete.json') if (directory / 'generation_complete.json').exists() else {}
    need(complete.get('completed') and complete.get('plan_sha256') == ph, 'Generation is not complete')
    score_path = directory / 'judgments.jsonl'
    score_data = score_path.read_bytes() if score_path.exists() else b''
    need(score_data.endswith(b'\n') and sum(bool(s.strip()) for s in score_data.splitlines()) == len(expected), 'Refuse partial judgments')
    need((directory / 'analysis_confirm.json').exists(), 'Final confirmation analysis is not yet available')
    report = load(directory / 'analysis_confirm.json')
    need(report['plan_sha256'] == ph and report['split'] == 'confirm', 'Analysis identity differs')
    for name in ('freeze.json', 'grading_freeze.json'):
        freeze = load(directory / name)
        need(freeze['plan_sha256'] == ph, f'Plan binding differs: {name}')
        for group in ('sources', 'resources'):
            for path, value in freeze.get(group, {}).items():
                path = Path(path)
                path = path if path.is_absolute() else ROOT / path
                need(sha(path) == (value.get('sha256') if isinstance(value, dict) else value), f'Frozen file changed: {path}')
    cases = indexed(plan['cases'], lambda r: r['sample_id'])
    results = indexed([r for a in ARMS for r in rows(directory / 'arms' / a / 'results.jsonl')], lambda r: (r['sample_id'], r['arm']))
    scores = indexed([json.loads(s) for s in score_data.decode().splitlines() if s.strip()], lambda r: (r['sample_id'], r['arm']))
    need(results.keys() == expected and scores.keys() == expected, 'Full four-arm denominator differs')
    traces = {}
    evaluator_hash = sha(ROOT / 'evaluation/evaluate_responses.py')
    for key, result in results.items():
        case, score = cases[key[0]], scores[key]
        need(result['plan_sha256'] == ph and score['plan_sha256'] == ph and result['input'] == case['input'], 'Result identity differs')
        need(score['generation_fingerprint'] == digest(dict(result=result, analysis_input=case['analysis_input'])), 'Judgment generation binding differs')
        need(type(score['score']) in (int, float) and score['score'] in (0, 1) and not score['unresolved_judge'], 'Refuse unresolved judgment')
        need(score['evaluator_sha256'] == evaluator_hash and score['judge_model'] == 'gpt-6-luna' and score['judge_max_tokens'] == 512 and score['judge_temperature'] == 0 and score['add_notanswerable'] is True, 'Judge contract differs')
        need(sha(result['trace_path']) == result['trace_sha256'], 'Trace hash differs')
        traces[key] = load(result['trace_path'])
        usage(result.get('usage'))
        failed = result['execution_status'] == 'failed'
        need(score['execution_failure'] == failed, 'Failure overlay differs')
        if failed:
            need(score['score'] == 0, 'Execution failure removed or not counted zero')
        else:
            raw = score['raw_result']
            decoded = json.loads(raw['explanation'])
            need(type(decoded['binary_correctness']) in (int, float) and decoded['binary_correctness'] == raw['score'] == score['score'], 'Raw binary judgment differs')
            need(raw['ground_truth'] == case['analysis_input']['answer'] and raw['predicted_answer'] == result['predicted_answer'] and raw['doc_id'] == case['input']['doc_id'] and raw['question'] == case['input']['question'], 'Judge input differs')
            need(tuple(raw['evidence_pages']) == tuple(case['analysis_input']['evidence_pages']), 'Evidence identity differs')
        if key[1] == 'A':
            need(result['request_sha256'] == case['source_request_sha256'], 'A is not the exact frozen baseline request')
        else:
            need(result['visual_tokens'] == case['visuals'][key[1]]['actual_visual_tokens'] <= case['budget_tokens'], 'Visual budget differs')
    confirm = [c for c in plan['cases'] if c['split'] == 'confirm']
    need(len(confirm) == len({c['input']['doc_id'] for c in confirm}) == 80, 'Confirmation is not 80 independent PDFs')
    need(Counter(c['group'] for c in confirm) == Counter(multi=40, single=20, NA=20), 'Confirmation strata differ')
    blocks = [('aggregate', confirm)] + [(group, [c for c in confirm if c['group'] == group]) for group in ('multi', 'single', 'NA')]
    primary_recomputed = {}
    for name, block in blocks:
        target = report['aggregate'] if name == 'aggregate' else report['strata'][name]
        ids = [c['sample_id'] for c in block]
        need(target['n'] == len(ids), 'Stratum denominator differs')
        for arm in ARMS:
            metric = target['arms'][arm]
            need(metric['n'] == len(ids) and metric['correct'] == sum(scores[s, arm]['score'] for s in ids), 'Arm score total differs')
            need(metric['execution_failures'] == sum(results[s, arm]['execution_status'] == 'failed' for s in ids), 'Failure denominator differs')
            need(metric['length_finishes'] == sum(results[s, arm]['final_truncated'] for s in ids), 'Truncation count differs')
            for k in TOKEN_KEYS:
                need(math.isclose(metric['mean_' + k], sum(results[s, arm]['usage'][k] for s in ids) / len(ids), abs_tol=1e-12), 'Arm logical usage mean differs')
            need(math.isclose(metric['mean_visual_tokens'], sum(results[s, arm]['visual_tokens'] for s in ids) / len(ids), abs_tol=1e-12), 'Arm visual cost mean differs')
        pvalues = {}
        for a, b in [('J', 'I'), ('J', 'G'), ('J', 'A'), ('I', 'A'), ('G', 'A')]:
            label = f'{a}-{b}'
            d = np.array([scores[s, a]['score'] - scores[s, b]['score'] for s in ids])
            wins, losses = int((d == 1).sum()), int((d == -1).sum())
            p = float(binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.
            rng = np.random.default_rng(20261024)
            ci = np.quantile(rng.choice(d, size=(10000, len(ids)), replace=True).mean(axis=1), [.025, .975])
            saved = target['contrasts'][label]
            need((saved['wins'], saved['losses'], saved['ties'], saved['net_correct']) == (wins, losses, len(ids)-wins-losses, wins-losses), 'Paired table differs')
            need(math.isclose(saved['mcnemar_exact_two_sided_p'], p, abs_tol=1e-12) and np.allclose(saved['document_cluster_bootstrap_ci95'], ci, rtol=0, atol=1e-12), 'Independent McNemar/bootstrap differs')
            pvalues[label] = p
            if name == 'aggregate' and label in ('J-I', 'J-G', 'J-A'):
                primary_recomputed[label] = dict(wins=wins, losses=losses, net=wins-losses, ci95=ci.tolist(), mcnemar_p=p)
        first, second = sorted(('J-I', 'J-G'), key=pvalues.get)
        adjusted = {first: min(1., 2*pvalues[first]), second: min(1., max(2*pvalues[first], pvalues[second]))}
        need(all(math.isclose(target['contrasts'][k]['holm_two_primary_adjusted_p'], v, abs_tol=1e-12) for k, v in adjusted.items()), 'Independent Holm differs')
    ledger = rows(directory / 'requests.jsonl')
    starts = indexed([r for r in ledger if r['event'] == 'start'], lambda r: r['request_id'])
    ends = indexed([r for r in ledger if r['event'] == 'end'], lambda r: r['request_id'])
    need(starts.keys() == ends.keys() and all(r['outcome'] == 'response_received' for r in ends.values()), 'QA physical ledger is unsettled')
    physical = indexed([r for r in results.values() if r['physical_request']], lambda r: r['request_id'])
    need(physical.keys() == starts.keys(), 'Physical result/ledger mapping differs')
    physical_usage = []
    for rid, event in ends.items():
        need(hashlib.sha256(wire(event['request_wire'])).hexdigest() == event['request_sha256'], 'Actual request hash differs')
        raw = json.loads(wire(event['response_wire']))
        need(raw['usage'] == physical[rid]['usage'], 'Actual response usage differs')
        need(math.isclose(event['seconds'], physical[rid]['physical_elapsed_seconds'], abs_tol=1e-9), 'Physical latency differs')
        physical_usage.append(raw['usage'])
    jobs = {f"{r['arm']}:{r['sample_id']}": r for r in results.values()}
    aliases = rows(directory / 'logical_aliases.jsonl') if (directory / 'logical_aliases.jsonl').exists() else []
    aliases_by_job = indexed(aliases, lambda r: r['job_id'])
    need(len(aliases) + len(starts) == len(expected), 'Alias/physical denominator differs')
    need(aliases_by_job.keys() == {job for job, r in jobs.items() if not r['physical_request']}, 'Alias jobs differ')
    for r in results.values():
        if not r['physical_request']:
            source = jobs[r['source_job_id']]
            need(source['physical_request'] and all(r[k] == source[k] for k in ('sample_id', 'request_id', 'request_sha256', 'predicted_answer', 'usage')), 'Alias source differs')
            need(r['physical_elapsed_seconds'] == 0, 'Alias charged physical latency')
    need(sum_usage(physical_usage) == report['qa_physical_usage_sums_all_splits'], 'Physical QA token sum differs')
    need(sum_usage([r['usage'] for r in results.values()]) == report['qa_logical_usage_sums_all_splits'], 'Logical QA token sum differs')
    need(math.isclose(sum(r['seconds'] for r in ends.values()), report['qa_physical_seconds_all_splits'], abs_tol=1e-6), 'Physical total latency differs')
    cal_starts, cal_ends = [], []
    for path in sorted(directory.glob('calibration*/*.requests.jsonl')):
        events = rows(path)
        ss = indexed([r for r in events if r['event'] == 'request_start'], lambda r: (r['id'], r['request_sha256']))
        ee = indexed([r for r in events if r['event'] == 'request_end'], lambda r: (r['id'], r['request_sha256']))
        need(ss.keys() == ee.keys(), 'Calibration physical ledger is unsettled')
        cal_starts.extend(ss.values()); cal_ends.extend(ee.values())
    need(sum_usage([r['usage'] for r in cal_ends]) == report['calibration_cost']['usage_sums'], 'Physical calibration token sum differs')
    need(report['physical_calls_all_splits']['qa_generation'] == len(starts) and report['physical_calls_all_splits']['calibration_generation'] == len(cal_starts), 'Physical call total differs')
    costs = {}
    for other in ('I', 'G', 'A'):
        entries = []
        for c in confirm:
            sid = c['sample_id']; delta = scores[sid, 'J']['score'] - scores[sid, other]['score']
            if delta:
                j, b = results[sid, 'J'], results[sid, other]
                entries.append(dict(sample_id=sid, group=c['group'], outcome='win' if delta > 0 else 'loss',
                                    visual_tokens_J=j['visual_tokens'], visual_tokens_other=b['visual_tokens'],
                                    prompt_tokens_J=j['usage']['prompt_tokens'], prompt_tokens_other=b['usage']['prompt_tokens'],
                                    completion_tokens_J=j['usage']['completion_tokens'], completion_tokens_other=b['usage']['completion_tokens'],
                                    total_tokens_J=j['usage']['total_tokens'], total_tokens_other=b['usage']['total_tokens']))
        costs[f'J-{other}'] = entries
    failures = {arm: dict(Counter(failure_type(results[c['sample_id'], arm], traces[c['sample_id'], arm]) for c in confirm)) for arm in ARMS}
    return dict(passed=True, read_only=True, auditor_sha256=sha(__file__), plan_sha256=ph, confirmation_cases=80, confirmation_PDFs=80,
                recomputed=primary_recomputed, failure_types_confirm=failures,
                source_page_counts=dict(Counter(len(c['pages_for_qa']) for c in confirm)),
                physical_QA_calls=len(starts), logical_QA_results=len(results), aliases=len(aliases), calibration_calls=len(cal_starts),
                physical_QA_usage=sum_usage(physical_usage), J_disagreement_costs=costs,
                numerical_continue_thresholds=dict(J_I_net_at_least_3=primary_recomputed['J-I']['net'] >= 3,
                                                   J_A_net_at_least_2=primary_recomputed['J-A']['net'] >= 2,
                                                   J_G_positive=primary_recomputed['J-G']['net'] > 0),
                remaining_interpretation='Review disagreement costs; equal visual caps do not establish equal compute or eliminate token exposure as an explanation.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=ROOT / 'research/results/T032')
    args = p.parse_args()
    print(json.dumps(audit(args.directory), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
