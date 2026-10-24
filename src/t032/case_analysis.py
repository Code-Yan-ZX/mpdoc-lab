"""Read-only case decomposition after complete, audited T032 judgment.

No API or new scoring. Default output is stdout. --output creates a new file
exclusively and refuses to overwrite any existing path.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ('A', 'I', 'G', 'J')
PAIRS = ('I', 'G', 'A')
EXECUTION_PAIRS = ('both_execution_success', 'J_success_other_failed', 'J_failed_other_success', 'both_failed')


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def counted_jsonl(path):
    path = Path(path)
    data = path.read_bytes() if path.exists() else b''
    need(not data or data.endswith(b'\n'), f'Incomplete JSONL: {path}')
    return data, sum(bool(line.strip()) for line in data.splitlines())


def parse_jsonl(data):
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def indexed(rows, key):
    found = {}
    for row in rows:
        identity = key(row)
        need(identity not in found, f'Duplicate input identity: {identity}')
        found[identity] = row
    return found


def completed_inputs(directory):
    """Check every completion gate before parsing any standing score."""
    directory = Path(directory)
    plan_path = directory / 'plan.json'
    plan, ph = load(plan_path), sha(plan_path)
    expected = {(c['sample_id'], arm) for c in plan['cases'] for arm in ARMS}
    need(len(expected) == 352, 'Expected the fixed 352 logical-result plan')
    generation_path = directory / 'generation_complete.json'
    generation = load(generation_path) if generation_path.exists() else {}
    need(generation.get('completed') is True and generation.get('plan_sha256') == ph and generation.get('results') == 352, 'Generation is incomplete')
    analysis_path, audit_path = directory / 'analysis_confirm.json', directory / 'audit_completed.json'
    need(analysis_path.exists(), 'Confirmation analysis is not complete')
    analysis = load(analysis_path)
    need(analysis.get('plan_sha256') == ph and analysis.get('split') == 'confirm', 'Confirmation analysis identity differs')
    need(audit_path.exists(), 'Formal audit_completed.json is missing')
    audit = load(audit_path)
    need(audit.get('passed') is True and audit.get('plan_sha256') == ph, 'Formal completed audit has not passed')
    score_path = directory / 'judgments.jsonl'
    score_data, n_scores = counted_jsonl(score_path)
    need(n_scores == 352, 'Refuse incomplete standing judgments')
    result_data, result_paths = [], []
    for arm in ARMS:
        path = directory / 'arms' / arm / 'results.jsonl'
        data, count = counted_jsonl(path)
        need(count == len(plan['cases']), f'Incomplete result arm: {arm}')
        result_paths.append(path)
        result_data.append(data)
    # All guards have passed. It is now permissible to inspect final labels.
    results = indexed([row for data in result_data for row in parse_jsonl(data)], lambda r: (r['sample_id'], r['arm']))
    scores = indexed(parse_jsonl(score_data), lambda r: (r['sample_id'], r['arm']))
    need(results.keys() == scores.keys() == expected, 'Full logical denominator differs')
    cases = indexed(plan['cases'], lambda r: r['sample_id'])
    for key in expected:
        result, score, case = results[key], scores[key], cases[key[0]]
        need(result['plan_sha256'] == score['plan_sha256'] == ph and result['input'] == case['input'], 'Case/plan binding differs')
        need(score['generation_fingerprint'] == digest(dict(result=result, analysis_input=case['analysis_input'])), 'Standing judgment generation binding differs')
        need(type(score['score']) in (int, float) and score['score'] in (0, 1) and not score['unresolved_judge'], 'Standing judgment is unresolved')
        need(result['execution_status'] in ('success', 'failed'), 'Unknown execution status')
        failed = result['execution_status'] == 'failed'
        need(score['execution_failure'] == failed and (not failed or score['score'] == 0), 'Failure-zero overlay differs')
        if not failed:
            raw = score['raw_result']
            need(raw['score'] == score['score'] and raw['predicted_answer'] == result['predicted_answer'] and raw['ground_truth'] == case['analysis_input']['answer'], 'Standing label identity differs')
    paths = [plan_path, generation_path, score_path, analysis_path, audit_path, *result_paths]
    bindings = {str(path.resolve()): sha(path) for path in paths}
    return plan, ph, results, scores, analysis, audit, bindings


def execution_pair(j, other):
    js, bs = j['execution_status'] == 'success', other['execution_status'] == 'success'
    return 'both_execution_success' if js and bs else 'J_success_other_failed' if js else 'J_failed_other_success' if bs else 'both_failed'


def arm_cost(case, result, arm):
    usage = result.get('usage')
    need(isinstance(usage, dict) and all(type(usage.get(k)) is int for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')), 'Missing actual usage')
    need(usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'], 'Usage total differs')
    images = case['visuals'][arm]['images']
    return dict(prompt_tokens=usage['prompt_tokens'], visual_tokens=result['visual_tokens'], images=len(images),
                completion_tokens=usage['completion_tokens'], total_tokens=usage['total_tokens'],
                crops=sum(image.get('kind') == 'crop' for image in images), physical_request=result['physical_request'],
                source_job_id=result['source_job_id'])


def group_catalog(visual):
    need('group_diagnostics' in visual, 'Missing frozen region-group diagnostics')
    catalog = {}
    for group in visual['group_diagnostics']:
        members = group['members']
        need(group['id'] not in catalog and len(set(members)) == len(members), 'Invalid group identity or repeated member')
        if len(members) >= 2:
            catalog[group['id']] = dict(members=sorted(members), relation=group['relation'])
    return catalog


def complete_cropped_groups(visual, catalog):
    cropped = {image['region_id'] for image in visual['images'] if image.get('kind') == 'crop'}
    completed = {gid for gid, group in catalog.items() if set(group['members']) <= cropped}
    declared = {g['id']: g for g in visual['group_diagnostics']}
    need(all(declared[gid]['all_members_cropped'] == (gid in completed) for gid in catalog), 'Stored and reconstructed group completion differ')
    return completed, cropped


def group_change(case, other):
    catalog = group_catalog(case['visuals']['J'])
    j, j_regions = complete_cropped_groups(case['visuals']['J'], catalog)
    if other == 'A':
        return dict(available=False, scope='nontrivial_group_detail_crops', reason='A is a full-page reference without a region-crop group scheme; its lack of crops is not missing evidence.',
                    J_complete_group_ids=sorted(j), J_cropped_region_ids=sorted(j_regions),
                    other_complete_group_ids=None, J_gained_group_ids=None, J_lost_group_ids=None)
    other_catalog = group_catalog(case['visuals'][other])
    need(catalog == other_catalog, 'Arms do not share the same nontrivial group catalog')
    b, b_regions = complete_cropped_groups(case['visuals'][other], catalog)
    gained, lost = sorted(j-b), sorted(b-j)
    return dict(available=True, scope='nontrivial_group_detail_crops',
                J_complete_group_ids=sorted(j), other_complete_group_ids=sorted(b),
                J_cropped_region_ids=sorted(j_regions), other_cropped_region_ids=sorted(b_regions),
                J_gained_group_ids=gained, J_lost_group_ids=lost,
                J_gained_groups={gid: catalog[gid] for gid in gained}, J_lost_groups={gid: catalog[gid] for gid in lost})


def cost_counts(entries):
    counts = dict(cases=len(entries), J_prompt_le_other=0, J_prompt_gt_other=0,
                  J_visual_le_other=0, J_visual_gt_other=0, J_prompt_and_visual_le_other=0,
                  J_images_le_other=0, J_images_gt_other=0, joint_prompt_visual_buckets={})
    buckets = Counter()
    for entry in entries:
        j, b = entry['costs']['J'], entry['costs']['other']
        prompt_le, visual_le = j['prompt_tokens'] <= b['prompt_tokens'], j['visual_tokens'] <= b['visual_tokens']
        counts['J_prompt_le_other' if prompt_le else 'J_prompt_gt_other'] += 1
        counts['J_visual_le_other' if visual_le else 'J_visual_gt_other'] += 1
        counts['J_prompt_and_visual_le_other'] += prompt_le and visual_le
        counts['J_images_le_other' if j['images'] <= b['images'] else 'J_images_gt_other'] += 1
        buckets[f"prompt_{'le' if prompt_le else 'gt'}_visual_{'le' if visual_le else 'gt'}"] += 1
    counts['joint_prompt_visual_buckets'] = dict(sorted(buckets.items()))
    return counts


def contrast_cases(cases, results, scores, other):
    entries, all_execution, groups = [], Counter(), []
    ties = 0
    for case in sorted(cases, key=lambda c: c['sample_id']):
        sid = case['sample_id']
        j, b = results[sid, 'J'], results[sid, other]
        kind = execution_pair(j, b)
        all_execution[kind] += 1
        change = group_change(case, other)
        groups.append(change)
        delta = scores[sid, 'J']['score'] - scores[sid, other]['score']
        if not delta:
            ties += 1
            continue
        jc, bc = arm_cost(case, j, 'J'), arm_cost(case, b, other)
        entries.append(dict(sample_id=sid, doc_id=case['input']['doc_id'], group=case['group'],
                            outcome='win' if delta > 0 else 'loss', standing_scores=dict(J=scores[sid, 'J']['score'], other=scores[sid, other]['score']),
                            execution_pair=kind, execution_status=dict(J=j['execution_status'], other=b['execution_status']),
                            costs=dict(J=jc, other=bc, J_minus_other={k: jc[k]-bc[k] for k in ('prompt_tokens','visual_tokens','images','completion_tokens','total_tokens')}),
                            group_change=change,
                            case_reference=dict(question=case['input']['question'], pages_for_qa=case['pages_for_qa'],
                                                J_image_paths=[im['path'] for im in case['visuals']['J']['images']],
                                                other_image_paths=[im['path'] for im in case['visuals'][other]['images']],
                                                J_trace_path=j['trace_path'], other_trace_path=b['trace_path'])))
    wins = [e for e in entries if e['outcome'] == 'win']
    losses = [e for e in entries if e['outcome'] == 'loss']
    decomposition = lambda values: {key: sum(e['execution_pair'] == key for e in values) for key in EXECUTION_PAIRS}
    group_summary = (dict(available=True,
                          cases_J_gained_groups=sum(bool(g['J_gained_group_ids']) for g in groups),
                          cases_J_lost_groups=sum(bool(g['J_lost_group_ids']) for g in groups),
                          group_additions=sum(len(g['J_gained_group_ids']) for g in groups),
                          group_losses=sum(len(g['J_lost_group_ids']) for g in groups)) if other != 'A' else dict(available=False, reason='Full-page A has no detail-crop group scheme.'))
    return dict(n=len(cases), wins=len(wins), losses=len(losses), ties=ties, net_correct=len(wins)-len(losses),
                execution_pairs_all_cases={key: all_execution[key] for key in EXECUTION_PAIRS},
                wins_decomposition=decomposition(wins), losses_decomposition=decomposition(losses),
                win_cost_counts=cost_counts(wins), loss_cost_counts=cost_counts(losses),
                group_changes_all_cases=group_summary, discordant_cases=entries,
                fixed_examples=dict(wins=wins[:2], losses=losses[:2]))


def analyze(directory):
    plan, ph, results, scores, analysis, audit, bindings = completed_inputs(directory)
    cases = [c for c in plan['cases'] if c['split'] == 'confirm']
    need(len(cases) == 80, 'Confirmation denominator is not 80')
    contrasts = {f'J-{other}': contrast_cases(cases, results, scores, other) for other in PAIRS}
    for name, value in contrasts.items():
        saved = analysis['aggregate']['contrasts'][name]
        need(all(value[k] == saved[k] for k in ('wins','losses','ties','net_correct')), 'Case decomposition differs from formal analysis')
        need(value['net_correct'] == audit['recomputed'][name]['net'], 'Case decomposition differs from formal completed audit')
    # Verify inputs stayed unchanged throughout this derived read.
    need(all(sha(path) == expected for path, expected in bindings.items()), 'An input changed during case analysis')
    return dict(experiment='T032', analysis='post-audit-standing-label-case-decomposition', read_only=True,
                source_sha256=sha(__file__), plan_sha256=ph, input_sha256=bindings,
                standing_judge_only=True, new_judge_calls=0, confirmation_denominator=80,
                cost_scope='Logical per-arm model exposure. Physical calls shared by aliases are billed once in the formal study audit.',
                group_scope='Complete means every nontrivial group member receives a detail crop; it does not establish readability or correct interpretation.',
                fixed_example_rule='For each contrast, sort sample_id lexicographically and select the first two wins and first two losses. No new scoring.',
                contrasts=contrasts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=ROOT / 'research/results/T032')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.output is not None:
        need(not args.output.exists(), 'Refuse to overwrite an existing output path')
    result = analyze(args.directory)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output is None:
        print(text, end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf8') as handle:
            handle.write(text)
        print(json.dumps(dict(output=str(args.output.resolve()), sha256=sha(args.output))))


if __name__ == '__main__':
    main()
