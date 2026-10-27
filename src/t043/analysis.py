"""CPU-only full-denominator analysis and conservative expansion decisions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from .runner import digest, load_plan, rows, save, sha


def exact_one_sided(wins, losses):
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else 1.


def paired(cases, results, scores, intervention, control):
    differences, clusters = {}, defaultdict(list)
    for case in cases:
        sid = case['sample_id']
        differences[sid] = scores[sid, intervention]['score'] - scores[sid, control]['score']
        clusters[case['pdf_sha256']].append(sid)
    wins = [sid for sid, d in differences.items() if d == 1]
    losses = [sid for sid, d in differences.items() if d == -1]
    lower = upper = None
    if cases:
        values = np.array([(sum(differences[s] for s in ids), len(ids))
                           for _, ids in sorted(clusters.items())], dtype=float)
        indices = np.random.default_rng(430044).integers(0, len(values), (10000, len(values)))
        draws = values[indices, 0].sum(axis=1) / values[indices, 1].sum(axis=1)
        lower, upper = map(float, np.quantile(draws, [.025, .975]))
    return dict(n=len(cases), wins=len(wins), losses=len(losses), ties=len(cases)-len(wins)-len(losses),
                net_correct=len(wins)-len(losses), difference=(len(wins)-len(losses))/len(cases) if cases else None,
                cluster_ci95=[lower, upper], one_sided_exact_mcnemar=exact_one_sided(len(wins), len(losses)),
                win_ids=wins, loss_ids=losses,
                both_normal_win_ids=[sid for sid in wins if all(results[sid, arm]['execution_status']=='success'
                                                               for arm in (intervention, control))],
                wins_due_to_control_execution_failure=[sid for sid in wins if results[sid, control]['execution_status']!='success'])


def analyze(plan_path):
    plan, ph, cases = load_plan(plan_path, verify_images=False)
    output = Path(plan['output_dir'])
    if not (output/'generation_complete.json').exists() or not (output/'grading_complete.json').exists():
        raise RuntimeError('Require complete generation and standing judgments; no partial accuracy')
    generated = rows(output/'results.jsonl'); judged = rows(output/'judgments.jsonl')
    results = {(r['sample_id'],r['arm']):r for r in generated}
    scores = {(r['sample_id'],r['arm']):r for r in judged}
    expected = {(c['sample_id'], a) for c in cases for a in plan['arms']}
    if (len(results)!=len(generated) or len(scores)!=len(judged)
        or set(results)!=expected or set(scores)!=expected):
        raise ValueError('Duplicate, missing or foreign logical results')
    by_id = {c['sample_id']:c for c in cases}
    for key in expected:
        result, score = results[key], scores[key]
        if (result['plan_sha256']!=ph or score['plan_sha256']!=ph
            or result['case_sha256']!=digest(by_id[key[0]]) or result['input']!=by_id[key[0]]['input']
            or score.get('unresolved_judge') or type(score.get('score')) not in (int,float)
            or score['score'] not in (0,1) or score['predicted_answer']!=result['predicted_answer']):
            raise ValueError('Generation/judge/GT binding or settled-score check failed')
    formal = [c for c in cases if c['split']=='formal']
    if not formal:
        raise ValueError('No formal cases')
    arms = {}
    for arm in plan['arms']:
        selected = [results[c['sample_id'],arm] for c in formal]
        correct = sum(scores[c['sample_id'],arm]['score'] for c in formal)
        arms[arm] = dict(n=len(formal),correct=correct,accuracy=correct/len(formal),
            execution_failures=sum(r['execution_status']!='success' for r in selected),
            explicit_refusals=sum((r.get('final_extraction') or {}).get('response_type')=='not_answerable' for r in selected),
            prompt_tokens=sum(r['prompt_tokens'] for r in selected),
            completion_tokens=sum(r['completion_tokens'] for r in selected),
            physical_calls=sum(r['physical_calls'] for r in selected),
            unknown_usage_calls=sum(r['unknown_usage_calls'] for r in selected))
    pairs = [('C','B'),('C','A'),('B','A')]
    if 'O' in plan['arms']:
        pairs += [('O','A'),('C','O'),('B','O')]
    if 'D' in plan['arms']:
        pairs += [('C','D'),('D','A')]
    contrasts = {f'{a}-{b}':paired(formal, results, scores,a,b) for a,b in pairs}
    main, anchor = contrasts['C-B'], contrasts['C-A']
    t043 = plan['experiment']=='T043'
    numerical_gate = main['net_correct']>=3 and anchor['net_correct']>=(3 if t043 and plan.get('phase')=='conditional' else 0)
    numerical_gate &= len(main['both_normal_win_ids'])>=3
    confirming = plan.get('phase')=='confirmation'
    if confirming:
        numerical_gate &= main['one_sided_exact_mcnemar']<=.025
    # A source review cannot create/replace correctness labels. It only confirms
    # the mechanism after all labels are settled, and is never inferred from wins.
    review_path = output/'mechanism_review.json'
    mechanism = json.loads(review_path.read_text()) if review_path.exists() else None
    valid_repairs = []
    if mechanism:
        if mechanism.get('plan_sha256')!=ph:
            raise ValueError('Foreign mechanism review')
        for row in mechanism.get('cases',[]):
            if (row.get('sample_id') in main['both_normal_win_ids'] and row.get('verified_real_repair') is True
                and len(set(row.get('independent_reviewers',[])))>=2):
                valid_repairs.append(row['sample_id'])
    mechanism_pass = len(set(valid_repairs))>=3
    gate = bool(numerical_gate and mechanism_pass)
    summary = dict(experiment=plan['experiment'],phase=plan.get('phase','pilot'),plan_sha256=ph,
        n=len(formal),physical_pdfs=len({c['pdf_sha256'] for c in formal}),arms=arms,contrasts=contrasts,
        numerical_gate=bool(numerical_gate),mechanism_status='reviewed' if mechanism else 'not_assessed',
        verified_repairs=sorted(set(valid_repairs)) if mechanism else None,mechanism_pass=mechanism_pass,
        promotion_allowed=gate,
        promotion_target='full1091' if confirming else 'natural_confirmation',
        oracle_results_never_authorize_expansion=True,training_effect_not_assessed=True,
        decision='PASS_FOR_NEXT_FROZEN_STAGE' if gate else 'NEEDS_MECHANISM_REVIEW' if numerical_gate else 'PILOT_GATE_FAIL_STOP_CURRENT_RECIPE',
        generation_receipt=json.loads((output/'generation_complete.json').read_text()),
        grading_receipt=json.loads((output/'grading_complete.json').read_text()))
    # The summary has no question, source transcription, model answer or GT.
    report = Path(plan['public_output_dir']);report.mkdir(parents=True,exist_ok=True)
    (report/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    public = []
    for case in cases:
        sid=case['sample_id']
        public.append(dict(sample_id=sid,split=case['split'],pdf_sha256=case['pdf_sha256'],
            scores={a:scores[sid,a]['score'] for a in plan['arms']},
            execution={a:results[sid,a]['execution_status'] for a in plan['arms']},
            generation_fingerprints={a:digest(results[sid,a]) for a in plan['arms']}))
    (report/'per_case.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in public))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args()
    result=analyze(args.plan)
    print(json.dumps({k:result[k] for k in ('experiment','phase','n','arms','numerical_gate','promotion_allowed','decision')},ensure_ascii=False))


if __name__=='__main__':
    main()
