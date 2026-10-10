"""T007: flip analysis across summary conditions (control / swap / none).

Answer-level flips: normalized answer text differs from control (messy legacy answers make
exact matching noisy; report both exact and judge-score-based deltas).
Score-level: uses the three deepseek-flash eval jsonl files.
"""
import json
import re
from collections import Counter

recs = [json.loads(l) for l in open('research/results/T007/swap_diag_results.jsonl')]
evals = {}
for cond in ['control', 'swap', 'none']:
    evals[cond] = {(r['doc_id'], r['question']): r['score']
                   for r in map(json.loads, open(f'research/results/T007/diag_{cond}_eval_deepseekflash.jsonl'))}
r2f = {(r['doc_id'], r['question']): r['score']
       for r in map(json.loads, open('research/results/T005/R2_eval_deepseekflash.jsonl'))}


def norm(s):
    return re.sub(r'\s+', '', (str(s) if s is not None else '').lower())[:200]


out = {}
for cond in ['swap', 'none']:
    ans_flip = score_flip_up = score_flip_down = n = 0
    same_score = 0
    paired = []
    for r in recs:
        k = (r['doc_id'], r['question'])
        if cond not in r.get('conditions', {}) or 'control' not in r.get('conditions', {}):
            continue
        n += 1
        if norm(r['conditions'][cond]['final_answer']) != norm(r['conditions']['control']['final_answer']):
            ans_flip += 1
        sc, sc0 = evals[cond].get(k), evals['control'].get(k)
        if sc is not None and sc0 is not None:
            paired.append((sc0, sc))
            if sc > sc0:
                score_flip_up += 1
            elif sc < sc0:
                score_flip_down += 1
            else:
                same_score += 1
    acc = sum(p[1] for p in paired) / len(paired) * 100 if paired else float('nan')
    acc0 = sum(p[0] for p in paired) / len(paired) * 100 if paired else float('nan')
    out[cond] = {'n': n, 'answer_flip_rate': ans_flip / n,
                 'score_up': score_flip_up, 'score_down': score_flip_down,
                 'score_same': same_score,
                 'acc_control': acc0, f'acc_{cond}': acc}
    print(cond, json.dumps(out[cond], indent=1))

# control-vs-R2-original: fresh-call agreement with the original run (noise baseline)
agree = sum(1 for r in recs
            if evals['control'].get((r['doc_id'], r['question'])) is not None
            and r2f.get((r['doc_id'], r['question'])) is not None
            and evals['control'][(r['doc_id'], r['question'])] == r2f[(r['doc_id'], r['question'])])
tot = sum(1 for r in recs if (r['doc_id'], r['question']) in evals['control'] and (r['doc_id'], r['question']) in r2f)
print(f"control fresh call vs original R2 (judge agreement): {agree}/{tot}")
out['control_vs_original_agreement'] = [agree, tot]
with open('research/results/T007/flip_analysis.json', 'w') as f:
    json.dump(out, f, indent=2)
