"""Local preparation and frozen paired analysis. No model calls in this file."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate_responses import extract_answer_from_original, normalize_pages

OUT = ROOT / 'research/results/T018'
SOURCES = {
    'legacy': 'research/results/T002/full_R2_results.json',
    'official': 'research/results/T003/sd_official_results.json',
    'docmemo': 'research/results/T002/full_R1_results.json',
}
LEGACY_EVAL = 'research/results/T002/full_R2_eval_gpt6luna.jsonl'
SEED, N_BOOT = 20261018, 100000


def read(path):
    path = Path(path)
    if path.suffix == '.jsonl':
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return json.loads(path.read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.jsonl':
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in data))
    else:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(r):
    s = r.get('input', r)
    return s['doc_id'], s['question'], tuple(normalize_pages(s['evidence_pages']))


def pred(r):
    # Exact process_item selection, including non-string historical lists.
    x = r.get('final_answer') or r.get('processed_response')
    if not x and 'ori_response' in r:
        x = extract_answer_from_original(r['ori_response'])
    return x or ''


def fp(r):
    s = r.get('input', r)
    return json.dumps([key(r), s.get('answer', r.get('ground_truth')), pred(r)
                      if 'predicted_answer' not in r else r['predicted_answer']],
                     ensure_ascii=False, sort_keys=True)


def valid(r):
    try:
        raw = json.loads(r.get('explanation', ''))
    except (TypeError, ValueError):
        return False
    return (not r.get('error') and type(r.get('score')) is int and r['score'] in (0, 1)
            and type(raw.get('binary_correctness')) is int
            and raw['binary_correctness'] == r['score'])


def correct(r):
    return int(r.get('score') == 1 and not r.get('error'))


def unresolved(r):
    return not valid(r) and not r.get('source_generation_failure')


def prepare():
    if (OUT/'source_audit.json').exists():
        raise RuntimeError('Preparation already frozen; use audit rather than overwrite')
    gtpath = ROOT/'data/MMLongBench/samples.json'
    gt = read(gtpath)
    assert len(gt) == 1091 and len({key(s) for s in gt}) == 1091
    gmap = {key(s): (i, s) for i, s in enumerate(gt)}
    old = read(ROOT/LEGACY_EVAL)
    assert len(old) == 1091 and len({key(s) for s in old}) == 1091
    cache = {}
    for row in old:
        i, g = gmap[key(row)]
        assert row['ground_truth'] == g['answer']
        assert row['is_notanswerable_gt'] == (g['answer'] == 'Not answerable')
        if valid(row):
            cache[fp(row)] = row
    audit = dict(ground_truth_sha256=sha(gtpath), n=1091,
                 documents=len({s['doc_id'] for s in gt}),
                 legacy_judge_source=LEGACY_EVAL, legacy_judge_sha256=sha(ROOT/LEGACY_EVAL),
                 legacy_judge_valid=len(cache),
                 legacy_judge_invalid=[dict(original_index=i,explanation=r.get('explanation'))
                     for i,r in enumerate(old) if not valid(r)],
                 legacy_judge_provenance='T008/T002 directive+log; unchanged original evaluator; raw valid JSON checked',
                 historical_judge_launch_max_tokens=None,
                 historical_judge_launch_note='Exact launch command not retained; evaluator default 512, no parse failures. Same prompt/model/NA policy established; history configuration unknown is disclosed.',
                 evaluator_sha256=sha(ROOT/'evaluation/evaluate_responses.py'),
                 base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                 systems={}, ambiguous_doc_question=[])
    counts = Counter((s['doc_id'], s['question']) for s in gt)
    for i,s in enumerate(gt):
        if counts[s['doc_id'],s['question']] > 1:
            audit['ambiguous_doc_question'].append(dict(sample_id=f'mmlb-{i:04}', **s))
    manifest = []
    for name, source in SOURCES.items():
        rows = read(ROOT/source)
        assert len(rows) == 1091 and len({key(s) for s in rows}) == 1091
        assert {key(s) for s in rows} == set(gmap)
        aligned = [None]*1091
        reordered = 0
        for source_i,r in enumerate(rows):
            i,g = gmap[key(r)]
            assert r['input'] == g, (name, i, 'input/GT mismatch')
            aligned[i] = dict(r, sample_id=f'mmlb-{i:04}', original_index=i,
                              source_index=source_i, system=name)
            reordered += i != source_i
        inp = OUT/f'inputs/{name}.jsonl'
        write(inp, aligned)
        reused, pending, failures, empties = 0,0,0,0
        for r in aligned:
            failures += isinstance(r.get('error'),str)
            empties += not pred(r)
            if fp(r) in cache and not isinstance(r.get('error'),str):
                reused += 1
            elif not isinstance(r.get('error'),str):
                pending += 1
        audit['systems'][name] = dict(source=source, source_sha256=sha(ROOT/source),
            input_sha256=sha(inp), rows=1091, reordered_rows=reordered,
            exact_legacy_score_reuse=reused, new_judgments_planned=pending,
            generation_failures=failures, empty_answers=empties,
            list_answers=sum(isinstance(pred(r),list) for r in aligned))
        if name == 'legacy':
            for r in aligned:
                g=r['input']
                manifest.append(dict(sample_id=r['sample_id'], original_index=r['original_index'],
                    doc_id=g['doc_id'], question=g['question'], ground_truth=g['answer'],
                    evidence_pages=list(normalize_pages(g['evidence_pages'])),
                    is_notanswerable_gt=g['answer']=='Not answerable'))
    write(OUT/'manifest.jsonl',manifest)
    audit['stage1_estimate']=dict(probes=9, new_score_requests=sum(
        a['new_judgments_planned'] for a in audit['systems'].values()),
        judge_cap=2600, generation_requests=0, gpu_seconds=0)
    write(OUT/'source_audit.json',audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2))


def mcnemar(w,l):
    n=w+l
    if not n:
        return 1.0
    return min(1.0, 2*sum(math.comb(n,j) for j in range(min(w,l)+1))/2**n)


def cluster_ci(differences, docs):
    unique=sorted(set(docs))
    totals=np.array([sum(v for v,d in zip(differences,docs) if d==doc) for doc in unique])
    sizes=np.array([docs.count(doc) for doc in unique])
    rng=np.random.default_rng(SEED)
    values=[]
    # Multinomial document counts equal sampling documents with replacement.
    for start in range(0,N_BOOT,2000):
        draws=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),
                              size=min(2000,N_BOOT-start))
        values.extend((100*(draws@totals)/(draws@sizes)).tolist())
    return np.quantile(values,[.025,.975]).tolist()


def paired(a,b,manifest):
    d=[correct(x)-correct(y) for x,y in zip(a,b)]
    w,l=d.count(1),d.count(-1)
    v,c=np.unique(d,return_counts=True)
    rng=np.random.default_rng(SEED)
    paired_boot=100*(rng.multinomial(len(d),c/len(d),size=N_BOOT)@v)/len(d)
    return dict(n=len(d), documents=len(set(m['doc_id'] for m in manifest)),
        win=w,loss=l,both_correct=sum(correct(x) and correct(y) for x,y in zip(a,b)),
        both_wrong=sum(not correct(x) and not correct(y) for x,y in zip(a,b)),
        delta_pp=100*sum(d)/len(d),
        cluster_bootstrap_ci95_pp=cluster_ci(d,[m['doc_id'] for m in manifest]),
        paired_row_sensitivity_ci95_pp=np.quantile(paired_boot,[.025,.975]).tolist(),
        mcnemar_exact_two_sided_p=mcnemar(w,l))


def summarize(rows, manifest):
    def metric(mask):
        selected=[r for r,m in zip(rows,manifest) if mask(m)]
        n=len(selected)
        return dict(correct=sum(map(correct,selected)), n=n,
                    accuracy_pct=100*sum(map(correct,selected))/n if n else None)
    return dict(overall=metric(lambda m:True),
        answerable=metric(lambda m:not m['is_notanswerable_gt']),
        not_answerable=metric(lambda m:m['is_notanswerable_gt']),
        multi_page_all=metric(lambda m:len(set(m['evidence_pages']))>=2),
        multi_page_answerable=metric(lambda m:len(set(m['evidence_pages']))>=2 and not m['is_notanswerable_gt']),
        empty_answers=sum(not r['predicted_answer'] for r in rows),
        score_minus1=sum(r['score']==-1 for r in rows),
        source_generation_failures=sum(r.get('source_generation_failure',False) for r in rows),
        unresolved_judge_errors=sum(not valid(r) and not r.get('source_generation_failure') for r in rows),
        reused=sum(bool(r.get('reused_from')) for r in rows))


def analyze():
    audit=read(OUT/'source_audit.json')
    assert sha(ROOT/'evaluation/evaluate_responses.py')==audit['evaluator_sha256']
    manifest=read(OUT/'manifest.jsonl')
    scores={}
    metrics=dict(seed=SEED,bootstrap_replicates=N_BOOT,systems={},comparisons={})
    for name in SOURCES:
        inp=read(OUT/f'inputs/{name}.jsonl')
        assert sha(OUT/f'inputs/{name}.jsonl')==audit['systems'][name]['input_sha256']
        raw=read(OUT/f'scores/{name}.jsonl')
        index={r['sample_id']:r for r in raw}
        assert len(index)==len(raw)==1091
        rows=[index[r['sample_id']] for r in inp]
        for r,s,m in zip(rows,inp,manifest):
            assert fp(r)==fp(s) and key(r)==key(m)
            assert r['ground_truth']==m['ground_truth'] and r['judge_model']=='gpt-6-luna'
        scores[name]=rows
        metrics['systems'][name]=summarize(rows,manifest)
    transitions=[]
    for name in ('official','docmemo'):
        comparison=f'legacy_minus_{name}'
        metrics['comparisons'][comparison]=paired(scores['legacy'],scores[name],manifest)
        # User/protocol quality gate concerns faults large enough to change the
        # conclusion, not a blanket zero-error rule. Bounds do not replace labels.
        def assigned(rows,value):
            return [dict(r,score=value,error=None) if unresolved(r) else r for r in rows]
        worst=paired(assigned(scores['legacy'],0),assigned(scores[name],1),manifest)
        best=paired(assigned(scores['legacy'],1),assigned(scores[name],0),manifest)
        metrics['comparisons'][comparison]['unresolved_error_bounds']={
            'unknown_legacy_ids':[r['sample_id'] for r in scores['legacy'] if unresolved(r)],
            'unknown_comparator_ids':[r['sample_id'] for r in scores[name] if unresolved(r)],
            'worst_for_legacy':worst,'best_for_legacy':best}
        for a,b,m in zip(scores['legacy'],scores[name],manifest):
            delta=correct(a)-correct(b)
            transitions.append(dict(m,comparison=comparison,legacy_correct=correct(a),
                comparator_correct=correct(b),delta=delta,
                direction='win' if delta==1 else 'loss' if delta==-1 else 'both_correct' if correct(a) else 'both_wrong',
                legacy_prediction=a['predicted_answer'],comparator_prediction=b['predicted_answer'],
                legacy_score_source=a.get('reused_from'),comparator_score_source=b.get('reused_from') or f'scores/{name}.jsonl'))
    write(OUT/'paired_all.jsonl',transitions)
    write(OUT/'wins_losses.jsonl',[r for r in transitions if r['delta']])
    candidates=[]
    for name in ('official','docmemo'):
        for direction in ('win','loss'):
            for na in (False,True):
                group=[r for r in transitions if r['comparison']==f'legacy_minus_{name}'
                       and r['direction']==direction and r['is_notanswerable_gt']==na]
                candidates.extend(sorted(group,key=lambda r:hashlib.sha256(
                    ('T018:case:'+r['sample_id']).encode()).hexdigest())[:3])
    chosen=defaultdict(list)
    for r in candidates:
        chosen[r['sample_id']].append(r)
    ids=sorted(chosen,key=lambda sid:hashlib.sha256(('T018:case:'+sid).encode()).hexdigest())[:28]
    cases=[dict(sample_id=sid,selections=chosen[sid],
                source_predictions={n:dict(path=SOURCES[n],source_index=read(OUT/f'inputs/{n}.jsonl')[int(sid[5:])]['source_index']) for n in SOURCES},
                mechanism_status='Not causally adjudicated; phase-two source inspection requires primary gate') for sid in ids]
    write(OUT/'cases.json',dict(rule='protocol fixed SHA256 strata, <=3 per comparator/direction/answerability, merge IDs, cap28',cases=cases))
    primary=metrics['comparisons']['legacy_minus_official']
    bounds=primary['unresolved_error_bounds']
    def effect_pass(result):
        return result['delta_pp']>=2 and result['cluster_bootstrap_ci95_pp'][0]>0
    decision_robust=(effect_pass(bounds['worst_for_legacy'])==effect_pass(bounds['best_for_legacy']))
    quality=(read(OUT/'probes.json')['passed']==9 and decision_robust)
    gate=dict(primary='legacy_minus_official',minimum_delta_pp=2,
        delta_gate=primary['delta_pp']>=2,
        cluster_lower_gate=primary['cluster_bootstrap_ci95_pp'][0]>0,
        evaluation_quality_gate=quality,
        unresolved_error_assignment_cannot_change_decision=decision_robust,
        pass_to_attribution=quality and primary['delta_pp']>=2 and primary['cluster_bootstrap_ci95_pp'][0]>0)
    gate['decision']='PROCEED_TO_AUDIT' if gate['pass_to_attribution'] else 'STOP_NO_CONFIRMED_ATTRIBUTABLE_ADVANTAGE' if quality else 'EVALUATION_BLOCKED'
    write(OUT/'metrics.json',metrics)
    write(OUT/'gate.json',gate)
    print(json.dumps(dict(metrics=metrics,gate=gate),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','analyze'])
    args=p.parse_args()
    {'prepare':prepare,'analyze':analyze}[args.action]()
