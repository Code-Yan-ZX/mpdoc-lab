"""Frozen analysis for P1/P2; no model calls, no post-hoc cohort selection."""
from collections import Counter
import json
import numpy as np
from src.t018.study import OUT,read,write,paired,correct,unresolved


def wider_ci(differences,docs):
    unique=sorted(set(docs))
    totals=np.array([sum(v for v,d in zip(differences,docs) if d==doc) for doc in unique])
    sizes=np.array([docs.count(doc) for doc in unique])
    rng=np.random.default_rng(20261018); values=[]
    for start in range(0,100000,2000):
        draws=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=2000)
        values.extend((100*(draws@totals)/(draws@sizes)).tolist())
    return np.quantile(values,[.0125,.9875]).tolist()


def analyze(factor,rep=False):
    name=factor+('_rep' if rep else '')
    cohort=read(OUT/f'ablation/{factor}_cohort.jsonl')
    if rep:
        selected=set(read(OUT/'ablation/manifest.json')[factor]['replication_ids'])
        cohort=[r for r in cohort if r['sample_id'] in selected]
    scores={}
    for arm in ('old','new'):
        rows=read(OUT/f'ablation/scores/{name}_{arm}.jsonl')
        idx={r['sample_id']:r for r in rows}
        assert len(rows)==len(idx)==len(cohort)
        scores[arm]=[idx[r['sample_id']] for r in cohort]
    manifest=[dict(doc_id=r['input']['doc_id']) for r in cohort]
    result=paired(scores['new'],scores['old'],manifest)
    d=[correct(a)-correct(b) for a,b in zip(scores['new'],scores['old'])]
    result['cluster_bootstrap_ci97_5_pp']=wider_ci(d,[r['doc_id'] for r in manifest])
    result.update(factor=factor,replication=rep,
        old_correct=sum(map(correct,scores['old'])),new_correct=sum(map(correct,scores['new'])),
        unresolved_judge_errors={a:[r['sample_id'] for r in scores[a] if unresolved(r)] for a in scores},
        source_generation_failures={a:[r['sample_id'] for r in scores[a] if r.get('source_generation_failure')] for a in scores})
    # Any unresolved new judge faults: no positive causal claim; do not optimize labels.
    quality=not any(result['unresolved_judge_errors'].values())
    quality &= all(len(ids)/len(cohort)<.05 for ids in result['source_generation_failures'].values())
    result['quality_pass']=quality
    result['signal_pass']=bool(quality and result['delta_pp']>0 and
        (result['cluster_bootstrap_ci95_pp'] if rep else result['cluster_bootstrap_ci97_5_pp'])[0]>0)
    subgroups={}
    for group,selection in [('answerable',lambda r:r['input']['answer']!='Not answerable'),
            ('not_answerable',lambda r:r['input']['answer']=='Not answerable'),
            ('parser_changed',lambda r:r.get('subgroup')=='parser_changed'),
            ('negative_control',lambda r:r.get('subgroup')=='parser_unchanged_negative_control')]:
        ids=[i for i,r in enumerate(cohort) if selection(r)]
        if ids:
            subgroups[group]=paired([scores['new'][i] for i in ids],[scores['old'][i] for i in ids],[manifest[i] for i in ids])
    result['descriptive_subgroups']=subgroups
    write(OUT/f'ablation/{name}_metrics.json',result)
    write(OUT/f'ablation/{name}_transitions.jsonl',[
        dict(sample_id=r['sample_id'],doc_id=r['input']['doc_id'],old_correct=correct(a),
            new_correct=correct(b),delta=correct(b)-correct(a),
            old_prediction=a['predicted_answer'],new_prediction=b['predicted_answer'])
        for r,a,b in zip(cohort,scores['old'],scores['new'])])
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('factor',choices=['P1','P2']);p.add_argument('--rep',action='store_true');a=p.parse_args()
    analyze(a.factor,a.rep)
