"""Offline identity, score lineage and independent paired-statistic checks."""
import json
import numpy as np
from scipy.stats import binomtest
from src.t018.study import ROOT,OUT,read,write,sha,fp,valid
from src.t018.cohort import cohort_for


def main():
    gt=read(ROOT/'data/MMLongBench/samples.json')
    events=read(OUT/'requests.jsonl')
    starts=[r for r in events if r['event']=='request_start']
    ends={r['request_id']:r for r in events if r['event']=='request_end'}
    results={};cache={}
    for name in ['P1','P1_rep','P2','P2_rep']:
        path=OUT/f'ablation/{name}_metrics.json'
        if not path.exists():continue
        metric=read(path);cohort=cohort_for(name[:2],name.endswith('_rep'))
        discovery=set(read(OUT/'ablation/manifest.json')['discovery_documents'])
        assert all(r['input']['doc_id'] not in discovery for r in cohort)
        indices={r['sample_id']:r for r in cohort};scores={}
        reused=0
        for arm in ['old','new']:
            label=f'{name}_{arm}'
            inputs={r['sample_id']:r for r in read(OUT/f'ablation/inputs/{label}.jsonl')}
            rows=read(OUT/f'ablation/scores/{label}.jsonl')
            scores[arm]={r['sample_id']:r for r in rows}
            assert len(rows)==len(scores[arm])==len(indices)
            assert set(inputs)==set(scores[arm])==set(indices)
            for sid,r in scores[arm].items():
                item=inputs[sid];original=indices[sid]
                assert item['input']==original['input']==gt[original['original_index']]
                assert fp(item)==fp(r)
                assert r['judge_model']=='gpt-6-luna'
                if r.get('reused_from'):
                    ref=r['reused_from'];p=ROOT/ref['path']
                    if p not in cache:cache[p]=(sha(p),read(p))
                    digest,prior=cache[p];source=prior[ref['row_index']]
                    assert digest==ref['sha256'] and fp(source)==fp(r)
                    assert valid(source) and source['score']==r['score']
                    reused+=1
                elif r.get('source_generation_failure'):
                    assert isinstance(item.get('error'),str) and r['score']==0
                else:
                    request_label=f'{label}:{sid}:attempt{r["judge_attempts"]}'
                    attempts=[s for s in starts if s['label']==request_label]
                    assert attempts
                    terminal=ends[attempts[-1]['request_id']]
                    if terminal['success']:
                        raw=terminal['response']['choices'][0]['message']['content']
                        if raw is None:
                            assert r['score']==0 and r['explanation'].startswith('Evaluation error:')
                        else:
                            assert raw.strip()==r['explanation']
                            try:expected=json.loads(raw.strip()).get('binary_correctness',0)
                            except ValueError:expected=-1
                            assert r['score']==expected
                    else:
                        assert r['score']==0 and r['explanation'].startswith('Evaluation error:')
        ids=[r['sample_id'] for r in cohort]
        old=np.array([int(scores['old'][sid]['score']==1 and not scores['old'][sid].get('error')) for sid in ids])
        new=np.array([int(scores['new'][sid]['score']==1 and not scores['new'][sid].get('error')) for sid in ids])
        diff=new-old;wins=int((diff==1).sum());losses=int((diff==-1).sum())
        p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.
        assert metric['win']==wins and metric['loss']==losses
        assert abs(metric['delta_pp']-100*diff.mean())<1e-12
        assert abs(metric['mcnemar_exact_two_sided_p']-p)<1e-12
        docs=[r['input']['doc_id'] for r in cohort];unique=sorted(set(docs))
        sums=np.array([sum(v for v,d in zip(diff,docs) if d==doc) for doc in unique])
        sizes=np.array([docs.count(doc) for doc in unique])
        # Independent integer-index cluster resampling, distinct seed; no effect on frozen gate.
        rng=np.random.default_rng(20261019);values=[]
        for _ in range(50):
            draw=rng.integers(0,len(unique),size=(2000,len(unique)))
            values.extend((100*sums[draw].sum(axis=1)/sizes[draw].sum(axis=1)).tolist())
        results[name]=dict(n=len(ids),documents=len(unique),old_correct=int(old.sum()),
            new_correct=int(new.sum()),wins=wins,losses=losses,exact_mcnemar_p=p,
            independent_ci95_pp=np.quantile(values,[.025,.975]).tolist(),
            independent_ci97_5_pp=np.quantile(values,[.0125,.9875]).tolist(),
            exact_reused_scores_checked=reused,all_original_identities_gt_predictions_match=True)
    assert results,'No completed factor analysis to audit'
    write(OUT/'ablation/score_audit.json',dict(passed=True,results=results,
        independent_seed=20261019,replicates=100000,model_requests=0))
    print(json.dumps(read(OUT/'ablation/score_audit.json'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
