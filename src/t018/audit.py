"""Independent integrity, prompt replay, accounting and statistical checks; no API."""
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import binomtest

from src.t018.study import ROOT,OUT,SOURCES,LEGACY_EVAL,read,write,sha,fp,pred,key,valid,correct
from evaluation.evaluate_responses import load_ground_truth,process_item,evaluate_response


def main():
    source=read(OUT/'source_audit.json')
    assert sha(ROOT/'evaluation/evaluate_responses.py')==source['evaluator_sha256']
    assert sha(ROOT/'data/MMLongBench/samples.json')==source['ground_truth_sha256']
    assert sha(ROOT/LEGACY_EVAL)==source['legacy_judge_sha256']
    original_gt=read(ROOT/'data/MMLongBench/samples.json')
    manifest=read(OUT/'manifest.jsonl')
    assert len(manifest)==1091
    assert all(m['sample_id']==f'mmlb-{i:04}' and key(m)==key(g)
               and m['ground_truth']==g['answer'] for i,(m,g) in enumerate(zip(manifest,original_gt)))
    assert manifest[504]['ground_truth']=='46%' and manifest[505]['ground_truth']=='Not answerable'
    assert key(manifest[504])!=key(manifest[505])
    events=read(OUT/'requests.jsonl')
    starts={e['request_id']:e for e in events if e['event']=='request_start'}
    ends={e['request_id']:e for e in events if e['event']=='request_end'}
    assert len(starts)==sum(e['event']=='request_start' for e in events)<=2600
    assert len(ends)==sum(e['event']=='request_end' for e in events)
    assert set(starts)==set(ends)==set(range(1,len(starts)+1))
    inputs={n:{r['sample_id']:r for r in read(OUT/f'inputs/{n}.jsonl')} for n in SOURCES}
    for p in (OUT/'ablation/inputs').glob('*.jsonl'):
        inputs[p.stem]={r['sample_id']:r for r in read(p)}
    with contextlib.redirect_stdout(io.StringIO()):
        exact,dq=load_ground_truth(str(ROOT/'data/MMLongBench/samples.json'))
        for rid,start in starts.items():
            payload=start['payload']
            assert payload['model']=='gpt-6-luna' and payload['temperature']==0 and payload['max_tokens']==512
            assert start['sdk_max_retries']==0
            import hashlib
            assert hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==start['payload_sha256']
            class Capture:
                def create(self,**kwargs):
                    assert kwargs==payload, (rid,'prompt/config mismatch')
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"binary_correctness": 0}'))])
            if start['label'].startswith('probe-'):
                p=read(OUT/'probes.json')['results'][int(start['label'].split('-')[1])]
                evaluate_response(Capture(),'gpt-6-luna',p['predicted_answer'],p['ground_truth'],p['question'],512,0.)
            else:
                name,sid,attempt=start['label'].split(':')
                r=inputs[name][sid]
                assert not isinstance(r.get('error'),str)
                output=process_item(r,Capture(),'gpt-6-luna',exact,dq,512,0.,True)
                assert output['ground_truth']==r['input']['answer']
                assert output['predicted_answer']==pred(r)
    metrics=read(OUT/'metrics.json')
    scores={}
    all_reuse=[]
    source_cache={}
    for name in SOURCES:
        assert sha(ROOT/SOURCES[name])==source['systems'][name]['source_sha256']
        assert sha(OUT/f'inputs/{name}.jsonl')==source['systems'][name]['input_sha256']
        rows=read(OUT/f'scores/{name}.jsonl')
        index={r['sample_id']:r for r in rows}
        assert len(index)==len(rows)==1091
        scores[name]=[index[m['sample_id']] for m in manifest]
        assert sum(map(correct,rows))==metrics['systems'][name]['overall']['correct']
        for r in rows:
            s=inputs[name][r['sample_id']]
            assert fp(r)==fp(s)
            assert r['is_notanswerable_gt']==(s['input']['answer']=='Not answerable')
            if r.get('reused_from'):
                reuse=r['reused_from']; p=ROOT/reuse['path']
                if p not in source_cache:
                    source_cache[p]=(sha(p),read(p))
                digest,prior_rows=source_cache[p]
                assert digest==reuse['sha256']
                prior=prior_rows[reuse['row_index']]
                assert fp(prior)==fp(r) and valid(prior) and prior['score']==r['score']
                all_reuse.append(dict(system=name,sample_id=r['sample_id'],source=reuse))
            elif r.get('source_generation_failure'):
                assert isinstance(s.get('error'),str) and r['score']==0
            else:
                last=sorted([e for e in starts.values() if e['label'].startswith(name+':'+r['sample_id']+':')],key=lambda e:e['request_id'])[-1]
                end=ends[last['request_id']]
                if end['success']:
                    raw=end['response']['choices'][0]['message']['content'].strip()
                    assert raw==r['explanation']
                    try: expected=json.loads(raw).get('binary_correctness',0)
                    except ValueError: expected=-1
                    assert r['score']==expected
                else:
                    assert r['explanation'].startswith('Evaluation error:') and r['score']==0
    # Independent implementation: draw document indices, then sum group totals/sizes.
    docs=sorted({m['doc_id'] for m in manifest})
    sizes=np.array([sum(m['doc_id']==d for m in manifest) for d in docs])
    ci_checks={}
    for name in ('official','docmemo'):
        a=np.array([correct(r) for r in scores['legacy']])
        b=np.array([correct(r) for r in scores[name]])
        diff=a-b
        w,l=int(sum(diff==1)),int(sum(diff==-1))
        result=metrics['comparisons']['legacy_minus_'+name]
        assert result['win']==w and result['loss']==l
        assert abs(result['delta_pp']-100*float(diff.mean()))<1e-12
        expected=binomtest(w,w+l,.5).pvalue if w+l else 1.
        assert abs(result['mcnemar_exact_two_sided_p']-expected)<1e-12
        totals=np.array([sum(v for v,m in zip(diff,manifest) if m['doc_id']==d) for d in docs])
        rng=np.random.default_rng(20261018)
        draws=rng.integers(len(docs),size=(100000,len(docs)))
        boot=100*totals[draws].sum(axis=1)/sizes[draws].sum(axis=1)
        interval=np.quantile(boot,[.025,.975]).tolist()
        assert max(abs(x-y) for x,y in zip(interval,result['cluster_bootstrap_ci95_pp']))<.25
        ci_checks[name]=dict(independent_document_index_resampling_ci95_pp=interval,
            frozen_multinomial_ci95_pp=result['cluster_bootstrap_ci95_pp'],
            note='Equivalent distribution, different RNG draw sequence; endpoints checked within .25pp Monte Carlo tolerance')
    unchanged=[]
    for r in read(OUT/'preexisting_uncommitted.json'):
        assert (ROOT/r['path']).is_file()
        assert sha(ROOT/r['path'])==r['sha256'],r['path']
        unchanged.append(r['path'])
    budget=read(OUT/'budget.json')
    assert budget['judge_requests_started']==len(starts)
    gen_path=OUT/'generation_requests.jsonl'
    gen=sum(e['event']=='request_start' for e in read(gen_path)) if gen_path.exists() else 0
    assert budget['generation_requests']==gen<=400
    write(OUT/'reuse_lineage.jsonl',all_reuse)
    write(OUT/'independent_audit.json',dict(passed=True,
        original_identities_checked=1091,score_rows_checked=3273,prompt_replays=len(starts),
        request_starts=len(starts),request_ends=len(ends),
        judge_transport_failures=sum(not e['success'] for e in ends.values()),
        exact_reuse_checks=len(all_reuse),source_files_unchanged=True,
        preexisting_uncommitted_unchanged=unchanged,statistics_checks=ci_checks,
        evaluator_unchanged=True,original_duplicate_gt_rows_separate=True))
    print(json.dumps(read(OUT/'independent_audit.json'),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
