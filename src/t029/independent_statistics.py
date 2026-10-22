"""Independent CPU-only reconstruction of T029 points, primary CIs and labels.

This module does not import the principal analyzer or grader. Cube differences
are enumerated from cell assignments and per-case labels; bootstrap samples
operate directly on document sums of each contrast, independently of the main
analyzer's arm-matrix implementation. No model/client library is called.
"""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from datetime import datetime,timezone
import fcntl
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T029'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    p=Path(path)
    if not p.exists():return []
    with p.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_SH);raw=f.read()
    if raw and not raw.endswith(b'\n'):raise ValueError('Partial JSONL record')
    return [json.loads(s) for s in raw.decode().splitlines() if s.strip()]


def independent_specs(plan):
    terms={}
    def put(name,items):
        result=defaultdict(float)
        for arm,coefficient in items:result[arm]+=coefficient
        terms[name]={a:result[a] for a in plan['arms']}
    for arm in plan['arms']:put('accuracy:'+arm,[(arm,1)])
    for name,cube in plan['cubes'].items():
        factors=cube['factors'];cells=cube['cells'];size=len(factors)
        put(name+':endpoint',[(cells['1'*size],1),(cells['0'*size],-1)])
        # Enumerate subsets by cardinality, independently of the main bitmask loop.
        for count in range(1,size+1):
            for active in itertools.combinations(range(size),count):
                items=[]
                for values in itertools.product((0,1),repeat=count):
                    assignment=['0']*size
                    for index,value in zip(active,values):assignment[index]=str(value)
                    items.append((cells[''.join(assignment)],(-1)**sum(1-v for v in values)))
                put(name+':anchor:'+''.join(factors[i] for i in active),items)
        for factor_index,factor in enumerate(factors):
            others=[i for i in range(size) if i!=factor_index];average=[]
            for assignment in itertools.product((0,1),repeat=len(others)):
                baseline=['0']*size
                for index,value in zip(others,assignment):baseline[index]=str(value)
                treatment=list(baseline);treatment[factor_index]='1'
                items=[(cells[''.join(treatment)],1),(cells[''.join(baseline)],-1)]
                key=name+':simple:'+factor+'|'+','.join(factors[i]+str(v) for i,v in zip(others,assignment))
                put(key,items);average.extend((a,v/(2**len(others))) for a,v in items)
            put(name+':marginal:'+factor,average)
    for family in ('primary_pairs','secondary_pairs'):
        for name,(first,second) in plan['analysis'][family].items():put('pair:'+name,[(first,1),(second,-1)])
    return terms


def primary_ci(ids,cases,contrasts,repetitions,seed):
    import numpy as np
    docs=sorted({cases[s]['input']['doc_id'] for s in ids})
    index={doc:i for i,doc in enumerate(docs)};count=[0]*len(docs)
    sums={name:[0.]*len(docs) for name in contrasts}
    for sid in ids:
        i=index[cases[sid]['input']['doc_id']];count[i]+=1
        for name,values in contrasts.items():sums[name][i]+=values[sid]
    # Identical deterministic cluster draws, but independently aggregated contrast sums.
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(docs),np.repeat(1./len(docs),len(docs)),size=repetitions)
    denom=weights@np.asarray(count)
    output={}
    for name,total in sums.items():
        distribution=(weights@np.asarray(total))/denom
        quantiles=np.quantile(distribution,[.025,.975,.0125,.9875])
        output[name]=dict(ci95=quantiles[:2].tolist(),ci97_5=quantiles[2:].tolist())
    return output


def two_sided_p(wins,losses):
    from scipy.stats import binomtest
    return float(binomtest(wins,wins+losses,p=.5,alternative='two-sided').pvalue) if wins+losses else 1.


def reconstruct(plan,metrics,scores,check):
    cases={c['sample_id']:c for c in plan['cases']};arms=plan['arms'];values={}
    expected={(sid,int(rep),a) for sid,c in cases.items() for rep,aa in c['replica_arms'].items() for a in aa}
    for r in scores:
        key=r['sample_id'],r['replica'],r['arm'];check(key in expected and key not in values,'score identity unique and planned')
        check(r['score'] in (0,1) and r['unresolved_judge'] is False,'binary score resolved')
        values[key]=float(r['score'])
    check(set(values)==expected,'all planned jobs scored')
    specifications=independent_specs(plan)
    check(len(specifications)==133,'all133 contrasts independently constructed')
    comparisons=0;ci_comparisons=0
    for view_name,view in metrics['views'].items():
        ids=view['case_ids'];n=len(ids);check(n==view['expected_n'],'view denominator')
        point_values={}
        for term,record in view['effects'].items():
            check(term in specifications,'known independent contrast')
            coefficients=specifications[term]
            check(record['coefficients']==coefficients,'contrast coefficients')
            observed={sid:sum(values[sid,1,a]*v for a,v in coefficients.items() if v) for sid in ids}
            point_values[term]=observed;net=sum(observed.values());mean=net/n
            check(record['complete'] is True,'reported contrast complete')
            check(abs(record['raw_net']-net)<1e-10,'raw contrast net')
            check(abs(record['estimate']-mean)<1e-12,'contrast point estimate')
            check(abs(record['effect_pp']-100*mean)<1e-10,'contrast pp')
            check(record['positive_cases']==sum(v>0 for v in observed.values()),'positive contrast cases')
            check(record['negative_cases']==sum(v<0 for v in observed.values()),'negative contrast cases')
            comparisons+=1
        primary={'pair:'+k:point_values['pair:'+k] for k in plan['analysis']['primary_pairs']}
        intervals=primary_ci(ids,cases,primary,plan['analysis']['bootstrap_repetitions'],plan['analysis']['bootstrap_seed'])
        ps={}
        for name,observed in primary.items():
            record=view['effects'][name];positive=sum(v>0 for v in observed.values());negative=sum(v<0 for v in observed.values());p=two_sided_p(positive,negative);ps[name]=p
            check(abs(record['exact_two_sided_mcnemar_p']-p)<1e-11,'independent SciPy exact paired p')
            for field,key in [('document_cluster_bootstrap95','ci95'),('document_cluster_bootstrap97_5','ci97_5')]:
                check(all(abs(a-b)<1e-11 for a,b in zip(record[field],intervals[name][key])),'independent primary cluster interval');ci_comparisons+=1
        # Closed-form two-hypothesis Holm reconstruction.
        order=sorted(ps,key=ps.get);adjusted={order[0]:min(1.,2*ps[order[0]])}
        adjusted[order[1]]=max(adjusted[order[0]],min(1.,ps[order[1]]))
        for name,p in adjusted.items():
            check(abs(view['effects'][name]['holm_adjusted_mcnemar_p']-p)<1e-11,'independent two-hypothesis Holm')
            supported=intervals[name]['ci97_5'][0]>0 and p<.05
            check(view['effects'][name]['superiority_supported_familywise']==supported,'primary support decision agrees with interval and adjusted p')
    # Fixed old labels and new end points are kept separate.
    fixed={a:sum(c['historical_scores'][a] for c in cases.values()) for a in ('sd','sdp','docmemo')}
    check(metrics['historical_fixed']['correct_counts']==fixed,'old fixed counts unchanged')
    for current,old in [('s0c0p0','sd'),('s1c1p1','sdp'),('docmemo_native','docmemo')]:
        observed=[sid for sid,c in cases.items() if values[sid,1,current]!=c['historical_scores'][old]]
        check(metrics['old_new_agreement'][current]['correctness_changed_ids']==observed,'old/new changed IDs')
        check(metrics['old_new_agreement'][current]['new_correct']==sum(values[sid,1,current] for sid in cases),'new endpoint correct count')
    return dict(recomputed_contrasts=comparisons,recomputed_primary_intervals=ci_comparisons,independent_primary_values={name:metrics['views']['full1091']['effects']['pair:'+name]['estimate'] for name in plan['analysis']['primary_pairs']},historical_correct_counts=fixed)


def endpoint_text_audit(plan, scores, path):
    """Describe old/new exact text and labels without changing old judgments."""
    cases={c['sample_id']:c for c in plan['cases']}
    new={(r['sample_id'],r['arm']):r for r in scores if r['replica']==1}
    fields=['sample_id','historical_method','current_arm','old_score','new_score','old_execution_status','new_execution_status','exact_final_text_equal','old_text_sha256','new_text_sha256','new_judgment_source']
    summaries={}
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for arm,method in [('s0c0p0','sd'),('s1c1p1','sdp'),('docmemo_native','docmemo')]:
            directory=ROOT/'research/results/T021/revision_v2/formal'/method
            old_results={r['sample_id']:r for r in rows(directory/'results.jsonl')}
            old_scores={r['sample_id']:r for r in rows(directory/'scores.jsonl')}
            summary=dict(n=len(cases),same_text_ids=[],changed_text_ids=[],same_text_changed_score_ids=[],same_text_same_execution_changed_score_ids=[])
            for sid,c in cases.items():
                previous=old_results[sid];before=old_scores[sid];after=new[sid,arm]
                oldtext=previous['predicted_answer'];newtext=after['predicted_answer'];same=oldtext==newtext
                summary['same_text_ids' if same else 'changed_text_ids'].append(sid)
                if same and c['historical_scores'][method]!=after['score']:
                    summary['same_text_changed_score_ids'].append(sid)
                    if before['execution_status']==after['execution_status']:summary['same_text_same_execution_changed_score_ids'].append(sid)
                writer.writerow(dict(sample_id=sid,historical_method=method,current_arm=arm,old_score=c['historical_scores'][method],new_score=after['score'],old_execution_status=before['execution_status'],new_execution_status=after['execution_status'],exact_final_text_equal=same,old_text_sha256=hashlib.sha256(oldtext.encode()).hexdigest(),new_text_sha256=hashlib.sha256(newtext.encode()).hexdigest(),new_judgment_source=after['judgment_source']['kind']))
            summary['interpretation']='Exact-text/label agreement is descriptive. Old labels remain fixed; execution status and standing raw-judgment reuse can explain label differences even when text agrees.'
            summaries[arm]=summary
    return summaries


def self_test():
    plan=json.loads((OUT/'plan.json').read_text());terms=independent_specs(plan)
    old=ROOT/'research/results/T028';cs=rows(old/'cohort.jsonl');scores=rows(old/'judgments.jsonl');values={(r['sample_id'],r['replica'],r['arm']):r['score'] for r in scores}
    nets={name:sum(sum(values[c['sample_id'],1,a]*v for a,v in term.items() if v) for c in cs) for name,term in terms.items() if name in ('SCP:anchor:S','SCP:anchor:C','SCP:anchor:SC','pair:work_minus_SD')}
    assert nets=={'SCP:anchor:S':11.,'SCP:anchor:C':1.,'SCP:anchor:SC':0.,'pair:work_minus_SD':12.}
    assert len(terms)==133 and abs(two_sided_p(124,104)-.20818489418414488)<1e-12
    return dict(passed=True,independent_T028_counts=nets,contrasts=133,new_API_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--plan',type=Path,default=OUT/'plan.json');p.add_argument('--metrics',type=Path,default=OUT/'metrics.json');p.add_argument('--scores',type=Path,default=OUT/'judgments.jsonl');p.add_argument('--output',type=Path,default=OUT/'independent_statistics.json');a=p.parse_args()
    if a.self_test:print(json.dumps(self_test()));return
    plan=json.loads(a.plan.read_text());metrics=json.loads(a.metrics.read_text());scores=rows(a.scores)
    if len(scores)!=plan['expected_jobs'] or metrics.get('resolved_scores')!=plan['expected_jobs']:raise SystemExit('All planned generation/scoring and final main statistics must complete before independent final statistics.')
    assertions=0;errors=[]
    def check(condition,label):
        nonlocal assertions
        assertions+=1
        if not condition:errors.append(label)
    check(metrics['plan_sha256']==sha(a.plan),'metrics plan binding')
    summary=reconstruct(plan,metrics,scores,check)
    summary['old_new_exact_text_agreement']=endpoint_text_audit(plan,scores,a.output.parent/'old_new_endpoint_agreement.csv')
    proof=dict(version='T029_independent_statistics_v1',created_utc=datetime.now(timezone.utc).isoformat(),passed=not errors,assertions=assertions,errors=errors,plan_sha256=sha(a.plan),metrics_sha256=sha(a.metrics),judgments_sha256=sha(a.scores),source_sha256=sha(Path(__file__)),new_API_calls=0,scope='All133 coefficients and points/nets/sign counts across reported views; two primary pair95/97.5 cluster intervals and exact/Holm p; old/new label consistency. Other contrast intervals not independently recomputed.',**summary)
    a.output.write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n');print(json.dumps(proof,ensure_ascii=False))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
