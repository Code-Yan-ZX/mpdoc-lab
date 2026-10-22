"""Frozen full-benchmark paired factorial statistics; no model/API calls."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import itertools
import json
import math
from pathlib import Path

from src.t029.grade import (OUT,ROOT,analysis_case,indexed_results,indexed_scores,load_plan,
                           planned_keys,read_rows,result_paths,save,sha)


def add_vector(arms,mapping):return [float(mapping.get(a,0)) for a in arms]


def contrasts(plan):
    arms=plan['arms'];vectors={};metadata={};cubes={}
    for a in arms:
        name='accuracy:'+a;vectors[name]=add_vector(arms,{a:1});metadata[name]=dict(kind='accuracy',arm=a)
    for cube,spec in plan['cubes'].items():
        fs=spec['factors'];cells=spec['cells'];d=len(fs);keys=[]
        if set(cells)!={''.join(map(str,b)) for b in itertools.product((0,1),repeat=d)}:raise ValueError('Incomplete frozen cube')
        if set(cells.values())-set(arms):raise ValueError('Unknown cube alias')
        def put(label,mapping,**meta):
            name=cube+':'+label;vectors[name]=add_vector(arms,mapping);metadata[name]=dict(cube=cube,**meta);keys.append(name);return name
        endpoint=put('endpoint',{cells['1'*d]:1,cells['0'*d]:-1},kind='endpoint')
        anchor_names=[]
        for mask in range(1,1<<d):
            active=[i for i in range(d) if mask&(1<<i)];mapping={}
            for sub in range(1<<len(active)):
                bits=[0]*d
                for j,i in enumerate(active):bits[i]=int(bool(sub&(1<<j)))
                arm=cells[''.join(map(str,bits))];mapping[arm]=(-1)**(len(active)-sub.bit_count())
            anchor_names.append(put('anchor:'+''.join(fs[i] for i in active),mapping,kind='anchor',active_factors=[fs[i] for i in active]))
        for i,factor in enumerate(fs):
            other=[j for j in range(d) if j!=i];average=[0.]*len(arms)
            for levels in itertools.product((0,1),repeat=d-1):
                low=[0]*d
                for j,v in zip(other,levels):low[j]=v
                high=low.copy();high[i]=1
                label='simple:'+factor+'|'+','.join(fs[j]+str(v) for j,v in zip(other,levels))
                name=put(label,{cells[''.join(map(str,high))]:1,cells[''.join(map(str,low))]:-1},kind='simple',factor=factor,background={fs[j]:v for j,v in zip(other,levels)})
                average=[a+b/(2**(d-1)) for a,b in zip(average,vectors[name])]
            name=cube+':marginal:'+factor;vectors[name]=average;metadata[name]=dict(cube=cube,kind='marginal',factor=factor);keys.append(name)
        if any(abs(sum(vectors[k][i] for k in anchor_names)-vectors[endpoint][i])>1e-12 for i in range(len(arms))):raise AssertionError('Cube decomposition coefficient identity failed')
        cubes[cube]=dict(factors=fs,cells=cells,condition=spec.get('condition'),contrasts=keys,anchor_terms=anchor_names,endpoint_contrast=endpoint)
    for family in ('primary_pairs','secondary_pairs'):
        for name,pair in plan['analysis'][family].items():
            key='pair:'+name;vectors[key]=add_vector(arms,{pair[0]:1,pair[1]:-1});metadata[key]=dict(kind='pair',family=family,first=pair[0],second=pair[1])
    identities={
        'work_minus_SD':['SCP:anchor:S','SCP:anchor:C','SCP:anchor:SC'],
        'historical_like_minus_SD':cubes['SCP']['anchor_terms'],
    }
    for target,terms in identities.items():
        if any(abs(sum(vectors[k][i] for k in terms)-vectors['pair:'+target][i])>1e-12 for i in range(len(arms))):raise AssertionError('Working/history SD identity failed')
    # C0N0O0Q0 is SCP101; native-vs-C0 is an independently exposed candidate bridge.
    dm_terms={'pair:cap_given_local':-1,'CNOQ:anchor:C':1,'pair:DocMemo_native_minus_commonC0':-1}
    for k,m in metadata.items():
        if m.get('cube')=='CNOQ' and m.get('kind')=='anchor' and 'C' not in m['active_factors']:dm_terms[k]=-1
    if any(abs(sum(vectors[k][i]*sign for k,sign in dm_terms.items())-vectors['pair:work_minus_DocMemo'][i])>1e-12 for i in range(len(arms))):raise AssertionError('DocMemo path coefficient identity failed')
    tq=vectors[cubes['TIA']['endpoint_contrast']]
    matches=[k for k,m in metadata.items() if m.get('cube')=='CNOQ' and m.get('kind')=='simple' and m.get('factor')=='Q' and m.get('background')=={'C':0,'N':1,'O':1}]
    if len(matches)!=1 or tq!=vectors[matches[0]]:raise AssertionError('TIA/Q bridge identity failed')
    return vectors,metadata,cubes,dict(SD=identities,DocMemo_work=dm_terms,TIA_equals_CNOQ=matches[0])


def exact_mcnemar(wins,losses):
    n=wins+losses
    return min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/(2**n)) if n else 1.


def holm(pvalues):
    ordered=sorted(pvalues,key=pvalues.get);result={};last=0.;m=len(ordered)
    for rank,name in enumerate(ordered):last=max(last,min(1.,pvalues[name]*(m-rank)));result[name]=last
    return result


def analyze_view(ids,cases,values,arms,vectors,repetitions,seed,bonferroni_keys=()):
    import numpy as np
    ids=list(ids);names=list(vectors);n=len(ids);coef=np.array([vectors[k] for k in names],float).T
    scores=np.array([[values.get((s,1,a),np.nan) for a in arms] for s in ids],float).reshape(n,len(arms))
    docs=sorted({cases[s]['input']['doc_id'] for s in ids});lookup={d:i for i,d in enumerate(docs)}
    did=np.array([lookup[cases[s]['input']['doc_id']] for s in ids],int)
    known=np.isfinite(scores);filled=np.nan_to_num(scores,nan=0.);per_case=filled@coef
    unresolved=(~known).astype(int)@(coef!=0).astype(int)>0
    complete=(~unresolved.any(axis=0)) & bool(n)
    estimates=per_case.sum(axis=0)/n if n else np.zeros(len(names))
    # Missing outcomes remain unknown. Bounds are computed per linear term.
    low=per_case+(~known).astype(int)@np.minimum(coef,0)
    high=per_case+(~known).astype(int)@np.maximum(coef,0)
    ci95={};ci975={}
    if n and complete.any():
        cluster=np.zeros((len(docs),len(arms)))
        np.add.at(cluster,did,filled)
        sizes=np.bincount(did,minlength=len(docs))
        rng=np.random.default_rng(seed);draw=rng.multinomial(len(docs),[1/len(docs)]*len(docs),size=repetitions)
        boot_arm=(draw@cluster)/(draw@sizes)[:,None]
        active=np.flatnonzero(complete);boot=boot_arm@coef[:,active]
        q=np.quantile(boot,[.025,.975,.0125,.9875],axis=0)
        for j,index in enumerate(active):ci95[index]=[float(q[0,j]),float(q[1,j])];ci975[index]=[float(q[2,j]),float(q[3,j])]
    effects={}
    for j,name in enumerate(names):
        nonzero=np.flatnonzero(coef[:,j]);pair=len(nonzero)==2 and sorted(coef[nonzero,j])==[-1.,1.]
        valid=~unresolved[:,j];xs=per_case[valid,j];wins=int((xs>0).sum());losses=int((xs<0).sum())
        row=dict(coefficients=dict(zip(arms,vectors[name])),complete=bool(complete[j]),known_cases=int(valid.sum()),
            unresolved_case_ids=[s for s,k in zip(ids,valid) if not k],estimate=float(estimates[j]) if complete[j] else None,
            raw_net=float(per_case[:,j].sum()) if complete[j] else None,effect_pp=float(estimates[j]*100) if complete[j] else None,
            estimate_bounds=[float(low[:,j].sum()/n),float(high[:,j].sum()/n)] if n else None,
            document_cluster_bootstrap95=ci95.get(j),document_cluster_bootstrap95_pp=[x*100 for x in ci95[j]] if j in ci95 else None,
            positive_cases=wins,negative_cases=losses,zero_cases=int((xs==0).sum()),pairwise_binary_contrast=pair,
            exact_two_sided_mcnemar_p=exact_mcnemar(wins,losses) if pair and complete[j] else None)
        if name in bonferroni_keys:
            row['document_cluster_bootstrap97_5']=ci975.get(j)
            row['document_cluster_bootstrap97_5_pp']=[x*100 for x in ci975[j]] if j in ci975 else None
        effects[name]=row
    primary={k:effects[k]['exact_two_sided_mcnemar_p'] for k in bonferroni_keys if effects[k]['complete']}
    adjusted=holm(primary) if len(primary)==len(bonferroni_keys) else {}
    for k in bonferroni_keys:
        effects[k]['holm_adjusted_mcnemar_p']=adjusted.get(k)
        interval=effects[k].get('document_cluster_bootstrap97_5')
        effects[k]['superiority_supported_familywise']=bool(interval and interval[0]>0 and adjusted.get(k,1)<.05)
    return dict(expected_n=n,document_clusters=len(docs),case_ids=ids,bootstrap_repetitions=repetitions,bootstrap_seed=seed,
        bootstrap_method='paired document-cluster percentile bootstrap; question-weighted ratio; identical cluster draws across all arms/contrasts',
        confidence_scope='Two primary pairs have97.5% Bonferroni intervals and Holm two-sided exact McNemar p; other terms pointwise exploratory95%.',effects=effects)


def repeats(plan,cases,results,values):
    output={}
    for replica,label in ((2,'cross_gpu'),(3,'same_gpu')):
        ids=[s for s,c in cases.items() if str(replica) in c['replica_arms']];arms={}
        for arm in plan['key_endpoints']:
            known=[s for s in ids if all((s,r,arm) in values for r in (1,replica))]
            generated=[s for s in ids if all((s,r,arm) in results for r in (1,replica))]
            arms[arm]=dict(expected_n=len(ids),known_pairs=len(known),correctness_flip_ids=[s for s in known if values[s,1,arm]!=values[s,replica,arm]],
                repeated_gain_ids=[s for s in known if values[s,replica,arm]>values[s,1,arm]],repeated_loss_ids=[s for s in known if values[s,replica,arm]<values[s,1,arm]],
                final_text_changed_ids=[s for s in generated if results[s,1,arm]['predicted_answer']!=results[s,replica,arm]['predicted_answer']],
                same_seed_pairs=sum(results[s,1,arm].get('seed')==results[s,replica,arm].get('seed') for s in generated),
                gpu_pairs=Counter(f"{results[s,1,arm].get('gpu_id')}->{results[s,replica,arm].get('gpu_id')}" for s in generated))
        pair_results={}
        for name,pair in plan['analysis']['primary_pairs'].items():
            pair_results[name]={}
            for rep in (1,replica):
                known=[s for s in ids if all((s,rep,a) in values for a in pair)]
                pair_results[name][str(rep)]=dict(known_pairs=len(known),net=sum(values[s,rep,pair[0]]-values[s,rep,pair[1]] for s in known))
        output[label]=dict(n=len(ids),case_ids=ids,arms=arms,primary_pairs=pair_results,
            interpretation='Descriptive end-to-end execution/GPU check. The cross-GPU and same-GPU cohorts differ; do not call their flip-rate difference an isolated GPU causal effect.')
    return output


def cost(path,start_event,end_event):
    rows=read_rows(path);starts={};ends={}
    for r in rows:
        if r.get('event')==start_event:
            if r['request_id'] in starts:raise ValueError('Duplicate request start')
            starts[r['request_id']]=r
        if r.get('event')==end_event:
            if r['request_id'] in ends:raise ValueError('Duplicate request end')
            ends[r['request_id']]=r
    usage=[r.get('usage') or (r.get('response') or {}).get('usage') for r in ends.values()];usage=[u for u in usage if isinstance(u,dict)]
    return dict(path=str(path),physical_requests=len(starts),settled_requests=len(ends),unknown_request_ids=sorted(starts.keys()-ends.keys()),
        orphan_end_ids=sorted(ends.keys()-starts.keys()),failed_request_ids=[rid for rid,r in ends.items() if r.get('success') is False or r.get('outcome')=='unknown'],
        usage_known_requests=len(usage),prompt_tokens=sum(u.get('prompt_tokens',0) or 0 for u in usage),completion_tokens=sum(u.get('completion_tokens',0) or 0 for u in usage),total_tokens=sum(u.get('total_tokens',0) or 0 for u in usage),
        image_exposures=sum(r.get('image_count',0) or 0 for r in ends.values()),by_stage=dict(Counter(r.get('stage','judge') for r in starts.values())))


def anomalous_ids(cases):
    p=ROOT/'research/results/T022/provenance/pdf_resource_audit.json';audit=json.loads(p.read_text());ids=[]
    for row in audit['affected_samples']:
        sid=row['sample_id']
        if sid not in cases:raise ValueError('PDF anomaly identity missing')
        sample=analysis_case(cases[sid])['input']
        if any(sample[k]!=row[k] for k in ('doc_id','question','evidence_pages')):raise ValueError('PDF anomaly binding differs')
        ids.append(sid)
    if len(ids)!=19 or len(set(ids))!=19:raise ValueError('Frozen PDF anomaly cohort changed')
    return ids,dict(path=str(p),sha256=sha(p),excluded_only_in_sensitivity=True,main_denominator_unchanged=True)


def export_csv(path,cases,arms,values,vectors):
    terms=[k for k in vectors if k.startswith('pair:') or ':anchor:' in k]
    fields=['sample_id','dataset_index','gpu_assignment','group',*[f'score:{a}' for a in arms],*terms]
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for sid,c in cases.items():
            r={k:c.get(k) for k in ('sample_id','dataset_index','gpu_assignment','group')}
            for a in arms:r['score:'+a]=values.get((sid,1,a))
            for name in terms:
                v=vectors[name];active=[a for a,w in zip(arms,v) if w]
                r[name]=sum(values[sid,1,a]*w for a,w in zip(arms,v) if w) if all((sid,1,a) in values for a in active) else None
            writer.writerow(r)


def analyze(args):
    plan,ph,cases=load_plan(args);arms=plan['arms'];results=indexed_results(args,cases,ph);scores=indexed_scores(args,cases,results,ph)
    values={k:float(s['score']) for k,s in scores.items() if s.get('unresolved_judge') is False and s.get('score') in (0,1)}
    vectors,metadata,cubes,identities=contrasts(plan);primary=['pair:'+k for k in plan['analysis']['primary_pairs']]
    reps=plan['analysis']['bootstrap_repetitions'];seed=plan['analysis']['bootstrap_seed'];ids=list(cases)
    bad,proof=anomalous_ids(cases)
    groups={'full1091':ids,'exclude_known_pdf_anomalies':[s for s in ids if s not in set(bad)]}
    views={name:analyze_view(ss,cases,values,arms,vectors,reps,seed,primary) for name,ss in groups.items()}
    limited={k:v for k,v in vectors.items() if k.startswith('pair:') or k.startswith('accuracy:')}
    for gpu in (1,2):
        ss=[s for s in ids if cases[s]['gpu_assignment']==gpu]
        views['gpu_'+str(gpu)]=analyze_view(ss,cases,values,arms,limited,reps,seed,primary)
    for group in ('answerable','NA'):
        ss=[s for s in ids if (analysis_case(cases[s])['input']['answer']=='Not answerable')==(group=='NA')]
        views[group]=analyze_view(ss,cases,values,arms,limited,reps,seed,primary)
    historical_arms=['sd','sdp','docmemo'];oldvals={(sid,1,a):float(c['historical_scores'][a]) for sid,c in cases.items() for a in historical_arms}
    oldvectors={'sdp_minus_sd':[-1,1,0],'sdp_minus_docmemo':[0,1,-1]}
    historical=analyze_view(ids,cases,oldvals,historical_arms,oldvectors,reps,seed)
    historical['correct_counts']={a:sum(c['historical_scores'][a] for c in cases.values()) for a in historical_arms};historical['fixed_results_preserved']=True
    agreements={}
    for new,old in [('s0c0p0','sd'),('s1c1p1','sdp'),('docmemo_native','docmemo')]:
        known=[s for s in ids if (s,1,new) in values]
        agreements[new]=dict(historical_method=old,known_n=len(known),correctness_changed_ids=[s for s in known if values[s,1,new]!=cases[s]['historical_scores'][old]],historical_correct=historical['correct_counts'][old],new_correct=sum(values[s,1,new] for s in known) if len(known)==len(ids) else None)
    executions={a:dict(expected_n=len(ids),generated_n=sum((s,1,a) in results for s in ids),failure_n=sum(results[s,1,a]['execution_status']=='failed' for s in ids if (s,1,a) in results),unresolved_judge_ids=[s for s in ids if (s,1,a) in scores and scores[s,1,a].get('unresolved_judge')]) for a in arms}
    costs=dict(generation=cost(args.plan.parent/'physical_requests.jsonl','start','end'),judge=cost(args.judge_requests,'request_start','request_end'))
    document=dict(task='T029',version='full_factorial_statistics_v1',created_utc=datetime.now(timezone.utc).isoformat(),plan_sha256=ph,
        primary_confirmatory_view='full1091',other_views_scope='Sensitivity and subgroup diagnostics are exploratory; no separate confirmatory subgroup claims.',
        cases=len(cases),arms=arms,expected_jobs=plan['expected_jobs'],expected_primary_jobs=plan['expected_primary_jobs'],generated_jobs=len(results),scored_jobs=len(scores),resolved_scores=len(values),
        contrasts_metadata=metadata,cubes=cubes,decomposition_identities=identities,views=views,execution=executions,costs=costs,
        repeat_diagnostics=repeats(plan,cases,results,values),historical_fixed=historical,old_new_agreement=agreements,
        pdf_anomaly_sensitivity=dict(case_ids=bad,**proof),judgment_sources=dict(Counter(s['judgment_source']['kind'] for s in scores.values())),
        limitations=['All principal effects are on this full fixed benchmark, not a new-dataset novelty claim.',
            'N/O/Q are declared existing implementation bundles; do not rename Q as a novel reading algorithm.',
            'TIA isolates the declared text/image/prompt factors only at C0N1O1 with common actual navigation.',
            'The summary factor replaces existing resources/production bundles; PDF text/thinking/extraction effects within that bundle are not separately identified.',
            'Failure-zero rows remain in every denominator; invalid/unknown judge outcomes remain unknown.',
            'Old vs new scores and GPU/execution repeats are reported separately; neither old positive point difference is assumed to be a stable advantage.'],
        bindings=dict(plan_path=str(args.plan.resolve()),grading_freeze_sha256=sha(args.plan.parent/'grading_freeze.json') if (args.plan.parent/'grading_freeze.json').exists() else None,
            scores_sha256=sha(args.scores) if args.scores.exists() else None,result_files=[dict(path=str(p),sha256=sha(p)) for p in result_paths(args,cases) if p.exists()]))
    args.output.parent.mkdir(parents=True,exist_ok=True);save(args.output,document)
    export_csv(args.output.parent/'per_case_contributions.csv',cases,arms,values,vectors)
    return document


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,default=OUT/'plan.json');p.add_argument('--results',type=Path)
    p.add_argument('--scores',type=Path,default=OUT/'judgments.jsonl');p.add_argument('--judge-requests',type=Path,default=OUT/'judge_requests.jsonl');p.add_argument('--output',type=Path,default=OUT/'metrics.json')
    a=p.parse_args();r=analyze(a);print(json.dumps(dict(cases=r['cases'],generated=r['generated_jobs'],resolved=r['resolved_scores'],output=str(a.output))))

if __name__=='__main__':main()
