"""Complete-cohort T048 technical-recovery reporting; no model requests.

Old T045 output/unknown receipts are preserved. This is an exposed development
comparison across a disclosed service restart, never an uninterrupted T045 run.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import io
from itertools import combinations
import json
from pathlib import Path
from src.t045.analysis import PAIR_FIELDS,paired_comparisons
from src.t048.common import ARMS,REFERENCE_ARMS,ART,OUT,digest,rows,save,sha,load_frozen,usage_cost
from src.t048 import grade as g

METHODS=('A_sd','C_hybrid','C2_zero_bm25_fallback','E_plain','F_context',*ARMS)
EXPECTED_COUNTS={'interface':6,'formal':160}
BOOTSTRAP_REPLICATES=20_000
BOOTSTRAP_SEED=20261028048
COST_FIELDS=('calls','prompt_tokens','completion_tokens','unknown_usage_calls','image_exposures',
             'image_blocks_sent','requested_candidates','generated_candidates','length_choices','model_http_seconds')


def decision(summary):
    return dict(status='descriptive_complete_recovery' if summary['status']=='complete' else 'withheld_incomplete_or_invalid',
                innovation_claim=False,sota_claim=False,automatic_actions=[],
                primary_comparisons=['B_doclens - A_sd','D_docpilot - A_sd'],
                other_comparisons='Descriptive; no method selected or hypotheses changed from these scores.',
                source_review_required=True,
                limitations=['The original T045 server was interrupted. T048 is a separately frozen technical recovery, not a continuous original T045 execution.',
                             'All examples are exposed internal development data; this cannot establish independent confirmation or external SOTA.',
                             'DocLens uses its native candidate multiplicity and DocPilot is an adapted framework, not a reproduction of the full trained paper system.',
                             'The prelaunch T045 DocPilot OCR JSON provenance gap remains a gap. Post-start receipts and a new freeze cannot prove the original missing prelaunch hashes.',
                             'Original unknown generation attempts remain unknown even when an exact replacement supplies a known result. Unknown usage is not reconstructed.',
                             'Execution success means a valid extracted answer, not proof that DocPilot reached a verified native terminal state.',
                             'Question-level exact McNemar assumes independent discordances. The PDF-cluster bootstrap preserves physical-PDF dependence.',
                             'Shared and historical inference is attributed to each full method. Recovery expense and CPU replay do not establish standalone latency or throughput.'])


def aggregate_cost(costs,*,prior_unknown=0):
    def numeric(v):
        import math
        return type(v) in (int,float) and math.isfinite(v) and v>=0
    result=dict(records=len(costs),prior_unknown_http_calls=prior_unknown)
    for key in COST_FIELDS:
        values=[c.get(key) for c in costs];valid=[v for v in values if numeric(v)]
        result[key]=sum(valid) if len(valid)==len(values) else None
        result[key+'_recorded_subtotal']=sum(valid)
    if result['unknown_usage_calls']!=0:
        result['prompt_tokens']=result['completion_tokens']=None
    if prior_unknown:
        result['generated_candidates']=None
    return result


def cost_errors(result):
    reference,new=result.get('reference_cost'),result.get('new_cost')
    if not isinstance(reference,dict) or not isinstance(new,dict):
        return ['Missing independent inherited/new cost records']
    errors=[]
    for key in COST_FIELDS:
        x,y,total=reference.get(key),new.get(key),result.get(key)
        if type(x) not in (int,float) or type(y) not in (int,float) or x<0 or y<0:
            errors.append('Invalid recorded cost subtotal: '+key)
        elif total!=x+y:
            errors.append('Full method cost is not inherited + new: '+key)
    old_known=result.get('reused_http_calls');old_unknown=result.get('prior_unknown_http_calls')
    fresh=result.get('new_http_calls');replayed=result.get('replayed_http_calls')
    if any(type(v) is not int or v<0 for v in (old_known,old_unknown,fresh,replayed)):
        errors.append('Invalid physical/replay count partition')
    elif (reference.get('calls')!=old_known or new.get('calls')!=fresh
          or result.get('calls')!=old_known+fresh or old_unknown>old_known or replayed>old_known-old_unknown):
        errors.append('Replay counted as extra physical cost or old unknown omitted')
    if type(old_unknown) is int and reference.get('unknown_usage_calls',-1)<old_unknown:
        errors.append('Original unknown usage was converted to known')
    if type(result.get('calls')) is int and result['calls']>64:
        errors.append('Per-case physical 64-call budget exceeded')
    if result.get('generation_source')=='reference_reuse' and (fresh!=0 or replayed!=0 or old_unknown!=0):
        errors.append('Completed output reuse unexpectedly sends/replays new generation')
    for name,cost in (('reference_request_ids',reference),('new_request_ids',new)):
        ids=result.get(name)
        if (not isinstance(ids,list) or ids!=cost.get('request_ids') or len(ids)!=cost.get('calls')
                or len(set(ids))!=len(ids)):
            errors.append('Physical request attribution differs: '+name)
    if set(result.get('new_request_ids',[])) & set(result.get('reference_request_ids',[])):
        errors.append('New/old physical request identifiers overlap')
    return errors


def grade_basic(label,result,truth,ph,reference):
    if any(label.get(k)!=v for k,v in g.base_record(result,truth,ph).items()):
        raise ValueError('New label full generation/GT/configuration binding differs')
    if label.get('unresolved_judge') is not False or not g.binary(label.get('score')):
        raise RuntimeError('Unresolved/invalid standing judge')
    source=label.get('judgment_source')
    if source in ('reference_judgment_reuse','execution_failure_zero'):
        g.validate_prior(label,result,truth,ph,reference=reference)
    elif source=='standing_evaluator':
        if (result['execution_status']!='success' or not g.valid_raw_judgment(label.get('raw_judgment'),truth,result['predicted_answer'])
                or label['raw_judgment']['score']!=label['score']
                or not isinstance(label.get('judge_request_ids'),list)
                or not 1<=len(label['judge_request_ids'])<=2
                or label.get('new_judge_physical_requests')!=len(label['judge_request_ids'])):
            raise ValueError('Standing raw label/physical request attribution differs')
    else:
        raise ValueError('Unknown recovery judgment source')


def analyze_data(plan,public_cases,truth_cases,references,generations,judgments,*,plan_sha256,
                 splits=('interface','formal'),expected_counts=None,bootstrap_replicates=BOOTSTRAP_REPLICATES,
                 force_progress=False):
    counts=EXPECTED_COUNTS if expected_counts is None else expected_counts
    if not splits or len(set(splits))!=len(splits) or any(s not in EXPECTED_COUNTS for s in splits):
        raise ValueError('Choose unique interface/formal splits')
    summary=dict(experiment='T048',status='progress_only',research_only=True,
        model='Qwen3.5-9B',judge='gpt-6-luna',plan_sha256=plan_sha256,
        original_continuous_T045=False,technical_recovery=True,
        requested_splits=list(splits),expected_counts={s:counts[s] for s in splits},
        denominator_policy='All fixed cases and all seven methods; any missing/unknown result or invalid/unresolved label withholds every effect and ranking.',
        bootstrap=dict(unit='physical_pdf_sha256',replicates=bootstrap_replicates,seed=BOOTSTRAP_SEED),
        progress={},validation_errors=[])
    errors=summary['validation_errors']
    try:
        public=g.index_cases(public_cases,'public');truth=g.index_cases(truth_cases,'truth');refs=g.index_cases(references,'private reference')
        generated=g.index_arms(generations,'recovery result');graded=g.index_arms(judgments,'recovery label')
    except (ValueError,KeyError,TypeError) as exc:
        errors.append(str(exc));summary['status']='invalid_progress_only';summary['decision']=decision(summary);return summary
    if list(public)!=list(truth) or list(public)!=list(refs):errors.append('Frozen public/private identities/order differ')
    if list(plan.get('arms',[]))!=list(ARMS) or plan.get('model')!='Qwen3.5-9B':errors.append('Frozen arms/backbone differ')
    if any(sid not in public for _,sid in (*generated,*graded)) or not set(graded)<=set(generated):errors.append('Foreign/orphan recovery result/label')
    scores={arm:{} for arm in METHODS};original={arm:{} for arm in REFERENCE_ARMS}
    complete=True
    for split in splits:
        selected=[c for c in public_cases if c.get('split')==split]
        progress=dict(expected_samples=counts[split],baseline_settled={arm:0 for arm in REFERENCE_ARMS},
            recovered={arm:dict(generations=0,settled_labels=0) for arm in ARMS},missing_records=[],unresolved_labels=[],invalid_records=[])
        if len(selected)!=counts[split]:errors.append(f'{split} denominator differs: {len(selected)} != {counts[split]}')
        for case in selected:
            sid=case['sample_id']
            try:
                true=truth[sid];container=refs[sid]
                if any(case.get(k)!=true.get(k) for k in ('sample_id','split','pdf_sha256')):raise ValueError('Public/private cohort identity differs')
                inp={k:true['input'][k] for k in ('doc_id','question')}
                if case.get('input_sha256')!=digest(inp) or any(case.get(k)!=v for k,v in inp.items()):raise ValueError('Public generation input differs from question/docid-only projection')
                for arm in REFERENCE_ARMS:
                    ref=g.reference_entry(true,container,arm)
                    if ref is None or ref.get('judgment') is None:raise ValueError('Frozen baseline lacks complete generation/settled label: '+arm)
                    original[arm][sid]=ref['generation'];scores[arm][sid]=int(ref['judgment']['score']);progress['baseline_settled'][arm]+=1
                for arm in ARMS:
                    key=arm,sid;result=generated.get(key);label=graded.get(key);reference=g.reference_entry(true,container,arm)
                    if result is None:
                        progress['missing_records'].append(dict(arm=arm,sample_id=sid,kind='generation'));continue
                    progress['recovered'][arm]['generations']+=1
                    g.validate_result(result,case,true,plan_sha256)
                    binding_errors=cost_errors(result)
                    if binding_errors:raise ValueError('; '.join(binding_errors))
                    g.reusable_reference(result,true,reference)
                    if label is None:
                        progress['missing_records'].append(dict(arm=arm,sample_id=sid,kind='judgment'));continue
                    if label.get('unresolved_judge') is not False:
                        progress['unresolved_labels'].append(dict(arm=arm,sample_id=sid));continue
                    grade_basic(label,result,true,plan_sha256,reference)
                    scores[arm][sid]=int(label['score']);progress['recovered'][arm]['settled_labels']+=1
            except (ValueError,RuntimeError,KeyError,TypeError,OSError) as exc:
                errors.append(f'{sid}: {exc}');progress['invalid_records'].append(sid)
        progress['complete']=(len(selected)==counts[split] and not progress['missing_records'] and not progress['unresolved_labels']
            and not progress['invalid_records'] and all(v['settled_labels']==counts[split] for v in progress['recovered'].values())
            and all(n==counts[split] for n in progress['baseline_settled'].values()))
        complete=complete and progress['complete'];summary['progress'][split]=progress
    if errors:summary['status']='invalid_progress_only'
    elif complete and not force_progress and 'formal' not in splits:summary['status']='interface_complete_no_effects'
    elif complete and not force_progress:
        summary['status']='complete';summary['effects']={}
        selected=[truth[c['sample_id']] for c in public_cases if c['split']=='formal']
        def describe(cases):
            ids=[c['sample_id'] for c in cases];n=len(ids)
            effect=dict(n=n,physical_pdf_clusters=len({c['pdf_sha256'] for c in cases}),arms={})
            for arm in METHODS:
                correct=sum(scores[arm][sid] for sid in ids)
                records=[original[arm][sid] if arm in REFERENCE_ARMS else generated[arm,sid] for sid in ids]
                effect['arms'][arm]=dict(correct=correct,incorrect=n-correct,accuracy_percent=100*correct/n,
                    execution_failures=sum(r['execution_status']=='failed' for r in records))
            effect['ranking']=sorted([dict(method=arm,**effect['arms'][arm]) for arm in METHODS],key=lambda r:(-r['correct'],METHODS.index(r['method'])))
            for rank,row in enumerate(effect['ranking'],1):row['rank']=1+sum(other['correct']>row['correct'] for other in effect['ranking'])
            paired=paired_comparisons(cases,scores,list(METHODS),'formal',replicates=bootstrap_replicates,seed=BOOTSTRAP_SEED)
            for pair in paired:pair['comparison_role']='primary' if pair['arm_a']=='A_sd' and pair['arm_b'] in ARMS else 'descriptive'
            effect['paired']=paired;effect['primary']=[p for p in paired if p['comparison_role']=='primary']
            effect['cost']={arm:dict(frozen_reference_generation=aggregate_cost([original[arm][sid] for sid in ids]),
                note='Missing receipt fields stay unknown; candidate/image-block totals are not inferred from call counts.') for arm in REFERENCE_ARMS}
            for arm in ARMS:
                records=[generated[arm,sid] for sid in ids];unknown=sum(r['prior_unknown_http_calls'] for r in records)
                effect['cost'][arm]=dict(new_recovery_physical_generation=aggregate_cost([r['new_cost'] for r in records]),
                    prior_generation_attributed=aggregate_cost([r['reference_cost'] for r in records],prior_unknown=unknown),
                    complete_method_and_technical_attempts=aggregate_cost(records,prior_unknown=unknown),
                    cpu_replay_calls=sum(r['replayed_http_calls'] for r in records),
                    note='CPU replay sends no HTTP and is not extra model work. Full expense includes the preserved original unknown attempt and the exact replacement. Unknown original tokens/candidates remain unknown; concurrent/reused elapsed time is not a latency comparison.')
            return effect
        effect=describe(selected)
        effect['by_group']={group:describe([c for c in selected if c.get('group','unspecified')==group]) for group in sorted({c.get('group','unspecified') for c in selected})}
        sources={c['sample_id']:' | '.join(arm+'='+generated[arm,c['sample_id']]['generation_source'] for arm in ARMS) for c in selected}
        effect['by_generation_source']={kind:describe(group) for kind in sorted(set(sources.values())) if (group:=[c for c in selected if sources[c['sample_id']]==kind])}
        failures={c['sample_id']:'both_recovered_outcomes_success' if all(generated[arm,c['sample_id']]['execution_status']=='success' for arm in ARMS) else 'at_least_one_execution_failure' for c in selected}
        effect['by_pipeline_execution']={kind:describe(group) for kind in sorted(set(failures.values())) if (group:=[c for c in selected if failures[c['sample_id']]==kind])}
        for strata in ('by_group','by_generation_source','by_pipeline_execution'):
            for index,pair in enumerate(effect['paired']):
                for key in ('n','b_wins','b_losses','net_correct'):
                    if sum(value['paired'][index][key] for value in effect[strata].values())!=pair[key]:raise AssertionError('Disjoint strata do not reconstruct paired effect')
        summary['effects']['formal']=effect
    summary['decision']=decision(summary)
    return summary


def write_report(directory,summary,suffix=''):
    directory=Path(directory);save(directory/f'summary{suffix}.json',summary);save(directory/f'decision{suffix}.json',summary['decision'])
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=(*PAIR_FIELDS,'comparison_role'),lineterminator='\n');writer.writeheader()
    for effect in summary.get('effects',{}).values():writer.writerows(effect['paired'])
    path=directory/f'paired{suffix}.csv';temp=path.with_suffix('.csv.tmp');temp.write_text(stream.getvalue());temp.replace(path)


def analyze_directory(directory=OUT,*,split='all',force_progress=False):
    directory=Path(directory);plan,ph,public=load_frozen(directory)
    watched=[directory/'judgments.jsonl',directory/'generation_requests.jsonl',directory/'judge_requests.jsonl']+[directory/'arms'/arm/'results.jsonl' for arm in ARMS]
    before={str(p):sha(p) if p.exists() else None for p in watched}
    truth=rows(plan['artifacts']['truth_cases']['path']);refs=rows(plan['artifacts']['reference_cases']['path'])
    results=[r for arm in ARMS for r in rows(directory/'arms'/arm/'results.jsonl')];labels=rows(directory/'judgments.jsonl')
    summary=analyze_data(plan,public,truth,refs,results,labels,plan_sha256=ph,
        splits=('interface','formal') if split=='all' else (split,),force_progress=force_progress)
    errors=[]
    try:
        journal=g.Journal(plan,ph,art=ART,out=directory)
        ti=g.index_cases(truth,'truth');ri=g.index_cases(refs,'reference');generated=g.index_arms(results,'result')
        for label in labels:
            sid,arm=label['sample_id'],label['arm']
            with redirect_stdout(io.StringIO()):g.validate_prior(label,generated[arm,sid],ti[sid],ph,reference=g.reference_entry(ti[sid],ri[sid],arm),journal=journal)
        old_events=rows(plan['artifacts']['original_judge_requests']['path']);old_starts=[r for r in old_events if r.get('event')=='start']
        if len(old_starts)!=plan['original_judge_physical_calls']:raise ValueError('Frozen original judge count differs')
        summary['judge_accounting']=dict(original_T045_physical_calls=len(old_starts),new_T048_physical_calls=len(journal.starts),
            original_plan_total_physical_calls=len(old_starts)+len(journal.starts),original_plan_total_cap=2200,new_T048_cap=400,
            reused_old_labels=sum(r.get('judgment_source')=='reference_judgment_reuse' for r in labels),
            new_usage=aggregate_judge_usage(list(journal.ends.values())))
        # The replay recorder audit must pass independently before final effects.
        receipt=directory/'generation_audit.json'
        summary['generation_audit_required']=True
        if receipt.exists():
            audit=json.loads(receipt.read_text());summary['generation_audit']=audit
            if (audit.get('plan_sha256')!=ph or audit.get('passed') is not True
                    or audit.get('errors',[]) or audit.get('validation_errors',[])):
                errors.append('Generation/recovery audit did not pass')
            expected={str(p):before[str(p)] for p in watched if p.name=='results.jsonl' or p.name=='generation_requests.jsonl'}
            if audit.get('bound_output_sha256')!=expected:errors.append('Generation audit does not bind this exact output snapshot')
        elif summary['status']=='complete':errors.append('Complete effects require independent generation/replay audit')
    except (ValueError,RuntimeError,KeyError,TypeError,OSError) as exc:errors.append(str(exc))
    after={str(p):sha(p) if p.exists() else None for p in watched}
    if before!=after:errors.append('Live outputs changed during read; rerun on a stable snapshot')
    if errors:summary['validation_errors'].extend(errors);summary['status']='invalid_progress_only';summary.pop('effects',None)
    summary['decision']=decision(summary);return summary


def aggregate_judge_usage(ends):
    costs=[usage_cost(r.get('usage')) for r in ends];unknown=sum(c['unknown_usage_calls'] for c in costs)
    result=dict(unknown_usage_calls=unknown)
    for key in ('prompt_tokens','completion_tokens'):
        subtotal=sum(c[key] for c in costs);result[key+'_recorded_subtotal']=subtotal;result[key]=subtotal if not unknown else None
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--split',choices=('all','interface','formal'),default='all');parser.add_argument('--progress',action='store_true');args=parser.parse_args()
    try:summary=analyze_directory(split=args.split,force_progress=args.progress)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:summary=dict(experiment='T048',status='invalid_progress_only',validation_errors=[str(exc)]);summary['decision']=decision(summary)
    write_report(OUT,summary,'' if args.split=='all' else '_'+args.split);print(json.dumps(dict(status=summary['status'],validation_errors=summary['validation_errors'])))


if __name__=='__main__':main()
