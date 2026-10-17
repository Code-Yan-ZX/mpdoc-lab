"""Reproduce T017 paired accuracy, uncertainty, costs, and expansion gate."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t014.common import read_rows,identity,sha256,write_json,write_jsonl
from src.t015.analyze import correct,paired,explicit_refusal

DEST=ROOT/'research/results/T017'


def index(path):
    rows=read_rows(path); out={r['sample_id']:r for r in rows}
    if len(out)!=len(rows): raise ValueError('Duplicate sample IDs')
    return out


def main(args):
    cohort=index(DEST/'cohort.jsonl'); expected=set(cohort)
    predictions={'A':index(DEST/'A_predictions.jsonl'),**{a:index(args.directory/f'{a}_predictions.jsonl') for a in ['B','C']}}
    evaluations={a:index(DEST/f'{a}_eval_gpt6luna.jsonl') for a in ['A','B','C']}
    for a in predictions:
        assert set(predictions[a])==set(evaluations[a])==expected
        for sid in expected:
            p,e=predictions[a][sid],evaluations[a][sid]
            assert identity(p)==identity(e)==identity(cohort[sid])
            assert p['final_answer']==e['predicted_answer']
            assert e.get('judge_model')=='gpt-6-luna'
            assert e.get('score') in [0,1] and not e.get('error')
    groups={'all':expected,'answerable':{s for s in expected if cohort[s]['stratum']!='NA'},
            'NA':{s for s in expected if cohort[s]['stratum']=='NA'},
            'single_or_no_evidence':{s for s in expected if cohort[s]['stratum']=='single'},
            'multi':{s for s in expected if cohort[s]['stratum']=='multi'},
            **{g:{s for s in expected if cohort[s]['question_type']==g} for g in ['calculation','comparison','other']}}
    scores={}
    for a in predictions:
        scores[a]={}
        for name,ids in groups.items():
            n=len(ids); good=sum(correct(evaluations[a][s]) for s in ids)
            scores[a][name]=dict(n=n,correct=good,accuracy_pct=100*good/n if n else None,
                explicit_refusals=sum(explicit_refusal(predictions[a][s]['final_answer']) for s in ids),
                wrong_refusals=sum(cohort[s]['stratum']!='NA' and explicit_refusal(predictions[a][s]['final_answer']) and not correct(evaluations[a][s]) for s in ids))
            tagged_refusals={s for s in ids if explicit_refusal(predictions[a][s]['final_answer']) or
                (predictions[a][s]['final_answer']==cohort[s]['baseline_answer'] and cohort[s]['legacy_qa']['response_type']=='not_answerable')}
            scores[a][name].update(explicit_or_inherited_legacy_tag_refusals=len(tagged_refusals),
                wrong_explicit_or_inherited_legacy_tag_refusals=sum(cohort[s]['stratum']!='NA' and not correct(evaluations[a][s]) for s in tagged_refusals))
    comparisons={}
    for a,b in [('C','B'),('C','A'),('B','A')]:
        comparisons[f'{a}-{b}']={name:paired(evaluations[a],evaluations[b],ids,resamples=100000,seed=20261017) for name,ids in groups.items()}
    trace_rows=read_rows(args.directory/'traces.jsonl')
    traces={(t['sample_id'],t['policy']):t for t in trace_rows}
    assert len(traces)==2*len(expected)
    cost={}; diagnostics={}; page_records=[]
    for policy,a in [('generic','B'),('constraint','C')]:
        ts=[traces[s,policy] for s in sorted(expected)]
        calls=[c for t in ts for c in t['calls']]
        physical=[c for c in calls if c.get('physical_request')]
        cost[a]=dict(logical_calls=len(calls),physical_requests=len(physical),cache_hits=sum(c.get('cache_reused',False) for c in calls),
            tokens={k:sum(c['usage'][k] for c in calls) for k in ['prompt_tokens','completion_tokens','total_tokens']},
            physical_tokens=sum(c['usage']['total_tokens'] for c in physical),
            mean_tokens=sum(c['usage']['total_tokens'] for c in calls)/len(ts),
            maximum_input_tokens=max(c['usage']['prompt_tokens'] for c in calls),
            image_presentations=sum(len(c['pages']) for c in calls),
            initial_page_instances=sum(len(t['initial_pages']) for t in ts),
            new_page_instances=sum(len(t['new_pages']) for t in ts),
            final_page_instances=sum(len(t['final_pages']) for t in ts),
            retained_model_seconds=sum(c['seconds'] for c in physical),
            sample_wall_seconds_sum=sum(t['seconds'] for t in ts),
            note='Incremental to frozen legacy; nominal tokens include cache replay; model seconds sum is not parallel wall time.')
        finals=[t['final'] for t in ts]
        diagnostics[a]=dict(revised=sum(t['revised'] for t in ts),retained_baseline=sum(not t['revised'] for t in ts),
            requested_revisions=sum(f['requested_revise'] is True for f in finals),
            rejected_revisions=sum(f['requested_revise'] is True and not f['revised'] for f in finals),
            final_format_failures=sum(not f['parse_valid'] for f in finals),
            intermediate_format_failures=sum(not c['parse_valid'] for c in calls if c['stage']!='final'),
            finish_reasons=dict(Counter(c['finish_reason'] for c in calls)),
            final_status=dict(Counter(f['status'] for f in finals)),
            runtime_stop_reasons=dict(Counter(t['stop_reason'] for t in ts)),
            completed_rounds=dict(Counter(str(t['completed_rounds']) for t in ts)),
            would_stop_rounds=sum(s['would_stop'] for t in ts for s in t['rounds']),
            query_fallback_rounds=sum(s['query_fallback_to_original'] for t in ts for s in t['rounds']),
            selection_fallback_rounds=sum(s.get('selection_result',{}).get('fallback',False) for t in ts for s in t['rounds']),
            calculation_checks=sum(f.get('calculation_check',{}).get('checked',False) for f in finals),
            invalid_calculations=sum(f.get('calculation_check',{}).get('provided',False) and not f.get('calculation_check',{}).get('valid',False) for f in finals))
        for t in ts:
            gt=set(t['input']['evidence_pages'])
            for i,step in enumerate(t['rounds']):
                added=set(step.get('selected_pages',[]))
                if not added: continue
                after=(t['rounds'][i+1]['state'] if i+1<len(t['rounds']) else t['final'])
                facts=[f for f in after['facts'] if f['page'] in added]
                page_records.append(dict(sample_id=t['sample_id'],arm=a,round=step['round'],query=step['query'],
                    new_pages=sorted(added),outside_legacy_top30=sorted(added-set(cohort[t['sample_id']]['candidate_pages'])),
                    annotated_page_increment=sorted(added & gt),reported_fact_pages=sorted({f['page'] for f in facts}),
                    reported_facts=facts,limit='Annotation overlap and model reports are proxies, not independently verified useful facts.'))
    transitions=[]
    for sid in sorted(expected):
        transitions.append(dict(sample_id=sid,input=cohort[sid]['input'],question_type=cohort[sid]['question_type'],
            correct={a:correct(evaluations[a][sid]) for a in evaluations},
            predictions={a:predictions[a][sid]['final_answer'] for a in predictions},
            revisions={a:traces[sid,p]['final'] for a,p in [('B','generic'),('C','constraint')]},
            new_pages={a:traces[sid,p]['new_pages'] for a,p in [('B','generic'),('C','constraint')]}))
    quality=json.loads((args.directory/'audit.json').read_text())['quality']
    increments={}
    for arm in ['B','C']:
        items=[r for r in page_records if r['arm']==arm]
        increments[arm]=dict(supplementary_readings=len(items),new_page_instances=sum(len(r['new_pages']) for r in items),
            outside_legacy_top30_instances=sum(len(r['outside_legacy_top30']) for r in items),
            annotated_page_increment=sum(len(r['annotated_page_increment']) for r in items),
            readings_with_annotated_increment=sum(bool(r['annotated_page_increment']) for r in items),
            reported_fact_page_instances=sum(len(r['reported_fact_pages']) for r in items),
            readings_with_reported_new_facts=sum(bool(r['reported_facts']) for r in items),
            limitation='Model fact reports and page annotations are separate diagnostic proxies, not a count of independently verified useful facts.')
    retained_physical=[]
    # Count physical calls only at their immutable generation origin. The
    # published smoke/boundary/study are local re-parses of those same calls.
    for label in ['smoke_v1','smoke_v2','smoke_v3','boundary_v2','boundary_v3','study_generated']:
        path=DEST/label/'traces.jsonl'
        if path.exists(): retained_physical.extend(c for t in read_rows(path) for c in t['calls'] if c.get('physical_request'))
    capacity=DEST/'capacity_probe.json'
    if capacity.exists(): retained_physical.append(json.loads(capacity.read_text())['call'])
    format_probe=DEST/'format_probe.json'
    if format_probe.exists():
        fp=json.loads(format_probe.read_text())
        retained_physical.append(fp.get('call',fp.get('record')))
    format_probe_v3=DEST/'format_probe_v3.json'
    if format_probe_v3.exists(): retained_physical.extend(json.loads(format_probe_v3.read_text())['calls'])
    experiment_cost=dict(retained_physical_requests=len(retained_physical),
        retained_physical_tokens=sum(c['usage']['total_tokens'] for c in retained_physical),
        includes='all original smoke/boundary versions, original study generation and output-contract/capacity probes; local reprojections add zero model calls; baseline history and judge costs separate',
        failures='No SDK retries are enabled for generation; failures, if any, require preserved separate attempt accounting.')
    cb=comparisons['C-B']['all']; ca=comparisons['C-A']['all']; ca_a=comparisons['C-A']['answerable']
    gates=dict(quality=quality['passed'],C_minus_B_at_least_2pp=cb['delta_pp']>=2,
        C_minus_B_CI_lower_positive=cb['paired_bootstrap_ci95_pp'][0]>0,
        C_minus_A_nonnegative=ca['delta_pp']>=0,C_minus_A_answerable_at_least_minus_1pp=ca_a['delta_pp']>=-1)
    gate=dict(checks=gates,expand_1091=all(gates.values()),decision='expand' if all(gates.values()) else 'stop_current_pilot_without_full_expansion',
        analysis_scope='Exploratory development-data comparisons; no correction for multiple subgroup tests.')
    metrics=dict(n_samples=len(expected),scores=scores,paired=comparisons,cost=cost,diagnostics=diagnostics,gate=gate,
        evidence_increments=increments,experiment_generation_cost=experiment_cost,
        inference='100000 aligned-difference bootstrap draws, seed20261017; exact two-sided McNemar',
        legacy_cost='Historical exact request/usage/finish not recoverable; incremental cost does not treat them as zero.',
        sources={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),DEST/'cohort.jsonl',args.directory/'traces.jsonl',
            args.directory/'config.json',args.directory/'audit.json',*[DEST/f'{a}_eval_gpt6luna.jsonl' for a in ['A','B','C']]]})
    write_json(DEST/'metrics.json',metrics);write_json(DEST/'gate.json',gate)
    write_jsonl(DEST/'page_increments.jsonl',page_records);write_jsonl(DEST/'transitions.jsonl',transitions)
    print(json.dumps(dict(scores={a:scores[a]['all'] for a in scores},paired={c:comparisons[c]['all'] for c in comparisons},gate=gate),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=DEST/'study')
    main(parser.parse_args())
