"""Reproduce T017 paired accuracy, uncertainty, costs, and expansion gate."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t014.common import read_rows,identity,sha256,write_json,write_jsonl
from src.t015.analyze import correct,paired,explicit_refusal

DEST=ROOT/'research/results/T017'
IMMUTABLE_ORIGINS=('smoke_v1','smoke_v2','smoke_v3','boundary_v2','boundary_v3','study_generated')
JOURNALS=Path('/home/yzx/doct/artifacts/t017/call_journals')
TOKEN_FIELDS=('prompt_tokens','completion_tokens','total_tokens')
FACT_PROXY_LIMIT=('Accepted structured model facts and page annotations are separate proxies, not independently verified useful facts. '
    'Truncated or invalid structured outputs can omit correctly read values: mmlb-1010 raw read 998, '
    'but that observation is absent from the accepted state fact count. No value is recovered from raw text by this metric.')


def _source_name(path):
    try: return str(path.relative_to(ROOT))
    except ValueError: return str(path)


def _call_summary(calls):
    for call in calls:
        if type(call.get('physical_request')) is not bool:
            raise ValueError('Missing explicit physical-request/cache provenance')
        if any(type(call.get('usage',{}).get(k)) is not int or call['usage'][k]<0 for k in TOKEN_FIELDS):
            raise ValueError('Missing or invalid measured usage; it must not become zero')
    physical=[call for call in calls if call['physical_request']]
    return dict(logical_calls=len(calls),cache_hits=sum(bool(call.get('cache_reused')) for call in calls),
        physical_requests=len(physical),nominal_tokens={k:sum(c['usage'][k] for c in calls) for k in TOKEN_FIELDS},
        physical_tokens={k:sum(c['usage'][k] for c in physical) for k in TOKEN_FIELDS},
        nominal_image_presentations=sum(len(c['pages']) for c in calls),
        physical_image_presentations=sum(len(c['pages']) for c in physical),
        retained_physical_model_seconds=sum(c['seconds'] for c in physical))


def _physical_key(call):
    # Engine parsing adds fields after the successful call is journaled. These
    # immutable request/response fields identify the same completion in both.
    keys=('stage','raw','prompt','pages','image_mapping','usage','finish_reason','seed','seconds',
          'cache_key','format_version','structured_outputs')
    return json.dumps({k:call.get(k) for k in keys},ensure_ascii=False,sort_keys=True,separators=(',',':'))


def physical_origin_cost(dest=DEST,journal_directory=JOURNALS):
    """Require all six original generations; never charge local re-parses twice."""
    by_origin={}; sources={}; retained_physical=[]; generation_physical=[]
    for label in IMMUTABLE_ORIGINS:
        directory=dest/label; config_path=directory/'config.json'; trace_path=directory/'traces.jsonl'
        # Missing attempts previously disappeared silently from the total.
        config=json.loads(config_path.read_text()); rows=read_rows(trace_path)
        selected=config['selected_sample_ids']; keys=[(r['sample_id'],r['policy']) for r in rows]
        if not isinstance(selected,list) or len(selected)!=len(set(selected)):
            raise ValueError(f'Immutable origin sample list is invalid: {label}')
        if (len(keys)!=len(set(keys)) or set(keys)!={(sid,p) for sid in selected for p in ['generic','constraint']}
                or any(r.get('error') or r.get('calls_incomplete') for r in rows)):
            raise ValueError(f'Immutable origin is incomplete or errored: {label}')
        if config.get('mode')=='local_raw_reprojection_no_model_calls':
            raise ValueError(f'Expected original generation, found a local reparse: {label}')
        if any(r.get('config_sha256')!=sha256(config_path) for r in rows):
            raise ValueError(f'Immutable origin config binding differs: {label}')
        calls=[c for row in rows for c in row['calls']]
        summary=_call_summary(calls)
        by_origin[label]=dict(summary,n_traces=len(rows),n_samples=len(selected),
            scope='original successful generation calls; cached replays have nominal but no new physical token cost')
        physical=[call for call in calls if call['physical_request']]
        retained_physical.extend(physical);generation_physical.extend(physical)
        sources.update({_source_name(path):sha256(path) for path in [config_path,trace_path]})
    for label,filename,multiple in [('capacity_probe','capacity_probe.json',False),
            ('format_probe_v2','format_probe.json',False),('format_probe_v3','format_probe_v3.json',True)]:
        path=dest/filename; record=json.loads(path.read_text())
        if record.get('status')!='completed' or record.get('error'):
            raise ValueError(f'Probe must have a retained completed response: {label}')
        calls=record['calls'] if multiple else [record.get('call',record.get('record'))]
        summary=_call_summary(calls)
        if summary['physical_requests']!=len(calls):
            raise ValueError(f'Capacity/format probe unexpectedly reused a cache: {label}')
        by_origin[label]=dict(summary,scope='non-benchmark capacity/output-contract probe')
        retained_physical.extend(calls);sources[_source_name(path)]=sha256(path)

    journal_paths=sorted(journal_directory.glob('*.jsonl')) if journal_directory.exists() else []
    journal_physical=[call for path in journal_paths for call in read_rows(path) if call.get('physical_request') is True]
    origin_counts=Counter(_physical_key(call) for call in generation_physical)
    journal_counts=Counter(_physical_key(call) for call in journal_physical)
    missing=origin_counts-journal_counts; extra=journal_counts-origin_counts
    representatives={_physical_key(call):call for call in journal_physical}
    extra_tokens=sum(representatives[key]['usage']['total_tokens']*count for key,count in extra.items())
    journal=dict(available=bool(journal_paths),files=len(journal_paths),
        successful_generation_physical_requests=len(journal_physical),
        matched_origin_physical_requests=sum((origin_counts&journal_counts).values()),
        origin_physical_requests_not_found_in_journals=sum(missing.values()),
        journal_only_physical_requests=sum(extra.values()),journal_only_physical_tokens=extra_tokens,
        successful_generation_calls_fully_matched=bool(journal_paths) and not missing and not extra,
        source_sha256={_source_name(path):sha256(path) for path in journal_paths},
        scope='Journals retain successful responses only; an HTTP failure without a response has no measured usage. '
              'All six required trace origins have no generation error; SDK retries are disabled. Probe requests are checked separately.')
    return dict(retained_physical_requests=len(retained_physical),
        retained_physical_tokens=sum(c['usage']['total_tokens'] for c in retained_physical),
        retained_physical_tokens_by_type={k:sum(c['usage'][k] for c in retained_physical) for k in TOKEN_FIELDS},
        retained_physical_image_presentations=sum(len(c['pages']) for c in retained_physical),
        retained_physical_model_seconds=sum(c['seconds'] for c in retained_physical),
        by_origin=by_origin,journal_coverage=journal,
        all_observed_physical_requests_including_journal_only=len(retained_physical)+sum(extra.values()),
        all_observed_physical_tokens_including_journal_only=sum(c['usage']['total_tokens'] for c in retained_physical)+extra_tokens,
        includes='all original smoke/boundary versions, original study generation and output-contract/capacity probes; local reprojections add zero model calls; baseline history and judge costs separate',
        failures='No SDK retries are enabled for generation; failures, if any, require preserved separate attempt accounting.',
        source_sha256=sources)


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
    assert set(traces)=={(sid,p) for sid in expected for p in ['generic','constraint']}
    for (sid,policy),trace in traces.items():
        assert not trace.get('error') and not trace.get('calls_incomplete')
        assert identity(trace)==identity(cohort[sid])
        assert trace['final_answer']==predictions[{'generic':'B','constraint':'C'}[policy]][sid]['final_answer']
    cost={'A':dict(logical_calls=None,physical_requests=None,cache_hits=None,
        tokens={k:None for k in TOKEN_FIELDS},physical_tokens=None,mean_tokens=None,
        maximum_input_tokens=None,image_presentations=None,retained_model_seconds=None,
        known_first_qa_page_instances=sum(len(r['initial_pages']) for r in cohort.values()),
        legacy_cost_status='unknown',note='Exact historical API/cache/usage/timing is unavailable; unknown is not zero. Only the actual first-QA page sets are known.')}
    diagnostics={}; page_records=[]
    for policy,a in [('generic','B'),('constraint','C')]:
        ts=[traces[s,policy] for s in sorted(expected)]
        calls=[c for t in ts for c in t['calls']]
        physical=[c for c in calls if c.get('physical_request')]
        cost[a]=dict(logical_calls=len(calls),physical_requests=len(physical),cache_hits=sum(c.get('cache_reused',False) for c in calls),
            tokens={k:sum(c['usage'][k] for c in calls) for k in ['prompt_tokens','completion_tokens','total_tokens']},
            physical_tokens=sum(c['usage']['total_tokens'] for c in physical),
            physical_tokens_by_type={k:sum(c['usage'][k] for c in physical) for k in TOKEN_FIELDS},
            mean_tokens=sum(c['usage']['total_tokens'] for c in calls)/len(ts),
            maximum_input_tokens=max(c['usage']['prompt_tokens'] for c in calls),
            image_presentations=sum(len(c['pages']) for c in calls),
            physical_image_presentations=sum(len(c['pages']) for c in physical),
            initial_page_instances=sum(len(t['initial_pages']) for t in ts),
            new_page_instances=sum(len(t['new_pages']) for t in ts),
            final_page_instances=sum(len(t['final_pages']) for t in ts),
            retained_model_seconds=sum(c['seconds'] for c in physical),
            sample_wall_seconds_sum=sum(t['seconds'] for t in ts),
            mean_logical_calls=len(calls)/len(ts),mean_new_pages=sum(len(t['new_pages']) for t in ts)/len(ts),
            mean_image_presentations=sum(len(c['pages']) for c in calls)/len(ts),
            parallel_wall_seconds=None,
            physical_cost_scope='Physical calls issued at the original study generation; earlier smoke/boundary requests replayed from cache are charged at their immutable origins, not again here.',
            note='Incremental to frozen legacy; nominal tokens/images include cache replay. Retained model seconds and summed task wall seconds are not parallel job wall time; cache replay is not an online algorithmic saving.')
        finals=[t['final'] for t in ts]
        diagnostics[a]=dict(revised=sum(t['revised'] for t in ts),retained_baseline=sum(not t['revised'] for t in ts),
            requested_revisions=sum(f['requested_revise'] is True for f in finals),
            rejected_revisions=sum(f['requested_revise'] is True and not f['revised'] for f in finals),
            final_format_failures=sum(not f['parse_valid'] for f in finals),
            intermediate_format_failures=sum(not c['parse_valid'] for c in calls if c['stage']!='final'),
            finish_reasons=dict(Counter(c['finish_reason'] for c in calls)),
            finish_reasons_by_stage={stage:dict(Counter(c['finish_reason'] for c in calls if c['stage']==stage))
                                     for stage in ['grounding','selection','final']},
            length_calls=sum(c['finish_reason']=='length' for c in calls),
            final_length_calls=sum(c['stage']=='final' and c['finish_reason']=='length' for c in calls),
            final_status=dict(Counter(f['status'] for f in finals)),
            runtime_stop_reasons=dict(Counter(t['stop_reason'] for t in ts)),
            completed_rounds=dict(Counter(str(t['completed_rounds']) for t in ts)),
            would_stop_rounds=sum(s['would_stop'] for t in ts for s in t['rounds']),
            query_fallback_rounds=sum(s['query_fallback_to_original'] for t in ts for s in t['rounds']),
            selection_fallback_rounds=sum(s.get('selection_result',{}).get('fallback',False) for t in ts for s in t['rounds']),
            calculation_checks=sum(f.get('calculation_check',{}).get('checked',False) for f in finals),
            invalid_calculations=sum(f.get('calculation_check',{}).get('provided',False) and not f.get('calculation_check',{}).get('valid',False) for f in finals),
            calculation_validation_modes=dict(Counter(f.get('calculation_check',{}).get('validation_mode') or 'not_checked' for f in finals)),
            budget_exhausted_samples=sum(t['stop_reason']=='budget_exhausted' for t in ts),
            budget_exhausted_with_reported_missing=sum(t['stop_reason']=='budget_exhausted' and bool(t['final']['missing']) for t in ts),
            empty_initial_page_samples=sum(not t['initial_pages'] for t in ts),
            historical_list_baseline_samples=sum(isinstance(t['baseline_answer'],list) for t in ts))
        for t in ts:
            gt=set(t['input']['evidence_pages'])
            for i,step in enumerate(t['rounds']):
                added=set(step.get('selected_pages',[]))
                if not added: continue
                after=(t['rounds'][i+1]['state'] if i+1<len(t['rounds']) else t['final'])
                consumer=(t['rounds'][i+1]['grounding'] if i+1<len(t['rounds']) else t['final_call'])
                facts=[f for f in after['facts'] if f['page'] in added]
                page_records.append(dict(sample_id=t['sample_id'],arm=a,round=step['round'],query=step['query'],
                    new_pages=sorted(added),outside_legacy_top30=sorted(added-set(cohort[t['sample_id']]['candidate_pages'])),
                    annotated_page_increment=sorted(added & gt),reported_fact_pages=sorted({f['page'] for f in facts}),
                    reported_facts=facts,consumer_stage=consumer['stage'],consumer_finish_reason=consumer['finish_reason'],
                    consumer_parse_valid=after['parse_valid'],consumer_parser_notes=after['parser_notes'],
                    consumer_raw_sha256=hashlib.sha256(consumer['raw'].encode()).hexdigest(),
                    fact_count_can_be_incomplete=not after['parse_valid'] or consumer['finish_reason']=='length',
                    limit=FACT_PROXY_LIMIT))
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
            readings_with_truncated_consumer=sum(r['consumer_finish_reason']=='length' for r in items),
            readings_with_invalid_consumer_schema=sum(not r['consumer_parse_valid'] for r in items),
            readings_with_incomplete_fact_count=sum(r['fact_count_can_be_incomplete'] for r in items),
            limitation=FACT_PROXY_LIMIT)
    experiment_cost=physical_origin_cost()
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
        sources={**{str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),DEST/'cohort.jsonl',args.directory/'traces.jsonl',
            args.directory/'config.json',args.directory/'audit.json',DEST/'A_predictions.jsonl',
            *[args.directory/f'{a}_predictions.jsonl' for a in ['B','C']],
            *[DEST/f'{a}_eval_gpt6luna.jsonl' for a in ['A','B','C']]]},**experiment_cost['source_sha256']})
    write_json(DEST/'metrics.json',metrics);write_json(DEST/'gate.json',gate)
    write_jsonl(DEST/'page_increments.jsonl',page_records);write_jsonl(DEST/'transitions.jsonl',transitions)
    print(json.dumps(dict(scores={a:scores[a]['all'] for a in scores},paired={c:comparisons[c]['all'] for c in comparisons},gate=gate),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=DEST/'study')
    main(parser.parse_args())
