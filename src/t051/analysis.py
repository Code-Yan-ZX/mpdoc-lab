"""Complete-cohort T051 reporting. No model clients or requests.

The primary contrast is C minus B. A and C2 are frozen inherited references;
new arbitration receipts and each method's full attributed pipeline stay separate.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from src.t045.analysis import PAIR_FIELDS, paired_comparisons
from src.t051.common import ARMS, ART, OUT, PUBLIC_REFERENCE_FIELDS, FINAL_EXTRACTION_FIELDS, digest, rows, save, sha, load_frozen, usage_cost
from src.t051 import grade as g

BASES = g.REFERENCE_ARMS
EXPECTED_COUNTS = {'interface': 6, 'formal': 160}
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20261028047
CONTRASTS = ((ARMS[0], ARMS[1]), (BASES[0], ARMS[0]), (BASES[1], ARMS[0]),
             (BASES[0], ARMS[1]), (BASES[1], ARMS[1]))
COST_NUMBERS = ('calls', 'prompt_tokens', 'completion_tokens', 'unknown_usage_calls',
                'image_exposures', 'image_blocks_sent', 'requested_candidates',
                'generated_candidates', 'length_choices', 'model_http_seconds')


def _decision(summary):
    decision = dict(innovation_claim=False, external_sota_claim=False, automatic_actions=[],
                    scope='internal_development_mechanism_pilot',
                    source_review_required_before_followup=True,
                    supported_normal_execution_condition_repairs_required=3)
    if summary['status'] != 'complete' or 'formal' not in summary.get('effects', {}):
        return dict(decision, status='withheld_incomplete_or_interface_only')
    formal = summary['effects']['formal']
    pair = formal['paired'][0]
    c_correct = formal['arms'][ARMS[1]]['correct']
    gate = (pair['net_correct'] >= 8 and pair['cluster_bootstrap_ci95_low_pp'] > 0
            and all(c_correct >= formal['arms'][arm]['correct'] for arm in (*BASES, ARMS[0])))
    decision.update(statistical_gate_passed=gate, source_review_completed=False,
                    source_supported_repairs=None,
                    status='source_review_required' if gate else 'do_not_train_this_recipe',
                    recommendation=('Review discordances against the actual source; at least three repairs with normal execution on both sides are needed before proposing further research.'
                                    if gate else 'Do not train, tune prompts, or expand this recipe on these results.'),
                    limitations=['These are exposed internal development examples, not an independent confirmation set or SOTA evidence.',
                                 'The two arbitration methods share candidates and pages; inherited calls are logically attributed to both methods.',
                                 'Exact McNemar treats discordant questions as independent; the PDF-cluster interval preserves physical-PDF dependence.',
                                 'Subgroups and secondary contrasts are descriptive; no automatic selection or multiplicity-adjusted claim is made.',
                                 'Condition decomposition and verification have prior art; this prototype alone establishes no original algorithm.'])
    return decision


def _index(records, label, *, arms=False):
    return g.index_arms(records, label) if arms else g.index_cases(records, label)


def reference_projection(generation):
    result = {key:generation[key] for key in PUBLIC_REFERENCE_FIELDS if key in generation}
    if isinstance(result.get('final_extraction'),dict):
        result['final_extraction'] = {key:result['final_extraction'][key] for key in FINAL_EXTRACTION_FIELDS if key in result['final_extraction']}
    return result


def _numeric(value):
    import math
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def aggregate_cost(costs):
    result = dict(samples=len(costs))
    for field in COST_NUMBERS:
        values = [cost.get(field) for cost in costs]
        valid = [value for value in values if _numeric(value)]
        result[field] = sum(valid) if len(valid) == len(values) else None
        result[field + '_recorded_subtotal'] = sum(valid)
    if result['unknown_usage_calls'] != 0:
        result['prompt_tokens'] = result['completion_tokens'] = None
    return result


def cost_errors(result, public):
    errors = []
    new, reference = result.get('new_cost'), result.get('reference_cost')
    if not isinstance(new, dict) or not isinstance(reference, dict):
        return ['Missing independent new/reference cost records']
    if digest(reference) != digest(public.get('reference_cost')):
        errors.append('Inherited cost differs from frozen public reference')
    if new.get('calls') != 1 or reference.get('calls') != 3:
        errors.append('Expected actual two A + one C2 inherited calls and one new arbitration')
    if result.get('new_http_calls') != 1 or result.get('reused_http_calls') != reference.get('calls'):
        errors.append('Physical/inherited call partition differs')
    for field in COST_NUMBERS:
        a, b, total = new.get(field), reference.get(field), result.get(field)
        # Explicit null fields preserve unknown receipt data rather than zero-fill.
        if not (_numeric(a) and _numeric(b)):
            if total is not None:
                errors.append('Unknown cost was converted to a number: ' + field)
        elif total != a + b:
            errors.append('Full pipeline attribution differs: ' + field)
    request_ids = result.get('new_request_ids')
    if not isinstance(request_ids, list) or len(request_ids) != 1:
        errors.append('Arbitration must attribute exactly one new physical request')
    inherited = result.get('reference_request_ids')
    if not isinstance(inherited, list) or len(inherited) != 3 or len(set(inherited)) != 3:
        errors.append('Inherited A/C2 physical request identities differ')
    if isinstance(request_ids,list) and new.get('request_ids') != request_ids:
        errors.append('New cost request identities differ from new physical attribution')
    if isinstance(inherited,list) and reference.get('request_ids') != inherited:
        errors.append('Inherited cost request identities differ from original physical attribution')
    if isinstance(request_ids, list) and isinstance(inherited, list) and set(request_ids) & set(inherited):
        errors.append('New and inherited request identities overlap')
    return errors


def _grade_basic(label, result, truth, ph, references):
    base = g.base_record(result, truth, ph)
    if any(label.get(k) != v for k, v in base.items()):
        raise ValueError('Label generation/full-input/configuration binding differs')
    if label.get('unresolved_judge') is not False or not g.binary(label.get('score')):
        raise RuntimeError('Unresolved or invalid judge label')
    source = label.get('judgment_source')
    if source in ('execution_failure_zero', 'reference_judgment_reuse', 'same_batch_judgment_reuse'):
        g.validate_prior(label, result, truth, ph, references=references)
    elif source == 'standing_evaluator':
        if (result['execution_status'] != 'success'
                or not g.valid_raw_judgment(label.get('raw_judgment'), truth, result['predicted_answer'])
                or label['raw_judgment']['score'] != label['score']
                or not isinstance(label.get('judge_request_ids'), list)
                or not 1 <= len(label['judge_request_ids']) <= 2
                or label.get('new_judge_physical_requests') != len(label['judge_request_ids'])):
            raise ValueError('Standing evaluator raw/physical attribution differs')
    else:
        raise ValueError('Unknown judge source')


def analyze_data(plan, public_cases, truth_cases, references, generations, judgments, *, plan_sha256,
                 splits=('interface', 'formal'), expected_counts=None,
                 bootstrap_replicates=BOOTSTRAP_REPLICATES, force_progress=False):
    """Pure complete-cohort analysis; small denominators only for CPU fixtures."""
    counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    if not splits or len(set(splits)) != len(splits) or any(s not in EXPECTED_COUNTS for s in splits):
        raise ValueError('Choose unique interface/formal splits')
    summary = dict(experiment='T051', status='progress_only', research_only=True,
                   model='Qwen3.5-9B', judge='gpt-6-luna', plan_sha256=plan_sha256,
                   primary_direction=f'{ARMS[1]} - {ARMS[0]}', requested_splits=list(splits),
                   expected_counts={s:counts[s] for s in splits}, validation_errors=[], progress={},
                   denominator_policy='All selected cases including known execution failures. Missing or unresolved records withhold all selected-split effects.',
                   bootstrap=dict(unit='physical_pdf_sha256', replicates=bootstrap_replicates, seed=BOOTSTRAP_SEED))
    errors = summary['validation_errors']
    try:
        public = _index(public_cases, 'public case')
        truths = _index(truth_cases, 'truth case')
        refs = _index(references, 'reference case')
        generated = _index(generations, 'generation', arms=True)
        graded = _index(judgments, 'judgment', arms=True)
    except (ValueError, KeyError, TypeError) as exc:
        summary['status'] = 'invalid_progress_only'; errors.append(str(exc))
        summary['decision'] = _decision(summary); return summary
    if list(public) != list(truths) or list(public) != list(refs):
        errors.append('Public/truth/reference identities or ordering differ')
    if list(plan.get('arms', [])) != list(ARMS) or plan.get('model') != 'Qwen3.5-9B':
        errors.append('Frozen model/arms differ')
    if any(sid not in public for _, sid in (*generated, *graded)) or not set(graded) <= set(generated):
        errors.append('Foreign generation or orphan judgment')
    scores = {arm:{} for arm in (*BASES, *ARMS)}
    originals = {arm:{} for arm in BASES}
    all_complete = True
    for split in splits:
        selected = [case for case in public_cases if case.get('split') == split]
        progress = dict(expected_samples=counts[split], arm_counts={arm:dict(generations=0, settled_labels=0) for arm in ARMS},
                        missing_records=[], unresolved_labels=[], invalid_records=[])
        if len(selected) != counts[split]:
            errors.append(f'{split} denominator {len(selected)} != {counts[split]}')
        for case in selected:
            sid = case['sample_id']; true = truths.get(sid)
            try:
                if not true or any(true.get(k) != case.get(k) for k in ('sample_id','split','pdf_sha256')):
                    raise ValueError('Public/truth identity differs')
                public_input = {k:true['input'][k] for k in ('doc_id','question')}
                if case.get('input_sha256') != digest(public_input) or any(case.get(k) != v for k,v in public_input.items()):
                    raise ValueError('Public generation input hash contains or differs from private truth')
                cache = g.reference_entries(true, refs[sid])
                for entry in cache:
                    arm = entry['generation']['arm']; originals[arm][sid] = entry['generation']
                    if case['reference_public_sha256'][arm] != digest(reference_projection(entry['generation'])):
                        raise ValueError('Public reference projection SHA differs')
                    scores[arm][sid] = int(entry['judgment']['score'])
                for arm in ARMS:
                    key = arm, sid; result, label = generated.get(key), graded.get(key)
                    if result is None:
                        progress['missing_records'].append(dict(arm=arm,sample_id=sid,kind='generation')); continue
                    progress['arm_counts'][arm]['generations'] += 1
                    g.validate_result(result, case, true, plan_sha256)
                    ce = cost_errors(result, case)
                    if ce:
                        raise ValueError('; '.join(ce))
                    if label is None:
                        progress['missing_records'].append(dict(arm=arm,sample_id=sid,kind='judgment')); continue
                    if label.get('unresolved_judge') is not False:
                        progress['unresolved_labels'].append(dict(arm=arm,sample_id=sid)); continue
                    if arm==ARMS[1] and sid not in scores[ARMS[0]]:
                        # Its declared B predecessor is missing/unresolved; withhold.
                        continue
                    _grade_basic(label,result,true,plan_sha256,cache)
                    cache.append(g.cached_batch_entry(true,result,label))
                    scores[arm][sid] = int(label['score'])
                    progress['arm_counts'][arm]['settled_labels'] += 1
            except (ValueError, RuntimeError, KeyError, TypeError, OSError) as exc:
                progress['invalid_records'].append(sid); errors.append(f'{sid}: {exc}')
        progress['complete'] = (len(selected) == counts[split] and not progress['missing_records']
                                and not progress['unresolved_labels'] and not progress['invalid_records']
                                and all(v['settled_labels'] == counts[split] for v in progress['arm_counts'].values()))
        summary['progress'][split] = progress
        all_complete = all_complete and progress['complete']
    if errors:
        summary['status'] = 'invalid_progress_only'
    elif all_complete and not force_progress and 'formal' not in splits:
        summary['status'] = 'interface_complete_no_effects'
    elif all_complete and not force_progress:
        summary['status'] = 'complete'; summary['effects'] = {}
        for split in ('formal',):
            selected = [truths[c['sample_id']] for c in public_cases if c['split']==split]
            def describe(cases):
                ids = [c['sample_id'] for c in cases]; n = len(ids)
                view = dict(n=n, physical_pdf_clusters=len({c['pdf_sha256'] for c in cases}), arms={})
                for arm in (*BASES,*ARMS):
                    correct = sum(scores[arm][sid] for sid in ids)
                    view['arms'][arm] = dict(correct=correct,incorrect=n-correct,accuracy_percent=100*correct/n,
                        execution_failures=sum((originals[arm][sid] if arm in BASES else generated[arm,sid])['execution_status']=='failed' for sid in ids))
                view['paired'] = [paired_comparisons(cases,scores,[a,b],split,replicates=bootstrap_replicates,seed=BOOTSTRAP_SEED)[0] for a,b in CONTRASTS]
                view['cost'] = {}
                for arm in ARMS:
                    records = [generated[arm,sid] for sid in ids]
                    view['cost'][arm] = dict(new_physical_generation=aggregate_cost([r['new_cost'] for r in records]),
                        inherited_generation_attributed=aggregate_cost([r['reference_cost'] for r in records]),
                        complete_pipeline_attributed=aggregate_cost(records),
                        note='Inherited receipts are attributed to each method. Shared execution is not free inference; summed model HTTP seconds do not measure standalone wall-clock latency or speedup.')
                view['primary_win_ids'] = [sid for sid in ids if scores[ARMS[1]][sid]>scores[ARMS[0]][sid]]
                view['primary_loss_ids'] = [sid for sid in ids if scores[ARMS[1]][sid]<scores[ARMS[0]][sid]]
                return view
            effect = describe(selected)
            effect['judgment_cache'] = {}
            for arm in ARMS:
                ids=[c['sample_id'] for c in selected]
                arm_labels=[graded[arm,sid] for sid in ids]
                effect['judgment_cache'][arm]=dict(
                    sources=dict(Counter(label['judgment_source'] for label in arm_labels)),
                    valid_matching_label_conflict_ids=[sid for sid in ids if graded[arm,sid].get('matching_reference_score_conflict') is True],
                    unchanged_prediction_different_historical_label={base:[sid for sid in ids
                        if generated[arm,sid]['predicted_answer']==originals[base][sid]['predicted_answer']
                        and scores[arm][sid]!=scores[base][sid]] for base in BASES},
                    note='All frozen baseline labels remain unchanged. Matching-cache order is A, C2, then B for C; historical valid label conflicts are disclosed, never resolved by selecting the higher score.')
            effect['by_group'] = {group:describe([c for c in selected if c.get('group','unspecified')==group]) for group in sorted({c.get('group','unspecified') for c in selected})}
            sources = {sid: ('candidates_exactly_equal' if originals[BASES[0]][sid]['predicted_answer']==originals[BASES[1]][sid]['predicted_answer'] else 'candidates_differ') for sid in (c['sample_id'] for c in selected)}
            effect['by_candidate_source'] = {key:describe(group) for key in sorted(set(sources.values())) if (group := [c for c in selected if sources[c['sample_id']]==key])}
            failures = {c['sample_id']: ('both_arbitrators_normal' if all(generated[arm,c['sample_id']]['execution_status']=='success' for arm in ARMS) else 'at_least_one_arbitrator_failure') for c in selected}
            effect['by_pipeline_execution'] = {key:describe(group) for key in sorted(set(failures.values())) if (group := [c for c in selected if failures[c['sample_id']]==key])}
            for strata in ('by_group','by_candidate_source','by_pipeline_execution'):
                for field in ('n','b_wins','b_losses','net_correct'):
                    if sum(v['paired'][0][field] for v in effect[strata].values()) != effect['paired'][0][field]:
                        raise AssertionError('Disjoint strata do not reconstruct primary effect')
            summary['effects'][split] = effect
    summary['decision'] = _decision(summary)
    return summary


def write_report(directory, summary, suffix=''):
    directory = Path(directory)
    save(directory/f'summary{suffix}.json', summary)
    save(directory/f'decision{suffix}.json', summary['decision'])
    stream=io.StringIO(newline=''); writer=csv.DictWriter(stream,fieldnames=PAIR_FIELDS,lineterminator='\n');writer.writeheader()
    for effect in summary.get('effects',{}).values():
        writer.writerows(effect['paired'])
    path=directory/f'paired{suffix}.csv'; temporary=path.with_suffix('.csv.tmp');temporary.write_text(stream.getvalue());temporary.replace(path)


def analyze_directory(directory=OUT, *, split='all', force_progress=False):
    directory=Path(directory);plan,ph,public=load_frozen(directory)
    watched=[directory/'judgments.jsonl',directory/'generation_requests.jsonl',directory/'judge_requests.jsonl']+[directory/'arms'/arm/'results.jsonl' for arm in ARMS]
    before={str(p):sha(p) if p.exists() else None for p in watched}
    truths=rows(plan['artifacts']['truth_cases']['path']);refs=rows(plan['artifacts']['reference_cases']['path'])
    results=[r for arm in ARMS for r in rows(directory/'arms'/arm/'results.jsonl')]
    labels=rows(directory/'judgments.jsonl')
    summary=analyze_data(plan,public,truths,refs,results,labels,plan_sha256=ph,
                         splits=('interface','formal') if split=='all' else (split,),force_progress=force_progress)
    errors=[]
    try:
        journal=g.Journal(plan,ph,art=ART,out=directory)
        true_idx=g.index_cases(truths,'truth');ref_idx=g.index_cases(refs,'reference');generated=g.index_arms(results,'generation');graded=g.index_arms(labels,'label')
        for case in public:
            sid=case['sample_id'];cache=g.reference_entries(true_idx[sid],ref_idx[sid])
            for arm in ARMS:
                key=arm,sid
                if key not in graded:continue
                with redirect_stdout(io.StringIO()):
                    g.validate_prior(graded[key],generated[key],true_idx[sid],ph,references=cache,journal=journal)
                cache.append(g.cached_batch_entry(true_idx[sid],generated[key],graded[key]))
        events=rows(directory/'generation_requests.jsonl')
        summary['new_request_accounting']=audit_new_requests(events,results,public,ph)
        errors.extend(summary['new_request_accounting']['validation_errors'])
        if summary['status'] in ('complete','interface_complete_no_effects') and not summary['new_request_accounting']['complete']:
            errors.append('Complete-cohort effects require every new request settled and attributed')
        summary['judge_accounting']=dict(physical_http_calls=len(journal.starts),
            physical_responses=len(journal.ends),new_judge_cap=400,
            **aggregate_judge_usage(list(journal.ends.values())),
            reference_reuse_labels=sum(r.get('judgment_source')=='reference_judgment_reuse' for r in labels),
            same_batch_reuse_labels=sum(r.get('judgment_source')=='same_batch_judgment_reuse' for r in labels))
    except (ValueError,RuntimeError,KeyError,TypeError,OSError) as exc:
        errors.append(str(exc))
    after={str(p):sha(p) if p.exists() else None for p in watched}
    if before!=after:errors.append('Live outputs changed during read; rerun the report on a stable snapshot')
    if errors:
        summary['validation_errors'].extend(errors);summary['status']='invalid_progress_only';summary.pop('effects',None)
    summary['decision']=_decision(summary)
    return summary


def aggregate_judge_usage(ends):
    costs = [usage_cost(row.get('usage')) for row in ends]
    unknown = sum(cost['unknown_usage_calls'] for cost in costs)
    result = dict(unknown_usage_calls=unknown)
    for key in ('prompt_tokens','completion_tokens'):
        subtotal = sum(cost[key] for cost in costs)
        result[key+'_recorded_subtotal'] = subtotal
        result[key] = subtotal if unknown==0 else None
    return result


def audit_new_requests(events,results,public_cases,ph):
    """Reconcile new receipts only; inherited calls never enter this ledger."""
    from src.t051.common import read_wire
    starts={};ends={};errors=[];public={c['sample_id']:c for c in public_cases}
    for event in events:
        rid=event.get('request_id');target=starts if event.get('event')=='start' else ends if event.get('event')=='end' else None
        if target is None or rid in target:errors.append('Duplicate/invalid new request event');continue
        target[rid]=event
        sid,arm=event.get('sample_id'),event.get('arm')
        if sid not in public or arm not in ARMS or event.get('plan_sha256')!=ph:
            errors.append('Foreign new request identity');continue
        case=public[sid]
        if (event.get('payload_sha256')!=case['target_payloads'][arm]['sha256'] or event.get('n')!=1 or event.get('seed')!=case['seed']):
            errors.append('New request payload/seed/candidate binding differs')
        try:
            payload=read_wire(event['request'])
            from src.t051.runner import validate_payload
            validate_payload(payload,case,arm)
            if digest(payload)!=event.get('payload_sha256'):raise ValueError('Payload hash differs')
            if event.get('event')=='end' and event.get('outcome')=='received':
                body=read_wire(event['response'])
                if (event.get('choices_count')!=len(body['choices']) or event.get('usage')!=body.get('usage')
                        or event.get('finish_reasons')!=[c.get('finish_reason') for c in body['choices']]):
                    raise ValueError('Raw response receipt differs')
        except (OSError,KeyError,ValueError,TypeError) as exc:errors.append(str(exc))
    linked=[]
    for result in results:
        ids=result.get('new_request_ids',[]);linked.extend(ids)
        if len(ids)!=1 or ids[0] not in starts or ids[0] not in ends:
            errors.append('Result missing its one completed new request');continue
        start,end=starts[ids[0]],ends[ids[0]]
        if any(start.get(k)!=end.get(k) for k in ('arm','sample_id','split','payload_sha256','plan_sha256')):
            errors.append('New start/end binding differs')
        if (start.get('arm'),start.get('sample_id'))!=(result['arm'],result['sample_id']) or end.get('outcome')!='received':
            errors.append('Result references foreign/unknown response')
        try:
            body=read_wire(end['response'])
            from src.t051.runner import known_result
            actual = known_result(body,end['status_code'],public[result['sample_id']]['selected_reader_pages'])
            if any(result.get(k)!=v for k,v in actual.items()):
                raise ValueError('Actual raw model final extraction differs from result')
        except (OSError,KeyError,ValueError,TypeError,IndexError,RuntimeError) as exc:errors.append(str(exc))
        usage=end.get('usage');cost=result['new_cost']
        try:
            actual_payload=read_wire(start['request'])
            images=sum(part.get('type')=='image_url' for message in actual_payload['messages']
                       if isinstance(message.get('content'),list) for part in message['content'])
            expected=dict(calls=1,request_ids=[ids[0]],image_blocks_sent=images,image_exposures=images,
                          requested_candidates=1,generated_candidates=end.get('choices_count'),
                          length_choices=sum(f=='length' for f in end.get('finish_reasons',[])),
                          model_http_seconds=end.get('seconds'),**usage_cost(usage))
            if any(cost.get(k)!=v for k,v in expected.items()):
                errors.append('Actual request/image/candidate/time attribution differs from new cost')
        except (OSError,KeyError,ValueError,TypeError) as exc:errors.append(str(exc))
        if cost.get('requested_candidates')!=1 or cost.get('generated_candidates')!=end.get('choices_count'):
            errors.append('New candidate attribution differs')
    if len(linked)!=len(set(linked)):errors.append('New physical request linked more than once')
    if set(ends)-set(starts):errors.append('Response without a request start')
    if set(starts)-set(ends):errors.append('Pending or unknown new generation request')
    counts=Counter((r.get('arm'),r.get('sample_id')) for r in starts.values())
    if len(starts)>332 or any(v>1 for v in counts.values()):errors.append('New generation hard cap exceeded')
    complete=(set(starts)==set(ends)==set(linked) and not errors)
    return dict(physical_http_calls=len(starts),physical_responses=len(ends),
                requested_candidates=sum(r.get('n',0) for r in starts.values()),
                observed_generated_candidates=sum(r.get('choices_count',0) for r in ends.values() if r.get('outcome')=='received'),
                unlinked_request_ids=sorted(set(starts)-set(linked)),complete=complete,validation_errors=errors)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--split',choices=('all','interface','formal'),default='all');parser.add_argument('--progress',action='store_true');args=parser.parse_args()
    try:summary=analyze_directory(split=args.split,force_progress=args.progress)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
        summary=dict(experiment='T051',status='invalid_progress_only',validation_errors=[str(exc)]);summary['decision']=_decision(summary)
    write_report(OUT,summary,'' if args.split=='all' else '_'+args.split)
    print(json.dumps(dict(status=summary['status'],validation_errors=summary['validation_errors'])))


if __name__=='__main__':main()
