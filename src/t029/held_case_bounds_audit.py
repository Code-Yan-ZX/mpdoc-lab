"""Independent CPU audit for the predeclared held-case identification bounds.

This is an explicit partial-identification supplement, not the original
all-valid terminal audit. Unknowns remain unknown in every canonical file.
Only synthetic fixtures may be evaluated before the final service-failure
trigger and sealed-input contract exist. This module never calls a model.
This pre-activation revision binds the explicit effective-stage pointer and
the immutable recursive stage proof. Only the original three0095 groups may
be unknown; all other recovered rows and actual attempts remain fixed evidence.
It supersedes prior source-only receipts without changing activated sources.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import inspect
import io
import itertools
import json
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import textwrap

from src.t029 import grade
from src.t029 import independent_statistics as independent
from src.t029 import judge_finalize_audit as final

ROOT, GENERATION_ROOT, VIEW = final.ROOT, final.GENERATION_ROOT, final.OUT
OUT = GENERATION_ROOT/'held_case_bounds'
PROTOCOL = ROOT/'research/protocols/T029_held_case_identification_bounds.md'
SID = final.SID
need, sha, raw_rows = final.need, final.sha, final.raw_rows
original = final.original


def close(actual, expected, name):
    import math
    need(type(actual) is not bool and type(expected) is not bool
         and math.isfinite(float(actual)) and math.isfinite(float(expected))
         and math.isclose(float(actual),float(expected),rel_tol=1e-10,abs_tol=1e-10),name)


def assignments(groups):
    """One joint completion mask; fixed actual labels are never re-enumerated."""
    unknown=[g['name'] for g in groups if g['known_score'] is None]
    return [dict(zip(unknown,bits)) for bits in itertools.product((0,1),repeat=len(unknown))]


def independent_points(plan,cases,values,groups,views):
    """Recompute all coefficient bounds and primary intervals from contrast sums.

    No principal analyzer is imported. Group coefficients are summed first;
    extrema are checked both analytically and by the exhaustive joint masks.
    The primary bootstrap uses the frozen independent direct-document routine.
    """
    specs=independent.independent_specs(plan)
    need(len(specs)==133,'all133_independent_contrasts')
    joint=assignments(groups)
    primary=['pair:'+name for name in plan['analysis']['primary_pairs']]
    need(len(primary)==2,'original_two_primary_family')
    result={}
    for view_name,ids in views.items():
        n=len(ids);need(n>0 and len(ids)==len(set(ids)),'nonempty_unique_view')
        included=set(ids)
        unknown={tuple(key):g['name'] for g in groups if g['known_score'] is None for key in g['keys']}
        expected={(sid,1,arm)for sid in ids for arm in plan['arms']}
        need(expected<=(set(values)|set(unknown)) and not(set(values)&set(unknown)),
             'all_primary_scores_known_or_one_shared_group')
        effects={};scenarios=[]
        for name,coeff in specs.items():
            known=sum(values[sid,1,arm]*weight for sid in ids for arm,weight in coeff.items()
                      if weight and(sid,1,arm)in values)
            group_coefficients={g['name']:sum(coeff[key[2]]for key in map(tuple,g['keys'])if key[0]in included)
                                for g in groups if g['known_score']is None}
            low=known+sum(min(0,b)for b in group_coefficients.values())
            high=known+sum(max(0,b)for b in group_coefficients.values())
            effects[name]=dict(coefficients=coeff,known_net=known,group_coefficients=group_coefficients,
                point_net_bounds=[low,high],point_bounds=[low/n,high/n],point_pp_bounds=[100*low/n,100*high/n])
        for mask in joint:
            scores=dict(values)
            for g in groups:
                if g['known_score']is None:
                    for key in g['keys']:scores[tuple(key)]=mask[g['name']]
            all_terms={name:{sid:sum(scores[sid,1,arm]*w for arm,w in coeff.items()if w)
                             for sid in ids}for name,coeff in specs.items()}
            totals={name:sum(xs.values())for name,xs in all_terms.items()}
            ci=independent.primary_ci(ids,cases,{name:all_terms[name]for name in primary},
                plan['analysis']['bootstrap_repetitions'],plan['analysis']['bootstrap_seed'])
            ps={name:independent.two_sided_p(sum(v>0 for v in all_terms[name].values()),
                                            sum(v<0 for v in all_terms[name].values()))for name in primary}
            order=sorted(ps,key=ps.get)
            adjusted={order[0]:min(1.,2*ps[order[0]])}
            adjusted[order[1]]=max(adjusted[order[0]],ps[order[1]])
            records={}
            for name,coeff in specs.items():
                xs=all_terms[name];nonzero=[w for w in coeff.values()if w]
                paired=sorted(nonzero)==[-1.,1.]
                wins=sum(x>0 for x in xs.values());losses=sum(x<0 for x in xs.values())
                records[name]=dict(raw_net=totals[name],estimate=totals[name]/n,effect_pp=100*totals[name]/n,
                    positive_cases=wins,negative_cases=losses,zero_cases=n-wins-losses,
                    exact_two_sided_mcnemar_p=independent.two_sided_p(wins,losses)if paired else None)
            for name in primary:
                records[name].update(document_cluster_bootstrap95=ci[name]['ci95'],
                    document_cluster_bootstrap97_5=ci[name]['ci97_5'],
                    exact_two_sided_mcnemar_p=ps[name],holm_adjusted_mcnemar_p=adjusted[name])
            scenarios.append(dict(assignment=mask,effects=records))
        for name,effect in effects.items():
            observed=[s['effects'][name]['raw_net']for s in scenarios]
            for a,b in zip(effect['point_net_bounds'],(min(observed),max(observed))):
                close(a,b,'group_formula_equals_exhaustive_joint_extrema:'+name)
            if name in primary:
                for field,target in (('document_cluster_bootstrap95','bootstrap95_envelope'),
                                     ('document_cluster_bootstrap97_5','bootstrap97_5_envelope')):
                    intervals=[s['effects'][name][field]for s in scenarios]
                    effect[target]=[min(v[0]for v in intervals),max(v[1]for v in intervals)]
                effect['worst_holm_p']=max(s['effects'][name]['holm_adjusted_mcnemar_p']for s in scenarios)
                effect['robust_superiority']=bool(effect['bootstrap97_5_envelope'][0]>0 and effect['worst_holm_p']<.05)
        result[view_name]=dict(case_ids=list(ids),expected_n=n,effects=effects,scenarios=scenarios,
            independent_scope='All133 point/known/group coefficients and joint extrema; both primary pairs each scenario direct-document bootstrap95/97.5 and SciPy exact/two-hypothesis Holm, with worst-case envelopes. Other exploratory confidence envelopes are not independently recomputed.')
    return result


def generation_prefix():
    """Derive only the unchanged frozen pre-judgment generation audit statements.

    The original method has one all-valid readiness call and then its complete
    generation/resource/wire/factor prefix before self.judge. This separate
    supplement replaces that readiness with its strict failure-trigger contract;
    it never executes original judgment/statistic/report success declarations.
    No original source, function, module global or output is monkeypatched.
    """
    source=textwrap.dedent(inspect.getsource(original.Audit.run))
    function=ast.parse(source).body[0]
    need(isinstance(function,ast.FunctionDef),'frozen_generation_prefix_is_method')
    body=function.body
    need(len(body)>4 and isinstance(body[1],ast.Assign)
         and isinstance(body[1].value,ast.Call)and isinstance(body[1].value.func,ast.Name)
         and body[1].value.func.id=='readiness'and isinstance(body[2],ast.If),
         'only_original_allvalid_readiness_is_replaced')
    boundary=[i for i,node in enumerate(body)if isinstance(node,ast.Assign)
              and isinstance(node.value,ast.Call)and isinstance(node.value.func,ast.Attribute)
              and isinstance(node.value.func.value,ast.Name)and node.value.func.value.id=='self'
              and node.value.func.attr=='judge']
    need(len(boundary)==1,'unique_frozen_prescore_boundary')
    function.name='_generation_evidence_only'
    function.body=[body[0],*body[3:boundary[0]],ast.Return(ast.Call(func=ast.Name(id='dict',ctx=ast.Load()),args=[],
        keywords=[ast.keyword(arg=name,value=ast.Name(id=name,ctx=ast.Load()))for name in(
            'plan','cases','expected','ph','fh','preserved','parent_summary','cache_result','results',
            'starts','ends','tokens','gpu_seconds','peak','factor_proof','result_hashes','physical_images','logical_images')]))]
    module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    namespace=dict(vars(original))
    exec(compile(module,str(Path(__file__).resolve())+':frozen_generation_prefix','exec'),namespace)
    return namespace[function.name],hashlib.sha256(source.encode()).hexdigest()


def sealed_contract(output=OUT):
    """Refuse before touching labels unless the separate input seal exists."""
    output=Path(output).resolve()
    need(output==OUT.resolve(),'only_declared_partial_identification_directory')
    path=output/'bounds_inputs_freeze.json'
    need(path.is_file(),'bounds_input_seal_absent_no_actual_analysis_allowed')
    freeze=json.loads(path.read_text())
    need(freeze['version']=='T029_held_case_bounds_inputs_freeze_v1'
         and freeze['plan_sha256']==sha(GENERATION_ROOT/'plan.json')
         and freeze['protocol_sha256']==sha(PROTOCOL),'explicit_partial_inputs_freeze_identity')
    contract=final.metadata(VIEW)
    need(freeze['final_supplement_sha256']==sha(VIEW/'supplement_freeze.json'),'partial_freeze_binds_final_preAPI_supplement')
    required=[ROOT/'src/t029'/name for name in('held_case_bounds.py','held_case_bounds_audit.py','held_case_bounds_finish.py')]+[PROTOCOL]
    for source in required:
        name=str(source.resolve())
        need(name in freeze['sources'] and name in contract['supplement']['sources']
             and freeze['sources'][name]==contract['supplement']['sources'][name]==sha(source),
             'bounds_sources_and_protocol_frozen_before_final_API:'+source.name)
    commit=freeze['git_commit'];need(re.fullmatch(r'[0-9a-f]{40,64}',commit)is not None,'committed_bounds_sources_required')
    for source in required+[ROOT/'src/t029/analyze.py']:
        blob=subprocess.run(['git','show',commit+':'+str(source.relative_to(ROOT))],cwd=ROOT,
            check=True,capture_output=True).stdout
        need(hashlib.sha256(blob).hexdigest()==sha(source),'bounds_source_and_protocol_commit_bound:'+source.name)
    for source,wanted in contract['supplement']['sources'].items():
        need(freeze['sources'].get(source)==wanted,'full_final_source_freeze_inherited:'+source)
    for source,wanted in freeze['sources'].items():need(sha(source)==wanted,'bounds_source_unchanged:'+source)
    required_inputs={str((VIEW/name).resolve())for name in('incident.json','supplement_freeze.json','links_manifest.json',
        'finalize_preflight.json','judgments.jsonl','judge_requests.jsonl')}
    required_inputs.update(contract['supplement']['sealed_parent_artifacts'])
    required_inputs.update(contract['supplement']['generation_results'])
    required_inputs.add(str((GENERATION_ROOT/'judge_incident_2.json').resolve()))
    required_inputs.add(str(final.POINTER.resolve()))
    required_inputs.add(str((ROOT/'research/results/T022/provenance/pdf_resource_audit.json').resolve()))
    required_inputs.add(str(Path(contract['supplement']['known_error_evidence']['raw_body_path']).resolve()))
    required_inputs.add(str((GENERATION_ROOT/'physical_requests.jsonl').resolve()))
    for name in('generation_complete.json','cache_watch_state.json','wire_audit_cache_progress.json','wire_audit_cache_index.json',
                'plan.json','freeze.json','grading_freeze.json','cohort.jsonl','carryover.json',
                'runtime_completion.json','runtime_completion_gpu1.json','runtime_completion_gpu2.json'):
        required_inputs.add(str((GENERATION_ROOT/name).resolve()))
    need(required_inputs<=set(freeze['inputs']),'all_actual_ancestor_generation_and_judge_evidence_sealed')
    for path,wanted in freeze['inputs'].items():need(sha(path)==wanted,'sealed_partial_input_unchanged:'+path)
    anomaly=ROOT/'research/results/T022/provenance/pdf_resource_audit.json'
    grading_sources=json.loads((GENERATION_ROOT/'grading_freeze.json').read_text())['sources']
    grading_sources={str((Path(path)if Path(path).is_absolute()else ROOT/path).resolve()):wanted
                     for path,wanted in grading_sources.items()}
    need(grading_sources[str(anomaly)]==sha(anomaly),
         'PDF_sensitivity_source_bound_to_original_grading_freeze')
    preflight=json.loads((VIEW/'finalize_preflight.json').read_text())
    need(preflight['passed']is True and preflight['prepared']is True
         and preflight['plan_sha256']==contract['incident']['plan_sha256']
         and preflight['incident_sha256']==sha(VIEW/'incident.json')
         and preflight['supplement_freeze_sha256']==sha(VIEW/'supplement_freeze.json')
         and preflight['source_sha256']==sha(ROOT/'src/t029/judge_finalize.py'),
         'final_stage_preflight_binds_zero_API_contract_before_service_failure')
    states={name:json.loads((VIEW/name).read_text())for name in('recovery_state.json','grading_driver_state.json')if(VIEW/name).exists()}
    need(states and any(state.get('stage')=='stopped_requires_inspection'for state in states.values()),
         'explicit_final_service_failure_stopped_phase_required')
    for name in states:need(str((VIEW/name).resolve())in freeze['inputs'],'stopped_phase_state_sealed:'+name)
    for name in('transport_recovery_complete.json','grading_progress.json'):
        if(VIEW/name).is_file():need(str((VIEW/name).resolve())in freeze['inputs'],'actual_partial_phase_marker_sealed:'+name)
    need(not(VIEW/'metrics.json').exists(),'normal_allvalid_analysis_must_not_have_run')
    need(not(VIEW/'final_audit.json').exists()or json.loads((VIEW/'final_audit.json').read_text()).get('passed')is not True,
         'original_allvalid_final_audit_does_not_pass')
    return dict(output=output,freeze=freeze,final_contract=contract,states=states)


def replay_actual(start,end,case,prediction):
    """Replay the unchanged evaluator against recorded content, never a client."""
    if end.get('success')is not True:return None
    from evaluation.evaluate_responses import normalize_pages,process_item
    gt=grade.analysis_case(case)['input']
    wrapper=grade.ReplayWrapper(start,end)
    exact={(gt['doc_id'],gt['question'],normalize_pages(gt['evidence_pages'])):gt}
    try:
        with redirect_stdout(io.StringIO()):
            raw=process_item(dict(input=gt,final_answer=prediction,processed_response=prediction),wrapper,
                             grade.JUDGE['model'],exact,{(gt['doc_id'],gt['question']):[gt]},512,0.,True)
    except(ValueError,KeyError,TypeError,IndexError,AttributeError):return None
    candidate=dict(raw_result=raw,execution_status='success',execution_failure=False,unresolved_judge=False,
        judge_truncated=wrapper.truncated,judge_model='gpt-6-luna',judge_max_tokens=512,judge_temperature=0,
        add_notanswerable=True,evaluator_sha256=grade.EVALUATOR_SHA256,sample_id=case['sample_id'],
        predicted_answer=prediction,score=raw.get('score')if raw else None,raw_judge_score=raw.get('score')if raw else None)
    return raw if grade.valid_raw(candidate,grade.analysis_case(case),prediction)else None


def standing_payload(case,prediction):
    gt=grade.analysis_case(case)['input']
    prompt=(f"Question: {gt['question']}\nPredicted Answer: {prediction}\nGround Truth Answer: {gt['answer']}\n\n"
            'Please evaluate if the predicted answer is correct compared to the ground truth.\n'
            'Score the answer on:\nBinary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect\n\n'
            'Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {"binary_correctness": 1}')
    return dict(model='gpt-6-luna',messages=[dict(role='user',content=prompt)],max_tokens=512,temperature=0.)


def evidence(output=OUT):
    contract=sealed_contract(output)
    fc=contract['final_contract'];ancestor=final.closed_ancestors(fc)
    plan=json.loads((VIEW/'plan.json').read_text());cases={c['sample_id']:c for c in plan['cases']}
    _,lines,rows=raw_rows(VIEW/'judgments.jsonl')
    _,ledger_lines,events=raw_rows(VIEW/'judge_requests.jsonl')
    starts,ends=original.settled(events,'request_start','request_end')
    n=len(ancestor['starts']);ph=fc['incident']['plan_sha256']
    need(b''.join(ledger_lines).startswith(ancestor['ledger_bytes'])
         and set(starts)==set(ends)==set(range(1,len(starts)+1))and n<len(starts)<=min(n+7,ancestor['conservative_full_segment_bound'],31720),
         'all_actual_attempts_settled_full_prefix_and_unchanged_budgets')
    need({rid for rid,end in ends.items()if rid<=n and end.get('success')is not True}==set(ancestor['failed_request_ids']),
         'all_and_only_independently_proved_ancestor_failures')
    need(31827<=len(rows)<=31831 and len({original.key(row)for row in rows})==len(rows),'partial_canonical_unique_size')
    groups=[];affected={};manual_raw={};new_unusable=[];overlaid=set()
    freeze_time=datetime.fromisoformat(fc['supplement']['created_utc']).timestamp()
    for index,(group,size)in enumerate(zip(fc['incident']['recovery_requests'],(4,6,2)),1):
        rid=group['recovery_request_id'];old=group['failed_request_id']
        need(old==final.ORIGINAL_NULL_REQUESTS[index-1]and rid==n+index
             and group['original_start']==starts[old]and group['original_end']==ends[old]
             and group['payload']==starts[old]['payload']==standing_payload(cases[SID],group['affected_scores'][0]['original_score']['predicted_answer'])
             and original.digest(group['payload'])==group['payload_sha256']==starts[old]['payload_sha256']
             and group['recovery_label']==group['original_label']+':manual_final_original_item:1'
             and len(group['affected_scores'])==size,'frozen_original_exact_payload_shared_group')
        actual_raw=None
        if rid in starts:
            start=starts[rid]
            need(start['payload']==group['payload']and start['payload_sha256']==group['payload_sha256']
                 and start['label']==group['recovery_label']and start['sdk_max_retries']==0
                 and start['unix']>=freeze_time,'one_final_original_payload_request_after_freeze')
            need(index==1 or(rid-1 in manual_raw and manual_raw[rid-1]is not None
                 and start['unix']>=ends[rid-1]['unix']),'manual_recoveries_stop_after_first_unusable')
            actual_raw=replay_actual(start,ends[rid],cases[SID],group['affected_scores'][0]['original_score']['predicted_answer'])
            manual_raw[rid]=actual_raw
            if actual_raw is None:new_unusable.append(rid)
        keys=[]
        for entry in group['affected_scores']:
            line=entry['line'];before=ancestor['parent_rows'][line-1]
            need(line not in affected and before==entry['original_score']and before['unresolved_judge']is True
                 and before['score']is None and before['sample_id']==SID and list(original.key(before))==entry['key']
                 and hashlib.sha256(ancestor['parent_lines'][line-1]).hexdigest()==entry['line_sha256'],
                 'only_original12_null_positions_eligible')
            affected[line]=group;keys.append(entry['key'])
            if lines[line-1]!=ancestor['parent_lines'][line-1]:
                need(actual_raw is not None,'no_overlay_without_actual_valid_raw')
                final.prior_audit.overlay(group,before,rows[line-1],entry,VIEW,sha(VIEW/'incident.json'),need)
                need(rows[line-1]['raw_result']==actual_raw,'overlaid_actual_response_preserved')
                overlaid.add(line)
        groups.append(dict(name='z'+str(index),keys=keys,known_score=actual_raw['score']if actual_raw else None,
                           request_id=rid if rid in starts else None,raw_result=actual_raw,
                           payload_sha256=group['payload_sha256']))
    need(len(affected)==12 and set(affected)=={line for line,_,_ in ancestor['nulls']},'complete12_shared_unknown_partition')
    for line,raw in enumerate(ancestor['parent_lines'],1):
        if line not in affected:need(lines[line-1]==raw,'all31815_original_valid_lines_byte_preserved')
    if overlaid:
        need(overlaid==set(affected)and all(g['known_score']in(0,1)for g in groups),
             'frozen_finalizer_writes_only_the_all12_completed_overlay')
        completion=json.loads((VIEW/'transport_recovery_complete.json').read_text())
        need(completion['completed']is True and completion['actual_recovery_requests']==3
             and completion['recovery_request_ids']==list(range(n+1,n+4))
             and completion['incident_sha256']==sha(VIEW/'incident.json')
             and completion['supplement_freeze_sha256']==sha(VIEW/'supplement_freeze.json')
             and completion['initial_resolved_view_sha256']==hashlib.sha256(b''.join(lines[:31827])).hexdigest()
             and completion['recovery_ledger_sha256']==hashlib.sha256(b''.join(raw for raw in ledger_lines if json.loads(raw)['request_id']<=n+3)).hexdigest(),
             'actual12_completed_overlay_marker_exact_score_and_ledger_prefix')
    else:need(not(VIEW/'transport_recovery_complete.json').exists(),'failed_manual_phase_did_not_claim_recovery_complete')
    r3={tuple(entry['key']):entry for entry in fc['incident']['r3_generations']}
    need(len(r3)==4 and set(r3)=={(SID,3,a)for a in cases[SID]['replica_arms']['3']},'four_held_r3_keys_remain_separate')
    need({original.key(row)for row in rows[31827:]}<=set(r3),'only_four_r3_rows_appended')
    ordinary={entry['ordinary_label']:entry for entry in r3.values()}
    seen=set();r3_response_values={}
    for rid,start in starts.items():
        if rid<=n+3:continue
        need(all(g['known_score']in(0,1)for g in groups)and(VIEW/'transport_recovery_complete.json').exists()
             and start['label']in ordinary and start['label']not in seen and start['sdk_max_retries']==0
             and start['payload_sha256']==original.digest(start['payload'])
             and start['unix']>=ends[n+3]['unix'],'only_original_r3_first_judgments_after_all_manual_groups_resolved')
        entry=ordinary[start['label']];seen.add(start['label'])
        need(start['payload']==standing_payload(cases[SID],entry['predicted_answer']),'r3_original_GT_final_judge_payload')
        raw=replay_actual(start,ends[rid],cases[SID],entry['predicted_answer'])
        r3_response_values[rid]=raw
        if raw is None:new_unusable.append(rid)
    need(new_unusable,'a_new_actual_unusable_response_triggers_bounds_never_a_valid_zero')
    for rid in new_unusable:
        end=ends[rid];status=end.get('status_code')
        need(end.get('success')is True or(type(status)is int and 400<=status<=599)
             or end.get('error_type')in('APITimeoutError','APIConnectionError','APIResponseValidationError'),
             'only_service_HTTP_transport_or_unusable_response_triggers_partial_analysis')
        detail=end.get('error_evidence')or{}
        if detail.get('available')is True:
            path=Path(detail['raw_body_path']).resolve()
            need(path.is_relative_to(Path(fc['incident']['error_artifact_directory']).resolve())
                 and detail['complete']is True and detail['representation']=='httpx_response.content'
                 and path.stat().st_size==detail['bytes']and sha(path)==detail['sha256']
                 and stat.S_IMODE(path.stat().st_mode)==0o600 and stat.S_IMODE(path.parent.stat().st_mode)==0o700
                 and str(path)in contract['freeze']['inputs'],
                 'new_available_HTTP_error_bytes_private_sealed_and_never_printed')
    need(all(end['unix']>=starts[rid]['unix']and end['label']==starts[rid]['label']for rid,end in ends.items()),
         'actual_ledger_start_end_labels_and_times')
    values={};canonical={}
    results={}
    for path in fc['supplement']['generation_results']:
        for result in original.r.rows(path):
            key=original.key(result);need(key not in results,'unique_all_generation_keys');results[key]=result
    expected=grade.planned_keys(cases)
    need(set(results)==expected and len(results)==31831,'all31831_real_generations_present')
    for key,entry in r3.items():
        row=results[key]
        need(entry['generation_fingerprint']==grade.fingerprint(row,cases[SID])
             and entry['predicted_answer']==row['predicted_answer']and entry['trace_sha256']==row['trace_sha256']==sha(row['trace_path']),
             'four_original_frozen_r3_generations_and_traces')
    for row in rows:
        key=grade.validate_score(row,cases,results,ph);canonical[key]=row
        need(type(row.get('unresolved_judge'))is bool,'actual_unresolved_status_is_boolean')
        if row.get('unresolved_judge')is False:
            need(type(row['score'])in(int,float)and row['score']in(0,1),'actual_valid_binary_score')
            values[key]=row['score']
        else:need(key[0]==SID and row['score']is None,'only_held0095_unresolved_no_failure_zero')
    other={key for key in expected if key[0]!=SID}
    need(len(other)==31798 and other<=set(values),'all_other1090_cases_resolved')
    need(any(row.get('unresolved_judge')for row in rows)or set(canonical)!=expected,'normal_allvalid_score_gate_still_fails')
    for group in groups:
        if group['known_score']is not None:
            for key in map(tuple,group['keys']):
                need(key not in values or values[key]==group['known_score'],'actual_group_raw_agrees_with_existing_valid_row')
                values[key]=group['known_score']
    primary={(sid,1,arm)for sid in cases for arm in plan['arms']}
    unknown={tuple(key)for g in groups if g['known_score']is None for key in g['keys']}
    need(primary-set(values)==unknown,'all_and_only_registered_shared_primary_unknowns')
    need({tuple(k)for g in groups for k in g['keys']}=={original.key(row)for _,row,_ in ancestor['nulls']},
         'no_semantic_group_merging_or_missing_alias')
    r3_status=[dict(key=list(k),status='actual_valid'if k in values else 'unresolved'if k in canonical else 'not_judged',
                    generation_fingerprint=grade.fingerprint(results[k],cases[SID]))for k in sorted(r3)]
    oldfacts=json.loads((GENERATION_ROOT/'mechanism_selection.json').read_text())['selected_case_ids']
    _,rootlines,rootrows=raw_rows(GENERATION_ROOT/'judgments.jsonl')
    before_facts={original.key(r):raw for r,raw in zip(rootrows,rootlines)if r['sample_id']in oldfacts and r['replica']==1}
    after_facts={original.key(r):raw for r,raw in zip(rows,lines)if r['sample_id']in oldfacts and r['replica']==1}
    need(len(before_facts)==len(after_facts)==348 and before_facts==after_facts,
         'locked348_fact_score_bytes_unchanged')
    return dict(**contract,ancestor=ancestor,plan=plan,cases=cases,rows=rows,lines=lines,starts=starts,ends=ends,
        ledger_lines=ledger_lines,results=results,expected=expected,groups=groups,values=values,
        new_unusable_request_ids=new_unusable,r3_status=r3_status,manual_raw=manual_raw,r3_response_values=r3_response_values)


class EvidenceAudit(original.Audit):
    """Original generation audit and genuine valid-row audit, never allvalid PASS."""
    def __init__(self,data):
        super().__init__(VIEW)
        self.data=data

    def valid_judgments(self):
        data=self.data;starts,ends=data['starts'],data['ends']
        roots=tuple(data['ancestor']['chain_views'])+(VIEW,)
        journals={Path(path).resolve():limit for path,limit in data['ancestor']['journal_limits'].items()}
        journals[(VIEW/'judge_requests.jsonl').resolve()]=None
        score_paths={(root/'judgments.jsonl').resolve()for root in roots}
        score_paths|={(root/'resolved_working_scores.jsonl').resolve()for root in roots if root not in(GENERATION_ROOT,final.VIEW1,final.VIEW2,VIEW)}
        score_cache={};journal_cache={};used=set();valid=[];valid_lines=[]
        for row,raw_line in zip(data['rows'],data['lines']):
            if row.get('unresolved_judge')is not False:continue
            valid.append(row);valid_lines.append(raw_line)
            source=row['judgment_source'];kind=source['kind'];key=original.key(row)
            if kind in('new_judge','completed_journal_replay'):
                path=Path(source['path']).resolve();self.check(path in journals,'actual_current_journal_path')
                if path not in journal_cache:
                    ss,ee=original.settled(original.r.rows(path),'request_start','request_end')
                    labels={s['label']:rid for rid,s in ss.items()}
                    self.check(len(labels)==len(ss),'actual_source_label_index_unique')
                    journal_cache[path]=(ss,ee,labels)
                ss,ee,labels=journal_cache[path];rid=source.get('request_id')or labels[source['label']]
                self.check(rid in ss and rid in ee and(journals[path]is None or rid<=journals[path])
                    and ss[rid]==starts[rid]and ee[rid]==ends[rid]and ee[rid].get('success')is True
                    and ee[rid]['response']['choices'][0]['message']['content'].strip()==row['raw_result']['explanation'],
                    'valid_raw_matches_actual_declared_journal_source')
                used.add(rid)
            elif kind=='T029_existing_same_case_answer':
                path=Path(source['path']).resolve();self.check(path in score_paths,'actual_current_score_source_path')
                if path not in score_cache:
                    source_rows=original.r.rows(path)
                    index={r['generation_fingerprint']:r for r in source_rows}
                    self.check(len(index)==len(source_rows),'actual_current_score_source_fps_unique');score_cache[path]=index
                origin=score_cache[path][source['generation_fingerprint']]
                self.check(original.key(origin)!=key and origin['sample_id']==key[0]
                    and origin['predicted_answer']==row['predicted_answer']and origin['raw_result']==row['raw_result']
                    and original.digest(origin['raw_result'])==source['raw_result_sha256']
                    and grade.valid_raw(origin,grade.analysis_case(data['cases'][key[0]]),row['predicted_answer']),
                    'reuse_from_actual_file_same_case_GT_final_raw_contract')
                grade.validate_score(origin,data['cases'],data['results'],data['final_contract']['incident']['plan_sha256'])
        omitted=set(starts)-used
        allowed=set(data['ancestor']['projection_omit'])|set(data['new_unusable_request_ids'])
        allowed|={rid for rid,raw in data['manual_raw'].items()if raw is not None}
        allowed|={rid for rid,raw in data['r3_response_values'].items()if raw is not None}
        self.check(omitted<=allowed and set(data['ancestor']['projection_omit'])<=omitted,
                   'projection_omissions_only_proved_ancestor_unusable_or_actual_held_final_evidence')
        with tempfile.TemporaryDirectory(prefix='t029_bounds_actual_valid_checker_')as directory:
            projection=Path(directory)
            (projection/'judgments.jsonl').write_bytes(b''.join(valid_lines))
            (projection/'judge_requests.jsonl').write_bytes(b''.join(raw for raw in data['ledger_lines']if json.loads(raw)['request_id']in used))
            actual_output=self.output
            try:
                self.output=projection
                original.Audit.judge(self,data['plan'],data['cases'],data['results'],
                    {original.key(row)for row in valid},data['final_contract']['incident']['plan_sha256'])
            finally:self.output=actual_output
        tokens=Counter(prompt_tokens=0,completion_tokens=0,total_tokens=0);unreported=[]
        for rid,end in ends.items():
            usage=(end.get('response')or{}).get('usage')
            if not isinstance(usage,dict):unreported.append(rid);continue
            for field in tokens:tokens[field]+=usage.get(field,0)or 0
        return dict(physical_calls=len(starts),settled_events=len(ends),reported_usage=dict(tokens),
            usage_known_requests=len(starts)-len(unreported),usage_unreported_request_ids=unreported,
            usage_unreported_namespace=str(VIEW/'judge_requests.jsonl'),
            known_unusable_HTTP_success_request_ids=data['ancestor']['unusable_success_request_ids'],known_truncated_response_usage=ends[5226]['response']['usage'],
            actual_failed_request_ids=sorted(rid for rid,end in ends.items()if end.get('success')is not True),
            actual_unusable_HTTP_success_request_ids=sorted(set(data['ancestor']['unusable_success_request_ids'])|
                {rid for rid in data['new_unusable_request_ids']if ends[rid].get('success')is True}),
            interpretation='All actual attempts counted once from final full-prefix ledger; absent usage is unreported, never certified zero.',
            temporary_valid_checker_projection_omitted_request_ids=sorted(omitted),
            actual_valid_canonical_rows_checked=len(valid),canonical_and_null_files_modified=False)

    def run_generation(self,workers=4):
        final.prior_audit.first.refresh_completed_cache(VIEW)
        run,prefix_sha=generation_prefix()
        result=run(self,workers=workers)
        result['prefix_source_sha256']=prefix_sha
        return result


def expected_views(cases):
    ids=list(cases)
    anomaly=json.loads((ROOT/'research/results/T022/provenance/pdf_resource_audit.json').read_text())
    bad={row['sample_id']for row in anomaly['affected_samples']}
    need(len(bad)==19 and bad<=set(ids),'original19_PDF_sensitivity_members')
    views=dict(full1091=ids,exclude_known_pdf_anomalies=[sid for sid in ids if sid not in bad])
    for gpu in(1,2):views['gpu_'+str(gpu)]=[sid for sid in ids if cases[sid]['gpu_assignment']==gpu]
    for group in('answerable','NA'):
        views[group]=[sid for sid in ids if(grade.analysis_case(cases[sid])['input']['answer']=='Not answerable')==(group=='NA')]
    return views


def normalized_mask(mask,groups):
    unknown={g['name']for g in groups if g['known_score']is None}
    known={g['name']:g['known_score']for g in groups if g['known_score']is not None}
    need(unknown<=set(mask)<=unknown|set(known),'one_global_registered_group_assignment_only')
    need(all(type(value)in(int,float)and value in(0,1)for value in mask.values()),'binary_hypothetical_assignment')
    need(all(mask[name]==known[name]for name in set(mask)&set(known)),'actual_known_groups_never_hypothetically_changed')
    return tuple((name,int(mask[name]))for name in sorted(unknown))


def check_statistics(data,main,packet):
    need(main['actual_standing_judgments_complete']is False and main['normal_final_audit_passed']is False,
         'bounds_output_does_not_claim_standing_or_normal_terminal_completion')
    for document in(main,packet):
        need(document['plan_sha256']==data['final_contract']['incident']['plan_sha256']
             and document['source_revision']=='unprepared_bounds_effective_stage_v3'
             and document['protocol_sha256']==sha(PROTOCOL)
             and document['bounds_inputs_freeze_sha256']==sha(data['output']/'bounds_inputs_freeze.json')
             and document['source_sha256']==sha(ROOT/'src/t029/held_case_bounds.py')
             and document['actual_standing_judgments_complete']is False
             and document['normal_final_audit_passed']is False and document['new_API_calls']==0
             and document['new_score_rows_created']==0 and document['canonical_nulls_modified']is False
             and document['hypothetical_values_applied']is False,'partial_artifact_source_input_and_nonverdict_contract')
    need(main['trigger']['known_ancestor_unusable_HTTP_success_ids']==data['ancestor']['unusable_success_request_ids']
         and main['trigger']['known_ancestor_truncated_response_usage']==data['ends'][5226]['response']['usage'],
         'bounds_trigger_fixes_actual1045_history_and_retains_known_usage')
    need(main['scenario_artifact_sha256']==sha(data['output']/'hypothetical_scenarios.json')
         and main['sources']==data['freeze']['sources']and main['inputs']==data['freeze']['inputs'],
         'bounds_report_binds_full_joint_packet_sources_and_actual_data')
    reported_groups=main['groups']
    need(len(reported_groups)==3,'three_registered_exact_answer_groups_reported')
    for actual,reported,frozen in zip(data['groups'],reported_groups,data['final_contract']['incident']['recovery_requests']):
        members=reported['members'];keys=[entry['key']if isinstance(entry,dict)else entry for entry in members]
        need(reported['name']==actual['name']and members==frozen['affected_scores']
             and keys==actual['keys']and reported['payload_sha256']==actual['payload_sha256']
             and reported['actual_known_score']==actual['known_score'],'reported_group_members_payload_and_real_known_mask')
        need(actual['known_score']is None or bool(reported['actual_known_provenance']),
             'real_known_raw_has_explicit_provenance_even_if_not_canonical_overlay')
        for provenance in reported['actual_known_provenance']:
            close(provenance['score'],actual['known_score'],'actual_known_provenance_score')
            if provenance['kind']=='actual_journal_response_even_if_not_overlaid':
                rid=actual['request_id']
                need(rid is not None and provenance['request_id']==rid
                     and Path(provenance['journal_path']).resolve()==(VIEW/'judge_requests.jsonl').resolve()
                     and provenance['payload_sha256']==actual['payload_sha256']
                     and provenance['raw_result_sha256']==original.digest(actual['raw_result'])
                     and provenance['response_sha256']==original.digest(data['ends'][rid]['response']),
                     'actual_ledger_only_known_group_provenance')
            else:
                need(provenance['kind']=='actual_canonical_verdict','only_actual_known_group_provenance_kinds')
                key=tuple(provenance['key']);row=next(r for r in data['rows']if original.key(r)==key)
                need(key in map(tuple,actual['keys'])and row.get('unresolved_judge')is False
                     and row['generation_fingerprint']==provenance['generation_fingerprint']
                     and original.digest(row['raw_result'])==provenance['raw_result_sha256'],
                     'actual_canonical_known_group_provenance')
    views=expected_views(data['cases'])
    need(set(main['views'])==set(views),'all_original_main_sensitivity_and_diagnostic_views_preserved')
    expected=independent_points(data['plan'],data['cases'],data['values'],data['groups'],views)
    actual_scenarios=packet['scenarios'];masks={}
    need(len({scenario['scenario_id']for scenario in actual_scenarios})==len(actual_scenarios),'unique_joint_scenario_ids')
    for scenario in actual_scenarios:
        need(scenario['hypothetical']is True,'every_scenario_marked_hypothetical_not_a_verdict')
        mask=normalized_mask(scenario['assignments'],data['groups'])
        need(mask not in masks,'no_duplicate_or_selected_joint_scenario');masks[mask]=scenario
    want={normalized_mask(mask,data['groups'])for mask in assignments(data['groups'])}
    need(set(masks)==want and 1<=len(masks)<=8,'all_and_only_feasible_joint_masks_enumerated')
    need(main['scenario_count']==packet['scenario_count']==len(masks)
         and main['feasible_scenarios']==[{key:scenario[key]for key in('scenario_id','hypothetical','assignments')}for scenario in actual_scenarios],
         'main_report_does_not_select_a_favorable_completion')
    need(main['unknown_variables']==[g['name']for g in data['groups']if g['known_score']is None]
         and main['bootstrap_repetitions']==data['plan']['analysis']['bootstrap_repetitions']==20000
         and main['bootstrap_seed']==data['plan']['analysis']['bootstrap_seed']==20261029,
         'unknown_mask_and_preregistered_statistical_settings')
    r3=main['r3_actual_status']
    need(r3['hypothetical_rep1_completions_not_applied_to_r3']is True
         and r3['known_keys']==[row['key']for row in data['r3_status']if row['status']=='actual_valid']
         and r3['unresolved_keys']==[row['key']for row in data['r3_status']if row['status']=='unresolved']
         and r3['missing_keys']==[row['key']for row in data['r3_status']if row['status']=='not_judged'],
         'r3_actual_status_kept_separate_from_primary_hypothetical_values')
    primary=['pair:'+name for name in data['plan']['analysis']['primary_pairs']]
    specs=independent.independent_specs(data['plan']);point_checks=primary_ci_checks=0
    for view_name,ids in views.items():
        terms=set(specs)if view_name in('full1091','exclude_known_pdf_anomalies')else{name for name in specs if name.startswith(('accuracy:','pair:'))}
        view=main['views'][view_name]
        clusters=len({data['cases'][sid]['input']['doc_id']for sid in ids})
        need(set(view['effects'])==terms and view['case_ids']==ids and view['expected_n']==len(ids)
             and view['document_clusters']==clusters
             and view['bootstrap_repetitions']==20000 and view['bootstrap_seed']==20261029,
             'all_declared_contrasts_and_members_preserved:'+view_name)
        for scenario in expected[view_name]['scenarios']:
            original_scenario=masks[normalized_mask(scenario['assignment'],data['groups'])]
            need(set(original_scenario['views'])==set(views),'same_mask_covers_every_view')
            observed_view=original_scenario['views'][view_name]
            need(observed_view['case_ids']==ids and observed_view['expected_n']==len(ids)
                 and observed_view['document_clusters']==clusters
                 and observed_view['bootstrap_repetitions']==data['plan']['analysis']['bootstrap_repetitions']
                 and observed_view['bootstrap_seed']==data['plan']['analysis']['bootstrap_seed']
                 and set(observed_view['effects'])==terms,'frozen_members_denominator_seed_and_full_contrast_set')
            for name in terms:
                got=observed_view['effects'][name];want_row=scenario['effects'][name]
                need(got['coefficients']==specs[name]and got['complete']is True and got['known_cases']==len(ids),
                     'scenario_exact_independent_coefficients_and_all_cases')
                for field in('raw_net','estimate','effect_pp','positive_cases','negative_cases','zero_cases'):
                    close(got[field],want_row[field],'independent_all_contrast_scenario_point:'+field)
                if want_row['exact_two_sided_mcnemar_p']is None:
                    need(got['exact_two_sided_mcnemar_p']is None,'non_pair_contrast_does_not_gain_p')
                else:close(got['exact_two_sided_mcnemar_p'],want_row['exact_two_sided_mcnemar_p'],'independent_exact_p')
                point_checks+=1
                if name in primary:
                    for field in('document_cluster_bootstrap95','document_cluster_bootstrap97_5'):
                        for a,b in zip(got[field],want_row[field]):close(a,b,'independent_each_mask_primary_interval')
                        primary_ci_checks+=1
                    close(got['holm_adjusted_mcnemar_p'],want_row['holm_adjusted_mcnemar_p'],'independent_each_mask_Holm')
        for name in terms:
            got=view['effects'][name];row=expected[view_name]['effects'][name]
            need(got['coefficients']==specs[name]
                 and got['structural_all_group_coefficients']=={
                     group['name']:sum(specs[name][key[2]]for key in map(tuple,group['keys'])if key[0]in set(ids))
                     for group in data['groups']},'all_three_structural_coefficients_independently_match')
            close(got['known_contribution_net'],row['known_net'],'independent_known_contribution_K')
            need(got['group_coefficients']==row['group_coefficients'],'independent_unknown_shared_group_B')
            for field,target in(('point_bounds_net','point_net_bounds'),('point_bounds_estimate','point_bounds'),('point_bounds_pp','point_pp_bounds')):
                for a,b in zip(got[field],row[target]):close(a,b,'independent_group_point_extrema:'+field)
            # All reported exploratory envelopes must be exact envelopes of all
            # serialized scenario intervals, even where their CIs are not independently recomputed.
            intervals=[scenario['views'][view_name]['effects'][name]['document_cluster_bootstrap95']for scenario in actual_scenarios]
            for a,b in zip(got['bootstrap95_envelope'],(min(ci[0]for ci in intervals),max(ci[1]for ci in intervals))):
                close(a,b,'all_scenario_95_envelope_no_selection')
            nets={scenario['scenario_id']:scenario['views'][view_name]['effects'][name]['raw_net']for scenario in actual_scenarios}
            need(set(got['scenario_extreme_ids']['minimum'])=={key for key,value in nets.items()if value==min(nets.values())}
                 and set(got['scenario_extreme_ids']['maximum'])=={key for key,value in nets.items()if value==max(nets.values())},
                 'all_extremizing_scenarios_reported_without_selection')
            if name in primary:
                for a,b in zip(got['bootstrap95_envelope'],row['bootstrap95_envelope']):close(a,b,'independent_primary95_envelope')
                for a,b in zip(got['primary97_5_envelope'],row['bootstrap97_5_envelope']):close(a,b,'independent_primary97_5_envelope')
                close(got['robust_holm_adjusted_p'],row['worst_holm_p'],'maximum_Holm_p_over_all_masks')
                need(got['all_scenario_lower97_5_positive']==(row['bootstrap97_5_envelope'][0]>0)
                     and got['robust_primary_support']==row['robust_superiority'],'all_masks_primary_support_rule')
    # Historical bridges are description only, checked for every joint mask.
    historical=[]
    for scenario in expected['full1091']['scenarios']:
        effect=scenario['effects'];counts={a:effect['accuracy:'+a]['raw_net']for a in data['plan']['arms']}
        h,w,d,m=(counts[a]for a in('s1c1p1','s1c1p0','s0c0p0','docmemo_native'))
        rp,rs,rm=664-h,628-d,644-m;cap=effect['pair:cap_given_local']['raw_net']
        sc=sum(effect[name]['raw_net']for name in('SCP:anchor:S','SCP:anchor:C','SCP:anchor:SC'))
        close(36,sc+cap+rp-rs,'each_mask_old36_exact_bridge')
        close(20,w-m+cap+rp-rm,'each_mask_old20_exact_bridge')
        original_scenario=masks[normalized_mask(scenario['assignment'],data['groups'])]
        reported=original_scenario['historical_reconciliation']
        need(reported['hypothetical']is True and reported['old_fixed_counts']==dict(sd=628,sdp=664,docmemo=644)
             and reported['conditional_new_endpoint_counts']==dict(sd=d,sdp=h,docmemo=m)
             and reported['old_minus_new_residuals']==dict(sd=rs,sdp=rp,docmemo=rm),'each_mask_reported_old_new_endpoints_and_residuals')
        bridge=reported['module_bridge']
        need(bridge['SCP_anchor_nets']=={name:effect['SCP:anchor:'+name]['raw_net']for name in('S','C','SC')}
             and bridge['cap_given_local_net']==cap and bridge['conditional_work_minus_SD']==w-d
             and bridge['conditional_work_minus_DocMemo']==w-m
             and bridge['reconstructed_old36']==36 and bridge['reconstructed_old20']==20,
             'each_mask_reported_module_cap_and_historical_residual_bridges')
        scores=dict(data['values'])
        for group in data['groups']:
            score=group['known_score']if group['known_score']is not None else scenario['assignment'][group['name']]
            for key in map(tuple,group['keys']):scores[key]=score
        direction=lambda value:'win'if value>0 else'loss'if value<0 else'tie'
        for label,baseline,arm,net,residual in(('old36','sd','s0c0p0',36,rs),('old20','docmemo','docmemo_native',20,rm)):
            cells={before:{after:0 for after in('win','loss','tie')}for before in('win','loss','tie')}
            for sid,case in data['cases'].items():
                before=direction(case['historical_scores']['sdp']-case['historical_scores'][baseline])
                after=direction(scores[sid,1,'s1c1p1']-scores[sid,1,arm]);cells[before][after]+=1
            observed=reported['comparisons'][label]
            need(observed['old_net']==observed['reconstructed_old_net']==net
                 and observed['residual_sdp']==rp and observed['residual_other']==residual
                 and observed['conditional_new_net']==h-(d if baseline=='sd'else m)
                 and observed['transition_counts']==cells,'each_mask_all1091_historical_transition_table')
        historical.append(dict(assignments=scenario['assignment'],old36=36,old20=20,
            old_minus_new_residuals=dict(sd=rs,sdp=rp,docmemo=rm),new_historical_net_SD=h-d,new_historical_net_DocMemo=h-m))
    return dict(all_feasible_scenarios=len(masks),independent_contrast_points=point_checks,
        independent_primary_interval_checks=primary_ci_checks,independent_historical_identities=historical,
        scope='All133 coefficient/known/group point bounds in full/PDF views, original limited diagnostic views, all joint scenario points and paired p; both primary CIs/Holm independently recomputed per mask/view. Every exploratory95 envelope reconstructed over serialized full scenario intervals; exploratory individual CIs not independently regenerated.')


def run(output=OUT,workers=4):
    data=evidence(output);output=data['output']
    main_path=output/'identification_bounds.json';packet_path=output/'hypothetical_scenarios.json'
    need(main_path.is_file()and packet_path.is_file(),'both_separate_bounds_products_required')
    main=json.loads(main_path.read_text());packet=json.loads(packet_path.read_text())
    statistics=check_statistics(data,main,packet)
    auditor=EvidenceAudit(data);generation=auditor.run_generation(workers)
    judge=auditor.valid_judgments();parent=generation['parent_summary']
    total_judge=parent['judge']['physical_calls']+judge['physical_calls']
    total_generation=parent['generation']['physical_calls']+len(generation['starts'])
    need(total_judge<=data['ancestor']['whole_experiment_bound']<=32000 and total_generation<=40000,'all_actual_parent_and_final_costs_in_unchanged_budgets')
    actual_valid=sum(row.get('unresolved_judge')is False for row in data['rows'])
    for field in('prompt_tokens','completion_tokens','total_tokens'):
        close(main['costs']['judge'][field],judge['reported_usage'][field],'bounds_report_actual_all_attempt_judge_reported_usage')
        close(main['costs']['generation'][field],generation['tokens'][field],'bounds_report_actual_generation_reported_usage')
    need(main['costs']['judge']['physical_requests']==main['costs']['judge']['settled_requests']==judge['physical_calls']
         and main['costs']['judge']['whole_experiment_requests']==total_judge
         and main['costs']['judge']['parent_excluded_segment_requests']==parent['judge']['physical_calls']
         and main['costs']['generation']['physical_requests']==main['costs']['generation']['settled_requests']==len(generation['starts']),
         'bounds_report_exact_cost_counts_include_final_failure_and_parent_once')
    parent_root=Path(parent['parent_output'])
    cost=dict(generation=dict(physical_calls=total_generation,hard_limit=40000,
        reported_usage={field:parent['generation'][field]+generation['tokens'][field]for field in('prompt_tokens','completion_tokens','total_tokens')},
        usage_unreported_by_namespace={str(parent_root/'physical_requests.jsonl'):parent['generation']['usage_unreported_request_ids'],
            str(GENERATION_ROOT/'physical_requests.jsonl'):[rid for rid,end in generation['ends'].items()if not isinstance(end.get('usage'),dict)]}),
        judge=dict(physical_calls=total_judge,hard_limit=32000,
            reported_usage={field:parent['judge'][field]+judge['reported_usage'][field]for field in('prompt_tokens','completion_tokens','total_tokens')},
            usage_known_requests=parent['judge']['usage_known_requests']+judge['usage_known_requests'],
            usage_unreported_by_namespace={str(parent_root/'judge_requests.jsonl'):parent['judge']['usage_unreported_request_ids'],
                str(VIEW/'judge_requests.jsonl'):judge['usage_unreported_request_ids']}),
        excluded_interrupted_parent=parent,R2_generation_physical_calls=len(generation['starts']),R2_judge=judge,
        gpu_seconds_by_gpu={gpu:parent['gpu_seconds_by_gpu'][gpu]+seconds for gpu,seconds in generation['gpu_seconds'].items()},
        usage_scope='Sum of reported usage only; every physical attempt counted, unreported usage retained by actual ledger namespace.',
        standing_complete=False,normal_final_audit_passed=False)
    original.r.save(output/'partial_total_cost.json',cost)
    bindings=dict(data['freeze']['inputs'])
    for path in(main_path,packet_path,output/'bounds_inputs_freeze.json',output/'partial_total_cost.json',Path(__file__),VIEW/'factor_audit.json',VIEW/'final_cache_snapshot.json'):
        bindings[str(path.resolve())]=sha(path)
    for path,wanted in data['freeze']['inputs'].items():need(sha(path)==wanted,'actual_input_bytes_unchanged_after_CPU_audit:'+path)
    proof=dict(version='T029_independent_partial_identification_audit_effective_stage_v3',passed=True,
        created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),plan_sha256=generation['ph'],
        standing_complete=False,normal_final_audit_passed=False,research_DONE_claim=False,
        passed_meaning='Sealed genuine evidence and complete hypothetical identification-bound coverage independently checked; original all-valid score/terminal gate remains unmet.',
        assertions=sum(auditor.counts.values()),statistics=statistics,bindings=bindings,actual_cost=cost,
        frozen_stage_auditor_sha256=sha(final.stage_audit.__file__),
        effective_view_pointer=data['final_contract']['incident']['effective_view_pointer'],
        known_unusable_HTTP_success_request_ids=judge['known_unusable_HTTP_success_request_ids'],known_truncated_response_usage=judge['known_truncated_response_usage'],
        held_case=dict(service_unusable_new_request_ids=data['new_unusable_request_ids'],
            shared_groups=[{key:value for key,value in group.items()if key!='raw_result'}for group in data['groups']],
            r3=data['r3_status'],canonical_rows=len(data['rows']),canonical_valid_rows=actual_valid,
            canonical_unresolved_rows=len(data['rows'])-actual_valid,canonical_missing_rows=31831-len(data['rows']),
            original31815_valid_lines_preserved=True,unknowns_never_written_as_verdicts=True),
        generation_evidence=dict(complete_jobs=len(generation['results']),factor_proof=generation['factor_proof'],
            frozen_prescore_prefix_sha256=generation['prefix_source_sha256'],
            original_auditor_sha256=sha(original.__file__),resource_and_runtime_checks_inherited=True,
            original_allvalid_readiness_explicitly_replaced_by_sealed_service_failure_trigger=True),
        new_API_calls=0,new_judge_calls=0,canonical_files_modified=False)
    original.r.save(output/'partial_identification_audit.json',proof)
    return dict(passed=True,path=str(output/'partial_identification_audit.json'),standing_complete=False,
        normal_final_audit_passed=False,all_feasible_scenarios=statistics['all_feasible_scenarios'],API_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();need(args.workers>0,'positive_CPU_workers')
    if args.self_test:
        need(not args.run,'synthetic_fixture_cannot_enable_actual_run')
        print(json.dumps(self_test(),ensure_ascii=False));return
    if not args.run:
        print(json.dumps(dict(run_enabled=False,input_seal_exists=(args.output/'bounds_inputs_freeze.json').is_file(),
            actual_scores_opened=False,actual_generation_opened=False,API_calls=0,
            standing_complete=False,normal_final_audit_passed=False)));return
    print(json.dumps(run(args.output,args.workers),ensure_ascii=False))


def self_test():
    """Entirely synthetic labels; never opens actual generations or scores."""
    import numpy as np
    plan=json.loads((GENERATION_ROOT/'plan.json').read_text())
    plan['analysis']=dict(plan['analysis'],bootstrap_repetitions=127)
    cases={f's{i}':dict(input=dict(doc_id=f'd{i//2}'))for i in range(6)}
    arms=plan['arms'];rng=np.random.default_rng(912)
    values={(sid,1,a):int(rng.integers(0,2))for sid in cases for a in arms}
    groups=[dict(name='z1',known_score=None,keys=[['s0',1,arms[0]],['s0',1,arms[1]]]),
            dict(name='z2',known_score=None,keys=[['s0',1,arms[2]]])]
    for group in groups:
        for key in group['keys']:values.pop(tuple(key))
    views=dict(all=list(cases),without_held=[sid for sid in cases if sid!='s0'])
    result=independent_points(plan,cases,values,groups,views)
    need(len(result['all']['scenarios'])==4,'synthetic_all_four_masks')
    specs=independent.independent_specs(plan)
    for name,row in result['without_held']['effects'].items():
        need(all(b==0 for b in row['group_coefficients'].values())and row['point_net_bounds'][0]==row['point_net_bounds'][1],
             'synthetic_excluded_held_case_cancels')
    fixed=dict(groups[0],known_score=1)
    known=dict(values)
    for key in fixed['keys']:known[tuple(key)]=1
    one=independent_points(plan,cases,known,[fixed,groups[1]],dict(all=list(cases)))
    need(len(one['all']['scenarios'])==2,'synthetic_known_group_not_reenumerated')
    need(len(specs)==133,'synthetic_all133_specs')
    function,prefix_sha=generation_prefix()
    need(callable(function)and len(prefix_sha)==64,'frozen_generation_prefix_compiles_without_running')
    return dict(passed=True,synthetic_only=True,API_calls=0,actual_scores_opened=False,
                actual_generation_opened=False,independent_contrasts=133,joint_masks=4)


if __name__=='__main__':main()
