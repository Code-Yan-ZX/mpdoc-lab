"""Reproduce anonymous T041 resource accounting on CPU, without inference.

Final files are written only after all fixed reader/judge records and owned
GPU release validate. An incomplete check reports unknowns and writes neither
final file. Physical token/HTTP cost is charged once; aliases remain explicit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from src.t041 import runner, runtime, grade


SPLITS=('interface','dev','formal')
ARMS=('A','B','C')
TOKEN_KEYS=('prompt_tokens','completion_tokens','total_tokens')


def need(ok,message):
    if not ok:raise ValueError(message)


def sum_usage(events):
    """Missing usage is unknown, with an explicitly separate known subtotal."""
    known=Counter();missing=Counter()
    for event in events:
        usage=event.get('usage')
        for key in TOKEN_KEYS:
            value=usage.get(key)if isinstance(usage,dict)else None
            if type(value)is int and value>=0:known[key]+=value
            else:missing[key]+=1
    return dict(total={k:None if missing[k]else known[k]for k in TOKEN_KEYS},
                known_subtotal={k:known[k]for k in TOKEN_KEYS},
                requests_missing_field={k:missing[k]for k in TOKEN_KEYS})


def summarize(manifest,starts,ends,results,judge_starts,judge_ends,judgments,gpu):
    """Pure projection of already validated records; never reads QA scores."""
    jobs={j['job_id']:j for j in manifest['jobs']}
    physical=runner._physical_map(manifest)
    need(len(jobs)==114 and len(physical)==102,'Frozen114 logical/102 physical inventory required')
    need(set(starts)==set(ends)and set(judge_starts)==set(judge_ends),'Unsettled request state')
    need(set(results)<=set(jobs),'Unexpected logical reader outcome')
    case_order={sid:i+1 for i,sid in enumerate(dict.fromkeys(j['sample_id']for j in manifest['jobs']))}
    anonymous=[];physical_ids=set()
    for ordinal,(rid,start)in enumerate(starts.items(),1):
        pid=start['physical_request_id'];end=ends[rid]
        need(pid in physical and pid not in physical_ids,'Unknown or repeated physical generation')
        physical_ids.add(pid)
        logical_ids=physical[pid]['logical_job_ids'];owner=jobs[logical_ids[0]]
        usage=end.get('usage');prompt=usage.get('prompt_tokens')if isinstance(usage,dict)else None
        estimate=owner['budget']['input_tokens']
        anonymous.append(dict(request_ordinal=ordinal,anonymous_case=f"case-{case_order[owner['sample_id']]:03d}",
            split=owner['split'],owner_arm=owner['arm'],logical_arms=[jobs[j]['arm']for j in logical_ids],
            logical_alias_count=len(logical_ids)-1,source_binding_eligible=owner['source_binding_eligible'],
            request_sha256=pid,response_sha256=end['response_sha256'],raw_response_path=end['response_path'],
            seed=owner['seed'],attempt=start['attempt'],http_status=end['status_code'],
            finish_reason=end['final_finish_reason'],wire_valid=end['wire_valid'],
            technical_valid=end['technical_valid'],normal_completion=end['execution_status']=='success',
            error_code=results.get(owner['job_id'],{}).get('reason'),
            usage={k:usage.get(k)if isinstance(usage,dict)else None for k in TOKEN_KEYS},
            http_seconds=end['elapsed_seconds'],image_count=len(owner['pages_for_qa']),
            prepared_source_tokens=owner['budget']['source_text_tokens'],
            prepared_visual_tokens=owner['budget']['visual_tokens'],prepared_input_tokens=estimate,
            observed_minus_prepared_prompt_tokens=prompt-estimate if type(prompt)is int else None))
    groups=[]
    for split in SPLITS:
        for arm in ARMS:
            wanted=[j for j in jobs.values()if j['split']==split and j['arm']==arm]
            rows=[results[j['job_id']]for j in wanted if j['job_id']in results]
            groups.append(dict(split=split,arm=arm,planned_logical=len(wanted),observed_logical=len(rows),
                missing_logical=len(wanted)-len(rows),normal=sum(r['execution_status']=='success'for r in rows),
                not_answerable=sum(r.get('answer_type')=='not_answerable'for r in rows),
                format_failures=sum(not r['technical_valid']for r in rows),
                execution_failures=sum(r['technical_valid']and r['execution_status']!='success'for r in rows),
                logical_response_aliases=sum(not r['physical_request']for r in rows),
                physical_calls=sum(r['split']==split and r['owner_arm']==arm for r in anonymous)))
    judged={}
    for row in judgments:
        jid=row['job_id'];need(jid in jobs and jid not in judged,'Unexpected/duplicate logical judgment')
        need(row.get('unresolved_judge')is False,'Unknown judge is not a known zero')
        if row['execution_failure']:
            need(row.get('judge_request_id')is None and not row['normal_completion'],'Failure overlay cannot have a judge')
        else:
            need(row['normal_completion']and row.get('judge_request_id')in judge_ends,'Normal outcome lacks durable judge')
        judged[jid]=row
    normal_judged=[r for r in judged.values()if not r['execution_failure']]
    used_judges={r['judge_request_id']for r in normal_judged}
    complete=(set(results)==set(jobs)and physical_ids==set(physical)and set(judged)==set(jobs)
              and used_judges==set(judge_starts)and gpu['released'])
    return dict(experiment='T041',schema_version=1,status='COMPLETE'if complete else'INCOMPLETE',
        ready_to_write_final_receipts=complete,accuracy_by_arm=None,qa_correctness_computed=False,
        generation=dict(planned_physical=102,planned_logical=114,observed_physical=len(starts),
            observed_logical=len(results),missing_logical=114-len(results),
            by_split_physical={s:sum(v['split']==s for v in starts.values())for s in SPLITS},
            by_split_logical={s:sum(v['split']==s for v in results.values())for s in SPLITS},
            logical_response_aliases=sum(not r['physical_request']for r in results.values()),
            by_split_arm=groups,usage=sum_usage(ends.values()),
            physical_http_seconds=sum(e['elapsed_seconds']for e in ends.values())),
        judging=dict(observed_physical=len(judge_starts),observed_logical=len(judged),
            pending_logical=114-len(judged),normal_logical=len(normal_judged),
            known_failure_zero_overlays=sum(r['execution_failure']for r in judged.values()),
            logical_judge_response_aliases=len(normal_judged)-len(used_judges),
            by_split_physical={s:sum(r['split']==s for r in judge_starts.values())for s in SPLITS},
            by_split_logical={s:sum(r['split']==s for r in judged.values())for s in SPLITS},
            usage=sum_usage(judge_ends.values()),physical_http_seconds=sum(e['seconds']for e in judge_ends.values())),
        gpu=gpu,all_request_states_settled=True,
        token_usage_complete=all(not any(sum_usage(e.values())['requests_missing_field'].values())for e in (ends,judge_ends)),
        host_agent_tokens_and_price=None,dollar_cost=None),anonymous


def _gpu(plan_path,starts=None,ends=None):
    plan,ph=runtime._basic_plan(plan_path)
    status=runtime.status(plan_path);record=status['record']
    ledger=Path(plan_path).resolve().parent/'gpu_sessions.jsonl'
    totals=runtime.session_totals(ledger)
    need(totals['occupied_seconds']<=plan['config']['gpu_limit_seconds'],
         'Settled GPU occupancy exceeds the original frozen cap')
    if record.get('state')=='released':
        runtime._verify_worker_ledger(record,ledger)
    sessions={};active={}
    exact_seconds=0.;upper_seconds=0.;upper_sessions=0;exact_sessions=0
    for event in totals['events']:
        need(event['plan_sha256']==ph and event['gpu_id']==plan['config']['gpu_id'],'GPU session belongs to another frozen plan/device')
        if event['event']=='start':active[event['session_id']]=event
        else:
            need(event['unix']<=plan['config']['deadline_unix'],
                 'GPU release exceeded the original absolute study deadline')
            sessions[event['session_id']]=(active.pop(event['session_id']),event)
            flag=event.get('occupied_seconds_is_upper_bound',False)
            need(type(flag)is bool,'GPU upper-bound marker must be boolean')
            if flag:upper_seconds+=event['occupied_seconds'];upper_sessions+=1
            else:exact_seconds+=event['occupied_seconds'];exact_sessions+=1
    for rid,start in (starts or {}).items():
        sid=start['service_session_id'];need(sid in sessions or sid in active,'Generation has no matching owned GPU session')
        began,ended=sessions[sid]if sid in sessions else(active[sid],None)
        need(began['unix']<=start['unix']<=ends[rid]['unix']<=plan['config']['deadline_unix'],
             'Generation is outside the GPU session/original absolute deadline')
        if ended:need(ends[rid]['unix']<=ended['unix'],'Generation finished after GPU release')
    released=bool(totals['events']and status['record_matches_plan']and record.get('state')=='released'and not status['live_child']and not status['live_wrapper']
                  and not totals['unresolved_sessions'])
    if released and record.get('child_identity'):
        released=not runtime.group_members(record['child_identity']['pgid'])
    return dict(released=released,occupied_seconds=totals['occupied_seconds']if released else None,
        known_settled_seconds=totals['occupied_seconds'],unresolved_sessions=len(totals['unresolved_sessions']),
        cost_kind=('conservative_upper_bound'if upper_sessions else'exact_measured')if released else'unresolved',
        known_settled_cost_kind='conservative_upper_bound'if upper_sessions else'exact_measured',
        occupied_seconds_is_upper_bound=bool(upper_sessions),
        occupied_seconds_lower_bound=exact_seconds,
        occupied_seconds_upper_bound=totals['occupied_seconds']if released else None,
        exact_settled_seconds=exact_seconds,upper_bound_settled_seconds=upper_seconds,
        exact_session_count=exact_sessions,upper_bound_session_count=upper_sessions,
        lower_bound_note='Only exactly timed settled sessions contribute; each upper-bound session contributes zero to this conservative lower bound.',
        occupied_includes='model loading, readiness/idle intervals, generation and owned shutdown',
        separate_gpu_active_compute_seconds=None,
        separate_gpu_active_compute_note='GPU-active inference is not separately instrumented; HTTP wall time is reported separately.',
        session_count=sum(e['event']=='start'for e in totals['events']),gpu_queries_by_accounting=0,
        first_session_started_unix=totals['events'][0]['unix']if totals['events']else None,
        last_session_released_unix=totals['events'][-1]['unix']if released else None)


def verified_prefix(path,expected):
    """Verify an archived JSONL SHA as a line-complete append-only prefix."""
    digest=hashlib.sha256();size=0;lines=0
    with Path(path).open('rb')as stream:
        for line in stream:
            digest.update(line);size+=len(line);lines+=1
            if line.endswith(b'\n')and digest.hexdigest()==expected:
                return dict(sha256=expected,bytes=size,lines=lines)
    raise ValueError('Original recovery journal/record prefix changed or disappeared')


def recovery_binding(plan_path):
    """Bind the registered record-only adapter and preserved old prefixes."""
    repo=Path(plan_path).resolve().parent;freeze_path=repo/'recovery_freeze.json'
    installed=getattr(runner._result,'t041_json_boundary_recovery',False)is True
    if not freeze_path.exists():
        need(not installed,'Installed recovery has no registered freeze')
        return None,{},{}
    need(installed,'Registered recovery requires the src.t041.recovery account entry point')
    frozen=json.loads(freeze_path.read_bytes())
    need(frozen.get('reader_plan_sha256')==runtime.sha(plan_path)and frozen.get('scientific_changes')is False,
         'Recovery binds another plan or scientific change')
    sources=frozen.get('source_sha256',{})
    required={str(runtime.ROOT/'src/t041/recovery.py'),str(runtime.ROOT/'research/protocols/T041_record_recovery.md')}
    need(required<=set(sources),'Recovery adapter and protocol hashes are required')
    for path,expected in sources.items():need(runtime.sha(path)==expected,'Registered recovery source changed')
    bindings={str(freeze_path):runtime.sha(freeze_path)};prefixes={};superseded={}
    start_path=repo/'recovery_start.json'
    if start_path.exists():
        start=json.loads(start_path.read_bytes())
        need(start.get('recovery_freeze_sha256')==runtime.sha(freeze_path)and
             start.get('reader_plan_sha256')==runtime.sha(plan_path),'Recovery launch/freeze binding differs')
        bindings[str(start_path)]=runtime.sha(start_path)
    prior_path=repo/'recovery_freeze_prelaunch.json'
    if frozen.get('prelaunch_original_freeze_sha256')is not None:
        need(runtime.sha(prior_path)==frozen['prelaunch_original_freeze_sha256'],'Original prelaunch recovery freeze changed')
        bindings[str(prior_path)]=runtime.sha(prior_path)
    append_names={'requests.jsonl','logical_results.jsonl','judge_requests.jsonl','gpu_sessions.jsonl'}
    for path,expected in frozen.get('pre_resume_input_sha256',{}).items():
        if Path(path).name in append_names:prefixes[path]=verified_prefix(path,expected)
        elif Path(path)==repo/'worker.json':superseded[path]=expected
        else:need(runtime.sha(path)==expected,'Immutable recovery snapshot input changed')
        if Path(path).is_file():bindings[path]=runtime.sha(path)
    settlement=repo/'recovery_settlement_applied.json'
    if settlement.exists():
        value=json.loads(settlement.read_bytes());bindings[str(settlement)]=runtime.sha(settlement)
        need(superseded.get(str(repo/'worker.json'))==value.get('released_worker_sha256'),
             'Superseded released-worker fingerprint differs from settlement receipt')
        review_path=Path(value['review_path'])
        need(runtime.sha(review_path)==value['review_sha256'],'Manual GPU settlement review changed')
        bindings[str(review_path)]=value['review_sha256']
        review=json.loads(review_path.read_bytes())
        for target,expected in ((Path(review['evidence_path']),review['evidence_sha256']),
                (runtime.ARTIFACT_DIR/'recovery/unresolved_worker.json',review['original_worker_sha256'])):
            need(runtime.sha(target)==expected,'Archived GPU settlement evidence changed')
            bindings[str(target)]=expected
    else:raise ValueError('Registered manual GPU settlement receipt is missing')
    return dict(installed=True,record_only=True,freeze_path=str(freeze_path),freeze_sha256=runtime.sha(freeze_path),
        original_append_only_prefixes=prefixes,superseded_worker_fingerprints=superseded,
        superseded_worker_note='The current worker receipt is independently bound; the old released fingerprint is preserved by the registered settlement snapshot.'),bindings,sources


def reproduction_command(plan_path,recovered=False):
    entry='src.t041.recovery account'if recovered else'src.t041.account'
    return runtime.PYTHON+' -B -m '+entry+' --plan '+str(Path(plan_path).resolve())


def _grading(plan_path,grading_dir):
    journal_path=grading_dir/'judge_requests.jsonl'
    starts,ends=grade.journal_entries(journal_path,require_valid=True)
    journal=SimpleNamespace(path=journal_path,starts=starts,ends=ends)
    judgments=[];complete={};bindings={};phase_hashes={}
    for split in SPLITS:
        pp=grading_dir/(split+'_plan.json');fp=grading_dir/(split+'_freeze.json')
        marker=grading_dir/grade.completion_name(split)
        if not pp.exists()or not fp.exists():
            complete[split]=False;continue
        phase,ph,directory=grade.load_phase(plan_path,split)
        phase_hashes[split]=ph
        path=directory/(split+'_judgments.jsonl');scores=grade.validate_scores(path,phase,ph,journal)
        judgments.extend(scores.values())
        for target in (pp,fp,path):
            if target.exists():bindings[str(target)]=runtime.sha(target)
        if not marker.exists():complete[split]=False;continue
        value=json.loads(marker.read_bytes());normal=sum(j['normal_completion']for j in phase['logical_items'])
        if split=='interface':
            need(grade.valid_smoke_receipt(value,plan_sha=phase['reader_plan_sha256'],
                manifest_sha=phase['prepared_manifest_sha256'],completion_sha=phase['reader_completion_sha256']),
                'Invalid judge smoke receipt')
            need(value.get('judgments_sha256')==runtime.sha(path)and value.get('phase_plan_sha256')==ph,
                 'Judge smoke score/phase binding differs')
        else:
            stable=dict(status='COMPLETE',split=split,logical_items=runner.EXPECTED[split],
                complete_judgments=runner.EXPECTED[split],pending_logical_items=0,phase_plan_sha256=ph,
                reader_plan_sha256=phase['reader_plan_sha256'],prepared_manifest_sha256=phase['prepared_manifest_sha256'],
                score_sha256=runtime.sha(path),valid_judge_outputs=normal,normal_execution_count=normal,
                execution_failure_zero_overlays=runner.EXPECTED[split]-normal)
            need(all(value.get(k)==v for k,v in stable.items()),'Judge complete receipt differs')
            prefix=value.get('cumulative_physical_judge_requests')
            need(type(prefix)is int and 0<=prefix<=len(starts),'Invalid judge completion journal prefix')
            allowed=SPLITS[:SPLITS.index(split)+1]
            expected_prefix=sum(start['split']in allowed for start in starts.values())
            need(prefix==expected_prefix and all(row['judge_request_id']<=prefix
                 for row in scores.values()if row['judge_request_id']is not None),
                 'Judge completed prefix is not the fixed phase boundary or omits referenced judgments')
            if split=='formal':need(prefix==len(starts),'Formal grading must bind the complete shared journal')
            lines=journal_path.read_bytes().splitlines(keepends=True)if journal_path.exists()else[]
            need(value.get('journal_sha256')==(hashlib.sha256(b''.join(lines[:2*prefix])).hexdigest()if lines else None),
                 'Judge completed prefix journal SHA differs')
        need(len(scores)==runner.EXPECTED[split],'Incomplete logical standing judgments')
        complete[split]=True;bindings[str(marker)]=runtime.sha(marker)
    if journal_path.exists():bindings[str(journal_path)]=runtime.sha(journal_path)
    plan,_=runtime._basic_plan(plan_path)
    for start in starts.values():
        need(start['deadline_unix']==plan['config']['deadline_unix']and
             start['phase_plan_sha256']==phase_hashes.get(start['split']),
             'Judge reservation original deadline/phase binding differs')
    anchor=grading_dir/'journal_anchor.json'
    if anchor.exists():
        value=json.loads(anchor.read_bytes());body=journal_path.read_bytes()
        need(type(value.get('bytes'))is int and 0<=value['bytes']<=len(body)and
             hashlib.sha256(body[:value['bytes']]).hexdigest()==value.get('sha256'),
             'Judge journal anchor prefix differs')
        bindings[str(anchor)]=runtime.sha(anchor)
    return starts,ends,judgments,complete,bindings


def account(plan_path):
    """Strict read-only CPU replay. Never constructs a client or opens a key."""
    plan_path=Path(plan_path).resolve()
    recovery,recovery_inputs,recovery_sources=recovery_binding(plan_path)
    plan,ph,manifest=runner.load_plan(plan_path)
    output=Path(plan['reader']['output_dir']);repo=Path(plan['config']['runtime_dir']);grading=Path(plan['config']['artifact_dir'])/'grading'
    need(repo==plan_path.parent,'Study ledgers must follow the frozen study directory')
    frozen_path=runtime.freeze_path(plan_path);frozen=json.loads(frozen_path.read_bytes())
    runtime._verify_model_inventory(plan,frozen)
    models={r['resolved']for r in json.loads(runtime.MODEL_INVENTORY.read_bytes())['files']}
    for name,expected in frozen['resources'].items():
        if name not in models:need(runtime.sha(name)==expected,'Frozen nonmodel resource changed')
    protection_path=repo/'protected_before.json';protected=json.loads(protection_path.read_bytes())
    need(len(protected['assets'])==209,'Frozen209 protected assets required')
    for asset in protected['assets']:need(runtime.sha(asset['path'])==asset['sha256'],'Protected asset changed')
    starts,ends=runner.checked_journal(output,ph,manifest);results=runner.collect_results(output,ph,manifest)
    js,je,judgments,grading_complete,bindings=_grading(plan_path,grading)
    gpu=_gpu(plan_path,starts,ends);report,rows=summarize(manifest,starts,ends,results,js,je,judgments,gpu)
    reader_complete={}
    for split in SPLITS:
        marker=output/runner.MARKERS[split]
        reader_complete[split]=marker.exists()
        if marker.exists():runner.verify_completion(output,split,ph,manifest);bindings[str(marker)]=runtime.sha(marker)
    complete=report['ready_to_write_final_receipts']and all(reader_complete.values())and all(grading_complete.values())
    report.update(status='COMPLETE'if complete else'INCOMPLETE',ready_to_write_final_receipts=complete,
        reader_complete=reader_complete,grading_complete=grading_complete,
        protected_assets_unchanged=209,model_weights_rehashed=False,
        frozen_source_files_verified=len(frozen['sources']),model_inventory_metadata_files_verified=len(models),
        nonmodel_resources_sha_verified=len(frozen['resources'])-len(models))
    old_path=runtime.ROOT/'research/results/T040/result_summary.json';old=json.loads(old_path.read_bytes())
    need({r['path']:r['sha256']for r in protected['assets']}.get(str(old_path))==runtime.sha(old_path),
         'Original T040 cost receipt is not protected')
    report['prior_T040_separate']=dict(status=old['status'],efficacy_status=old['efficacy_status'],
        physical_generation_calls=old['generated_physical_calls'],judge_calls=old['actual_judge_calls'],
        gpu_occupied_seconds=old['gpu_occupied_seconds'],generation_usage=old['generation_usage'],
        included_in_T041_limits=False,receipt_path=str(old_path),receipt_sha256=runtime.sha(old_path))
    study_path=repo/'study_start.json';study=json.loads(study_path.read_bytes())
    report['clock']=dict(started_unix=plan['config']['started_unix'],deadline_unix=plan['config']['deadline_unix'],
        last_recorded_execution_unix=max([e['unix']for e in [*ends.values(),*je.values()]]+
            [gpu['last_session_released_unix']or plan['config']['started_unix']]),
        pre_registration_research_cost=study['pre_registration_research_cost'])
    report['clock']['registration_to_last_recorded_execution_seconds']=(
        report['clock']['last_recorded_execution_unix']-plan['config']['started_unix'])
    body=b''.join(runtime.encoded(r)+b'\n'for r in rows)
    report['generation_outcomes_sha256']=hashlib.sha256(body).hexdigest()
    report['reproduction_command']=reproduction_command(plan_path,bool(recovery))
    report['record_boundary_recovery']=recovery
    for target in (plan_path,frozen_path,output/'prepared_manifest.json',output/'requests.jsonl',output/'logical_results.jsonl',
                   repo/'gpu_sessions.jsonl',repo/'worker.json',protection_path,study_path,old_path):
        if target.exists():bindings[str(target)]=runtime.sha(target)
    for end in list(ends.values())+list(je.values()):
        path=Path(end.get('response_path')or end['raw_path']);bindings[str(path)]=runtime.sha(path)
    bindings.update(recovery_inputs);report['input_sha256']=bindings
    report['source_sha256']={str(Path(p).resolve()):runtime.sha(p)for p in (__file__,runner.__file__,runtime.__file__,grade.__file__)}
    report['source_sha256'].update(recovery_sources)
    report['new_model_calls']=report['new_judge_calls']=0
    return report,rows


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--check',action='store_true',help='Never write final artifacts')
    args=parser.parse_args(argv)
    try:report,rows=account(args.plan)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError)as exc:
        report=dict(experiment='T041',status='INCOMPLETE_OR_INTEGRITY_FAILURE',ready_to_write_final_receipts=False,
            reason_type=type(exc).__name__,reason=str(exc),accuracy_by_arm=None,
            observed_generation_physical=None,observed_judge_physical=None,gpu_occupied_seconds=None,
            new_model_calls=0,new_judge_calls=0)
        rows=[]
    wrote=False
    if report['ready_to_write_final_receipts']and not args.check:
        destination=Path(args.plan).resolve().parent
        runner._save_bytes_once(destination/'generation_outcomes.jsonl',b''.join(runtime.encoded(r)+b'\n'for r in rows))
        runner._save_once(destination/'accounting.json',report);wrote=True
    print(json.dumps(dict(status=report['status'],wrote_final_files=wrote,
        accounting_path=str(Path(args.plan).resolve().parent/'accounting.json')if wrote else None,
        report=report if args.check or not wrote else None)))
    return 0 if report['ready_to_write_final_receipts']else 2


if __name__=='__main__':raise SystemExit(main())
