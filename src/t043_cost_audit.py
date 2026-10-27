"""Independently reconcile final T043 physical cost and owned-resource closure.

CPU-only. Refuses to inspect outcome records until generation and grading are
complete. It never computes accuracy, loads a model, calls an API or signals a
process. Public output contains counters and hashes, no document/answer text.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import socket
import time


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'research/results/T043/plan.json'
OUT = ROOT / 'research/results/T043/cost_and_release.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def encoded(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def rows(path):
    body=Path(path).read_bytes()
    if body and not body.endswith(b'\n'):raise ValueError('Truncated durable journal')
    return [json.loads(line)for line in body.splitlines()if line.strip()]


def require(ok,message):
    if not ok:raise ValueError(message)


def tokens(usage):
    usage=usage if isinstance(usage,dict)else {}
    known={k:usage.get(k)for k in('prompt_tokens','completion_tokens','total_tokens')}
    valid=all(type(v)is int and v>=0 for v in known.values())
    if valid:require(known['total_tokens']==known['prompt_tokens']+known['completion_tokens'],
                     'Reported token total differs from prompt plus completion')
    result={k:v if type(v)is int and v>=0 else 0 for k,v in known.items()}
    result['usage_complete']=valid
    details=usage.get('prompt_tokens_details')or {}
    result['cached_prompt_tokens']=details.get('cached_tokens')if isinstance(details,dict)else None
    details=usage.get('completion_tokens_details')or {}
    result['reasoning_completion_tokens']=details.get('reasoning_tokens')if isinstance(details,dict)else None
    return result


def aggregate(events):
    result=dict(physical_requests=len(events),prompt_tokens=0,completion_tokens=0,total_tokens=0,
                unknown_usage_requests=0,successful_http_200=0,request_seconds_sum=0.,
                reported_cached_prompt_tokens=0,reported_reasoning_completion_tokens=0,
                finish_reasons={},status_codes={})
    finish,status=Counter(),Counter()
    for event in events:
        u=tokens(event.get('usage'))
        for key in('prompt_tokens','completion_tokens','total_tokens'):result[key]+=u[key]
        result['unknown_usage_requests']+=bool(event.get('unknown_usage')or not u['usage_complete'])
        for source,target in(('cached_prompt_tokens','reported_cached_prompt_tokens'),
                             ('reasoning_completion_tokens','reported_reasoning_completion_tokens')):
            if type(u[source])is int:result[target]+=u[source]
        result['successful_http_200']+=event.get('status_code')==200
        result['request_seconds_sum']+=event.get('seconds',0.)
        if 'finish_reason'in event:finish[str(event.get('finish_reason'))]+=1
        status[str(event.get('status_code'))]+=1
    result['request_seconds_sum']=round(result['request_seconds_sum'],6)
    result['finish_reasons']=dict(sorted(finish.items()));result['status_codes']=dict(sorted(status.items()))
    return result


def paired_journal(records,start_event,end_event,key):
    starts,ends={},{}
    for row in records:
        require(row.get('event')in(start_event,end_event),'Unexpected physical journal event')
        dest=starts if row['event']==start_event else ends
        require(row[key]not in dest,'Duplicate physical journal identity')
        dest[row[key]]=row
    require(starts.keys()==ends.keys(),'Unresolved physical requests remain')
    return starts,ends


def proc_identity(pid):
    try:
        value=Path(f'/proc/{pid}/stat').read_text();fields=value[value.rindex(')')+2:].split()
        return dict(pid=int(pid),state=fields[0],pgid=int(fields[2]),session_id=int(fields[3]),start_ticks=fields[19])
    except(FileNotFoundError,ProcessLookupError):return None


def resource_closure(run,plan,ph):
    starts,ends=paired_journal(rows(run/'gpu_sessions.jsonl'),'start','end','session_id')
    require(starts,'No recorded owned GPU sessions')
    live=[]
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            try:identity=proc_identity(entry.name)
            except(PermissionError,ValueError):continue
            if identity and identity['state']!='Z':live.append(identity)
    checks=[]
    for sid,start in starts.items():
        end=ends[sid];identity=start['identity']
        require(start['plan_sha256']==end['plan_sha256']==ph,'Foreign GPU session')
        require(end['process_released']and not end['port_still_listening']and not end['remaining_group_members'],
                'Recorded model resource release failed')
        receipt=run/f'runtime_release_{sid}.json'
        require(json.loads(receipt.read_bytes())==end,'Runtime release receipt and session journal differ')
        owned=[p for p in live if p['pgid']==identity['pgid']and p['session_id']==identity['session_id']
               and int(p['start_ticks'])>=int(identity['start_ticks'])]
        leader=proc_identity(identity['pid'])
        same_leader=bool(leader and leader['start_ticks']==identity['start_ticks'])
        require(not owned and not same_leader,'Owned process group remains live')
        checks.append(dict(session_key=hashlib.sha256(sid.encode()).hexdigest()[:16],
                           recorded_release_verified=True,remaining_owned_group_members=0,
                           recorded_pid_start_ticks_no_longer_live=True,
                           gpu_id=plan['gpu_id'],gpu_seconds=end['seconds'],
                           wall_seconds_from_timestamps=end['unix']-start['unix'],
                           release_receipt_sha256=sha(receipt)))
    with socket.socket()as sock:
        sock.settimeout(2);listening=sock.connect_ex(('127.0.0.1',plan['port']))==0
    require(not listening,'Port is listening; do not infer owned cleanup without inspection')
    seconds=sum(e['seconds']for e in ends.values())
    require(seconds<=plan['gpu_limit_seconds'],'Owned GPU time exceeds frozen cap')
    return dict(owned_sessions=len(checks),gpu_id=plan['gpu_id'],gpu_seconds_including_load_and_idle=seconds,
                gpu_hours_including_load_and_idle=seconds/3600,
                recorded_and_live_process_release_verified=True,live_port=plan['port'],
                live_loopback_port_listening=False,session_checks=checks,
                resource_probe='Read proc stat identities/groups and TCP connect_ex only; no HTTP/model call or process signal')


def protected_snapshot(plan):
    path=ROOT/'research/results/T043_T044/baseline_snapshot.json'
    require(sha(path)==plan['source_sha256'][str(path)],'Protected baseline snapshot changed')
    entries=json.loads(path.read_bytes())
    for e in entries:
        p=ROOT/e['path'];require(sha(p)==e['sha256']and p.stat().st_size==e['bytes'],'Protected historical baseline asset changed')
    return dict(snapshot_entries=len(entries),unique_asset_paths=len({e['path']for e in entries}),
                snapshot_entry_bytes_sum=sum(e['bytes']for e in entries),
                unique_asset_bytes_sum=sum(e['bytes']for e in {e['path']:e for e in entries}.values()),
                all_sha256_and_bytes_unchanged=True,snapshot_sha256=sha(path))


def audit(plan_path=PLAN,output=OUT):
    began=time.monotonic();plan_path=Path(plan_path);plan=json.loads(plan_path.read_bytes());ph=sha(plan_path)
    run=Path(plan['output_dir']);gen_path=run/'generation_complete.json';grade_path=run/'grading_complete.json'
    # This gate precedes reading results or judgments. No partial accuracy view
    # is read, produced or used anywhere in the audit.
    require(gen_path.exists()and grade_path.exists(),'WAIT_FOR_BOTH_COMPLETION_RECEIPTS')
    complete=json.loads(gen_path.read_bytes());graded=json.loads(grade_path.read_bytes())
    freeze_path=plan_path.with_name('freeze.json');freeze=json.loads(freeze_path.read_bytes())
    require(freeze['plan_sha256']==ph,'Generation plan changed after freeze')
    require(complete['plan_sha256']==graded['plan_sha256']==ph,'Foreign completion receipt')
    require(complete['unresolved']==graded['unresolved']==0,'Completion receipt contains unresolved outcomes')
    require(complete['results_sha256']==sha(run/'results.jsonl'),'Generation completion result hash differs')
    require(graded['judgments_sha256']==sha(run/'judgments.jsonl'),'Grading completion judgment hash differs')
    generation_records=rows(run/'generation_requests.jsonl')
    starts,ends=paired_journal(generation_records,'pending','end','job_id')
    require(len(starts)==complete['physical_requests']<=plan['max_generation_requests'],'Generation call cap or receipt mismatch')
    for jid,start in starts.items():
        end=ends[jid]
        require(start['plan_sha256']==end['plan_sha256']==ph,'Foreign generation physical record')
        require(start['request_sha256']==end['request_sha256']==sha(start['request_path']),'Generation wire hash differs')
        require(not end['unknown_transport'],'Unknown generation transport remains')
        require(sha(end['response_path'])==end['response_sha256'],'Generation response hash differs')
        # Reconcile usage from the physical response without exposing its text.
        response=json.loads(Path(end['response_path']).read_bytes())
        require((response.get('usage')or {})==(end.get('usage')or {}),'Journal/response usage differs')
        require(all(start[k]==end[k]for k in('arm','split','stage','request_id')),'Generation metadata pairing differs')
        require(start['sdk_max_retries']==0,'Generation automatic retries were not disabled')
    require({s['request_id']for s in starts.values()}==set(range(1,len(starts)+1)),
            'Generation physical request IDs are not contiguous')
    results=rows(run/'results.jsonl')
    require(len(results)==complete['results'],'Result snapshot count differs')
    by_result={};split_by_sid={}
    for row in results:
        key=row['sample_id'],row['arm'];require(key not in by_result,'Duplicate logical generation result')
        by_result[key]=row;split_by_sid[row['sample_id']]=row['split']
        physical=[ends[jid]for jid in row['job_ids']]
        require(row['physical_calls']==len(physical),'Logical generation call sum differs')
        require(row['request_ids']==[e['request_id']for e in physical],'Logical request identity list differs')
        require(row['prompt_tokens']==sum(tokens(e.get('usage'))['prompt_tokens']for e in physical),'Logical prompt token snapshot differs')
        require(row['completion_tokens']==sum(tokens(e.get('usage'))['completion_tokens']for e in physical),'Logical completion token snapshot differs')
        require(math.isclose(row['elapsed_seconds'],sum(e['seconds']for e in physical),rel_tol=1e-10,abs_tol=1e-7),
                'Logical request-seconds snapshot differs')
    require(sum(r['physical_calls']for r in results)==len(starts),'Logical and physical call sums differ')
    assigned=Counter(jid for r in results for jid in r['job_ids'])
    require(set(assigned)==set(ends)and all(n==1for n in assigned.values()),
            'Physical generation requests are not accounted exactly once by logical snapshots')
    group=defaultdict(list)
    for event in ends.values():group[(event['arm'],event['split'],event['stage'])].append(event)
    by_arm_split_stage=[dict(arm=a,split=s,stage=t,**aggregate(v))for(a,s,t),v in sorted(group.items())]
    gen=aggregate(list(ends.values()))
    for key in('physical_requests','prompt_tokens','completion_tokens','total_tokens','unknown_usage_requests'):
        require(sum(group[key]for group in by_arm_split_stage)==gen[key],'Generation grouped cost totals differ')
    gen.update(logical_outcomes=len(results),logical_by_arm_split=[dict(arm=a,split=s,count=n)
               for(a,s),n in sorted(Counter((r['arm'],r['split'])for r in results).items())],
               by_arm_split_stage=by_arm_split_stage,physical_retries=0,cross_arm_response_aliases=0,
               unknown_transport_requests=0,unresolved_physical_requests=0,
               logical_snapshot_cost_sums_match_physical_journal=True,
               request_wall_window_seconds=max(e['unix']for e in ends.values())-min(s['unix']for s in starts.values()))
    judge_records=rows(run/'judge_requests.jsonl')
    jstarts,jends=paired_journal(judge_records,'request_start','request_end','request_id')
    require(len(jstarts)==graded['physical_judge_requests']<=plan['max_judge_requests'],'Judge call cap or receipt mismatch')
    require(set(jstarts)==set(range(1,len(jstarts)+1)),'Judge physical IDs not contiguous')
    judge_by_split=defaultdict(list);retry_count=0;target_labels=set();retry_errors=Counter()
    for rid,start in jstarts.items():
        end=jends[rid];require(start['plan_sha256']==end['plan_sha256']==ph,'Foreign judge physical record')
        require(start['label']==end['label']and start['sdk_max_retries']==0,'Judge binding/automatic retry mismatch')
        require(sha(start['request_path'])==start['request_file_sha256'],'Judge request wire changed')
        retry=start.get('retry_of_request_id');retry_count+=retry is not None
        if retry is not None:
            require(retry in jstarts and retry<rid,'Invalid explicit judge retry parent')
            require(not jends[retry]['success']and jends[retry]['error_type']in plan['judge_retry_policy']['eligible_error_types'],
                    'Judge retry not authorized by frozen policy')
            require(start['payload_sha256']==jstarts[retry]['payload_sha256'],'Explicit retry changed judge payload')
            retry_errors[jends[retry]['error_type']]+=1
        target_label=start['label'].rsplit(':attempt',1)[0];target_labels.add(target_label)
        # Label format contains source IDs internally, never in public output.
        sid=target_label.split(':')[2];require(sid in split_by_sid,'Judge target absent from final generation')
        if end.get('success'):
            require(sha(end['response_path'])==end['response_sha256'],'Judge response wire changed')
            body=json.loads(Path(end['response_path']).read_bytes())
            require((body.get('usage')or {})==(end.get('usage')or {}),'Judge response/journal usage differs')
            if body.get('choices'):end['finish_reason']=body['choices'][0].get('finish_reason')
        judge_by_split[split_by_sid[sid]].append(end)
    judgments=rows(run/'judgments.jsonl')
    require(len(judgments)==graded['judgments']==len(results),'Final logical judgment snapshot differs')
    keys=set();answer_groups=defaultdict(list);known_failure_zeros=0;unresolved=0;sources=Counter()
    for row in judgments:
        key=row['sample_id'],row['arm'];require(key not in keys and key in by_result,'Invalid logical judgment target')
        keys.add(key)
        # Never access score or raw_result: only exact-answer identity is used
        # to count physical-target deduplication and is not exported.
        require(row['predicted_answer']==by_result[key]['predicted_answer'],'Judgment answer identity differs')
        require(row['split']==by_result[key]['split'],'Judgment split identity differs')
        known_failure_zeros+=bool(row['execution_failure']);unresolved+=bool(row['unresolved_judge'])
        sources[row['judgment_source']['kind']]+=1
        if not row['execution_failure']:
            answer_groups[(row['sample_id'],hashlib.sha256(row['predicted_answer'].encode()).hexdigest())].append(row)
    require(unresolved==0,'Unresolved final judgment metadata')
    unique_answer_targets=len(answer_groups);logical_success_records=len(judgments)-known_failure_zeros
    require(len(target_labels)<=unique_answer_targets,'More physical judge targets than successful answer groups')
    judge=aggregate(list(jends.values()))
    judge.update(logical_judgment_records=len(judgments),successful_generation_judgment_records=logical_success_records,
                 unique_successful_case_answer_targets=unique_answer_targets,
                 exact_case_answer_reuse_logical_records=logical_success_records-unique_answer_targets,
                 known_generation_failure_zero_records=known_failure_zeros,
                 newly_requested_unique_targets=len(target_labels),explicit_retry_physical_requests=retry_count,
                 explicit_retry_error_types=dict(retry_errors),automatic_sdk_retries=0,
                 failed_physical_requests=sum(not e.get('success')for e in jends.values()),
                 unknown_transport_outcome_or_billing_requests=sum(not e.get('success')and e.get('status_code')is None for e in jends.values()),
                 unresolved_physical_requests=0,unresolved_logical_judgments=unresolved,
                 judgment_source_metadata_counts=dict(sources),
                 by_split=[dict(split=s,**aggregate(v))for s,v in sorted(judge_by_split.items())],
                 request_wall_window_seconds=max(e['unix']for e in jends.values())-min(s['unix']for s in jstarts.values()))
    connectivity=ROOT/'research/results/T043/judge_connectivity.json';probe_binding=json.loads(connectivity.read_bytes())
    probe_report=Path(probe_binding['raw_report_path']);require(sha(probe_report)==probe_binding['sha256'],'Connectivity report changed')
    pstarts,pends=paired_journal(rows(probe_report.with_name('requests.jsonl')),'request_start','request_end','request_id')
    require(len(pstarts)==probe_binding['physical_requests']==2,'Expected exactly two separate connectivity probes')
    probe_events=[]
    for rid,start in pstarts.items():
        end=pends[rid];require(start['sdk_max_retries']==0and end['success'],'Connectivity probe did not settle successfully')
        probe_events.append(dict(usage=end.get('response',{}).get('usage')or {},seconds=end.get('seconds',0.),status_code=200))
    probes=aggregate(probe_events);probes.update(excluded_from_benchmark_judge_requests=True,physical_retries=0,purpose='Synthetic standing-evaluator connectivity/interface probes only')
    resources=resource_closure(run,plan,ph);baseline=protected_snapshot(plan)
    study=ROOT/'research/results/T043_T044/study_budget.json';budget=json.loads(study.read_bytes())
    require(gen['physical_requests']<=budget['generation_hard_cap'],'Combined pilot generation hard cap exceeded')
    require(resources['gpu_seconds_including_load_and_idle']<=budget['gpu_limit_seconds'],'Combined pilot GPU budget exceeded')
    source_files={'plan':plan_path,'freeze':freeze_path,'generation_completion':gen_path,'grading_completion':grade_path,
                  'generation_physical_journal':run/'generation_requests.jsonl','generation_logical_results_snapshot':run/'results.jsonl',
                  'judge_physical_journal':run/'judge_requests.jsonl','logical_judgments_snapshot':run/'judgments.jsonl',
                  'gpu_sessions':run/'gpu_sessions.jsonl','connectivity_public_binding':connectivity,
                  'connectivity_report':probe_report,'connectivity_physical_journal':probe_report.with_name('requests.jsonl'),
                  'study_budget':study,'audit_script':Path(__file__)}
    result=dict(schema='T043_final_physical_cost_and_release_v1',status='PASS',experiment='T043',
                audited_at_utc=datetime.now(timezone.utc).isoformat(),completion_receipts_both_present=True,
                no_partial_accuracy_read_or_computed=True,generation=gen,judge=judge,connectivity_probes=probes,
                benchmark_plus_connectivity_judge_physical_requests=judge['physical_requests']+probes['physical_requests'],
                benchmark_plus_connectivity_judge_known_tokens={k:judge[k]+probes[k]for k in('prompt_tokens','completion_tokens','total_tokens')},
                owned_resource_closure=resources,protected_baseline_snapshot=baseline,
                frozen_caps=dict(T043_generation_physical=plan['max_generation_requests'],T043_judge_physical=plan['max_judge_requests'],
                                 combined_pilot_generation_physical=budget['generation_hard_cap'],combined_pilot_gpu_seconds=budget['gpu_limit_seconds']),
                accounting_limits=dict(dollar_cost=None,complete_CPU_wall_and_development_accounting=False,
                    usage_totals_are_lower_bounds_when_unknown_requests_exist=True,
                    explanation='Known provider token usage and recorded local GPU occupancy are audited. Monetary billing, CPU parsing/rendering/tokenization, agent/development labor, and unreported usage on failed requests are not fully priced or timed. Parallel judge request-seconds are not wall time.'),
                source_hashes={role:dict(sha256=sha(path),bytes=path.stat().st_size)for role,path in source_files.items()},
                recompute_command='/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t043_cost_audit --output /tmp/T043_cost_and_release_replay.json',
                audit_CPU_wall_seconds=round(time.monotonic()-began,6),audit_generation_calls=0,audit_judge_calls=0,
                private_question_answer_image_wire_text_included=False)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    require(not output.exists(),'Refuse to replace an existing final cost audit; use a new replay output')
    output.write_bytes(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,default=PLAN)
    parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args()
    result=audit(args.plan,args.output)
    print(json.dumps(dict(status=result['status'],generation_physical_requests=result['generation']['physical_requests'],
                         judge_physical_requests=result['judge']['physical_requests'],connectivity_probes=2,
                         gpu_seconds=result['owned_resource_closure']['gpu_seconds_including_load_and_idle'],
                         all_owned_resources_released=True),sort_keys=True))


if __name__=='__main__':main()
