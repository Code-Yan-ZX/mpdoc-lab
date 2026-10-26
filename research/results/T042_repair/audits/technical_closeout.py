"""Audit incomplete judging without computing any answer-accuracy statistic."""
import datetime
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/home/yzx/doct/mpdoc-lab')
OUT = ROOT / 'research/results/T042_repair'
OLD = ROOT / 'research/results/T042'
ART = Path('/home/yzx/doct/artifacts/T042_repair')
ARMS = ('A', 'B', 'C')
TOKEN_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')
CHECKS = []


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Truncated JSONL: {path}')
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def check(name, value):
    CHECKS.append(dict(name=name, passed=bool(value)))
    if not value:
        raise AssertionError(name)


def usage_summary(usages):
    usages = list(usages)
    unknown = sum(not isinstance(u, dict) or not all(type(u.get(k)) in (int, float)
                  and math.isfinite(u[k]) and u[k] >= 0 for k in TOKEN_KEYS) for u in usages)
    lower = {key: sum(u[key] for u in usages if isinstance(u, dict) and type(u.get(key)) in (int,float)
                     and math.isfinite(u[key]) and u[key] >= 0) for key in TOKEN_KEYS}
    return dict(requests=len(usages), unknown_usage_requests=unknown, usage_complete=unknown == 0,
                token_sums=lower if not unknown else None, known_token_sums_lower_bound=lower)


def generation_audit(output, plan_hash, expected_count, isolated=False):
    events = rows(output/'generation_requests.jsonl')
    starts = {r['job_id']: r for r in events if r['event'] == 'start'}
    ends = {r['job_id']: r for r in events if r['event'] == 'end'}
    check(str(output)+':generation count/pairing', len(events) == 2*expected_count
          and len(starts) == len(ends) == expected_count and starts.keys() == ends.keys())
    by_arm, by_stage, values = defaultdict(list), defaultdict(list), []
    seconds_by_arm, final_images, page_images = defaultdict(float), Counter(), Counter()
    for jid, start in starts.items():
        end = ends[jid]
        check(str(output)+':'+jid+':event identity', all(start[k] == end[k] for k in
              ('arm','sample_id','split','stage','page','plan_sha256','request_sha256'))
              and start['plan_sha256'] == plan_hash)
        check(str(output)+':'+jid+':zero retry/known response',start['sdk_max_retries'] == 0 and end['unknown_transport'] is False)
        check(str(output)+':'+jid+':request hash',sha(start['request_path']) == start['request_sha256'])
        check(str(output)+':'+jid+':response hash',sha(end['response_path']) == end['response_sha256'])
        if isolated:
            check(jid+':repair wire isolation','/T042_repair/' in start['request_path'] and '/T042_repair/' in end['response_path'])
            payload=json.loads(Path(start['request_path']).read_bytes())
            image_count=sum(part.get('type')=='image_url' for message in payload['messages']
                            if isinstance(message.get('content'),list) for part in message['content'])
            if start['stage']=='final':
                final_images[start['arm']]+=image_count
            else:
                check(jid+':one page image per extra reading call',image_count==1)
                page_images[start['arm']]+=image_count
        try:
            body = json.loads(Path(end['response_path']).read_bytes())
        except (ValueError, UnicodeError):
            body = {}
        check(str(output)+':'+jid+':raw usage',end['usage'] == (body.get('usage') or {}) if end['status_code'] == 200 else end['usage'] == {})
        values.append(end['usage']);by_arm[end['arm']].append(end['usage']);by_stage[end['stage']].append(end['usage'])
        seconds_by_arm[end['arm']]+=end['seconds']
    return starts, ends, dict(physical_requests=expected_count, usage=usage_summary(values),
        by_arm={k:dict(**usage_summary(v),summed_request_seconds=seconds_by_arm[k],
                       final_image_count=final_images[k] if isolated else None,
                       extra_reading_image_count=page_images[k] if isolated else None)
                for k,v in sorted(by_arm.items())},
        by_stage={k:usage_summary(v) for k,v in sorted(by_stage.items())},
        status_code_counts=dict(Counter(str(r['status_code']) for r in ends.values())),
        summed_request_seconds=sum(r['seconds'] for r in ends.values()),
        journal_sha256=sha(output/'generation_requests.jsonl'))


def gpu_audit(output, plan_hash):
    events=rows(output/'gpu_sessions.jsonl')
    starts={r['session_id']:r for r in events if r['event']=='start'}
    ends={r['session_id']:r for r in events if r['event']=='end'}
    check(str(output)+':GPU session pairing',len(events)==2*len(starts) and starts.keys()==ends.keys())
    for sid,end in ends.items():
        check(str(output)+f':GPU {sid}:released',end['plan_sha256']==starts[sid]['plan_sha256']==plan_hash
              and end['process_released'] is True and end['port_still_listening'] is False
              and end['remaining_group_members']==[])
    return dict(seconds=sum(r['seconds'] for r in ends.values()),released=True,
                sessions=len(starts),journal_sha256=sha(output/'gpu_sessions.jsonl'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--output',type=Path,help='Write a new receipt; refuses to overwrite an existing file.')
    mode.add_argument('--check-only',action='store_true',help='Read-only verification and stdout summary (also the default).')
    args=parser.parse_args()
    plan=json.loads((OUT/'plan.json').read_text());ph=sha(OUT/'plan.json')
    check('expected repair plan',ph=='35dfd0d8bb2a2cfb490098726cb298815dfedd82bc38a81652f49e84b3a18e68')
    check('separate frozen receipt',json.loads((OUT/'freeze.json').read_text())['plan_sha256']==ph)
    for source,expected in plan['source_sha256'].items():check('frozen source:'+source,sha(source)==expected)
    old_plan=json.loads(Path(plan['original_plan_path']).read_text());old_ph=sha(plan['original_plan_path'])
    check('original plan binding',old_ph==plan['original_plan_sha256'])
    public=rows(plan['cases_path']);cases=rows(plan['analysis_cases_path'])
    check('public exact original prefix',public==rows(old_plan['cases_path'])[:18])
    check('analysis exact original prefix',cases==rows(old_plan['analysis_cases_path'])[:18])
    check('18 distinct cases/PDFs',len(cases)==len({c['sample_id'] for c in cases})==len({c['pdf_sha256'] for c in cases})==18)
    check('16 formal 2 interface',Counter(c['split'] for c in cases)==dict(formal=16,interface=2))
    case_map={c['sample_id']:c for c in cases}
    result_rows=rows(OUT/'results.jsonl');results={(r['sample_id'],r['arm']):r for r in result_rows}
    expected={(c['sample_id'],arm) for c in cases for arm in ARMS}
    check('all 54 generations retained',len(result_rows)==54 and results.keys()==expected)
    complete=json.loads((OUT/'generation_complete.json').read_text())
    check('complete generation receipt',complete['plan_sha256']==ph and complete['results']==54
          and complete['physical_requests']==204 and complete['unresolved']==0
          and complete['results_sha256']==sha(OUT/'results.jsonl'))
    starts,ends,new_cost=generation_audit(OUT,ph,204,True)
    planned_jobs={f"{c['sample_id']}/{arm}/final" for c in public for arm in ARMS}
    planned_jobs|={f"{c['sample_id']}/{arm}/page_{im['page']}" for c in public for arm in ('B','C') for im in c['images']}
    check('all planned requests exactly once',set(starts)==planned_jobs)
    failure_by_arm={};finish_by_arm={}
    for arm in ARMS:
        arm_rows=[r for r in result_rows if r['arm']==arm]
        failure_by_arm[arm]=dict(total=len(arm_rows),formal=sum(r['split']=='formal' for r in arm_rows),
            interface=sum(r['split']=='interface' for r in arm_rows),
            execution_failures=sum(r['execution_status']=='failed' for r in arm_rows),
            failure_ids=[r['sample_id'] for r in arm_rows if r['execution_status']=='failed'])
        finish_by_arm[arm]=dict(Counter(str(r['finish_reason']) for r in arm_rows))
    for key,result in results.items():
        final=ends[f'{key[0]}/{key[1]}/final'];owned=[r for r in ends.values() if (r['sample_id'],r['arm'])==key]
        check(f'{key}:result binding',result['plan_sha256']==ph and result['split']==case_map[key[0]]['split']
              and result['pdf_sha256']==case_map[key[0]]['pdf_sha256']
              and result['final_response_path']==final['response_path'] and result['final_response_sha256']==final['response_sha256'])
        check(f'{key}:physical cost',result['physical_calls']==len(owned)
              and result['prompt_tokens']==sum(r['usage'].get('prompt_tokens',0) for r in owned)
              and result['completion_tokens']==sum(r['usage'].get('completion_tokens',0) for r in owned)
              and result['unknown_usage_calls']==sum(not r['usage'] for r in owned)
              and math.isclose(result['elapsed_seconds'],sum(r['seconds'] for r in owned),abs_tol=1e-7))
    for arm in ARMS:
        check(f'{arm}:final image exposure agrees with results',new_cost['by_arm'][arm]['final_image_count']==sum(len(r['retained_image_pages']) for r in result_rows if r['arm']==arm))
    mechanism={}
    for split in ('formal','interface'):
        mechanism[split]={}
        selected=[c for c in public if c['split']==split]
        for arm in ('B','C'):
            all_notes=[]
            for case in selected:
                sid=case['sample_id'];notes=json.loads((OUT/'notes'/f'{sid}_{arm}.json').read_text())
                check(f'{sid}/{arm}:all original page note entries', [n['page'] for n in notes]==case['pages_for_qa'])
                result=results[sid,arm]
                check(f'{sid}/{arm}:retained-image mapping',[n['page'] for n in notes if n['keep_image']]==result['retained_image_pages'])
                final_payload=json.loads(Path(starts[f'{sid}/{arm}/final']['request_path']).read_bytes())
                texts=[part['text'] for message in final_payload['messages'] if isinstance(message.get('content'),list)
                       for part in message['content'] if part.get('type')=='text']
                check(f'{sid}/{arm}:all notes forwarded including omitted-image pages',all(any(n['notes'] in text for text in texts) for n in notes))
                all_notes.extend(notes)
            mechanism[split][arm]=dict(cases=len(selected),page_calls=len(all_notes),
                retained_images=sum(n['keep_image'] for n in all_notes),omitted_images=sum(not n['keep_image'] for n in all_notes),
                parse_status_counts=dict(Counter(n['parse_status'] for n in all_notes)),
                relevance_counts=dict(Counter(str(n['relevance']) for n in all_notes)),
                invalid_response_pages=sum(n['response_valid'] is not True for n in all_notes),
                note_characters=sum(len(n['notes']) for n in all_notes))
    # Verify already-materialized labels without summing or interpreting correctness.
    judge_events=rows(OUT/'judge_requests.jsonl')
    js={r['request_id']:r for r in judge_events if r['event']=='request_start'}
    je={r['request_id']:r for r in judge_events if r['event']=='request_end'}
    check('six judge start/end pairs',len(judge_events)==12 and set(js)==set(je)==set(range(1,7)))
    successes=[r for r in je.values() if r.get('success') is True]
    unknown=[r for r in je.values() if r.get('success') is False]
    check('five successful one unknown judge outcome',len(successes)==5 and len(unknown)==1)
    check('unknown judge is recorded APIConnectionError',unknown[0]['request_id']==6
          and unknown[0]['error_type']=='APIConnectionError' and unknown[0].get('status_code') is None)
    by_label={r['label']:(r,je[r['request_id']]) for r in js.values()}
    check('six distinct physical labels',len(by_label)==6)
    for rid,start in js.items():
        end=je[rid]
        check(f'judge {rid}:physical identity',start['label']==end['label'] and start['label'].startswith('T042_repair:'+ph+':'))
        check(f'judge {rid}:payload integrity',digest(start['payload'])==start['payload_sha256'])
        check(f'judge {rid}:unchanged config/no retry',start['sdk_max_retries']==0
              and all(start['payload'].get(k)==v for k,v in dict(model='gpt-6-luna',temperature=0,max_tokens=512).items()))
    label_rows=rows(OUT/'judgments.jsonl');labels={(r['sample_id'],r['arm']):r for r in label_rows}
    check('eight unique materialized logical labels',len(label_rows)==len(labels)==8 and set(labels)<=expected)
    settled=[r for r in label_rows if r.get('unresolved_judge') is False]
    unresolved=[r for r in label_rows if r.get('unresolved_judge') is True]
    check('seven settled one unresolved logical label',len(settled)==7 and len(unresolved)==1)
    check('unresolved exact case and null score',unresolved[0]['sample_id']=='mmlb-0185'
          and unresolved[0]['arm']=='B' and unresolved[0]['score'] is None)
    check('two known execution zero overlays',sum(r['execution_failure'] is True for r in settled)==2)
    for key,label in labels.items():
        result=results[key];case=case_map[key[0]]
        check(f'{key}:label fingerprint',label['plan_sha256']==ph and label['predicted_answer']==result['predicted_answer']
              and label['generation_fingerprint']==digest(dict(result=result,analysis_input=case['analysis_input'])))
        check(f'{key}:standing label contract',label['judge_model']=='gpt-6-luna' and label['judge_max_tokens']==512
              and label['judge_temperature']==0 and label['add_notanswerable'] is True
              and label['automatic_retry'] is False and label['evaluator_sha256']==sha(ROOT/'evaluation/evaluate_responses.py'))
        if label['execution_failure']:
            check(f'{key}:known execution zero binding',result['execution_status']=='failed' and label['score']==0 and label['raw_result'] is None)
            continue
        identity=f"T042_repair:{ph}:{key[0]}:{digest(dict(prediction=result['predicted_answer']))}"
        check(f'{key}:physical label binding',identity in by_label)
        _,end=by_label[identity]
        if label['unresolved_judge']:
            check(f'{key}:unknown preserved',end['success'] is False and label['score'] is None)
        else:
            # This compares recorded evidence only; it never creates/revises a score.
            text=end['response']['choices'][0]['message']['content'].strip()
            check(f'{key}:existing label raw evidence',end['success'] is True
                  and label['raw_result']['explanation']==text
                  and label['score']==label['raw_result']['score']==json.loads(text)['binary_correctness'])
    unmaterialized=sorted(expected-set(labels))
    check('46 logical judgments not materialized',len(unmaterialized)==46)
    check('analysis has not run',not (OUT/'analysis.json').exists() and not (OUT/'per_case_contributions.csv').exists())
    workflow=rows(OUT/'workflow_events.jsonl')
    check('workflow stopped in judging',any(r.get('stage')=='judging' and r.get('event')=='end' and r.get('returncode')!=0 for r in workflow)
          and not any(r.get('stage')=='analysis' for r in workflow))
    _,_,old_cost=generation_audit(OLD,old_ph,217)
    check('old outputs ungraded and isolated',rows(OLD/'judge_requests.jsonl')==[] and not (OLD/'analysis.json').exists())
    new_gpu=gpu_audit(OUT,ph);old_gpu=gpu_audit(OLD,old_ph)
    check('original GPU accounting unchanged',math.isclose(old_gpu['seconds'],plan['original_gpu_seconds'],abs_tol=1e-7))
    check('repair GPU within remaining budget',new_gpu['seconds']<=plan['gpu_limit_seconds'])
    total_gpu=old_gpu['seconds']+new_gpu['seconds']
    check('total GPU within four hours',total_gpu<=plan['total_gpu_limit_seconds']==14400)
    check('absolute deadline unchanged',plan['deadline_unix']==old_plan['deadline_unix']==1793036310.6747932)
    check('all repair dispatches before deadline',all(r['unix']<plan['deadline_unix'] for r in list(starts.values())+list(js.values())))
    judge_cost=usage_summary(end.get('response',{}).get('usage') for end in je.values())
    all_generation_usage=usage_summary([r.get('usage') for r in ends.values()]+[r.get('usage') for r in rows(OLD/'generation_requests.jsonl') if r['event']=='end'])
    statistical_fields=dict(accuracy=None,arm_correct_counts=None,answerable_accuracy=None,UNA_accuracy=None,
        paired_wins_losses=None,paired_net_difference=None,bootstrap_ci95=None,mcnemar_p=None,
        current_A_correct_harmed=None,normal_answer_improvement=None,execution_recovery_effect=None)
    receipt=dict(experiment='T042_repair',status='INCOMPLETE_JUDGING_NO_EFFECT_ESTIMATE',technical_audit_passed=True,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=ph,
        check_count=len(CHECKS),checks=CHECKS,
        generation=dict(logical_results=54,formal_cases=16,interface_cases=2,physical_requests=204,
                        execution_by_arm=failure_by_arm,finish_reason_by_arm=finish_by_arm),
        mechanism=mechanism,
        judging=dict(physical_request_starts=6,physical_request_ends=6,successful_responses=5,
            unknown_outcomes=1,unknown_request_id=6,error_type='APIConnectionError',http_status_code=None,
            logical_rows=8,settled_logical_rows=7,unresolved_logical_rows=1,
            unresolved_case_arm=['mmlb-0185','B'],unmaterialized_logical_rows=46,
            unmaterialized_case_arms=[list(k) for k in unmaterialized],automatic_retry=False),
        statistics=statistical_fields,
        statistical_scope='Complete-label gate was not passed. No partial or complete accuracy, paired effect, '
            'confidence interval or significance statistic was computed. Existing standing labels were checked '
            'against their recorded raw evidence only. Unknown judge outcomes and unmaterialized labels remain unknown, '
            'never zero; no claim about accuracy gain or harm is supported by this run.',
        cost=dict(repair_generation=new_cost,repair_judging=judge_cost,original_generation=old_cost,
            combined_generation_requests=421,combined_generation_usage=all_generation_usage,
            original_gpu=old_gpu,repair_gpu=new_gpu,total_gpu_seconds=total_gpu,total_gpu_hours=total_gpu/3600,
            gpu_limit_seconds=14400,remaining_gpu_seconds=14400-total_gpu,
            unknown_judge_usage_note='The APIConnectionError has no reported usage. Known token sums are a lower bound, not a zero-cost assumption.'),
        api_requests_by_this_audit=0,source_code_changes=False,accuracy_computed=False,
        audit_script_path=str(Path(__file__).resolve()),audit_script_sha256=sha(__file__),
        reproduce_command='cd /home/yzx/doct/mpdoc-lab && /home/yzx/doct/artifacts/envs/mpdoc/bin/python '
            'research/results/T042_repair/audits/technical_closeout.py --check-only',
        complete_statistics_script_path=str(ART/'independent_statistics_review.py'),
        complete_statistics_script_sha256=sha(ART/'independent_statistics_review.py'),
        artifact_sha256={name:sha(OUT/name) for name in ('plan.json','results.jsonl','judgments.jsonl',
            'generation_requests.jsonl','judge_requests.jsonl','gpu_sessions.jsonl','workflow_events.jsonl')})
    target=args.output
    serialized=json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if target is not None:
        with target.open('x') as handle:handle.write(serialized)
    print(json.dumps(dict(status=receipt['status'],technical_audit_passed=True,checks=len(CHECKS),
        generation=receipt['generation'],judging={k:v for k,v in receipt['judging'].items() if k!='unmaterialized_case_arms'},
        repair_generation_usage=new_cost['usage'],judge_usage=judge_cost,total_gpu_seconds=total_gpu,
        accuracy_computed=False,read_only=target is None,review_path=str(target) if target else None,
        review_sha256=sha(target) if target else None),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
