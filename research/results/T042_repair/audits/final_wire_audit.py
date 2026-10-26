import base64, collections, hashlib, json, re, sys, time
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, '/home/yzx/doct/mpdoc-lab')
from src.t042_repair import runner, runtime
from src.t042.mechanism import parse_page, _load_complete_json
from src.t021_revision.response import extract_final

OUT = Path('/home/yzx/doct/mpdoc-lab/research/results/T042_repair')
def digest(b): return hashlib.sha256(b).hexdigest()
def file_hash(p): return digest(Path(p).read_bytes())
def canonical(obj): return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
def read_snapshot(name):
    body = (OUT/name).read_bytes()
    if body and not body.endswith(b'\n'): raise RuntimeError('Concurrent partial JSONL snapshot; retry later')
    return body, [json.loads(x) for x in body.splitlines() if x.strip()]

plan_bytes = (OUT/'plan.json').read_bytes(); plan = json.loads(plan_bytes); ph = digest(plan_bytes)
freeze = json.loads((OUT/'freeze.json').read_bytes())
if not (OUT/'generation_complete.json').exists():
    print(json.dumps({'status':'WAITING','reason':'generation_complete receipt absent'})); sys.exit(10)
completion_bytes=(OUT/'generation_complete.json').read_bytes(); completion=json.loads(completion_bytes)
cases_bytes, cases = read_snapshot('cases.jsonl')
result_bytes, result_rows = read_snapshot('results.jsonl')
selected = cases
result_map = {(r['sample_id'],r['arm']):r for r in result_rows}
expected = {(c['sample_id'],arm) for c in selected for arm in ('A','B','C')}
if not expected <= result_map.keys():
    print(json.dumps({'status':'WAITING','missing_results':sorted(expected-result_map.keys())})); sys.exit(10)
journal_bytes, journal = read_snapshot('generation_requests.jsonl')
by_job = collections.defaultdict(list)
for r in journal: by_job[r['job_id']].append(r)
checks=[]; job_reviews=[]; case_reviews=[]
def need(name, condition):
    checks.append({'check':name,'pass':bool(condition)})
    if not condition: raise AssertionError(name)
need('plan_matches_freeze', freeze['plan_sha256']==ph)
need('completed_18_cases_54_results',len(cases)==18 and len(result_rows)==len(result_map)==54 and set(result_map)==expected)
need('completion_receipt_matches_results_and_plan', completion['plan_sha256']==ph and completion['results_sha256']==digest(result_bytes) and completion['results']==54 and completion['physical_requests']==completion['expected_physical_requests']==204 and completion['unresolved']==0)
need('new_freeze_source_table_matches_plan',freeze['source_sha256']==plan['source_sha256'])
need('cases_match_plan', digest(cases_bytes)==plan['cases_sha256'])
session_bytes, sessions = read_snapshot('gpu_sessions.jsonl')
active = [s for s in sessions if s['event']=='start'][-1]
pid = active['identity']['pid']
current_identity = runtime.process_identity(pid)
prior_path=OUT/'interface_wire_review.json'
prior_bytes=prior_path.read_bytes(); prior=json.loads(prior_bytes)
need('prior_live_process_audit_immutable',digest(prior_bytes)=='d7f508be259761da97709e5275512484e73f27af5872ac2fa42214348cc5f26d')
actual_command=prior['service_snapshot']['command']
need('actual_process_command_evidence_matches_session',actual_command==active['command'] and prior['plan_sha256']==ph and all(prior['service_snapshot']['identity'][k]==active['identity'][k] for k in ('pid','start_ticks','pgid','session_id')))
need('actual_process_cache_zero',actual_command[actual_command.index('--mm-processor-cache-gb')+1]=='0')
need('actual_process_image_limit_thirty',json.loads(actual_command[actual_command.index('--limit-mm-per-prompt')+1])=={'image':30})
ended_sessions=[s for s in sessions if s['event']=='end']
need('service_session_closed_and_released',len(ended_sessions)==len([s for s in sessions if s['event']=='start'])==1 and ended_sessions[0]['process_released'] and not ended_sessions[0]['port_still_listening'] and not ended_sessions[0]['remaining_group_members'] and ended_sessions[0]['error_type'] is None)
need('original_service_pid_no_longer_live',current_identity is None or current_identity['start_ticks']!=active['identity']['start_ticks'] or current_identity['state'] in ('Z','X'))
log_bytes = (OUT/'server_1.log').read_bytes()
need('server_config_log_cache_zero', b"'mm_processor_cache_gb': 0.0" in log_bytes)
all_ends = [r for r in journal if r['event']=='end']
need('complete_204_settled_start_end_pairs',len(all_ends)==len(by_job)==204 and len(journal)==408)
need('all_204_http200_no_http500',all(r.get('status_code')==200 and r.get('unknown_transport') is False for r in all_ends))
need('no_http500_in_server_log_snapshot', b'500 Internal Server Error' not in log_bytes)
need('all_new_wire_paths_inside_repair_root', all(Path(r[k]).resolve().is_relative_to(runner.ART.resolve()) for r in journal for k in ('request_path','response_path') if k in r))
response_ids = set()
old_plan_path=Path(plan['original_plan_path']); old_plan=json.loads(old_plan_path.read_bytes())
need('old_plan_binding',file_hash(old_plan_path)==plan['original_plan_sha256'])
need('fixed_prefix_18_unchanged', cases==runner.rows(old_plan['cases_path'])[:18])
baseline_path=Path('/home/yzx/doct/mpdoc-lab/research/results/T042/data_baseline_protection.json')
baseline=json.loads(baseline_path.read_bytes())
need('original_baseline_contract_unchanged',file_hash(baseline['contract_path'])==baseline['contract_sha256'])
need('baseline_asset_count_22',baseline['verified_assets']==len(baseline['assets'])==22)
for asset in baseline['assets']:
    need('protected_baseline_asset:'+asset['path'],file_hash(asset['path'])==asset['sha256'] and Path(asset['path']).stat().st_size==asset['bytes'])
old_gpu=runner.rows(Path('/home/yzx/doct/mpdoc-lab/research/results/T042/gpu_sessions.jsonl'))
old_seconds=sum(r['seconds'] for r in old_gpu if r['event']=='end')
new_seconds=sum(r['seconds'] for r in ended_sessions)
need('combined_gpu_usage_within_original_limit',old_seconds+new_seconds<=old_plan['gpu_limit_seconds']==14400 and new_seconds<=plan['gpu_limit_seconds'])
need('deadline_retained_and_respected',plan['deadline_unix']==old_plan['deadline_unix'] and ended_sessions[0]['unix']<=plan['deadline_unix'])
need('combined_generation_requests_within_original_limit',plan['original_generation_requests']+len(all_ends)==421<=old_plan['max_generation_requests']==632)


for source, expected_sha in plan['source_sha256'].items():
    need('frozen_source_unchanged:'+source, file_hash(source)==expected_sha)

for c in selected:
    sid=c['sample_id']; pages=c['pages_for_qa']
    need(sid+':model_input_keys_only_doc_question', set(c['input'])=={'doc_id','question'})
    old_bytes=Path(c['source_qa_payload_path']).read_bytes(); old=json.loads(old_bytes)
    need(sid+':original_payload_hash', digest(old_bytes)==c['source_qa_payload_sha256'])
    orig_images=[p for p in old['messages'][0]['content'] if p['type']=='image_url']
    image_hashes=[]
    for im, part in zip(c['images'],orig_images):
        hb=digest(base64.b64decode(part['image_url']['url'].split(',',1)[1],validate=True))
        need(sid+':image_hash:'+str(im['page']), hb==im['sha256']==file_hash(im['path']))
        image_hashes.append(hb)
    need(sid+':image_order', [i['page'] for i in c['images']]==pages and len(orig_images)==len(pages))
    summary={'sample_id':sid,'split':c['split'],'original_pages':pages,'arms':{}}
    for arm in ('A','B','C'):
        result=result_map[sid,arm]
        need(sid+'/'+arm+':result_plan', result['plan_sha256']==ph)
        page_notes=[]; selected_ends=[]; page_statuses=[]
        jobs=[(f'{sid}/{arm}/page_{p}','page',p) for p in pages] if arm!='A' else []
        jobs += [(f'{sid}/{arm}/final','final',None)]
        for jid,stage,page in jobs:
            records=by_job[jid]
            need(jid+':unique_start_then_end',len(records)==2 and [r['event'] for r in records]==['start','end'])
            start,end=records
            need(jid+':identity_binding',all(r['plan_sha256']==ph and r['sample_id']==sid and r['arm']==arm and r['split']==c['split'] and r['stage']==stage and r['page']==page for r in records))
            need(jid+':transport_settled',end['unknown_transport'] is False)
            req_bytes=Path(start['request_path']).read_bytes(); payload=json.loads(req_bytes)
            raw=Path(end['response_path']).read_bytes()
            response_object = json.loads(raw)
            need(jid+':fresh_service_request_times', start['unix']>=active['unix'] and end['unix']>=start['unix'] and response_object['created']>=int(active['unix']))
            need(jid+':fresh_unique_response_id', response_object['id'] not in response_ids)
            response_ids.add(response_object['id'])
            old_raw_path = Path('/home/yzx/doct/artifacts/T042/wire')/jid/'response.bin'
            need(jid+':new_response_not_old_raw_copy', old_raw_path.exists() and response_object['id']!=json.loads(old_raw_path.read_bytes()).get('id') and digest(raw)!=file_hash(old_raw_path))
            need(jid+':new_artifacts_created_after_dispatch', Path(start['request_path']).stat().st_mtime>=active['unix'] and Path(end['response_path']).stat().st_mtime>=start['unix'])
            need(jid+':request_binding',digest(req_bytes)==start['request_sha256']==end['request_sha256'])
            need(jid+':response_binding',digest(raw)==end['response_sha256'])
            need(jid+':no_sdk_retries',start['sdk_max_retries']==0)
            text,finish,usage,ok=runner.response_text(raw,end['status_code'])
            need(jid+':response_metadata_replay',finish==end['finish_reason'] and usage==end['usage'] and ok==end['response_valid'])
            need(jid+':usage_within_requested_budget',isinstance(usage.get('prompt_tokens'),int) and isinstance(usage.get('completion_tokens'),int) and usage['prompt_tokens']>=0 and 0<=usage['completion_tokens']<=payload['max_tokens'] and usage.get('total_tokens')==usage['prompt_tokens']+usage['completion_tokens'])
            need(jid+':decode',payload['temperature']==.1 and payload['top_p']==.001 and payload['chat_template_kwargs']=={'enable_thinking':False} and payload['repetition_penalty']==old['repetition_penalty'])
            if stage=='page':
                im=next(i for i in c['images'] if i['page']==page)
                need(jid+':page_budget',payload['max_tokens']==2048 and payload['seed']==42001)
                need(jid+':exact_page_payload',req_bytes==canonical(runner.page_payload(c,arm,im)))
                content=payload['messages'][0]['content']
                need(jid+':single_physical_image',len(content)==2 and content[1]['type']=='image_url' and digest(base64.b64decode(content[1]['image_url']['url'].split(',',1)[1],validate=True))==im['sha256'])
                need(jid+':page_identifier',f"\nPhysical PDF page: {page}\nQuestion: {c['input']['question']}" in content[0]['text'])
                parsed=parse_page(arm,text,page,finish if ok else None)
                if not parsed['keep_image']:
                    need(jid+':only_certified_ir_drops',arm=='C' and ok and finish=='stop' and parsed['parse_status']=='valid_json' and parsed['relevance']=='IR')
                if arm=='C' and parsed['parse_status']=='valid_json':
                    complete = _load_complete_json(text)
                    need(jid+':all_raw_clues_kept_in_notes', json.loads(parsed['notes'].split('\n',1)[1])==complete['clues'])
                if arm=='B':
                    need(jid+':B_keeps_original_image', parsed['keep_image'])
                parsed.update(page=page,response_valid=ok,source_job_id=jid)
                page_notes.append(parsed)
                page_statuses.append({'page':page,'parse_status':parsed['parse_status'],'relevance':parsed['relevance'],'keep_image':parsed['keep_image'],'status_code':end['status_code'],'finish_reason':finish})
            else:
                need(jid+':final_budget',payload['max_tokens']==16384 and payload['seed']==c['seed'])
                need(jid+':exact_final_payload_replay',req_bytes==canonical(runner.final_payload(c,arm,page_notes)))
                need(jid+':final_response_result_binding',end['response_path']==result['final_response_path'] and end['response_sha256']==result['final_response_sha256'])
                extraction=extract_final(text,finish_reason=finish)
                need(jid+':unchanged_parser_replay',extraction==result['final_extraction'] and result['finish_reason']==finish)
                success=ok and extraction['status']=='success'
                need(jid+':final_execution_status_replay',result['execution_status']==('success' if success else 'failed') and result['predicted_answer']==(extraction['answer'] if success else ''))
                if arm=='A':
                    need(jid+':A_original_wire_byte_identical',req_bytes==old_bytes)
                    kept=pages
                else:
                    saved=json.loads((OUT/'notes'/f'{sid}_{arm}.json').read_bytes())
                    need(jid+':all_page_notes_raw_replay',saved==page_notes and [n['page'] for n in saved]==pages)
                    kept=[n['page'] for n in saved if n['keep_image']]
                    content=payload['messages'][0]['content']
                    need(jid+':all_notes_present_in_final',all(n['notes'] in content[1]['text'] for n in saved))
                    attached=[p for p in content if p['type']=='image_url']
                    attached_hashes=[digest(base64.b64decode(p['image_url']['url'].split(',',1)[1],validate=True)) for p in attached]
                    need(jid+':filtered_images_preserve_mapping',attached_hashes==[im['sha256'] for im,n in zip(c['images'],saved) if n['keep_image']])
                    labels=[p['text'] for p in content[2:] if p['type']=='text']
                    need(jid+':physical_image_labels',labels==[f'Physical PDF page {p}.' for p in kept])
                    declared=re.findall(r'<retrieved_pages>(.*?)</retrieved_pages>',content[0]['text'],flags=re.S)
                    need(jid+':retrieved_pages_match_images',len(declared)==1 and [int(x.strip()) for x in declared[0].split(',') if x.strip()]==kept)
                    for tag in ('question','document_summary'):
                        need(jid+':original_'+tag+'_unchanged',re.findall('<'+tag+'>(.*?)</'+tag+'>',content[0]['text'],flags=re.S)==re.findall('<'+tag+'>(.*?)</'+tag+'>',old['messages'][0]['content'][0]['text'],flags=re.S))
                need(jid+':retained_pages_result_binding',result['retained_image_pages']==kept)
            selected_ends.append(end)
            job_reviews.append({'job_id':jid,'status_code':end['status_code'],'finish_reason':finish,'request_sha256':digest(req_bytes),'response_sha256':digest(raw),'request_path':start['request_path'],'response_path':end['response_path']})
        need(sid+'/'+arm+':physical_calls',result['physical_calls']==len(jobs))
        need(sid+'/'+arm+':case_result_binding',result['selected_pages']==pages and result['pdf_sha256']==c['pdf_sha256'])
        need(sid+'/'+arm+':unknown_usage_replay',result['unknown_usage_calls']==sum(not e['usage'] for e in selected_ends))
        need(sid+'/'+arm+':elapsed_seconds_replay',abs(result['elapsed_seconds']-sum(e['seconds'] for e in selected_ends))<1e-6)
        need(sid+'/'+arm+':usage_replay',result['prompt_tokens']==sum(e['usage'].get('prompt_tokens',0) for e in selected_ends) and result['completion_tokens']==sum(e['usage'].get('completion_tokens',0) for e in selected_ends))
        summary['arms'][arm]={'physical_calls':len(jobs),'execution_status':result['execution_status'],'retained_image_pages':result['retained_image_pages'],'page_statuses':page_statuses}
    case_reviews.append(summary)

need('every_journal_job_audited_exactly_once',len(job_reviews)==204 and {r['job_id'] for r in job_reviews}==set(by_job))
need('C_screening_actually_omitted_images',any(len(c['arms']['C']['retained_image_pages'])<len(c['original_pages']) for c in case_reviews))
review={'schema':'T042_repair_final_wire_review_v1','status':'PASS_COMPLETE','as_of_utc':datetime.now(timezone.utc).isoformat(),'scope':'All 18 frozen cases (2 interface and 16 formal), all three arms, all 54 final results including failed extraction, and all 204 physical requests after immutable generation_complete receipt. Technical execution/provenance only; no correctness assessment.','source_freeze_commit':'2ee61e3e','plan_sha256':ph,'ground_truth_read':False,'analysis_cases_read':False,'new_model_calls':0,'new_judge_calls':0,'snapshot':{'results_sha256':digest(result_bytes),'results_bytes':len(result_bytes),'results_rows':len(result_rows),'journal_sha256':digest(journal_bytes),'journal_bytes':len(journal_bytes),'journal_rows':len(journal),'scope_results':len(expected),'scope_physical_requests':len(job_reviews),'scope_cases':len(selected)},'check_count':len(checks),'anomalies':[],'checks':checks,'cases':case_reviews,'jobs':job_reviews,'completion_receipt':{'path':str(OUT/'generation_complete.json'),'sha256':digest(completion_bytes),'contents':completion},'baseline_protection':{'receipt_path':str(baseline_path),'receipt_sha256':file_hash(baseline_path),'contract_sha256':baseline['contract_sha256'],'verified_assets':22,'content_access':'Opaque byte hashing only; no label or score contents parsed.'},'execution_summary':{'final_status_counts':dict(collections.Counter(r['execution_status'] for r in result_rows)),'failed_results':[{'sample_id':r['sample_id'],'arm':r['arm'],'finish_reason':r['finish_reason'],'extraction_reason':r['final_extraction']['reason']} for r in result_rows if r['execution_status']!='success'],'C_images_retained':sum(len(c['arms']['C']['retained_image_pages']) for c in case_reviews),'C_images_dropped':sum(len(c['original_pages'])-len(c['arms']['C']['retained_image_pages']) for c in case_reviews),'C_page_parse_status':dict(collections.Counter(p['parse_status'] for c in case_reviews for p in c['arms']['C']['page_statuses'])),'C_relevance':dict(collections.Counter(str(p['relevance']) for c in case_reviews for p in c['arms']['C']['page_statuses'])),'total_prompt_tokens':sum(e['usage']['prompt_tokens'] for e in all_ends),'total_completion_tokens':sum(e['usage']['completion_tokens'] for e in all_ends),'old_gpu_seconds':old_seconds,'new_gpu_seconds':new_seconds,'combined_gpu_seconds':old_seconds+new_seconds},'service_snapshot':{'prior_actual_process_audit_path':str(prior_path),'prior_actual_process_audit_sha256':digest(prior_bytes),'command_evidence':'Actual /proc command captured during interface audit; service now released. Cross-checked against durable GPU session command and startup config log.','pid':pid,'identity':current_identity,'command':actual_command,'gpu_sessions_sha256':digest(session_bytes),'server_log_sha256':digest(log_bytes),'journal_completed_requests':len(all_ends),'journal_http_status_counts':dict(collections.Counter(str(r.get('status_code')) for r in all_ends)),'journal_pending_job_ids':sorted(set(by_job)-{r['job_id'] for r in all_ends}),'new_unique_response_ids':len(response_ids)},'script_path':str(Path(__file__).resolve()),'script_sha256':file_hash(__file__),'limitations':['This review establishes payload, mapping, parser and journal consistency only; it does not establish factual correctness, answerability quality, source validity of generated clues or method benefit.','Generation is complete and all generation jobs are settled. No judge output or analysis labels were read; judging is outside this audit.','The service has exited. Actual command provenance is anchored to the prior live /proc audit, the matching durable session identity/command, and server config log; release is checked from the settled GPU session and current process identity. Fresh response IDs, timing and repair-only paths establish provenance, not correctness.']}
runner.save(OUT/'final_wire_review.json',review)
print(json.dumps({k:review[k] for k in ('status','snapshot','check_count')},ensure_ascii=False))
