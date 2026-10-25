"""Recompute the registered T037 component stop; local reads only, no HTTP/model."""
import json
import time
from pathlib import Path
from src.t037.common import ART,OUT,ROOT,rows,save,sha,study
from src.t037.driver import source_hashes
from src.t037.scorer_probe import completed_probe
from src.t037.runtime import identity,session_totals,verify_prior_ledgers

probe=completed_probe(OUT)
receipt=json.loads((OUT/'scorer_probe.json').read_text())
state=json.loads((OUT/'driver_state.json').read_text())
server=json.loads((OUT/'server.json').read_text())
plan=json.loads((OUT/'preparation_v2_plan.json').read_text())
verify_prior_ledgers(OUT,plan['config'])
encoder,unknown_encoder=session_totals(OUT/'prep_gpu_sessions.jsonl')
services,unknown_services=session_totals(OUT/'service_sessions.jsonl')
counts={}
for key,path in [('summary',OUT/'summary_requests.jsonl'),('interface_navigation_and_qa',ART/'interface/requests.jsonl'),('formal_navigation_and_qa',ART/'confirm/requests.jsonl')]:
 counts[key]=sum(e.get('event')=='start' for e in rows(path))
judges=set(ART.rglob('judge_requests.jsonl'))|set(OUT.rglob('judge_requests.jsonl'))
counts['judge']=sum(e.get('event')=='start' for p in judges for e in rows(p))
usage=probe['usage']
assert len(usage)==5 and all(isinstance(u,dict) for u in usage)
usage_sum={key:sum(u[key] for u in usage) for key in ('prompt_tokens','completion_tokens','total_tokens')}
baseline=json.loads((OUT/'baseline_closeout_review.json').read_text())
assert all(sha(ROOT/item['path'])==item['sha256'] for item in baseline['assets'])
encoder_ends=[e for e in rows(OUT/'prep_gpu_sessions.jsonl') if e.get('event')=='end']
cases=rows(ART/'data_manifest.jsonl')
confirm=[c for c in cases if c['split']=='confirm']
checks=dict(component_failed=probe['passed'] is False and receipt['status']=='FAIL',
 exact_five_component_calls=probe['study_physical_requests']==5 and probe['physical_requests']==2 and probe['prior_physical_requests']==3,
 registered_stage_stopped=state['stage']=='scorer_probe' and state['status']=='stopped_for_inspection',
 no_downstream_calls=all(v==0 for v in counts.values()),
 gpu_settled=not unknown_encoder and not unknown_services,
 gpu_under_eight_hours=encoder+services<28800,
 service_released=server['state']=='released' and not identity(server['pid']) and not identity(server['wrapper_pid']),
 driver_exited=not identity(state['pid']),
 exact_source_freeze=json.loads((OUT/'v2_prelaunch_cpu_tests.json').read_text())['source_sha256']==source_hashes(),
 cpu_108_pass=json.loads((OUT/'v2_prelaunch_cpu_tests.json').read_text())['tests']==108,
 new48_plus2=len(confirm)==48 and len(cases)==50,
 formal_pdf_identity_unique=len({c['pdf_sha256'] for c in confirm})==48,
 old_baseline_protected=json.loads((OUT/'baseline_closeout_review.json').read_text())['status']=='PASS')
assert all(checks.values()),checks
snapshot=time.time()
report=dict(status='COMPLETED_FEASIBILITY_FAIL_STOPPED',checks=checks,
 current_component_observed=receipt['observed'],component_calls=dict(v1=3,v2=2,total=5),
 component_usage=usage_sum,component_request_seconds=probe['request_seconds'],
 downstream_physical_starts=counts,training_calls=0,
 encoder_page_forwards=sum(e['page_encoder_forwards'] for e in encoder_ends),
 encoder_query_forwards=sum(e['query_encoder_forwards'] for e in encoder_ends),
 encoder_gpu_seconds=encoder,generation_service_gpu_seconds=services,total_gpu_seconds=encoder+services,
 total_gpu_minutes=(encoder+services)/60,source_commit='504aaaa8',
 cpu_tests=json.loads((OUT/'v2_prelaunch_cpu_tests.json').read_text())['tests'],
 formal_questions=len(confirm),interface_questions=len(cases)-len(confirm),
 audit_script_path=str(Path(__file__).resolve()),audit_script_sha256=sha(__file__),
 snapshot_unix=snapshot,study_start_unix=study()['start_unix'],
 elapsed_wall_seconds_at_snapshot=snapshot-study()['start_unix'],
 deadline_unix=study()['deadline_unix'],wall_budget_pass=snapshot<study()['deadline_unix'],
 formal_qa_effect_measured=False,recipe_closed_no_v3=True,
 evidence={str(OUT/name):sha(OUT/name) for name in ['scorer_probe.json','scorer_probe_requests.jsonl','scorer_probe_freeze.json','scorer_probe_prior_attempts.json','prep_gpu_sessions.jsonl','service_sessions.jsonl','server.json','driver_state.json','scorer_v2_execution_independent_review.json','probe_v2_execution_independent_review.json','baseline_closeout_review.json']})
save(OUT/'final_stop_audit.json',report)
print(json.dumps({k:report[k] for k in ['status','component_calls','component_usage','downstream_physical_starts','total_gpu_seconds','total_gpu_minutes','cpu_tests','wall_budget_pass']},ensure_ascii=False,indent=2))
