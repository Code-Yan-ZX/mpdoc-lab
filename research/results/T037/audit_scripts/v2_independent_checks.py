"""Independent v2 review proofs; all new HTTP responses mocked, archives read-only."""
import copy,json,shutil,time
from pathlib import Path
from unittest.mock import patch
from src.t037 import scorer_probe as probe, analysis, driver, runner, runtime, summary_runner
from src.t037.common import append,save,sha,rows,encoded,digest,ROOT,OUT,ART
from src.t037.test_scorer_probe import ProbeContracts
from src.t037.test_analysis import synthetic

started=time.time();cpu=time.process_time();checks={};results={}
fixture=ART/'scorer_v2_fixtures/independent_literary_structure.json'
public=OUT/'scorer_v2_fixture_definition.json'
assert sha(fixture)=='3cfbe7665c30c3bd7b89641324343989c2f287fc69101efe6923d1ae5328663e'
if public.exists():assert public.read_bytes()==fixture.read_bytes()
else:public.write_bytes(fixture.read_bytes())
checks['public_fixture_byte_exact']=public.read_bytes()==fixture.read_bytes()
actual_history=probe.prior_probe_attempts(OUT)
checks['actual_v1_preserved_failed']=actual_history['physical_requests']==3 and actual_history['attempts'][0]['passed'] is False and actual_history['attempts'][0]['status']=='FAIL'
checks['actual_v1_controls_recomputed']=actual_history['controls_passed'] is True
checks['actual_v1_usage1807']=sum(u['total_tokens'] for u in actual_history['usage'])==1807

for missing_usage in (False,True):
 f=ProbeContracts('test_analysis_requires_probe_and_counts_all_five_physical_calls');f.setUp()
 try:
  f.patches[0].stop();f.patches[1].stop()
  shutil.copyfile(OUT/'scorer_probe_prior_attempts.json',f.root/'scorer_probe_prior_attempts.json')
  f.check();count=[0]
  def response(*a,**kw):
   result=f.response(*a,**kw);count[0]+=1
   if missing_usage and count[0]==1:
    raw=json.loads(result.content);raw.pop('usage');result.content=encoded(raw)
   return result
  with patch('httpx.Client') as client:
   client.return_value.__enter__.return_value.post.side_effect=response
   report=probe.execute(f.args('run'))
   assert client.return_value.__enter__.return_value.post.call_count==2
  completed=probe.completed_probe(f.root)
  prefix='unknown' if missing_usage else 'known'
  checks[prefix+'_history3_plus_current2']=completed['physical_requests']==2 and completed['prior_physical_requests']==3 and completed['study_physical_requests']==5 and len(completed['journal_events'])==10 and len(completed['usage'])==5
  checks[prefix+'_failed_history_not_relabelled']=completed['prior_attempts'][0]['status']=='FAIL' and completed['prior_attempts'][0]['passed'] is False
  for name in ('prep_gpu_sessions.jsonl','service_sessions.jsonl'):
   append(f.root/name,dict(event='start',session_id=name,plan_sha256='session',unix=time.time()))
   append(f.root/name,dict(event='end',session_id=name,plan_sha256='session',unix=time.time(),occupied_seconds=60))
  for i in range(50):
   append(f.root/'summary_requests.jsonl',dict(event='start',job_id=str(i),unix=time.time()))
   append(f.root/'summary_requests.jsonl',dict(event='end',job_id=str(i),unix=time.time(),outcome='response_received',status_code=200,usage=dict(prompt_tokens=10,completion_tokens=2,total_tokens=12)))
  for name,value in [('summary_job_index.json',dict(jobs=50)),('source_index.json',dict(seconds=1)),('candidate_index.json',{})]:save(f.root/name,value)
  plan,result,_,_=synthetic();run=f.root/'formal';run.mkdir()
  plan['config'].update(study_output_dir=str(f.root),deadline_unix=f.config['deadline_unix'],study_run_dirs=[str(run)])
  def cost():
   with patch.object(analysis,'checked_journal',return_value=({},{})),patch.object(analysis,'study_request_count',return_value=0),patch.object(analysis,'integrity_checks',return_value={}):
    return analysis.costs(plan,'formal-hash',run,f.root/'decoy',result,f.root)
  c=cost()
  checks[prefix+'_analysis5_calls55study']=c['offline_scorer_probe_requests']==5 and c['current_scorer_probe_requests']==2 and c['prior_scorer_probe_requests']==3 and c['study_physical_qwen_requests']==55
  checks[prefix+'_cost_gate_passes']=c['checks']['synthetic_scorer_probe_passed'] and c['all_checks_passed']
  if missing_usage:
   checks['unknown_probe_not_zero_filled']=c['offline_scorer_probe_usage']['token_sums'] is None and c['offline_scorer_probe_usage']['unknown_usage_requests']==1 and c['offline_scorer_probe_usage']['known_token_sums_lower_bound']['total_tokens']==1917
   checks['unknown_study_not_zero_filled']=c['study_physical_qwen_usage']['token_sums'] is None and c['study_physical_qwen_usage']['known_token_sums_lower_bound']['total_tokens']==2517
  else:
   checks['known_all5_usage_exact']=c['offline_scorer_probe_usage']['token_sums']['total_tokens']==2027 and c['study_physical_qwen_usage']['token_sums']['total_tokens']==2627
  receipt=f.root/'scorer_probe.json';saved=receipt.read_bytes();receipt.unlink();c=cost()
  checks[prefix+'_missing_probe_blocks']=not c['all_checks_passed'] and not c['checks']['synthetic_scorer_probe_passed'] and c['offline_scorer_probe_requests'] is None
  receipt.write_bytes(saved)
  journal=f.root/'scorer_probe_requests.jsonl';events=rows(journal);journal.write_bytes(b''.join(encoded(e)+b'\n' for e in events[:-1]))
  try:cost();blocked=False
  except RuntimeError:blocked=True
  checks[prefix+'_unsettled_blocks_analysis']=blocked
 finally:f.tearDown()

# Actual frozen v2 inputs: pure SHA/identity/payload checks, never dispatch or edit.
old=OUT/'preparation_plan.json';oldfreeze=OUT/'preparation_freeze.json';new=OUT/'preparation_v2_plan.json';newfreeze=OUT/'preparation_v2_freeze.json'
a=json.loads(old.read_text());b=json.loads(new.read_text());fa=json.loads(oldfreeze.read_text());fb=json.loads(newfreeze.read_text())
checks['old_preparation_plan_sha_unchanged']=sha(old)=='0cabd0e094a047be6aff68629b1f3d47f316143eee59555197376bf400b4e5d6'
checks['adopted_jobs_exact_original']=a['jobs_path']==b['jobs_path'] and a['jobs_sha256']==b['jobs_sha256'] and a['summary_job_count']==b['summary_job_count']==1500
base_a=copy.deepcopy(a);base_b=copy.deepcopy(b);base_b.pop('adopted_v1_plan_sha256')
for key in set(base_b['config'])-set(base_a['config']):base_b['config'].pop(key)
base_b['config']['completion_marker']=base_a['config']['completion_marker']
checks['only_phase_metadata_changed']=base_a==base_b
resources_verified=0
for path,expect in fa['resources'].items():
 expect=expect['sha256'] if isinstance(expect,dict) else expect
 assert sha(path)==expect and fb['resources'][path]==fa['resources'][path]
 resources_verified+=1
checks['all_original_resources_sha_identical']=resources_verified==len(fa['resources'])
checks['v2_freeze_sha_and_sources']=fb['plan_sha256']==sha(new) and all(sha(p)==h for p,h in fb['sources'].items())
runtime.verify_prior_ledgers(OUT,b['config'])
checks['actual_global_gpu_ledgers_preserve_v1_prefix']=True
secs1,pending1=runtime.session_totals(OUT/'prep_gpu_sessions.jsonl');secs2,pending2=runtime.session_totals(OUT/'service_sessions.jsonl')
checks['actual_global_gpu_settled_no_reset']=not pending1 and not pending2 and secs1>=1308.433227300644 and secs2>=241.8534554434009
cases=json.loads((ART/'scorer_probe_v2/cases.json').read_text());spec=json.loads(fixture.read_text())
checks['fresh_strings_exact']=len(cases)==2 and cases[0]['input']['question']==cases[1]['input']['question']==spec['question'] and cases[0]['pages'][0]['summary']==spec['retained_summary'] and cases[1]['pages'][0]['summary']==spec['omitted_summary'] and cases[0]['pages'][0]['source_units'][0]['text']==spec['source_clue']+'\n'
x=copy.deepcopy(cases[0]);y=copy.deepcopy(cases[1]);x.pop('sample_id');y.pop('sample_id');x['pages'][0]['summary']=y['pages'][0]['summary']
checks['only_summary_differs_same_physical_source']=x==y and sha(cases[0]['pdf_path'])==cases[0]['pdf_sha256']==cases[1]['pdf_sha256']
current_freeze=json.loads((OUT/'scorer_probe_freeze.json').read_text())
requests={key:runner.build_navigation_request(case,'shared_navigation',b['config']) for key,case in zip(probe.PROBE_IDS,cases)}
probe._verify_freeze(OUT,new,sha(new),cases,requests,actual_history)
checks['actual_v2_request_freeze_exact']=True
checks['fixture_notes_not_in_model_payload']=all('retained_entailment_note' not in json.dumps(req) and 'omitted_relation_note' not in json.dumps(req) and spec['fixture_id'] not in json.dumps(req) for req in requests.values())
checks['decode_and_seed_unchanged']=all((req['seed'],req['model'],req['temperature'],req['top_p'],req['max_tokens'],req['chat_template_kwargs'])==(2026103701,'docmemo-model',.6,.95,8192,{'enable_thinking':False}) for req in requests.values())
checks['cap2_history3_total5']=current_freeze['physical_call_cap']==2 and b['config']['scorer_probe_expected_calls']==2 and b['config']['study_scorer_probe_hard_cap']==5 and actual_history['physical_requests']==3
results=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,all_passed=all(checks.values()),actual_model_calls=0,actual_judge_calls=0,new_http_calls_mocked=4,scope='Independent CPU review only; existing immutable v1 raw responses read, no formal QA predictions/labels used.',resources_sha_reverified=resources_verified,actual_gpu_seconds=dict(encoder=secs1,services=secs2),fixture_copies={str(fixture):sha(fixture),str(public):sha(public)},source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/t037/runner.py',ROOT/'src/t037/scorer_probe.py',ROOT/'src/t037/analysis.py',ROOT/'src/t037/driver.py',ROOT/'src/t037/runtime.py',ROOT/'src/t037/summary_runner.py']},wall_seconds=time.time()-started,cpu_seconds=time.process_time()-cpu)
save(ART/'v2_independent_checks.json',results)
print(json.dumps(results,indent=2));assert all(checks.values())
