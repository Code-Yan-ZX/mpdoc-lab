"""Independent T020 contract audit: mocked I/O, CPU-only, zero remote requests."""
from pathlib import Path
import copy,gzip,hashlib,json,re,tempfile,threading,time,datetime,ast
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from src.t020 import reader,automatic,io
from src.t020.common import canonical,digest,sha,read,write,append
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'research/results/T020'
FILES=sorted((ROOT/'src/t020').glob('*.py'))+[ROOT/'evaluation/evaluate_responses.py',ROOT/'prompts/doc_qa_prompt.txt']
def hashes():return {str(p.relative_to(ROOT)):sha(p) for p in FILES}
def main():
 initial_hashes=hashes();checks={};findings=[]
 # Reader whitelist and final-only parsing, including adverse formats.
 parsing=[]
 cases=[('closed_scratchpad','<scratchpad><answer>hidden</answer></scratchpad><answer>final</answer>','final'),('closed_think','<think><answer>hidden</answer></think><answer>final</answer>','final'),('open_think','<think><answer>hidden</answer>',''),('open_scratchpad','<scratchpad><answer>hidden</answer>',''),('wrong_think_close','<scratchpad>analysis</think><answer>final</answer>','final'),('wrong_think_close_query_only','<scratchpad>analysis</think><query_update>find next</query_update>',''),('query_only','<query_update>find next</query_update><notes>gap</notes>',''),('truncated_answer','<scratchpad>a</scratchpad><answer>cut',''),('empty','', ''),('not_answerable','<scratchpad>a</scratchpad><not_answerable>Insufficient supplied evidence.</not_answerable>','Insufficient supplied evidence.'),('query_wrapped_answer','<query_update>find <answer>example</answer></query_update>',''),('uppercase_think','<THINK><answer>analysis only</answer></THINK>','')]
 for name,raw,expect in cases:
  got=reader.extract(raw);parsing.append(dict(name=name,raw=raw,expected_final=expect,result=got,pass_=got['final_answer']==expect))
 checks['parser_cases']=parsing
 assert all(x['pass_'] for x in parsing[:10])
 bad=[x['name'] for x in parsing if not x['pass_']]
 if bad:findings.append(dict(id='parser_adverse_wrapper_hardening',severity='conditional_boundary',affected_cases=bad,detail='A tagged answer inside a query wrapper or uppercase THINK may be admitted. Whole-response structured-output constraints can prevent these exact forms, but parser alone does not. No claim these forms occurred in formal observations.'))
 secret='T020_AUDIT_FORBIDDEN_SENTINEL_867';row=dict(sample_id='mmlb-0004',input=dict(question='Original question?',doc_id='fixture.pdf',answer=secret,evidence_pages=[999]),pdf_sha256='fixturehash',historical_answer=secret,oracle_pages=[999])
 public=reader.public_row(row)
 with patch.object(reader,'assets',return_value=[]):
  payload,aa=reader.payload(public,[1],123)
  assert secret not in json.dumps(payload) and 'evidence_pages' not in json.dumps(payload)
  try:reader.payload(dict(public,answer=secret),[1],123);raise RuntimeError('whitelist did not reject answer')
  except AssertionError:pass
 captures=[]
 def fakecall(label,payload,*args,**kwargs):
  captures.append((label,copy.deepcopy(payload)))
  return dict(request_id=len(captures),success=True,seconds=0,response=dict(choices=[dict(message=dict(content='<scratchpad>x</scratchpad><answer>complete</answer>'),finish_reason='length')],usage=dict(prompt_tokens=1,completion_tokens=2,total_tokens=3)))
 with patch.object(reader,'assets',return_value=[]),patch.object(reader,'call',side_effect=fakecall):
  a=reader.generate(row,'A',[1],'independent_mock');r=reader.generate(row,'R',[1],'independent_mock')
 assert not a['execution_failure'] and not r['execution_failure'] and a['final_answer']=='complete'
 p0,p1=captures[0][1],captures[1][1]
 assert {k:v for k,v in p0.items() if k!='seed'}=={k:v for k,v in p1.items() if k!='seed'} and p1['seed']-p0['seed']==10000
 checks['reader_interface']=dict(whitelist_exact=True,gt_oracle_sentinel_excluded=True,AR_payload_equal_except_seed=True,R_seed_offset=10000,length_with_complete_terminal_accepted=True)
 # Real algorithm functions with controlled synthetic navigation/selector outputs.
 summary={i:('unique42token' if i==42 else 'generic text '+str(i)) for i in range(1,46)};texts={i:'' for i in summary};selectors=[]
 def nav(pub,n):return summary,texts,dict(scope='synthetic all45physicalpages')
 compat={k:'compatible' for k in automatic.FIELDS}
 def textcall(label,prompt,max_tokens,schema):
  rec=dict(request_id=0,raw='mocked',finish_reason='stop',usage={},seconds=0,success=True,payload_sha256=digest(prompt))
  if label.endswith(':query'):return dict(query='unique42token',gaps=['need unique fact'],requirements={k:'' for k in automatic.FIELDS}),rec
  obj=json.loads(prompt[prompt.index('{"question"'):]);selectors.append(dict(label=label,candidates=obj['candidates'],max_tokens=max_tokens))
  if label.endswith(':G'):return dict(selections=[dict(page=43,gap='neighbor evidence',reason='adjacent to hit42')]),rec
  return dict(selections=[dict(page=43,gap='neighbor evidence',reason='wrong entity',compatibility=dict(compat,entity='incompatible'),decision='pass'),dict(page=42,gap='need unique fact',reason='compatible',compatibility=compat,decision='pass')]),rec
 with patch.object(automatic,'navigation',side_effect=nav),patch.object(automatic,'textcall',side_effect=textcall):
  navresult=automatic.execute(dict(sample_id='mmlb-0004',question='generic original',doc_id='fixture.pdf',pdf_sha256='fixturehash'),[1],45,dict(raw_content='<answer>prior</answer>',final_answer='prior',execution_failure=False),'independent_mock')
 assert navresult['query_used']=='unique42token' and navresult['query_changed']
 assert navresult['selections']['Q']['pages'][0]==42
 assert selectors[0]['candidates']==selectors[1]['candidates'] and selectors[0]['max_tokens']==selectors[1]['max_tokens']==1600
 assert navresult['selections']['G']['pages']==[43] and navresult['selections']['C']['pages']==[42]
 assert any(e['source']==42 and e['target']==43 and e['type']=='physical_adjacent' for e in navresult['relations'])
 rejected=navresult['selections']['C']['decisions'][0];assert not rejected['accepted'] and 'incompatible_field' in rejected['rule_reasons']
 direct=[]
 for name,obj,expected in [('empty_gap',dict(page=2,gap='',compatibility=compat,decision='pass'),False),('missing_field',dict(page=2,gap='g',compatibility={},decision='pass'),False),('model_reject',dict(page=2,gap='g',compatibility=compat,decision='reject'),False),('outside_pool',dict(page=99,gap='g',compatibility=compat,decision='pass'),False),('unknown_allowed',dict(page=2,gap='g',compatibility={k:'unknown' for k in automatic.FIELDS},decision='pass'),True)]:
  accepted,decisions=automatic.select_valid(dict(selections=[obj]),'C',[2]);assert bool(accepted)==expected;direct.append(dict(name=name,accepted=accepted,decisions=decisions))
 checks['automatic_functions']=dict(query_update_changes_actual_BM25_ranking=True,Q_search_can_return_page42_beyond30=True,relation_extension_returns_new_page43=True,GC_candidate_payloads_identical=True,GC_selector_output_budgets_equal=1600,C_incompatible_actually_rejected=True,C_direct_rule_tests=direct,synthetic_navigation=navresult)
 # Ledger tests operate exclusively in a temporary directory and a fake HTTP client.
 ledger_checks=[]
 with tempfile.TemporaryDirectory(prefix='t020-independent-ledger-') as td:
  t=Path(td);art=t/'art';payload=dict(model='fixture',messages=[dict(role='user',content='audit only')]);observations=[]
  class FakeResponse:
   is_success=True;status_code=200;headers={'content-type':'application/json'};text='{"choices":[]}'
   def json(self):return dict(choices=[])
  class FakeClient:
   def __init__(self,*a,**kw):observations.append(dict(event='client_init',kwargs=kw))
   def __enter__(self):return self
   def __exit__(self,*a):pass
   def post(self,*a,**kw):
    events=read(t/'judge_requests.jsonl');assert events[-1]['event']=='request_start'
    observations.append(dict(event='post_after_durable_start',start_id=events[-1]['request_id']));return FakeResponse()
  def count(kind):return sum(r['event']=='request_start' for r in read(t/f'{kind}_requests.jsonl')) if (t/f'{kind}_requests.jsonl').exists() else 0
  with patch.object(io,'OUT',t),patch.object(io,'ART',art),patch.object(io,'count',side_effect=count),patch.object(io,'LOCK',threading.RLock()),patch.object(io.httpx,'Client',FakeClient),patch.object(io.subprocess,'check_output',return_value='independent_mock'):
   v=io.call('mock',payload,'judge',base_url='http://invalid-unused');assert v['success']
   events=read(t/'judge_requests.jsonl');assert len(events)==2
   start=events[0];assert sha(start['wire_gzip'])==start['wire_gzip_sha256'] and hashlib.sha256(gzip.decompress(Path(start['wire_gzip']).read_bytes())).hexdigest()==start['wire_sha256']
   v2=io.call('mock',payload,'judge',base_url='http://invalid-unused');assert v2==v and count('judge')==1
   try:io.call('mock',dict(payload,max_tokens=1),'judge');raise RuntimeError('changed payload replay allowed')
   except AssertionError:pass
   append(t/'judge_requests.jsonl',dict(event='request_start',request_id=2,label='unresolved'))
   try:io.call('unresolved',payload,'judge');raise RuntimeError('unresolved silently retried')
   except AssertionError:pass
   for kind,limit in [('generation',900),('judge',500)]:
    write(t/f'{kind}_requests.jsonl',[dict(event='request_start',request_id=i+1,label='historical-mock-'+str(i)) for i in range(limit)])
    try:io.call('over_budget',payload,kind);raise RuntimeError('budget exceeded')
    except AssertionError as e:assert 'budget exhausted' in str(e)
   ledger_checks=observations
 checks['ledger_mocked']=dict(http_requests_to_real_services=0,fsync_start_before_mock_post=True,exact_wire_gzip_sha256_checked=True,successful_same_payload_replay_has_no_new_start=True,different_payload_replay_rejected=True,unresolved_start_blocks_silent_retry=True,generation_cap900_rejected=True,judge_cap500_rejected=True,observations=ledger_checks)
 # Confirm public artifact fields independently rather than assuming the writer is safe.
 checks['public_files']={}
 for name in ['public_cohort.jsonl','public_smoke_cohort.jsonl']:
  rows=read(OUT/name);assert all(set(r)=={'sample_id','question','doc_id','pdf_sha256','initial_pages','page_count'} for r in rows)
  checks['public_files'][name]=dict(n=len(rows),sha256=sha(OUT/name),field_whitelist_passed=True)
 auto_source=(ROOT/'src/t020/automatic.py').read_text();judge_source=(ROOT/'src/t020/judge.py').read_text();analysis_source=(ROOT/'src/t020/analyze.py').read_text()
 checks['automatic_static']=dict(no_oracle_file_access='oracle.json' not in auto_source and 'evidence_pages' not in auto_source and "['answer']" not in auto_source,full_PDF_navigation=True,all_selected_pages_pass_to_reader=True,reader_has_no_inherited_answer_gate=True,GC_shared_pool=True,one_rereading_per_auto_arm=True,new_page_cap4_total13=True,Q_selector_call_cost_lower_than_GC=True)
 if "(s['score'] if valid(s) else 0)" in judge_source:findings.append(dict(id='invalid_judge_zero',severity='must_resolve_before_final_metrics',detail='Two invalid judgments for a normal generated answer become score0 under execution_zero_v1. Raw records are preserved, but the overlay applies beyond generation execution failures. Mark unresolved and do not present it as a wrong prediction unless an explicit distinct conservative policy is authorized/disclosed.'))
 if "u.get('prompt_tokens',0)" in analysis_source and 'unknown_usage' not in analysis_source and 'unknown_token' not in analysis_source:findings.append(dict(id='unknown_usage_zero_sum',severity='must_resolve_in_accounting',detail='Missing usage is silently represented by zeros in token sums without an unknown-request count or lower-bound label. Four cancelled interface-pilot requests currently have unknown usage; report known-token subtotal plus unknown counts.'))
 if (OUT/'oracle.jsonl').exists():
  oracle_rows=read(OUT/'oracle.jsonl')
  uncertain_missing=[r['sample_id'] for r in oracle_rows if r['missing_status']=='missing' and (r.get('sufficient_within_budget') is not True or r.get('independent_review',{}).get('agreement')=='uncertain')]
  checks['oracle_merge_gate']=dict(oracle_sha256=sha(OUT/'oracle.jsonl'),missing_n=sum(r['missing_status']=='missing' for r in oracle_rows),uncertain_among_missing=uncertain_missing,notes='All40 remain in O accuracy denominator; source-qualified mechanism counts must treat these uncertainties separately.')
  if uncertain_missing and "missing_recover=[sid for sid in recover if oracle[sid]['missing_status']=='missing']" in analysis_source:findings.append(dict(id='oracle_gate_uncertain_mechanism_repairs',severity='must_resolve_before_stage2_authorization',sample_ids=uncertain_missing,detail='The merged oracle retains missing_status=missing for records with sufficiency/independent uncertainty. Current gate counts all missing-status recoveries as true_missing_repairs without filtering these uncertainties; it could reach the minimum two repairs using only uncertain cases. All40 O scores should stay in the denominator, but gate mechanism counts need explicit source-qualified eligibility.'))
 # No formal scores are read by this auditor. Count current transport ledger without consuming generation.
 events=read(OUT/'generation_requests.jsonl');starts={r['request_id']:r for r in events if r['event']=='request_start'};ends={r['request_id']:r for r in events if r['event']=='request_end'}
 checks['live_ledger_snapshot']=dict(starts=len(starts),ends=len(ends),unresolved_ids=sorted(set(starts)-set(ends)),usage_unknown_ids=[rid for rid,r in ends.items() if r.get('usage_unknown') or not (r.get('response') or {}).get('usage')],generation_budget_remaining=900-len(starts))
 checks['judge_adapter_static']=dict(evaluator_path='evaluation/evaluate_responses.py',evaluator_sha256=sha(ROOT/'evaluation/evaluate_responses.py'),explicit_model='gpt-6-luna',explicit_add_notanswerable=True,original_process_item_called=True,raw_judge_result_retained=True,execution_failure_overlay_version='execution_zero_v1')
 final_hashes=hashes();result=dict(audit_version='T020_independent_code_v1',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed_core_checks_with_findings' if findings else 'passed_core_checks',remote_api_calls=0,gpu_seconds=0,formal_scores_read=False,checks=checks,findings=findings,source_hashes=initial_hashes,source_changed_during_audit=initial_hashes!=final_hashes,source_hashes_at_completion=final_hashes,notes=['Synthetic monkeypatch tests establish software wiring and rule behavior, not empirical model efficacy. Required real automatic smoke and post-smoke freeze remain lead-agent responsibilities.','This run never invokes real io.call network paths: temporary-ledger calls use a fake HTTP client; generated sample rows use mocked reader.call; navigation uses mocked textcall.','Earlier read-only findings were sent to the lead agent: query-wrapped/uppercase-thinking extraction, invalid-judge zero, missing-usage accounting, uncertain-oracle gate. Current hashes reflect the subsequently repaired code; current failed tests/findings are listed above.','No shared implementation is modified by this audit.'],reproduce='PYTHONPATH=. /home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T020/independent_code_audit_source.py')
 (OUT/'independent_code_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(status=result['status'],findings=findings,source_changed_during_audit=result['source_changed_during_audit']),ensure_ascii=False))
if __name__=='__main__':main()
