"""Independent narrow audit of the T020 pre-judgment automatic-arm fairness revision."""
from pathlib import Path
import copy,datetime,json,tempfile
from unittest.mock import patch
from src.t020 import automatic
from src.t020.common import read,write,sha,digest
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'research/results/T020'
def main():
 source=ROOT/'src/t020/automatic.py';protocol=ROOT/'research/protocols/T020_automatic_fairness.md'
 before={str(p.relative_to(ROOT)):sha(p) for p in [source,protocol,OUT/'analysis_freeze.json',OUT/'analysis_freeze_before_fairness.json',OUT/'independent_code_audit.json',Path(__file__).resolve()]}
 frozen=read(OUT/'analysis_freeze.json');assert frozen['files']['src/t020/automatic.py']==sha(source);assert frozen['files']['research/protocols/T020_automatic_fairness.md']==sha(protocol)
 summaries={i:('unique-target-token' if i==60 else 'generic description '+str(i)) for i in range(1,71)}
 texts={i:'' for i in summaries};texts[1]='For details see physical PDF page 70.';texts[61]='Table continued'
 public=dict(sample_id='mmlb-0004',question='generic original question',doc_id='fixture.pdf',pdf_sha256='fixture-pdf-sha')
 first=dict(raw_content='<scratchpad>Need data.</scratchpad><answer>prior answer</answer>',final_answer='prior answer',execution_failure=False)
 initial=[1,2];calls=[];generated=[]
 def navigation(p,n):
  assert p==public and n==70
  return summaries,texts,dict(scope='synthetic70physicalpages')
 def textcall(label,prompt,max_tokens,schema):
  body=json.loads(prompt[prompt.index('{"question"'):]);calls.append(dict(label=label,body=body,max_tokens=max_tokens,schema=schema))
  meta=dict(request_id=len(calls),raw='mocked',finish_reason='stop',usage=dict(prompt_tokens=0,completion_tokens=0,total_tokens=0),seconds=0,success=True,payload_sha256=digest(prompt))
  if label.endswith(':query'):return dict(query='unique-target-token',gaps=['need target measurement'],requirements={k:'' for k in automatic.FIELDS}),meta
  if label.endswith(':Q'):
   pages=[p['page'] for p in body['candidates'][:6]]
   return dict(selections=[dict(page=p,gap='need target measurement',reason='retrieval hit') for p in pages]),meta
  if label.endswith(':G'):return dict(selections=[dict(page=70,gap='need target measurement',reason='explicit physical page reference')]),meta
  return dict(selections=[dict(page=70,gap='need target measurement',reason='incompatible entity',compatibility={k:('incompatible' if k=='entity' else 'unknown') for k in automatic.FIELDS},decision='pass'),dict(page=60,gap='need target measurement',reason='compatible candidate',compatibility={k:'compatible' for k in automatic.FIELDS},decision='pass')]),meta
 with patch.object(automatic,'navigation',side_effect=navigation),patch.object(automatic,'textcall',side_effect=textcall):
  result=automatic.execute(public,initial,70,first,'independent_v2_mock')
 assert len(calls)==4 and [c['max_tokens'] for c in calls]==[1200,1600,1600,1600]
 query_calls=[c for c in calls if c['label'].endswith(':query')];assert len(query_calls)==1
 selectors={c['label'].rsplit(':',1)[1]:c for c in calls if ':select:' in c['label']}
 assert set(selectors)=={'Q','G','C'}
 qpool=result['Q_candidate_pool'];gpool=result['shared_candidate_pool']
 expected_q=[r['page'] for r in automatic.bm25_rank('unique-target-token',summaries) if r['page'] not in initial][:40]
 assert [r['page'] for r in qpool]==expected_q
 assert len(qpool)==len(gpool)==40 and len(set(r['page'] for r in gpool))==40
 assert all('relations' not in r for r in qpool)
 assert selectors['G']['body']['candidates']==selectors['C']['body']['candidates']==gpool
 assert selectors['Q']['body']['candidates']==qpool
 assert 70 not in expected_q and 70 in [r['page'] for r in gpool]
 assert any(e['source']==1 and e['target']==70 and e['type']=='explicit_physical_page_reference' for e in result['relations'])
 assert result['selections']['G']['pages']==[70] and result['selections']['C']['pages']==[60]
 assert len(result['selections']['Q']['pages'])==4 and all(not d['accepted'] and 'page_budget' in d['rule_reasons'] for d in result['selections']['Q']['decisions'][4:])
 assert 'incompatible_field' in result['selections']['C']['decisions'][0]['rule_reasons']
 assert all(set(c['body'])=={'question','state','candidates'} for c in selectors.values())
 sentinel='FORBIDDEN_ORACLE_GT_SENTINEL'
 for p,f in [(dict(public,answer=sentinel),first),(public,dict(first,evidence_pages=[999]))]:
  try:automatic.execute(p,initial,70,f,'independent_v2_forbidden');raise RuntimeError('whitelist accepted forbidden field')
  except AssertionError:pass
 # Verify run() actually forwards selected new pages to each common reader call.
 def generate(row,arm,pages,phase):
  assert set(row)=={'sample_id','input','pdf_sha256'} and set(row['input'])=={'question','doc_id'}
  assert len(pages)<=13 and len(set(pages)-set(initial))<=4
  generated.append(dict(arm=arm,pages=pages,phase=phase,row=row))
  return dict(sample_id=row['sample_id'],arm=arm,pages=pages,execution_failure=False)
 with tempfile.TemporaryDirectory(prefix='t020-independent-fairness-') as td:
  tmp=Path(td);write(tmp/'public_smoke_cohort.jsonl',[dict(public,initial_pages=initial,page_count=70)]);write(tmp/'smoke_reader_v4.jsonl',[dict(sample_id=public['sample_id'],arm='smoke',**first)])
  with patch.object(automatic,'OUT',tmp),patch.object(automatic,'navigation',side_effect=navigation),patch.object(automatic,'textcall',side_effect=textcall),patch.object(automatic,'generate',side_effect=generate):automatic.run(smoke=True,workers=1)
  nav=read(tmp/'auto_smoke.jsonl')[0];answers=read(tmp/'auto_smoke_answers.jsonl')
 assert len(generated)==len(answers)==3
 for g in generated:assert g['pages']==sorted(set(initial+nav['selections'][g['arm']]['pages']))
 assert next(g for g in generated if g['arm']=='G')['pages']==[1,2,70]
 assert next(g for g in generated if g['arm']=='C')['pages']==[1,2,60]
 # Exhausted/small document candidate pools never duplicate or invent pages.
 for n in [2,3,7,25,45,70]:
  ss={i:'topic' for i in range(1,n+1)};tt={i:'' for i in ss};init=[1,2]
  ranks,pool,edges=automatic.relation_pool('topic',ss,tt,init)
  pp=[r['page'] for r in pool]
  assert len(pp)==min(40,n-2) and len(pp)==len(set(pp)) and all(p not in init for p in pp)
 after={str(p.relative_to(ROOT)):sha(p) for p in [source,protocol,OUT/'analysis_freeze.json',OUT/'analysis_freeze_before_fairness.json',OUT/'independent_code_audit.json',Path(__file__).resolve()]}
 assert before==after,'Source/freeze or prior audit changed during narrow audit'
 audit=dict(audit_version='T020_independent_code_v2_automatic_fairness',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed',scope='Only automatic fairness revision; earlier independent_code_audit.json preserved and not rerun/overwritten.',remote_api_calls=0,gpu_seconds=0,formal_scores_read=False,source_hashes=before,checks=dict(analysis_freeze_source_and_protocol_hashes_match=True,previous_audit_preserved=True,shared_query_physical_calls=1,query_output_limit=1200,selector_calls_per_arm=dict(Q=1,G=1,C=1),selector_output_limits=dict(Q=1600,G=1600,C=1600),reader_output_limit_from_existing_interface=16384,Q_candidates_exact_full_BM25_unread_top40=True,Q_candidates_contain_no_relation_fields=True,GC_candidate_payloads_identical=True,GC_pool_top20_plus_relations_filled_to40=True,explicit_relation_page70_outside_Q_top40_retained=True,Q_selection_page_cap4_enforced=True,C_incompatible_page_actually_rejected=True,public_and_first_response_whitelists_reject_GT_oracle_fields=True,selected_new_pages_really_forwarded_to_common_reader=True,all_reader_inputs_public_only=True,new_page_cap4_total13_enforced=True,small_or_exhausted_candidate_pool_sizes_checked=[2,3,7,25,45,70]),synthetic_trace=result,synthetic_reader_calls=generated,findings=[],limitations=['These mocked tests verify wiring and hard limits, not actual navigation/model quality; lead agent must still run real automatic smoke before formal automatic generation.','Equal request counts/output limits do not imply equal actual tokens or read pages. Q has no relation metadata; G-Q combines relation metadata and expanded-candidate effects; only C-G holds candidate payloads exactly identical.','Q/G/C share one physical query; nominal per-arm query allocation must not triple count physical cost.','The candidate cap40 may discard low-BM25 relation targets when the pre-fill union exceeds40; this is explicit budgeted selection, not an unlimited relation graph.'],reproduce='PYTHONPATH=. /home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T020/independent_code_audit_v2_fairness_source.py')
 write(OUT/'independent_code_audit_v2_automatic_fairness.json',audit)
 print(json.dumps(dict(status=audit['status'],checks=audit['checks']),ensure_ascii=False))
if __name__=='__main__':main()
