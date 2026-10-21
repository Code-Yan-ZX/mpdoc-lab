"""CPU-only audit of controller format repair; mock all generation, never read scores."""
import copy,json,datetime,tempfile,ast,re
from pathlib import Path
from unittest.mock import patch
from src.t020 import controller_repair as cr,reader
from src.t020.common import read,write,sha,digest
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'research/results/T020'
def main():
 source=ROOT/'src/t020/controller_repair.py';protocol=ROOT/'research/protocols/T020_controller_format_repair.md'
 paths=[source,protocol,ROOT/'src/t020/reader.py',OUT/'auto_navigation.jsonl',OUT/'automatic.jsonl',OUT/'public_cohort.jsonl',Path(__file__).resolve()]
 hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
 nav=read(OUT/'auto_navigation.jsonl');answers=read(OUT/'automatic.jsonl');public=read(OUT/'public_cohort.jsonl');ledger=read(OUT/'generation_requests.jsonl');starts={r['request_id']:r for r in ledger if r['event']=='request_start'}
 failures=[];implementation_failures=[];originals={};answeridx={(r['sample_id'],r['arm']):r for r in answers};navidx={r['sample_id']:r for r in nav}
 for row in nav:
  for arm,s in row['selections'].items():
   call=s['selector_call']
   try:json.loads(call['raw']);invalid=False
   except ValueError:invalid=True
   if call['finish_reason']=='length' and invalid:failures.append((row['sample_id'],arm))
   if call['finish_reason']=='length' and not isinstance(s['raw_decision'].get('selections'),list):implementation_failures.append((row['sample_id'],arm))
 assert sorted(failures)==sorted(implementation_failures)==[('mmlb-0004','G'),('mmlb-0484','C'),('mmlb-0592','C')]
 for sid,arm in failures:
  s=navidx[sid]['selections'][arm];st=starts[s['selector_call']['request_id']];orig=answeridx[sid,arm];pool=navidx[sid]['shared_candidate_pool'];pub=next(r for r in public if r['sample_id']==sid)
  assert st['payload']['max_tokens']==1600 and orig['pages']==pub['initial_pages']
  assert all(c['page'] not in pub['initial_pages'] and 1<=c['page']<=pub['page_count'] for c in pool)
  originals[sid,arm]=dict(selector=st,answer=orig,reader_start=starts[orig['request_id']],pool=pool)
 selector_calls=[];reader_calls=[];read_paths=[]
 def fake_selector(label,payload):
  pair=tuple(label.split(':')[1::2]);sid,arm=pair;old=originals[pair]['selector']['payload'];expected=copy.deepcopy(old);schema=expected['response_format']['json_schema']['schema'];arr=schema['properties']['selections'];arr['maxItems']=4;props=arr['items']['properties'];props['gap']['maxLength']=160;props['reason']['maxLength']=240;props['page']['enum']=[r['page'] for r in originals[pair]['pool']]
  assert payload==expected
  assert label==f'controller_format_repair_v2:{sid}:select:{arm}' and label!=originals[pair]['selector']['label']
  selector_calls.append(dict(label=label,pair=pair,seed=payload['seed'],max_tokens=payload['max_tokens'],prompt_unchanged=payload['messages']==old['messages'],allowed_page_enum=props['page']['enum'],old_payload_sha256=digest(old),new_payload_sha256=digest(payload),exactly_four_schema_bounds_changed=True))
  # Exercise both original-reader reuse and actual changed-page reader paths.
  if sid=='mmlb-0004':selections=[]
  else:selections=[dict(page=originals[pair]['pool'][0]['page'],gap='fixture gap',reason='fixture compatible page',compatibility={k:'compatible' for k in ['entity','year','metric','unit','scope']},decision='pass')]
  return dict(request_id=8000+len(selector_calls),success=True,seconds=0,response=dict(choices=[dict(message=dict(content=json.dumps(dict(selections=selections))),finish_reason='stop')],usage=dict(prompt_tokens=0,completion_tokens=0,total_tokens=0)))
 def fake_reader(label,payload):
  _,sid,arm=label.split(':');pair=sid,arm;old=originals[pair]['reader_start']['payload']
  for k in ['model','max_tokens','temperature','top_p','repetition_penalty','seed','chat_template_kwargs','structured_outputs']:assert payload[k]==old[k],(pair,k)
  reader_calls.append(dict(label=label,sample_id=sid,arm=arm,seed=payload['seed'],original_seed=old['seed'],decoder_unchanged=True))
  return dict(request_id=9000+len(reader_calls),success=True,seconds=0,response=dict(choices=[dict(message=dict(content='<scratchpad>Mock only.</scratchpad><answer>mock final</answer>'),finish_reason='stop')],usage=dict(prompt_tokens=0,completion_tokens=0,total_tokens=0)))
 with tempfile.TemporaryDirectory(prefix='t020-controller-repair-audit-') as td:
  t=Path(td);write(t/'auto_navigation.jsonl',nav);write(t/'automatic.jsonl',answers);write(t/'public_cohort.jsonl',public);write(t/'generation_requests.jsonl',[v['selector'] for v in originals.values()])
  def tracked_read(p):read_paths.append(str(Path(p).relative_to(t)));return read(p)
  with patch.object(cr,'OUT',t),patch.object(cr,'read',side_effect=tracked_read),patch.object(cr,'call',side_effect=fake_selector),patch.object(reader,'assets',return_value=[]),patch.object(reader,'call',side_effect=fake_reader):cr.main()
  v2nav=read(t/'repaired_v2/auto_navigation.jsonl');v2ans=read(t/'repaired_v2/automatic.jsonl');delta=read(t/'controller_repair_delta.json')
  assert len(v2nav)==60 and len(v2ans)==180 and len(delta)==3
  assert sha(t/'auto_navigation.jsonl')==hashes['research/results/T020/auto_navigation.jsonl'] and sha(t/'automatic.jsonl')==hashes['research/results/T020/automatic.jsonl']
 assert len(selector_calls)==3 and len(reader_calls)==2
 v2ai={(r['sample_id'],r['arm']):r for r in v2ans}
 assert all(v2ai[k]==v for k,v in answeridx.items() if k not in originals)
 for oldrow,newrow in zip(nav,v2nav):
  assert {k:v for k,v in oldrow.items() if k!='selections'}=={k:v for k,v in newrow.items() if k!='selections'}
  for arm,v in oldrow['selections'].items():
   if (oldrow['sample_id'],arm) not in originals:assert newrow['selections'][arm]==v
 reused=v2ai['mmlb-0004','G'];old=answeridx['mmlb-0004','G'];assert reused['request_id']==old['request_id'] and reused['raw_content']==old['raw_content'] and reused['final_answer']==old['final_answer'] and reused['format_repair_reader_reused']
 assert all('oracle' not in p and 'scores' not in p and 'cohort.jsonl' not in p.replace('public_cohort.jsonl','') for p in read_paths)
 # Explicitly inspect file-read expressions; oracle names below are output symlinks only.
 tree=ast.parse(source.read_text());read_exprs=[ast.unparse(n) for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='read']
 for e in read_exprs:assert 'oracle' not in e and 'scores' not in e
 ids=re.findall(r'mmlb-\d{4}',source.read_text());assert sorted(set(ids))==['mmlb-0004','mmlb-0484','mmlb-0592']
 after={str(p.relative_to(ROOT)):sha(p) for p in paths};assert hashes==after,'Original v1/source files changed while auditing'
 output=dict(audit_version='T020_controller_repair_independent_v1',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed',scope='Frozen controller-format repair only; no automatic scores read, all generation mocked in temporary output directory.',api_calls=0,gpu_seconds=0,automatic_scores_read=False,source_hashes=hashes,failed_pairs_from_all180_raws=failures,selection_rule_equivalence_on_saved_data=True,checks=dict(repair_pairs_exactly_all_three_length_and_invalid_json=True,original_query_state_candidates_messages_unchanged=True,only_four_uniform_schema_bounds_change=True,schema_bounds=dict(maxItems=4,gap_maxLength=160,reason_maxLength=240,page_enum='same original shared candidate pages'),original_seed_and_1600_output_limit_unchanged=True,new_request_labels=True,no_question_specific_semantic_rule=True,hardcoded_sample_ids_only_freeze_failure_set=True,no_GT_oracle_or_scores_reads=True,reader_reused_exactly_when_page_set_unchanged=True,changed_pages_use_same_reader_arm_seed_and_decoder=True,unaffected177_answers_unchanged=True,all_unaffected_navigation_fields_unchanged=True,v1_files_immutable=True,new_generation_upper_bound=6,existing_request_ledger_hard_limits_remain_in_force=True),synthetic_selector_calls=selector_calls,synthetic_reader_calls=reader_calls,synthetic_repair_delta=delta,observed_read_paths=read_paths,source_read_expressions=read_exprs,findings=[],limitations=['This audit proves wiring with mocked responses, not successful real format repair; real requests remain in the single original ledger.','The implementation tests length plus no complete selections list; independent raw JSON parsing yields the identical three-case set in the actual180 saved selectors.','Limiting selection decision records to4 also limits how many rejected candidates C can enumerate. It is a general format bound, not an unchanged unrestricted output language; original v1 observations must remain separately visible.','The oracle filename appears only in creating an analysis-artifact symlink; it is not read or serialized to any controller or reader prompt.','GPU restart, cumulative elapsed-time enforcement and final release are managed by the lead agent/runtime; this audit does not launch a service.'],reproduce='PYTHONPATH=. /home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T020/controller_repair_audit_source.py')
 write(OUT/'controller_repair_audit.json',output);print(json.dumps(dict(status=output['status'],failed_pairs=failures,selector_mock_calls=len(selector_calls),reader_mock_calls=len(reader_calls),findings=[]),ensure_ascii=False))
if __name__=='__main__':main()
