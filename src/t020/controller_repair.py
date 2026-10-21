"""Uniform syntax-bounded retry of all/only failed selector JSONs; no GT/oracle reads."""
import copy,json,time
from src.t020.common import *
from src.t020.io import call
from src.t020.reader import generate
from src.t020.automatic import select_valid

def prepare():
 nav=read(OUT/'auto_navigation.jsonl');answers=read(OUT/'automatic.jsonl');starts={r['request_id']:r for r in read(OUT/'generation_requests.jsonl') if r['event']=='request_start'}
 failed=[]
 for row in nav:
  for arm,s in row['selections'].items():
   if s['selector_call']['finish_reason']=='length' and not isinstance(s['raw_decision'].get('selections'),list):failed.append((row['sample_id'],arm))
 assert sorted(failed)==[('mmlb-0004','G'),('mmlb-0484','C'),('mmlb-0592','C')],failed
 p=OUT/'controller_repair_freeze.json'
 config=dict(failed_pairs=failed,selection_rule='length and no complete selections object; never scores',maxItems=4,gap_maxLength=160,reason_maxLength=240,max_tokens=1600,original_raws_and_scores_immutable=True,source_sha256=sha(Path(__file__)),protocol_sha256=sha(ROOT/'research/protocols/T020_controller_format_repair.md'),unix=time.time())
 if p.exists():assert read(p)['source_sha256']==config['source_sha256']
 else:write(p,config)
 return nav,answers,starts,failed

def main():
 nav,answers,starts,failed=prepare();public={r['sample_id']:r for r in read(OUT/'public_cohort.jsonl')};newnav=copy.deepcopy(nav);navindex={r['sample_id']:r for r in newnav};newans=copy.deepcopy(answers);answerindex={(r['sample_id'],r['arm']):i for i,r in enumerate(newans)}
 repairs=[]
 for sid,arm in failed:
  row=navindex[sid];sel=row['selections'][arm];old=copy.deepcopy(sel);payload=copy.deepcopy(starts[sel['selector_call']['request_id']]['payload']);oldpayload=copy.deepcopy(payload)
  schema=payload['response_format']['json_schema']['schema'];items=schema['properties']['selections'];items['maxItems']=4
  fields=items['items']['properties'];fields['gap']['maxLength']=160;fields['reason']['maxLength']=240;fields['page']['enum']=[c['page'] for c in row['shared_candidate_pool']]
  assert payload['messages']==oldpayload['messages'] and payload['seed']==oldpayload['seed'] and payload['max_tokens']==1600
  record=call(f'controller_format_repair_v2:{sid}:select:{arm}',payload)
  assert record['success']
  choice=record['response']['choices'][0];raw=choice['message']['content'];obj=json.loads(raw);assert choice['finish_reason']!='length' and isinstance(obj.get('selections'),list)
  pages,decisions=select_valid(obj,arm,[c['page'] for c in row['shared_candidate_pool']]);assert len(pages)<=4
  trace=dict(request_id=record['request_id'],raw=raw,finish_reason=choice['finish_reason'],usage=record['response']['usage'],seconds=record['seconds'],success=True,payload_sha256=digest(payload))
  row['selections'][arm]=dict(pages=pages,decisions=decisions,selector_call=trace,raw_decision=obj,repaired_from=old,repair_version='selector_bounded_schema_v2')
  oldanswer=newans[answerindex[sid,arm]];target=sorted(set(public[sid]['initial_pages']+pages));assert len(target)<=13
  if target==oldanswer['pages']:
   answer=copy.deepcopy(oldanswer);answer['format_repair_reader_reused']=True
  else:
   r=public[sid];reader_row=dict(sample_id=sid,input=dict(question=r['question'],doc_id=r['doc_id']),pdf_sha256=r['pdf_sha256'])
   answer=generate(reader_row,arm,target,'controller_format_repair_v2');answer['format_repair_reader_reused']=False
  answer['format_repair_from_generation_request_id']=oldanswer['request_id'];newans[answerindex[sid,arm]]=answer
  repair=dict(sample_id=sid,arm=arm,old_selector_request_id=old['selector_call']['request_id'],new_selector_request_id=record['request_id'],old_pages=oldanswer['pages'],new_pages=target,reader_reused=answer['format_repair_reader_reused'],old_generation_request_id=oldanswer['request_id'],new_generation_request_id=answer['request_id'],old_payload_sha256=digest(oldpayload),new_payload_sha256=digest(payload),prompt_unchanged=oldpayload['messages']==payload['messages'],seed_unchanged=oldpayload['seed']==payload['seed'])
  repairs.append(repair);append(OUT/'controller_repair_progress.jsonl',repair)
  print(repair,flush=True)
 target=OUT/'repaired_v2';target.mkdir(exist_ok=True)
 write(target/'auto_navigation.jsonl',newnav);write(target/'automatic.jsonl',newans);write(OUT/'controller_repair_delta.json',repairs)
 # Small unchanged files use relative symlinks, large raw ledgers remain at one origin.
 for name in ['cohort.jsonl','oracle.jsonl','stage1.jsonl','generation_requests.jsonl','judge_requests.jsonl','server_sessions.jsonl','server.json','stage1_mechanism_part1.jsonl','stage1_mechanism_part2.jsonl','automatic_fact_checks_part1.jsonl','automatic_fact_checks_part2.jsonl']:
  p=target/name
  if not p.exists() and not p.is_symlink():p.symlink_to('../'+name)
 print('v2 generation prepared',flush=True)
if __name__=='__main__':main()
