"""Post-hoc descriptive mechanism/cost supplement; never imported by generation."""
from collections import Counter
from src.t020.common import *

def main():
 cohort={r['sample_id']:r for r in read(OUT/'cohort.jsonl')};oracle={r['sample_id']:r for r in read(OUT/'oracle.jsonl')};nav={r['sample_id']:r for r in read(OUT/'auto_navigation.jsonl')};generated=read(OUT/'stage1.jsonl')+read(OUT/'automatic.jsonl');gg={(r['sample_id'],r['arm']):r for r in generated};scores={(r['sample_id'],r['arm']):r for r in read(OUT/'scores.jsonl')}
 confirmed=read(OUT/'stage1_gate.json')['observed']['confirmed_missing_ids'];missing=[sid for sid,r in oracle.items() if r['missing_status']=='missing'];recover=read(OUT/'metrics.json')['oracle']['recoverable_ids'];true_recover=read(OUT/'metrics.json')['oracle']['true_missing_recovered_ids']
 out=dict(oracle_missing_n=len(missing),confirmed_unambiguous_missing_n=len(confirmed),A_wrong_O_correct_ids=recover,confirmed_new_fact_A_wrong_O_correct_ids=true_recover,query_gap_missing_diagnostics={})
 for label,ids in [('all9_source_missing',missing),('confirmed7',confirmed),('confirmed6_O_repairs',true_recover)]:
  out['query_gap_missing_diagnostics'][label]=dict(n=len(ids),empty_gap_list_ids=[sid for sid in ids if not nav[sid]['query_state'].get('gaps')],per_arm_no_added_page_ids={a:[sid for sid in ids if not nav[sid]['selections'][a]['pages']] for a in ['Q','G','C']})
 starts={r['request_id']:r for r in read(OUT/'generation_requests.jsonl') if r['event']=='request_start'};ends={r['request_id']:r for r in read(OUT/'generation_requests.jsonl') if r['event']=='request_end'}
 out['automatic']={}
 for a in ['Q','G','C']:
  flips=[sid for sid in cohort if scores[sid,a]['score']!=scores[sid,'A']['score']]
  wins=[sid for sid in flips if scores[sid,a]['score']==1];loss=[sid for sid in flips if scores[sid,a]['score']!=1]
  reqids=[]
  for sid in cohort:reqids.extend([nav[sid]['query_call']['request_id'],nav[sid]['selections'][a]['selector_call']['request_id'],gg[sid,a]['request_id']])
  usage=[ends[rid]['response']['usage'] for rid in reqids]
  out['automatic'][a]=dict(wrong_to_right_ids=wins,right_to_wrong_ids=loss,oracle_recoverable_answer_recovery_ids=[sid for sid in recover if scores[sid,a]['score']==1],confirmed6_answer_recovery_ids=[sid for sid in true_recover if scores[sid,a]['score']==1],wrong_to_right_without_new_pages=[sid for sid in wins if not nav[sid]['selections'][a]['pages']],wrong_to_right_initial_facts_already_present=[sid for sid in wins if sid in oracle and oracle[sid]['missing_status']=='present'],wrong_to_right_NA=[sid for sid in wins if cohort[sid]['group']=='NA'],nominal_incremental_calls=180,physical_shared_query_calls=60,prompt_tokens_including_shared_query=sum(u['prompt_tokens'] for u in usage),completion_tokens_including_shared_query=sum(u['completion_tokens'] for u in usage),model_HTTP_latency_sum_seconds=sum(ends[rid]['seconds'] for rid in reqids),new_pages=sum(len(nav[sid]['selections'][a]['pages']) for sid in cohort),image_presentations=sum(len(gg[sid,a]['pages']) for sid in cohort),empty_selections=sum(not nav[sid]['selections'][a]['pages'] for sid in cohort),scope='Incremental after shared fresh A; query charged fully to each standalone method, shared physical cost counted once in whole ledger; latency is HTTP sum, not standalone online wall time')
 cdec=[d for n in nav.values() for d in n['selections']['C']['decisions']]
 out['C_checks']=dict(no_proposal_ids=[sid for sid,n in nav.items() if not n['selections']['C']['raw_decision'].get('selections')],no_applicability_check_ids=[sid for sid,n in nav.items() if not n['selections']['C']['decisions']],considered=len(cdec),accepted=sum(d['accepted'] for d in cdec),rejected=sum(not d['accepted'] for d in cdec),reason_counts=dict(Counter(reason for d in cdec for reason in d['rule_reasons'])))
 from src.t020.analyze import paired
 out['C_minus_R_answerable']=paired(scores,cohort,'C','R')
 # Count original failures and repair work as actual method cost, without hiding retries.
 origin=ROOT/'research/results/T020';original_nav={r['sample_id']:r for r in read(origin/'auto_navigation.jsonl')};original_answers={(r['sample_id'],r['arm']):r for r in read(origin/'automatic.jsonl')}
 repairs=read(origin/'controller_repair_delta.json')
 for arm in ['Q','G','C']:
  ids=[]
  for sid in cohort:ids.extend([original_nav[sid]['query_call']['request_id'],original_nav[sid]['selections'][arm]['selector_call']['request_id'],original_answers[sid,arm]['request_id']])
  for r in repairs:
   if r['arm']==arm:
    ids.append(r['new_selector_request_id'])
    if not r['reader_reused']:ids.append(r['new_generation_request_id'])
  out['automatic'][arm]['actual_including_execution_repair']=dict(logical_calls_including_shared_query=len(ids),prompt_tokens=sum(ends[r]['response']['usage']['prompt_tokens'] for r in ids),completion_tokens=sum(ends[r]['response']['usage']['completion_tokens'] for r in ids),model_HTTP_seconds=sum(ends[r]['seconds'] for r in ids))
 # Mechanism reviews quote the fixed judge; multiple independent 0327 reviews deduplicated.
 reviews={}
 for file in ['stage1_mechanism_part2.jsonl','stage1_mechanism_part1.jsonl']:
  for r in read(OUT/file):reviews[r['sample_id']]=r
 families={}
 for a in ['A','R','O']:
  vals=[]
  for sid,r in reviews.items():
   if scores[sid,a]['score']==1:continue
   vals.append((r.get('arm_error_families') or r.get('error_family_by_arm') or {}).get(a) or r.get('error_family') or 'uncertain')
  families[a]=dict(Counter(v if isinstance(v,str) else str(v) for v in vals))
 out['answerable_error_primary_family_descriptive']=families
 factrows=[]
 for file in ['automatic_fact_checks_part1.jsonl','automatic_fact_checks_part2.jsonl']:
  if (OUT/file).exists():factrows.extend(read(OUT/file))
 facts={(r['sample_id'],r['arm']):r for r in factrows}
 out['original_fact_review']={}
 for a in ['Q','G','C']:
  for label,ids in [('all9',missing),('confirmed7',confirmed),('confirmed6_O_repairs',true_recover)]:
   records=[facts[sid,a] for sid in ids if (sid,a) in facts]
   out['original_fact_review'][a+'_'+label]=dict(expected_n=len(ids),reviewed_n=len(records),fact_available_ids=[r['sample_id'] for r in records if r['fact_recovered'] is True],reader_used_ids=[r['sample_id'] for r in records if r.get('reader_used_fact') is True],uncertain_ids=[r['sample_id'] for r in records if r['fact_recovered'] not in [True,False]])
 phases={}
 for phase in ['formal_v3','auto_formal_v1']:
  ids=[rid for rid,r in starts.items() if r['label'].startswith(phase+':')]
  phases[phase]=dict(physical_requests=len(ids),wall_start_unix=min(starts[rid]['unix'] for rid in ids),wall_end_unix=max(ends[rid]['unix'] for rid in ids),wall_seconds=max(ends[rid]['unix'] for rid in ids)-min(starts[rid]['unix'] for rid in ids))
 out['generation_stage_wall']=phases
 write(OUT/'diagnostics.json',out)
 # Historical answers stay a labelled side column, never mixed into paired effects.
 write(OUT/'per_sample_summary.jsonl',[dict(sample_id=sid,group=r['group'],historical_SDP_answer_side_column=r['historical_answer'],fresh={a:dict(score=scores[sid,a]['score'],final_answer=gg[sid,a]['final_answer'],pages=gg[sid,a]['pages'],execution_failure=gg[sid,a]['execution_failure']) for a in ['A','R','O','Q','G','C'] if (sid,a) in gg}) for sid,r in cohort.items()])
 print(out)
if __name__=='__main__':main()
