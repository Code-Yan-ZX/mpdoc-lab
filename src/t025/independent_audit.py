"""Independently check the final T025 report against retained data; CPU and files only."""
import argparse
argparse.ArgumentParser(description=__doc__).parse_args()
from pathlib import Path
import json, hashlib, csv, collections, datetime
ROOT=Path(__file__).resolve().parents[2]; P=ROOT/'research/results/T025'
def js(n): return json.loads((P/n).read_text())
def jl(n): return [json.loads(x) for x in (P/n).read_text().splitlines() if x.strip()]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
errors=[]; assertions=0
def ck(ok,desc):
 global assertions
 assertions+=1
 if not ok: errors.append(desc)
def tally(rows):
 w=sum(x['direction']=='sdp_win' for x in rows);l=len(rows)-w
 return dict(n=len(rows),local_wins=w,local_losses=l,net_local=w-l)
def clean(x):
 if isinstance(x,dict): return {k:clean(v) for k,v in x.items() if k!='sample_ids'}
 if isinstance(x,list): return [clean(v) for v in x]
 return x
def eq(got,expected,label): ck(clean(got)==clean(expected), f'{label}: got {clean(got)!r}; expected {clean(expected)!r}')
co=jl('cohort.jsonl');rv=jl('reviewed224.jsonl');me=jl('mechanical_comparison.jsonl')
s=js('summary.json');a=js('audit.json');ms=js('mechanical_summary.json');d=js('derived_views.json');ra=js('summary_resource_audit.json');sa=js('source_and_score_audit.json')
report=ROOT/'research/reports/T025_report.md';text=report.read_text(); frozen_report_sha=sha(report)
for rows,label in [(co,'cohort'),(rv,'reviewed224'),(me,'mechanical')]:
 eq(len(rows),224,label+' length');eq(len({x['sample_id'] for x in rows}),224,label+' unique IDs')
eq([x['sample_id'] for x in co],[x['sample_id'] for x in rv],'review order')
eq([x['sample_id'] for x in co],[x['sample_id'] for x in me],'mechanical order')
eq([x['case_index'] for x in co],list(range(224)),'case indices')
eq([x['dataset_index'] for x in co],sorted(x['dataset_index'] for x in co),'original dataset order')
for c,r,m in zip(co,rv,me):
 sid=c['sample_id'];eq(c['direction'],r['direction'],sid+' review direction');eq(c['direction'],m['direction'],sid+' comparison direction')
 eq(c['baseline_scores']['sdp']-c['baseline_scores']['sd'],1 if c['direction']=='sdp_win' else -1,sid+' fixed score delta')
 eq(r['review_index'],c['case_index'],sid+' review index');eq(r['review_status'],'completed',sid+' status')
 loser='sd' if c['direction']=='sdp_win' else 'sdp';eq(r['losing_method'],loser,sid+' loser')
 failed=m['methods'][loser]['terminal']['execution_status']!='success';eq(r['primary_stage']=='execution',failed,sid+' execution priority')
 if r['primary_stage']=='answerability':ck(c['input']['answer'].strip().lower()=='not answerable',sid+' answerability is true NA')
 for method in ['sd','sdp']:
  mm=m['methods'][method];eq(mm['terminal']['score'],c['baseline_scores'][method],sid+' '+method+' standing score')
  eq(mm['terminal']['execution_status'],c['results_by_method'][method]['execution_status'],sid+' '+method+' execution status')
  eq(mm['terminal']['predicted_answer_v2'],c['results_by_method'][method]['predicted_answer'],sid+' '+method+' unchanged final')
  eq(r['trace_sha256'][method],mm['original_trace_stored_sha256'],sid+' '+method+' trace binding')
  eq([x['stage'] for x in mm['all_physical_requests']],['retrieval','qa','retrieval'],sid+' '+method+' actual stage order')
  eq(mm['physical_counts']['physical_generation_calls'],3,sid+' '+method+' physical calls')
  eq(len(mm['all_qa_requests']),1,sid+' '+method+' sole QA')
  for req in mm['all_physical_requests']:
   ck(not req['actual_wire_seed_present'],sid+' no transmitted seed');eq(req['actual_endpoint_from_ledger'],'http://127.0.0.1:8044/v1/chat/completions',sid+' endpoint')
  eq(m['historical_server_provenance']['gpu'],1,sid+' historical GPU')
 eq(m['first_retrieval_comparison']['same_outside_summary_prompt'],True,sid+' prompt outside summaries')
 eq(m['first_retrieval_comparison']['same_sampling_and_request_parameters'],True,sid+' first sampling and budget')
 eq(m['earliest_observable_input_divergence']['stage'],'first_retrieval_request',sid+' first input divergence')
 eq(m['first_retrieval_comparison']['same_summary_region_bytes'],False,sid+' summary divergence')
 for q in m['qa_request_comparisons']:
  eq(q['common_page_images_different'],[],sid+' common PNG equality')
  eq(q['same_sampling_and_parameters'],True,sid+' QA parameters')
fixed=tally(co);eq(fixed,dict(n=224,local_wins=130,local_losses=94,net_local=36),'fixed paired aggregate')
primary={stage:tally([r for r in rv if r['primary_stage']==stage]) for stage in ['execution','source_integrity','answerability','find','select','read','use','unknown']}
expected={'execution':(42,25),'source_integrity':(0,0),'answerability':(10,10),'find':(0,0),'select':(32,19),'read':(16,9),'use':(18,20),'unknown':(12,11)}
labels={'execution':'未形成有效终答／执行','source_integrity':'资源身份妨碍核查','answerability':'不可答前提、实体及范围','find':'必要事实未进候选','select':'必要事实在候选、未提供给QA','read':'事实已提供、读取分歧','use':'事实已读出、使用分歧','unknown':'事实或评分解释边界，无法确定'}
for stage,t in primary.items():
 w,l=expected[stage];eq((t['local_wins'],t['local_losses']),(w,l),stage+' main row')
 eq(t,s['primary_stage'].get(stage,dict(n=0,local_wins=0,local_losses=0,net_local=0)),stage+' summary agreement')
 ck(f"| {labels[stage]} | {w} | {l} | {w-l:+d} |" in text,stage+' report main table exact')
eq(sum(v['n'] for v in primary.values()),224,'mutually exclusive total');eq(sum(v['net_local'] for v in primary.values()),36,'main net36')
na={str(v):tally([c for c in co if (c['input']['answer'].strip().lower()=='not answerable')==v]) for v in [False,True]}
eq(na,s['by_NA'],'NA strata summary');eq(na['True']['net_local'],-1,'NA net');eq(na['False']['net_local'],37,'answerable net')
branches={
 'candidate_set_and_summary':tally([m for m in me if not m['candidate_comparison']['same_set']]),
 'same_candidates_summary_availability':tally([m for m in me if m['candidate_comparison']['same_set'] and not m['first_retrieval_comparison']['same_presented_order']]),
 'same_candidates_summary_text':tally([m for m in me if m['candidate_comparison']['same_set'] and m['first_retrieval_comparison']['same_presented_order']])}
eq(branches,s['earliest_input_branch_groups'],'first input branch groups');eq(sum(m['candidate_comparison']['same_set'] for m in me),144,'same candidate144');eq(branches['candidate_set_and_summary']['n'],80,'different candidate80');eq(branches['same_candidates_summary_text']['n'],133,'same presented133');eq(branches['same_candidates_summary_availability']['n'],11,'summary skipped11');eq(sum(m['candidate_comparison']['same_rank'] for m in me),0,'no identical rank')
sameqa=tally([m for m in me if m['qa_request_comparisons'][0]['same_page_set']]);eq(sameqa,d['same_qa_image_page_set'],'sameQA12 group');eq(sameqa['n'],12,'sameQA12');eq(sum(m['qa_request_comparisons'][0]['same_complete_actual_qa_payload'] for m in me),0,'no same full QA')
cap=tally([m for m in me if m['methods']['sdp']['first_accepted_navigation']['cap_removed_pages']]);eq(cap,d['local_nine_page_cap_actually_removed_pages'],'cap group');eq(cap,dict(n=20,local_wins=5,local_losses=15,net_local=-10),'cap20 5/15')
failgroups=collections.defaultdict(list)
for m in me:
 loser='sd' if m['direction']=='sdp_win' else 'sdp';t=m['methods'][loser]['terminal']
 if t['execution_status']!='success':
  reason=t['final_extraction']['reason'];g='navigation_only' if reason=='navigation_only' else 'length' if t['final_finish_reason']=='length' else 'stop_format_rejection';failgroups[g].append(m)
fail={k:tally(v) for k,v in failgroups.items()};eq(fail,s['execution_failure_groups_independent_of_review'],'original execution groups')
for g,expected_pair in [('navigation_only',(33,15)),('length',(4,8)),('stop_format_rejection',(5,2))]:eq((fail[g]['local_wins'],fail[g]['local_losses']),expected_pair,g+' split')
success=tally([m for m in me if all(v['terminal']['execution_status']=='success' for v in m['methods'].values())]);eq(success,dict(n=157,local_wins=88,local_losses=69,net_local=19),'both success157 net19')
secondary={stage:tally([r for r in rv if r['primary_stage']=='execution' and stage in r['secondary_stages']]) for stage in ['find','select','read','use','answerability']}
eq(secondary,d['execution_secondary_single_stage_nonadditive'],'nonadditive execution secondary')
for label,words in {
 'nonadditive warning':'同一病例可重叠，不能再加到+17或上表净差上',
 'scope224':'不能外推为全1091题各阶段的失败率或召回率',
 'unknown boundaries':'unknown`的23题保留原分但不强塞归因',
 'placeholder noncausal':'不能把它们的净21说成模板造成的获分',
 'cap descriptive':'净−10仅是共现账本，不是cap消融效应',
 'find zero not cache zero':'不能从该0推出缓存候选的因果效应为0',
 'source limitation':'历史摘要生成的每页完整raw未保存',
 'negative use':'使用事实净−2',
 '0705 scope':'当前20页可核Figure1–12',
 '0705 no visual advantage':'不能据此声称本地完整读图更强',
 'fixed baseline':'固定T021-v2未重跑、未重抽、未改分',
 'no component causal gain':'现有实验尚不支持该主张'
 }.items():ck(words in text,label+' retained in final prose')
exposure={method:collections.Counter(c['direction'] for c in ra['cases'] if c['methods'][method]['actual_first_navigation_placeholder_pages']) for method in ['sd','sdp']}
eq(exposure['sd'],collections.Counter(sdp_win=69,sdp_loss=48),'actual wire117');eq(sum(exposure['sd'].values()),117,'wire placeholder117');eq(sum(exposure['sdp'].values()),0,'local wire placeholders0')
resource={m:ra['global_existing_resource_inventory'][m]['counts'] for m in ['sd','sdp']}
eq(resource['sd'],dict(documents=135,pages=6522,exact_placeholder_pages=271,empty_pages=12,documents_with_placeholder=81),'official resource271/12');eq(resource['sdp'],dict(documents=135,pages=6522,exact_placeholder_pages=0,empty_pages=0,documents_with_placeholder=0),'local resource0')
# Independently read all 2182 fixed score rows, without parser rerun or judgment.
fullscores={method:{x['sample_id']:x['score'] for x in [json.loads(z) for z in (ROOT/f'research/results/T021/revision_v2/formal/{method}/scores.jsonl').read_text().splitlines() if z.strip()]} for method in ['sd','sdp']}
for method,n in [('sd',628),('sdp',664)]:eq(len(fullscores[method]),1091,method+' full1091');eq(sum(fullscores[method].values()),n,method+' original correct')
eq(set(fullscores['sd']),set(fullscores['sdp']),'same fullpopulation identity')
cross=collections.Counter((fullscores['sd'][sid],fullscores['sdp'][sid]) for sid in fullscores['sd']);eq(cross,collections.Counter({(1,1):534,(0,0):333,(0,1):130,(1,0):94}),'full fixed overlap')
eq({sid for sid in fullscores['sd'] if fullscores['sd'][sid]!=fullscores['sdp'][sid]},{x['sample_id'] for x in co},'all and only discordances retained')
for c in co:
 for method in ['sd','sdp']:eq(c['baseline_scores'][method],fullscores[method][c['sample_id']],c['sample_id']+' original fixed score identity')
eq(a['passed'],True,'main audit passed');eq(a['complete'],True,'main audit complete');eq(a['errors'],[],'main audit no errors');eq(a['counts'],dict(protected_files=2613,case_pairs=224,reviews=224,original_quotes_checked=534,visual_evidence_references=251),'main audit evidence counts');eq(a['assertions'],8448,'main audit8448');eq(a['manual_correctness_labels_added'],0,'no manual labels')
for data,keys,label in [(s,['new_generation_requests','new_judge_requests','gpu_calls'],'summary'),(d,['new_generation_requests','new_judge_requests','gpu_calls'],'derived'),(a,['new_model_or_api_calls'],'mainaudit'),(ra,['new_generation_requests','new_judge_requests'],'resource'),(sa,['new_model_calls','new_judge_calls'],'source')]:
 for k in keys:eq(data[k],0,label+' zero '+k)
eq(sa['gpu_used'],False,'noGPU');eq(sa['verified_score_bindings'],2182,'source audit2182')
# Verify every current input advertised by the final outputs (no circular manifest).
bindings={}
for data,key,label in [(a,'sources','mainaudit sources'),(a,'review_sources','mainaudit reviews'),(d,'inputs','derived inputs'),(sa,'input_sha256','source inputs'),(ra,'inputs','resource inputs')]:
 for name,expected_hash in data[key].items():
  p=Path(name);ck(p.is_file(),label+' exists '+name)
  if p.is_file():
   actual=sha(p);eq(actual,expected_hash,label+' currenthash '+name);bindings[str(p)]=actual
eq(sha(P/'case_paths.csv'),d['case_paths_sha256'],'current LF CSV hash')
ck(b'\r\n' not in (P/'case_paths.csv').read_bytes(),'CSV LF-only')
with (P/'case_paths.csv').open(newline='') as f: csvrows=list(csv.DictReader(f))
eq(len(csvrows),224,'CSV224');eq([r['sample_id'] for r in csvrows],[r['sample_id'] for r in co],'CSV original order')
for c,r,cr in zip(co,rv,csvrows):
 for k in ['sample_id','direction','primary_stage','subtype','confidence']:eq(cr[k],r[k],c['sample_id']+' CSV '+k)
 for method in ['sd','sdp']:eq(cr[f'fixed_{method}_score'],str(c['baseline_scores'][method]),c['sample_id']+' CSV fixed '+method)
eq(sha(ROOT/'src/t025/compare.py'),ms['source_sha256'],'mechanical checker hash');eq(sha(P/'cohort.jsonl'),ms['cohort_sha256'],'mechanical cohort hash');eq(sha(P/'mechanical_comparison.jsonl'),ms['comparison_sha256'],'mechanical output hash')
eq(sha(ROOT/'src/t025/summary_resource_audit.py'),ra['source_sha256'],'resource checker hash')
for name in ['summary.json','audit.json','derived_views.json','source_and_score_audit.json','summary_resource_audit.json','mechanical_summary.json','mechanical_comparison.jsonl','reviewed224.jsonl','cohort.jsonl','case_paths.csv','reviews_a.jsonl','reviews_b.jsonl','reviews_c.jsonl','root_tail_unused_navigation_audit.json','baseline_snapshot.json','review_schema.json','review_assignments.json']:
 bindings[str(P/name)]=sha(P/name)
for name in ['report.py','export.py','compare.py','audit.py','summary_resource_audit.py','independent_audit.py']:
 bindings[str(ROOT/'src/t025'/name)]=sha(ROOT/'src/t025'/name)
bindings[str(report)]=frozen_report_sha;eq(sha(report),frozen_report_sha,'report unchanged during independent check')
out=dict(version='T025_independent_final_report_audit_v1',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reviewer='candidate_runner',passed=not errors,assertions=assertions,errors=errors,report_path=str(report),report_sha256=frozen_report_sha,report_source_sha256=bindings[str(ROOT/'src/t025/report.py')],export_source_sha256=bindings[str(ROOT/'src/t025/export.py')],scope='Independent final arithmetic, identity, current source binding, CSV agreement and prose-boundary audit; no new correctness labels.',fixed_population=dict(n=1091,sd_correct=628,sdp_correct=664,both_correct=534,both_wrong=333),fixed_discordances=fixed,primary_stage=primary,first_input_branch_groups=branches,execution_failure_groups=fail,both_success=success,execution_secondary_nonadditive=secondary,actual_same_QA_page_set=sameqa,actual_same_complete_QA_payloads=0,local_cap_removed=cap,summary_resource_counts=resource,actual_wire_placeholder_exposure={m:dict(v) for m,v in exposure.items()},historical_requests=dict(sd=672,sdp=672,total=1344,seed_transmitted=0,endpoint='http://127.0.0.1:8044/v1/chat/completions',historical_gpu=1),new_generation_requests=0,new_judge_requests=0,new_embedding_requests=0,gpu_calls=0,main_audit_reference=dict(path=str(P/'audit.json'),sha256=sha(P/'audit.json'),assertions=a['assertions'],counts=a['counts'],protected_assets_verification='The current complete main audit rehashed 2613 assets; this final arithmetic pass binds that result and source hashes rather than duplicating that full-file scan.'),limitations=['224 fixed discordances only; not full1091 stage error or recall rates.','Stage labels describe retained trace paths; they are not independent component causal effects.','Execution secondary stages overlap and must not be added to the execution primary row.','271 static placeholder pages and117 exposed cases are descriptive counts, not score contributions.','Unknown23 and negative use net−2 are preserved with fixed original scores.','0705 retained PDF20pages/contents21–23 limits full-publication figure claims; onlyFigure1–12 are currently verifiable.','No fresh generation, judgment, parser extraction, embedding search or GPU action was performed.'],sources_sha256=bindings)
correction=Path('/home/yzx/doct/artifacts/T025/independent_final_audit_correction/correction.json')
if correction.is_file():
 note=json.loads(correction.read_text())
 out['audit_checker_correction']={'path':str(correction),'sha256':sha(correction),'corrected_checker_path':str(ROOT/'src/t025/independent_audit.py'),'corrected_checker_sha256':sha(ROOT/'src/t025/independent_audit.py'),'original_failed_json_sha256_from_original_tool_output':note['original_failed_audit_sha256_from_original_tool_output'],'first_failed_bytes_unavailable':True,'reproduction_explicitly_marked':True,'scientific_data_changed':False}
p=P/'independent_final_audit.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(passed=out['passed'],assertions=assertions,errors=errors,report_sha256=frozen_report_sha,audit_path=str(p),audit_sha256=sha(p)),ensure_ascii=False))
