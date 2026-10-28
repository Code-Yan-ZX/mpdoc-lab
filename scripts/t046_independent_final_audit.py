"""Read-only T046 audit. No client creation, network/API, or server operations."""
from __future__ import annotations
import sys
sys.path.insert(0,'/home/yzx/doct/mpdoc-lab')
import json, pathlib, gzip, hashlib, math, time, datetime, collections, traceback, io, base64
from contextlib import redirect_stdout
from types import SimpleNamespace
import numpy as np
from src.t046.common import load_frozen, digest, encoded, sha, rows, read_wire, COST_FIELDS, OUTCOME_FIELDS, PUBLIC_GENERATION_FIELDS, FINAL_EXTRACTION_FIELDS, process_identity
from src.t046.prepare import evaluator_functions
from src.t021_revision.response import extract_final
ROOT=pathlib.Path('/home/yzx/doct/mpdoc-lab'); OUT=ROOT/'research/results/T046'; ART=pathlib.Path('/home/yzx/doct/artifacts/T046')
RECEIPT=OUT/'independent_final_audit.json'; EXPECTED={'interface':6,'formal':160}
ERRORS=[]; CHECKS=collections.Counter(); WIRE_SPECS={}; PER_CASE=[]
def check(value,name,**detail):
 CHECKS[name]+=1
 if not value:ERRORS.append(dict(check=name,**detail))
 return value
def unique(items,name):
 d={}
 for r in items:
  k=r['sample_id'];check(k not in d,'unique_'+name,sample_id=k);d[k]=r
 return d
def numeric(x):return type(x) in (int,float) and math.isfinite(x)
def binary(x):return type(x) is int and x in (0,1)
def wire(spec):
 p=pathlib.Path(spec['path']);b=p.read_bytes();check(hashlib.sha256(b).hexdigest()==spec['sha256'],'wire_compressed_or_raw_SHA',path=str(p))
 data=gzip.decompress(b) if p.suffix=='.gz' else b
 if spec.get('decoded_sha256'):check(hashlib.sha256(data).hexdigest()==spec['decoded_sha256'],'wire_decoded_SHA',path=str(p))
 obj=json.loads(data);WIRE_SPECS[str(p)]=dict(sha256=hashlib.sha256(b).hexdigest(),decoded_sha256=hashlib.sha256(data).hexdigest(),bytes=len(b))
 if spec.get('original_path'):check(sha(spec['original_path'])==spec['original_sha256']==spec['sha256'],'copied_original_wire_exact_SHA',path=str(p))
 return obj

def events(es,name):
 st,en={},{}
 for e in es:
  check(e['event'] in ('start','end'),'known_event_type',journal=name)
  target=st if e['event']=='start' else en;k=e['request_id'];check(k not in target,'unique_request_event',journal=name,request_id=k);target[k]=e
 check(st.keys()==en.keys(),'no_pending_requests',journal=name)
 return st,en

def objectify(o):
 if isinstance(o,dict):return SimpleNamespace(**{k:objectify(v) for k,v in o.items()})
 if isinstance(o,list):return [objectify(v) for v in o]
 return o

class OfflineReplay:
 def __init__(self,mapping):self.mapping=mapping;self.calls=[]
 def create(self,**payload):
  key=digest(payload);self.calls.append(key)
  if key not in self.mapping:raise ValueError('No exact persisted judge request matches reconstructed evaluator prompt')
  body=self.mapping[key]['body'];return objectify(body)

def replay(functions,truth,pred,mapping,raw,sid,label):
 inp=truth['input'];k=(inp['doc_id'],inp['question']);ex={(*k,functions['normalize_pages'](inp.get('evidence_pages',[]))):inp};wrapper=OfflineReplay(mapping)
 with redirect_stdout(io.StringIO()):
  res=functions['process_item'](dict(input=inp,final_answer=pred,processed_response=pred),wrapper,'gpt-6-luna',ex,{k:[inp]},512,0,True)
 check(len(wrapper.calls)==1,'offline_evaluator_exact_one_call',sample_id=sid,label=label)
 check(encoded(res)==encoded(raw),'offline_evaluator_raw_reproduced_exactly',sample_id=sid,label=label)
 check(raw.get('ground_truth')==inp['answer'] and raw.get('doc_id')==inp['doc_id'] and raw.get('question')==inp['question'] and raw.get('predicted_answer')==pred and not raw.get('error'),'raw_judgment_full_GT_and_prediction_binding',sample_id=sid,label=label)
 explanation=json.loads(raw['explanation']);value=explanation.get('binary_correctness');check(type(value) in (int,float) and value in (0,1) and binary(raw.get('score')) and value==raw['score'],'strict_numeric_binary_judge_label',sample_id=sid,label=label)
 return wrapper.calls[0] if wrapper.calls else None

def prepare_judge_mapping(st,en,label):
 mapping={}
 for rid,s in st.items():
  req=wire(s['request']);check(digest(req)==s['payload_sha256'],'judge_payload_SHA',journal=label,request_id=rid)
  check(req.get('model')=='gpt-6-luna' and type(req.get('max_tokens')) is int and req['max_tokens']==512 and type(req.get('temperature')) in (int,float) and req['temperature']==0,'judge_config',journal=label,request_id=rid)
  e=en.get(rid)
  if not e:continue
  outcome=e.get('outcome')
  if label=='reference':
   received=bool(e.get('success'))
  else:received=outcome=='received'
  if not received:
   check(label!='reference' and outcome=='transport_error' and e.get('error_type') in ('APIConnectionError','APITimeoutError'),'only_explicit_allowed_judge_transport_retry',journal=label,request_id=rid)
   continue
  body=wire(e['response']);choices=body.get('choices',[]);check(len(choices)==1 and choices[0].get('finish_reason')=='stop','judge_normal_single_completion',journal=label,request_id=rid)
  parsed=json.loads(choices[0]['message']['content']);val=parsed.get('binary_correctness');check(type(val) in (int,float) and val in (0,1),'judge_wire_binary_numeric',journal=label,request_id=rid)
  if label=='reference':check(e.get('success') is True and e.get('finish_reason')=='stop','reference_judge_successful_SDK_receipt_status_not_persisted',journal=label,request_id=rid)
  else:check(e.get('status_code')==200,'judge_HTTP200',journal=label,request_id=rid)
  check(e.get('usage')==body.get('usage'),'judge_raw_usage_once_binding',journal=label,request_id=rid)
  mapping[digest(req)]=dict(body=body,request_id=rid,start=s,end=e)
 return mapping

def check_configuration(j,arm,ph,sid):
 for k,v in dict(arm=arm,plan_sha256=ph,judge_model='gpt-6-luna',judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,evaluator_sha256='f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21',unresolved_judge=False).items():check(j.get(k)==v,'standing_judgment_configuration',sample_id=sid,field=k)
 check(type(j.get('add_notanswerable')) is bool and type(j.get('judge_temperature')) in (int,float),'standing_judge_configuration_types',sample_id=sid)
 check(binary(j.get('score')),'settled_integer_binary_score',sample_id=sid)

def cost_from(s,e,body):
 u=body.get('usage');known=isinstance(u,dict);u=u if known else {}
 return dict(calls=1,request_ids=[s['request_id']],prompt_tokens=u.get('prompt_tokens',0),completion_tokens=u.get('completion_tokens',0),unknown_usage_calls=int(not known),image_exposures=s['image_count']*s['n'],model_http_seconds=e['seconds'],length_choices=sum(c.get('finish_reason')=='length' for c in body.get('choices',[])))

def check_generation(result,public,s,e,expected_payload,label):
 sid=public['sample_id'];req=wire(s['request']);body=wire(e['response']);check(encoded(req)==encoded(expected_payload),'actual_full_payload_and_seed_exact_match',sample_id=sid,label=label)
 check(digest(req)==s['payload_sha256'] and req.get('seed')==public['seed'],'actual_payload_SHA_seed',sample_id=sid,label=label)
 for k in ('sample_id','split','arm','plan_sha256','payload_sha256','n','image_count','seed'):
  check(s.get(k)==e.get(k),'generation_end_start_identity',sample_id=sid,label=label,field=k)
 check(s['sample_id']==sid and s['split']==public['split'] and s.get('step')==1 and s.get('stage')=='qa' and s.get('n')==1,'one_QA_one_candidate_per_sample',sample_id=sid,label=label)
 check(e.get('outcome')=='received' and e.get('status_code')==200 and len(body.get('choices',[]))==1,'known_received_generation_HTTP200_one_choice',sample_id=sid,label=label)
 check(e.get('choices_count')==len(body.get('choices',[])) and e.get('finish_reasons')==[c.get('finish_reason') for c in body.get('choices',[])],'actual_completion_counts',sample_id=sid,label=label)
 check(e.get('usage')==body.get('usage'),'generation_raw_usage_binding',sample_id=sid,label=label)
 images=[]
 for msg in req['messages']:
  if isinstance(msg['content'],list):
   for p in msg['content']:
    if p.get('type')=='image_url':
     url=p['image_url']['url'];check(url.startswith('data:image/png;base64,'),'actual_image_is_PNG',sample_id=sid,label=label);b=base64.b64decode(url.split(',',1)[1],validate=True);images.append(dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
 check(images==s.get('images') and len(images)==s['image_count'],'actual_PNG_image_block_identity',sample_id=sid,label=label)
 check(len(images)==len(result['pages_for_qa']),'reader_page_image_count',sample_id=sid,label=label)
 choice=body['choices'][0];final=extract_final(choice['message'].get('content') or '',finish_reason=choice.get('finish_reason'))
 check(result.get('final_extraction')==final and result.get('predicted_answer')==final['answer'] and result.get('final_finish_reason')==choice.get('finish_reason') and result.get('execution_status')==('success' if final['status']=='success' else 'failed'),'actual_response_fixed_parser_outcome_replay',sample_id=sid,label=label)
 cc=cost_from(s,e,body)
 for k,v in cc.items():check(result.get(k)==v,'one_count_generation_cost',sample_id=sid,label=label,field=k)
 return cc

def sum_cost(rs):
 result={k:sum(r[k] for r in rs) for k in ('calls','prompt_tokens','completion_tokens','image_exposures','unknown_usage_calls','length_choices','model_http_seconds')}
 result['tokens']=result['prompt_tokens']+result['completion_tokens'];return result

def paired_independent(cases,js,refs):
 a=np.array([refs[c['sample_id']]['judgment']['score'] for c in cases],dtype=np.int64);b=np.array([js[c['sample_id']]['score'] for c in cases],dtype=np.int64);diff=b-a
 wins=int(np.sum(diff==1));losses=int(np.sum(diff==-1));n=len(cases);discord=wins+losses
 p2=min(1.,2*sum(math.comb(discord,k) for k in range(min(wins,losses)+1))/2**discord) if discord else 1.
 p1=sum(math.comb(discord,k) for k in range(wins,discord+1))/2**discord if discord else 1.
 keys=sorted({c['pdf_sha256'] for c in cases});groups=[[i for i,c in enumerate(cases) if c['pdf_sha256']==k] for k in keys];counts=np.array([len(g) for g in groups],dtype=np.int64);sums=np.array([int(sum(diff[g])) for g in groups],dtype=np.int64)
 seed=20261028046 if cases[0]['split']=='formal' else 20261028047
 rng=np.random.default_rng(seed);draw=rng.integers(0,len(groups),size=(20000,len(groups)));boot=100*sums[draw].sum(axis=1)/counts[draw].sum(axis=1);ci=np.quantile(boot,[.025,.975],method='linear')
 return dict(n=n,pdf_clusters=len(keys),a_correct=int(sum(a)),b_correct=int(sum(b)),b_wins=wins,b_losses=losses,both_correct=int(np.sum((a==1)&(b==1))),both_incorrect=int(np.sum((a==0)&(b==0))),net_correct=wins-losses,net_percentage_points=100*(wins-losses)/n,mcnemar_exact_two_sided_p=p2,b_greater_exact_one_sided_p=p1,cluster_bootstrap_ci95_low_pp=float(ci[0]),cluster_bootstrap_ci95_high_pp=float(ci[1]),bootstrap_replicates=20000,bootstrap_seed=seed)

def run():
 started=time.time();complete=OUT/'workflow_complete.json';sp=OUT/'summary.json'
 if not complete.exists() or not sp.exists() or json.load(sp.open()).get('status')!='complete':raise RuntimeError('Complete-denominator gate not passed; no partial correctness inspected or computed')
 summary=json.load(sp.open());workflow=json.load(complete.open());sources_before={str(p):sha(p) for p in [OUT/'results.jsonl',OUT/'judgments.jsonl',OUT/'generation_requests.jsonl',OUT/'judge_requests.jsonl',OUT/'generation_budget.json',OUT/'judge_budget.json',sp,complete]}
 check(summary['status']=='complete' and summary['validation_errors']==[],'complete_summary_gate')
 plan,ph,publics=load_frozen();freeze=json.load((OUT/'freeze.json').open());check(ph==summary['plan_sha256'],'summary_frozen_plan_binding')
 public=unique(publics,'public');truth=unique(rows(plan['artifacts']['truth_cases']['path']),'truth');refs=unique(rows(plan['artifacts']['reference_cases']['path']),'reference');pubgens=unique(rows(plan['artifacts']['reference_public_generations']['path']),'public_reference_projection');results=unique(rows(OUT/'results.jsonl'),'result');js=unique(rows(OUT/'judgments.jsonl'),'judgment')
 check(list(public)==list(truth)==list(refs)==list(pubgens),'all_frozen_166_identities_and_order');check(set(public)==set(results)==set(js) and len(public)==166,'all_166_result_judgment_denominator')
 check(dict(collections.Counter(c['split'] for c in publics))==EXPECTED,'six_interface_160_formal')
 original=unique(rows(plan['artifacts']['original_cases']['path']),'original_case');live_g=unique(rows(ROOT/'research/results/T045/arms/C_hybrid/results.jsonl'),'original_live_C');live_j=unique([j for j in rows(ROOT/'research/results/T045/judgments.jsonl') if j['arm']=='C_hybrid'],'original_live_C_judgment')
 check(set(original)==set(public),'reference_original_166_identities')
 st,en=events(rows(OUT/'generation_requests.jsonl'),'new_generation');ost,oen=events(rows(plan['artifacts']['reference_generation_requests']['path']),'reference_generation');jst,jen=events(rows(OUT/'judge_requests.jsonl'),'new_judge');ojst,ojen=events(rows(plan['artifacts']['reference_judge_requests']['path']),'reference_judge')
 check(len(st)==49 and len(ost)==166,'49_new_and_166_original_physical_calls')
 check(all(e['unix']<=plan['frozen_unix'] for e in oen.values()),'all_reference_inferences_precede_new_freeze');check(set(st).isdisjoint(ost),'old_and_new_request_ID_disjoint');check(dict(collections.Counter(s['split'] for s in st.values()))=={'interface':3,'formal':46},'new_generation_3_interface_46_formal')
 for name,ss,path,limit in [('generation',st,OUT/'generation_budget.json',166),('judge',jst,OUT/'judge_budget.json',220)]:
  a=json.load(path.open());jp=OUT/(name+'_requests.jsonl');check(a['plan_sha256']==ph and a['reserved']==len(ss) and a['journal_sha256']==sha(jp) and len(ss)<=limit,'cumulative_budget_anchor_full_journal_not_split_reset',journal=name)
  times=[x['unix'] for x in ss.values()];check(times==sorted(times) and all(plan['frozen_unix']<=t<plan['deadline_unix'] for t in times),'requests_within_frozen_deadline',journal=name)
 check(set(jst)==set(range(1,len(jst)+1)),'judge_cumulative_contiguous_physical_sequence')
 bylabel=collections.defaultdict(list)
 for s in jst.values():bylabel[s['label']].append(s)
 for lab,rr in bylabel.items():
  check(len(rr)<=2 and [r['attempt'] for r in rr]==list(range(1,len(rr)+1)) and len({r['payload_sha256'] for r in rr})==1,'judge_explicit_retry_limits',label=lab)
  if len(rr)==2:check(jen[rr[0]['request_id']].get('outcome')=='transport_error' and jen[rr[0]['request_id']].get('error_type') in ('APIConnectionError','APITimeoutError'),'judge_retry_only_connection_timeout',label=lab)
 judge_map=prepare_judge_mapping(jst,jen,'new');original_judge_map=prepare_judge_mapping(ojst,ojen,'reference');functions=evaluator_functions();new_linked=set();old_linked=set();judge_linked=set();reuse_counts=collections.Counter();label_counts=collections.Counter();source_counts=collections.Counter();reference_replay_ids=set();source_decision_changed=collections.Counter();full_hash_vs_projection_different=0
 for sid,c in public.items():
  before=len(ERRORS)
  try:
   tr,ref,rg,r,j=truth[sid],refs[sid],pubgens[sid],results[sid],js[sid];old,oj=ref['generation'],ref['judgment'];full_old=digest(old);provenance=ref['reference_provenance']
   check(original[sid]['input']==tr['input']==ref['input'],'full_original_GT_unchanged',sample_id=sid)
   check(c['input_sha256']==r['input_sha256']==old['input_sha256']==digest(tr['input']) and c['pdf_sha256']==tr['pdf_sha256']==ref['pdf_sha256']==r['pdf_sha256']==old['pdf_sha256'],'full_input_GT_PDF_SHA_binding',sample_id=sid)
   check(c['sample_id']==tr['sample_id']==r['sample_id']==j['sample_id'] and c['split']==tr['split']==ref['split']==r['split']==j['split'],'case_split_identity',sample_id=sid)
   check(r['arm']==plan['arm'] and r['plan_sha256']==ph and old['arm']=='C_hybrid' and old['plan_sha256']==plan['reference_plan_sha256'],'generation_method_plan_identity',sample_id=sid)
   check(c['seed']==original[sid]['seed']==20261028+original[sid]['dataset_index'],'original_preselected_seed_unchanged',sample_id=sid)
   check(c['doc_id']==tr['input']['doc_id'] and c['question']==tr['input']['question'],'public_question_private_truth_identity',sample_id=sid)
   check(old==live_g[sid] and oj==live_j[sid],'full_original_C_result_and_judgment_unchanged',sample_id=sid)
   check(sha(old['trace_path'])==old['trace_sha256']==sha(provenance['trace_path'])==provenance['trace_sha256'],'original_and_copied_trace_full_SHA',sample_id=sid)
   check(provenance['original_generation_sha256']==rg['original_generation_sha256']==full_old and provenance['original_judgment_sha256']==digest(oj),'full_original_result_SHA_binding',sample_id=sid)
   projection={k:old[k] for k in PUBLIC_GENERATION_FIELDS if k in old}
   if isinstance(projection.get('final_extraction'),dict):projection['final_extraction']={k:projection['final_extraction'][k] for k in FINAL_EXTRACTION_FIELDS if k in projection['final_extraction']}
   check(rg['generation']==projection and rg['projection_sha256']==digest(projection),'public_generation_projection_distinguished_from_full_original',sample_id=sid)
   full_hash_vs_projection_different+=full_old!=rg['projection_sha256']
   check(j['generation_fingerprint']==digest(dict(result=r,input=tr['input'],pdf_sha256=tr['pdf_sha256'])) and j['result_sha256']==digest(r) and oj['generation_fingerprint']==digest(dict(result=old,input=tr['input'],pdf_sha256=tr['pdf_sha256'])),'generation_GT_fingerprints',sample_id=sid)
   check_configuration(j,plan['arm'],ph,sid);check_configuration(oj,'C_hybrid',plan['reference_plan_sha256'],sid)
   check(j['predicted_answer']==r['predicted_answer'] and oj['predicted_answer']==old['predicted_answer'],'grade_prediction_identity',sample_id=sid)
   check(r.get('outcome_known') is True and r['execution_status'] in ('success','failed') and r.get('known_execution_failure') is (r['execution_status']=='failed') and j.get('execution_failure') is (r['execution_status']=='failed'),'unknown_not_zero_and_known_failure_overlay',sample_id=sid)
   target=wire(c['target_payload_spec']);check(digest(target)==c['target_payload_sha256']==r['target_payload_sha256'] and target['seed']==c['seed'],'frozen_target_full_payload_and_seed',sample_id=sid)
   check(target.get('model')=='docmemo-model' and target.get('max_tokens')==16384 and target.get('temperature')==.1 and target.get('top_p')==.001 and target.get('repetition_penalty')==1.05 and target.get('chat_template_kwargs')=={'enable_thinking':False} and target.get('n',1)==1 and target.get('stream') is False,'fixed_generation_configuration',sample_id=sid)
   ranking=json.load(open(c['ranking_path']));allzero=all(p['bm25_score']==0 for p in ranking['pages']);pure=sorted(ranking['pages'],key=lambda p:(-p['colqwen_score'],p['page_1based']));newpages=sorted(p['page_1based'] for p in pure[:8]) if allzero else ranking['selected_reader_pages'];oldpages=ranking['selected_reader_pages'];changed=newpages!=oldpages
   check(c['bm25_all_zero']==allzero and c['selected_reader_pages']==newpages and c['original_reader_pages']==oldpages and c['pages_changed']==changed and c['reuse_generation']==(not changed),'independent_source_only_page_rule',sample_id=sid)
   source_decision_changed[(c['split'],changed)]+=1
   rid=old['request_ids'][0];old_linked.add(rid);oldreq=wire(ost[rid]['request']);check(digest(oldreq)==c['reference_payload_sha256'],'actual_original_payload_binding',sample_id=sid);check(encoded(target)==encoded(oldreq) if not changed else encoded(target)!=encoded(oldreq),'full_payload_equality_exactly_defines_117_reuses',sample_id=sid)
   check_generation(old,c,ost[rid],oen[rid],oldreq,'original_C');check(old['pages_for_qa']==oldpages,'original_C_page_binding',sample_id=sid)
   if not changed:
    reuse_counts[c['split']]+=1;check(r['generation_source']=='reference_reuse' and r['reference_generation_sha256']==full_old and r['reference_generation_sha256']!=rg['projection_sha256'],'reused_result_binds_full_not_projection_SHA',sample_id=sid)
    for k in OUTCOME_FIELDS+COST_FIELDS:
     if k in old:check(r.get(k)==old[k],'reuse_preserves_original_outcome_and_full_cost',sample_id=sid,field=k)
    check(r['new_http_calls']==0 and r['reused_http_calls']==1 and r['new_request_ids']==[] and r['reference_request_ids']==old['request_ids'],'explicit_reuse_never_fake_new_HTTP',sample_id=sid)
   else:
    ids=r['new_request_ids'];check(len(ids)==1 and r['request_ids']==ids and r['generation_source']=='new_http' and r['new_http_calls']==1 and r['reused_http_calls']==0 and r['reference_request_ids']==[],'new_result_exact_one_fresh_HTTP',sample_id=sid);nr=ids[0];new_linked.add(nr);check_generation(r,c,st[nr],en[nr],target,'new_C2');check(r['pages_for_qa']==newpages,'new_C2_page_binding',sample_id=sid)
   if old['execution_status']=='failed':check(oj['score']==0 and oj['execution_failure'] is True and oj['judgment_source']=='execution_failure_zero' and ref['raw_judgment'] is None,'original_known_failure_zero_without_judge',sample_id=sid)
   else:
    check(oj['execution_failure'] is False and oj['judgment_source']=='standing_evaluator','original_standing_raw_source',sample_id=sid)
    original_raw=wire(dict(path=oj['raw_result_path'],sha256=oj['raw_result_sha256']));check(encoded(original_raw)==encoded(ref['raw_judgment']),'original_raw_judgment_file_full_SHA_and_frozen_copy',sample_id=sid)
    proof_ids=provenance['original_judge_request_ids'];check(len(proof_ids)==1 and proof_ids[0] in ojst,'explicit_original_judge_proof_ID_bound',sample_id=sid);proof_id=proof_ids[0];proof_payload=wire(ojst[proof_id]['request']);proof_mapping={digest(proof_payload):dict(body=wire(ojen[proof_id]['response']),request_id=proof_id)}
    key=replay(functions,tr,old['predicted_answer'],proof_mapping,ref['raw_judgment'],sid,'original_C');reference_replay_ids.add(proof_id);check(ref['raw_judgment']['score']==oj['score'],'original_raw_score_binding',sample_id=sid)
   label_counts[j['judgment_source']]+=1;source_counts[r['generation_source']]+=1
   if j['judgment_source']=='execution_failure_zero':check(r['generation_source']=='new_http' and r['execution_status']=='failed' and j['score']==0 and j['raw_judgment'] is None and j['new_judge_physical_requests']==0 and j['judge_request_ids']==[],'new_known_failure_zero_without_judge',sample_id=sid)
   elif j['judgment_source']=='reference_judgment_reuse':
    check(tr['input']==ref['input'] and r['predicted_answer']==old['predicted_answer'] and r['execution_status']==old['execution_status'] and j['reference_generation_sha256']==full_old and j['reference_judgment_sha256']==digest(oj) and j['reference_provenance']==provenance and j['score']==oj['score'] and j['raw_judgment']==ref['raw_judgment'] and j['judge_request_ids']==[] and j['new_judge_physical_requests']==0,'judge_reuse_full_native_input_GT_prediction_and_raw_identity',sample_id=sid)
   elif j['judgment_source']=='standing_evaluator':
    check(r['execution_status']=='success','fresh_judge_only_known_success',sample_id=sid);key=replay(functions,tr,r['predicted_answer'],judge_map,j['raw_judgment'],sid,'new_C2');last=judge_map[key]['request_id'];label=f'grade:{plan["arm"]}:{sid}:{j["generation_fingerprint"]}';attempts=bylabel[label];ids=[v['request_id'] for v in attempts];judge_linked.update(ids);check(j['judge_request_ids']==ids and j['new_judge_physical_requests']==len(ids) and ids[-1]==last and j['raw_judgment']['score']==j['score'],'fresh_judge_physical_attribution_and_score',sample_id=sid)
   else:check(False,'known_judgment_source',sample_id=sid)
   PER_CASE.append(dict(sample_id=sid,split=c['split'],new_generation=changed,generation_source=r['generation_source'],result_sha256=digest(r),truth_sha256=digest(tr['input']),full_original_generation_sha256=full_old,public_projection_sha256=rg['projection_sha256'],new_judgment_sha256=digest(j),original_judgment_sha256=digest(oj),target_payload_sha256=c['target_payload_sha256'],reference_payload_sha256=c['reference_payload_sha256'],score=j['score'],original_score=oj['score'],judgment_source=j['judgment_source'],checks_passed=len(ERRORS)==before))
  except Exception as exc:ERRORS.append(dict(check='case_audit_exception',sample_id=sid,error_type=type(exc).__name__,error=str(exc)));PER_CASE.append(dict(sample_id=sid,checks_passed=False,error_type=type(exc).__name__))
 check(new_linked==set(st),'all_new_HTTP_exactly_once_attributed');check(old_linked==set(ost),'all_original_HTTP_exactly_once_attributed');check(judge_linked==set(jst),'all_new_judge_HTTP_exactly_once_attributed');check(dict(reuse_counts)=={'interface':3,'formal':114},'117_reuses_3_interface_114_formal');check(source_counts=={'new_http':49,'reference_reuse':117},'166_method_samples_49_new_117_reuse');check(full_hash_vs_projection_different==166,'full_original_SHA_never_confused_with_projection_SHA')
 check(len({s['sample_id'] for s in st.values()})==49 and all(s['attempt']==1 and s['sdk_max_retries']==0 for s in st.values()),'generation_one_attempt_no_retry')
 formal_starts=[s['unix'] for s in st.values() if s['split']=='formal'];interface_ends=[e['unix'] for e in en.values() if e['split']=='interface'];interface_judge_ends=[e['unix'] for e in jen.values() if ':mmlb-' in e.get('label','') and any(c['split']=='interface' and c['sample_id'] in e.get('label','') for c in publics)];check(min(formal_starts)>=max(interface_ends+interface_judge_ends),'formal_started_after_interface_observed_calls_settled')
 costs={};metrics={}
 for split in ('interface','formal'):
  cases=[c for c in publics if c['split']==split];rs=[results[c['sample_id']] for c in cases];original_rs=[refs[c['sample_id']]['generation'] for c in cases];new=[r for r in rs if r['generation_source']=='new_http'];reused=[r for r in rs if r['generation_source']=='reference_reuse'];costs[split]=dict(original_C_full_method=sum_cost(original_rs),new_C2_physical=sum_cost(new),reused_C_attributed=sum_cost(reused),full_C2_attributed=sum_cost(rs))
  accounting=summary['request_accounting']['by_split'][split]
  for key,kind in [('genuinely_new_physical_generation','new_C2_physical'),('reused_reference_attributed_generation','reused_C_attributed'),('full_c2_method_attributed_generation','full_C2_attributed'),('original_c_full_reference_generation','original_C_full_method')]:
   comp=costs[split][kind]
   for sk,ak in [('physical_http_calls','calls'),('requested_candidates','calls'),('generated_candidates','calls'),('prompt_tokens','prompt_tokens'),('completion_tokens','completion_tokens'),('image_blocks_sent','image_exposures')]:check(accounting[key].get(sk)==comp[ak],'independent_cost_vs_summary_physical_and_attributed',split=split,cost=kind,field=sk)
  check(costs[split]['full_C2_attributed']['calls']==len(cases),'logical_method_cost_includes_reuse',split=split)
  p=paired_independent(cases,js,refs);metrics[split]=p
  published=summary['effects'][split]['paired'][0]
  for k,v in p.items():check(published.get(k)==v if type(v) is int else numeric(published.get(k)) and math.isclose(published[k],v,rel_tol=1e-12,abs_tol=1e-12),'independent_paired_statistics_equal_published',split=split,field=k)
  for arm,v in [('C_hybrid',p['a_correct']),('C2_zero_bm25_fallback',p['b_correct'])]:check(summary['effects'][split]['arms'][arm]['correct']==v,'independent_correct_totals_equal_summary',split=split,arm=arm)
  for kind in ['original_C_full_method','full_C2_attributed']:
   arm='C_hybrid' if kind=='original_C_full_method' else plan['arm']
   for k,v in costs[split][kind].items():
    if k=='tokens':continue
    q=summary['effects'][split]['arms'][arm].get(k);check(q==v if type(v) is int else numeric(q) and math.isclose(q,v,rel_tol=1e-12,abs_tol=1e-9),'independent_logical_cost_vs_summary',split=split,arm=arm,field=k)
  # All reused cases are the identical observed predictions and labels by design.
  reused_ids=[r['sample_id'] for r in reused];check(all(js[sid]['score']==refs[sid]['judgment']['score'] for sid in reused_ids),'reuse_identical_by_construction_no_independent_rerun_claim',split=split)
 gate=json.load((OUT/'interface_gate.json').open());ige={e['sample_id']:e for e in gate['entries']};interface=[c['sample_id'] for c in publics if c['split']=='interface'];check(gate['count']==6 and gate['settled'] is True and gate['plan_sha256']==ph and set(ige)==set(interface),'public_interface_gate_all_six');check(gate['generation_results_sha256']==digest(sorted((results[s] for s in interface),key=lambda r:r['sample_id'])),'interface_gate_generation_collection_hash');check(all(ige[s]['result_sha256']==digest(results[s]) and ige[s]['label_sha256']==digest(js[s]) and ige[s]['predicted_answer']==results[s]['predicted_answer'] for s in interface),'interface_gate_exact_result_label_binding')
 check(all(j['new_judge_physical_requests']==len(j['judge_request_ids']) for j in js.values()),'all_judge_physical_counts_consistent')
 judge_usage=[e['usage'] for e in jen.values() if e.get('outcome')=='received' and isinstance(e.get('usage'),dict)]
 judge_cost=dict(physical_HTTP=len(jst),received_HTTP=sum(e.get('outcome')=='received' for e in jen.values()),explicit_transport_errors=sum(e.get('outcome')=='transport_error' for e in jen.values()),returned_candidates=sum(len(wire(e['response']).get('choices',[])) for e in jen.values() if e.get('outcome')=='received'),prompt_tokens=sum(u['prompt_tokens'] for u in judge_usage),completion_tokens=sum(u['completion_tokens'] for u in judge_usage),unknown_usage_count=sum(not isinstance(e.get('usage'),dict) for e in jen.values()))
 check(summary['judge_physical_accounting']['physical_http_calls']==judge_cost['physical_HTTP'],'independent_judge_HTTP_total')
 live={};live_errors=[]
 for expected in plan['shared_server_identity']['processes']:
  try:
   actual=process_identity(expected['pid']);live[str(expected['pid'])]=actual;check(actual==expected,'same_live_original_model_service_identity',pid=expected['pid'])
  except OSError as exc:live_errors.append(dict(pid=expected['pid'],error_type=type(exc).__name__,note='Process no longer live; this audit sends no signal and never restarts it.'))
 check(json.load((OUT/'workflow_started.json').open()).get('shared_server_owner') is False,'T046_is_nonowner_client')
 check(plan['shared_server_identity']['original_server_receipt_sha256']==sha(plan['artifacts']['original_server']['path'])==sha(ROOT.parent/'artifacts/T045/server.json'),'same_original_server_receipt')
 check(all(sha(p)==h for p,h in sources_before.items()),'completed_outputs_stable_during_audit')
 check(plan['design'].find('not independent confirmation or SOTA')>=0 and summary['decision'].get('sota_claim') is False and summary['decision'].get('innovation_claim') is False,'no_novelty_or_SOTA_claim')
 report=dict(experiment='T046',audit_type='independent_read_only_final_records_numerical_and_raw_evaluator_replay',status='PASS' if not ERRORS else 'FAIL',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.time()-started,auditor_script_path=__file__,auditor_script_sha256=sha(__file__),plan_sha256=ph,freeze_sha256=sha(OUT/'freeze.json'),full_load_frozen_private_and_public_hash_check_passed=True,frozen_source_count=len(freeze['sources']),frozen_prepared_resource_count=len(freeze['prepared_resources']),snapshot_SHA256=sources_before,checks=dict(CHECKS),errors=ERRORS,coverage=dict(all_samples=166,formal_samples=160,interface_samples=6,new_generations=dict(collections.Counter(s['split'] for s in st.values())),reused_generations=dict(reuse_counts),generation_sources=dict(source_counts),judgment_sources=dict(label_counts),reference_offline_replays=sum(refs[s]['generation']['execution_status']=='success' for s in refs),unique_original_judge_requests_used=len(reference_replay_ids),full_original_SHA_differs_from_public_projection_count=full_hash_vs_projection_different,wire_files_checked=len(WIRE_SPECS)),independently_computed_paired_results=metrics,independently_computed_generation_costs=costs,new_physical_judge_cost=judge_cost,live_original_server_identity_read_only=live,live_identity_unavailable=live_errors,limitations=['The original T045 judge receipt preserves SDK success, finish reason and actual response bytes but does not persist an HTTP status field; no retrospective HTTP200 claim is made for those original judge calls.','No API or HTTP client was created; existing actual judge responses were injected into hash-verified unmodified evaluator functions for offline replay.','Generation cost retains historical C usage for all 117 identical-payload reused outcomes; elapsed_seconds=0 reuse bookkeeping is not zero inference cost or a speedup.','The 117 reused responses are identical by construction. This is an internal source-only conventional retrieval control, not a novel method, independent confirmation, or SOTA.','Cumulative full-journal hashes, request identities, one-attempt bounds and current anchors were checked; no record-only audit proves the absence of entirely unrecorded external activity.','Same original model service PID/start identity and configuration are checked read-only. No weight-shard prelaunch hash is claimed, and no service signal/lease/STOP_SERVER action is taken.','No full question, ground-truth answer, long prediction, PDF content or base64 is embedded in this audit receipt.'],per_case_records=PER_CASE)
 RECEIPT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'status':report['status'],'errors':len(ERRORS),'formal_independent':metrics['formal'],'receipt':str(RECEIPT),'sha256':sha(RECEIPT)},ensure_ascii=False),flush=True)
 return 0 if not ERRORS else 2

if __name__=='__main__':
 try:raise SystemExit(run())
 except Exception as exc:
  report=dict(experiment='T046',status='AUDIT_ERROR_NOT_PASS',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),checks=dict(CHECKS),errors=ERRORS,note='No API or service operations. Audit failure is reported without altering scientific records or scores.')
  RECEIPT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False));raise SystemExit(2)
