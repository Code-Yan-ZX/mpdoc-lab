"""Frozen primary-discordance selection and read-only factual review packets.

This analysis tool never generates or judges answers. PDF keyword snippets are
review aids, never correctness decisions or evidence-page overlap claims.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import re
import uuid

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T029'
PRIMARY=('s1c1p0','s0c0p0','docmemo_native')
LIMIT=12


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def encoded(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def public(case):return {k:case['input'][k]for k in ('doc_id','question')}
def rows(p):
 p=Path(p)
 if not p.exists():return []
 with p.open('rb')as h:fcntl.flock(h,fcntl.LOCK_SH);b=h.read()
 if b and not b.endswith(b'\n'):raise RuntimeError('Unsettled analysis input journal')
 return [json.loads(x)for x in b.splitlines()if x.strip()]
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_bytes(encoded(v)+b'\n');q.replace(p)
def require(v,msg):
 if not v:raise ValueError(msg)


def specification(plan,ph,fh):
 return dict(version='T029_mechanism_review_frozen_rule_v1',plan_sha256=ph,freeze_sha256=fh,
  source_path=str(Path(__file__).resolve()),source_sha256=sha(__file__),selection_limit=LIMIT,
  case_order='Exact plan.cases order; ignore job/judge completion order',replica=1,
  answerable_definition="analysis_input.answer != 'Not answerable', matching official evaluator",
  primary_arms=list(PRIMARY),discordance='score(s1c1p0)!=score(s0c0p0) OR score(s1c1p0)!=score(docmemo_native)',
  streaming_rule='Stop at the first answerable case missing any of the three primary scores. Freeze the first12 eligible cases only after all preceding answerable primary comparisons are known.',
  directions='Retain all observed directions and original labels; no quota, balancing, ranking by effect size, resampling, or substitution',
  judge_policy='Read unchanged gpt-6-luna judgments only; no new or manual rejudging',
  packet_requirement='All29 replica1 result/score records for a selected case; pending packets never change the selected list',
  factual_policy='Support each claim with actual PDF text/image facts and verbatim source quotes plus navigation/QA usage. Page-number overlap alone is not factual support. Missing/contradictory support and failure paths must be reported.',
  output_schema=dict(selection=dict(selected_case_ids='ordered frozen primary-discordant prefix',prefix_complete='boolean',first_unscored_case='id or null',source_hashes='plan/freeze/judgment snapshots'),
   packet=dict(sample_id='id',frozen_order='integer',public_question='text',original_labels='unaltered metadata',judgments='all29 original scores and sources',
    summaries='S0/S1 original full page summaries with file hashes',candidates='C0/C1/CD frozen lists',
    arms='all29 actual request/response pointers, navigation raw, QA pages/text/raw, image provenance, v2 parsed result, existing judge score',
    PDF_pages='full extracted text artifacts plus question-keyword snippets and provenance; actual QA union plus annotated evidence for factual review',
    factual_review=dict(status='pending_manual_fact_verification|reviewed',
     fact_units=[dict(claim='specific checkable numerical/text/visual fact',PDF_page='physical 1-indexed',verbatim_quote='exact source text or image annotation',source_sha256='hash',
      supported='supports|contradicts|not_established',S0_S1_summary_presence='actual source quotations or explicit uncertainty',candidate_entry='actual C gates',
      navigation_entry='actual raw quotation',QA_input_entry='actual prompt/image page fact',QA_usage='actual raw quotation',judge_score='unchanged existing label')],
     factor_contrasts='S/C/P/CNOQ/TIA paired arms with exact changed inputs; include gains, losses, unsupported claims, and execution/parser failures'))),
  no_new_API=True,no_score_changes=True)


def load(output):
 plan=json.loads((output/'plan.json').read_text());ph=sha(output/'plan.json');fh=sha(output/'freeze.json')
 require(json.loads((output/'freeze.json').read_text())['plan_sha256']==ph,'Plan/freeze differ')
 require(sha(output/'cohort.jsonl')==plan['cohort_sha256'],'Cohort changed')
 require(rows(output/'cohort.jsonl')==plan['cases'],'Plan execution order differs from cohort')
 return plan,ph,fh


def read_scores(output,ph,plan):
 score_path=output/'judgments.jsonl';body=b''
 if score_path.exists():
  with score_path.open('rb')as handle:fcntl.flock(handle,fcntl.LOCK_SH);body=handle.read()
 require(not body or body.endswith(b'\n'),'Unsettled judgment snapshot')
 values=[json.loads(v)for v in body.splitlines()if v.strip()];scores={}
 for v in values:
  if v['replica']!=1:continue
  require(v['plan_sha256']==ph and v['judge_model']=='gpt-6-luna' and v['score']in(0,1)and not v['unresolved_judge'],'Invalid existing primary score')
  key=(v['sample_id'],v['arm']);require(key not in scores,'Duplicate existing score');scores[key]=v
 return scores,hashlib.sha256(body).hexdigest()


def selection(plan,ph,fh,scores,output,score_snapshot_sha256=None):
 selected=[];blocked=None;scanned=0
 for index,case in enumerate(plan['cases']):
  gt=case.get('analysis_input',case['input'])
  if gt['answer']=='Not answerable':continue
  sid=case['sample_id']
  if not all((sid,a)in scores for a in PRIMARY):blocked=sid;break
  scanned+=1;work,sd,dm=[scores[sid,a]['score']for a in PRIMARY]
  if work!=sd or work!=dm:
   selected.append(dict(sample_id=sid,frozen_order=index,primary_scores=dict(zip(PRIMARY,[work,sd,dm])),
                        directions=dict(work_minus_SD=work-sd,work_minus_DocMemo=work-dm),original_labels=case.get('historical_scores'),original_group=case.get('group')))
   if len(selected)==LIMIT:break
 final=len(selected)==LIMIT or blocked is None
 return dict(version='T029_mechanism_selection_v1',plan_sha256=ph,freeze_sha256=fh,
             rule_sha256=sha(output/'mechanism_review_spec.json'),source_sha256=sha(__file__),
             created_utc=datetime.now(timezone.utc).isoformat(),final_selection=final,
             selected_case_ids=[v['sample_id']for v in selected],selected=selected,
             scanned_answerable_primary_complete_cases=scanned,first_unscored_case=blocked,
             judge_snapshot_sha256=score_snapshot_sha256,
             new_API_calls=0,new_judge_calls=0,scores_modified=False)


def read_wire(spec):
 p=Path(spec['path']);require(sha(p)==spec['stored_sha256'],'Stored wire changed');b=gzip.decompress(p.read_bytes())
 require(hashlib.sha256(b).hexdigest()==spec['sha256'],'Wire changed');return json.loads(b)


def snippets(text,question):
 stop={'the','and','for','are','was','were','what','which','how','does','this','that','with','from','not','has','have','its','can','when','where','who','many','much','between','than','about','does','into','their','there','these','those'}
 words=sorted({v.lower()for v in re.findall(r'[A-Za-z][A-Za-z0-9%-]{2,}|\d+(?:[.,]\d+)?%?',question)if v.lower()not in stop})
 result=[];seen=set()
 for word in words:
  for hit in re.finditer(re.escape(word),text,re.I):
   start=max(0,hit.start()-160);end=min(len(text),hit.end()+240)
   if any(abs(start-old)<120 for old in seen):continue
   seen.add(start);result.append(dict(keyword=word,start=start,end=end,verbatim_quote=text[start:end]))
   if len(result)>=12:return result
 return result


def packet(case,index,plan,ph,fh,scores,output,artifact_dir):
 import fitz
 sid=case['sample_id'];pub=public(case);arms={};all_pages=set()
 require(all((sid,a)in scores for a in plan['arms']),'Selected case still lacks some29-arm scores')
 for arm in plan['arms']:
  d=output/'arms/r1'/arm;result=next((v for v in rows(d/'results.jsonl')if v['sample_id']==sid),None)
  require(result is not None,'Missing selected29-arm result');require(result['predicted_answer']==scores[sid,arm]['predicted_answer'],'Judged final text differs')
  require(sha(result['trace_path'])==result['trace_sha256'],'Trace changed');trace=json.loads(Path(result['trace_path']).read_text())
  calls=[v for v in rows(d/'requests.jsonl')if v['sample_id']==sid and v['event']=='end'];stages={}
  for call in calls:
   response=read_wire(call['response_wire']);choice=(response.get('choices')or[{}])[0]
   data=dict(request_wire=call['request_wire'],response_wire=call['response_wire'],physical_request_id=call['physical_request_id'],
             request_sha256=call['request_sha256'],reused=call['reused'],raw_content=(choice.get('message')or{}).get('content'),
             finish_reason=choice.get('finish_reason'),image_provenance=call['image_provenance'])
   request=read_wire(call['request_wire']);content=request['messages'][0]['content']
   data['actual_input_text']=content if isinstance(content,str)else'\n'.join(v['text']for v in content if v['type']=='text')
   stages[call['stage']]=data
  all_pages.update(result['pages_for_qa']);arms[arm]=dict(result=result,existing_judgment=scores[sid,arm],stages=stages,
      actual_events=trace['trace'],document_summary=trace.get('document_summary'),relevant_pages=trace.get('relevant_pages'),
      failure_path=dict(execution_status=result['execution_status'],error=result.get('error'),final_extraction=result['final_extraction']))
 gt=case.get('analysis_input',case['input']);annotated=set(int(v)for v in gt.get('evidence_pages',[])if int(v)>0)
 pdf_path=ROOT/'data/MMLongBench/documents'/pub['doc_id'];pdf_pages=[];destination=artifact_dir/sid
 with fitz.open(pdf_path)as pdf:
  for page in sorted(all_pages|annotated):
   if not 1<=page<=pdf.page_count:continue
   text=pdf.load_page(page-1).get_text();text_path=destination/'PDF_text'/f'{page:04d}.txt';text_path.parent.mkdir(parents=True,exist_ok=True)
   if text_path.exists():require(text_path.read_text()==text,'Existing PDF extraction differs')
   else:text_path.write_text(text)
   pdf_pages.append(dict(page=page,in_actual_QA_union=page in all_pages,annotated_evidence_label=page in annotated,
                         full_extracted_text_path=str(text_path),full_extracted_text_sha256=sha(text_path),
                         question_keyword_snippets=snippets(text,pub['question']),
                         text_empty_requires_image_review=not bool(text.strip())))
 summaries={}
 for level in('0','1'):
  p=Path(plan['config']['summary_dirs_by_level'][level])/(pub['doc_id']+'.json');summaries[level]=dict(path=str(p),sha256=sha(p),original_content=json.loads(p.read_text()))
 value=dict(version='T029_factual_mechanism_packet_v1',plan_sha256=ph,freeze_sha256=fh,sample_id=sid,frozen_order=index,
            input=pub,analysis_ground_truth_metadata=gt,original_labels=case.get('historical_scores'),original_group=case.get('group'),
            candidates=dict(C0=case['candidate_pages_by_level']['0'],C1=case['candidate_pages_by_level']['1'],CD=case['docmemo_candidate_pages']),
            summaries=summaries,PDF=dict(path=str(pdf_path),sha256=sha(pdf_path),pages=pdf_pages),arms=arms,
            factual_review=dict(status='pending_manual_fact_verification',fact_units=[],factor_contrasts=[],unsupported_or_failure_paths=[]),
            packet_is_not_a_new_correctness_judgment=True,new_API_calls=0,new_judge_calls=0)
 target=destination/'packet.json';save(target,value);return dict(sample_id=sid,path=str(target),sha256=sha(target))


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('freeze','select','packets'));p.add_argument('--output',type=Path,default=OUT)
 p.add_argument('--artifacts',type=Path,default=Path('/home/yzx/doct/artifacts/T029/mechanism_packets'));a=p.parse_args();plan,ph,fh=load(a.output)
 spec=specification(plan,ph,fh);sp=a.output/'mechanism_review_spec.json'
 if a.mode=='freeze':
  if sp.exists():require(json.loads(sp.read_text())==spec,'Existing mechanism rule differs; no silent revision')
  else:save(sp,spec)
  print(json.dumps(dict(rule_frozen=True,source_sha256=sha(__file__),spec_sha256=sha(sp),plan_sha256=ph,freeze_sha256=fh)));return
 require(json.loads(sp.read_text())==spec,'Mechanism rule/source changed after freeze')
 scores,snapshot=read_scores(a.output,ph,plan);chosen=selection(plan,ph,fh,scores,a.output,snapshot);selection_path=a.output/'mechanism_selection.json'
 if selection_path.exists()and json.loads(selection_path.read_text()).get('final_selection'):
  old=json.loads(selection_path.read_text());require(old['selected_case_ids']==chosen['selected_case_ids'],'Frozen selected case list changed')
 save(selection_path,chosen)
 if a.mode=='select':print(json.dumps(chosen));return
 require(chosen['final_selection'],'Await earlier primary scores; packet selection is not final')
 packets=[];pending=[]
 for selected in chosen['selected']:
  case=plan['cases'][selected['frozen_order']]
  if not all((case['sample_id'],arm)in scores for arm in plan['arms']):pending.append(case['sample_id']);continue
  packets.append(packet(case,selected['frozen_order'],plan,ph,fh,scores,a.output,a.artifacts))
 save(a.output/'mechanism_packet_manifest.json',dict(plan_sha256=ph,freeze_sha256=fh,selection_sha256=sha(selection_path),packets=packets,pending=pending,
       factual_assessment_complete=False,no_new_API=True,no_new_judging=True))
 print(json.dumps(dict(selected=chosen['selected_case_ids'],packets=len(packets),pending=pending)))


if __name__=='__main__':main()
