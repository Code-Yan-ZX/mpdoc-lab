"""Read-only mechanism evidence audit; never generates, judges or edits scores."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import argparse,fcntl,gzip,hashlib,importlib.util,json,sys
import fitz
from PIL import Image
ROOT=Path('/home/yzx/doct/mpdoc-lab');sys.path.insert(0,str(ROOT))
from src.t029 import mechanism_review as frozen
spec=importlib.util.spec_from_file_location('independent_evidence_validator',Path(__file__).with_name('validate_review_evidence.py'))
validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)

def enc(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def digest(v):return hashlib.sha256(enc(v)).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(v,msg):
 if not v:raise AssertionError(msg)

def audit(output,base,dest,partial=False):
 plan,ph,fh=frozen.load(output);scores,snapshot=frozen.read_scores(output,ph,plan)
 physical_rows=frozen.rows(output/'physical_requests.jsonl');physical_starts={v['physical_request_id']:v for v in physical_rows if v['event']=='start'};physical_ends={v['physical_request_id']:v for v in physical_rows if v['event']=='end'}
 # The sealed interrupted ledger is read for identity exclusion only, never labels.
 old_physical_rows=frozen.rows(ROOT/'research/results/T029/physical_requests.jsonl');old_physical_ids={v['physical_request_id']for v in old_physical_rows}
 need(not(set(physical_starts)&old_physical_ids),'Fresh physical identities overlap interrupted segment')
 need(json.loads((output/'mechanism_review_spec.json').read_text())==frozen.specification(plan,ph,fh),'Rule changed')
 chosen=frozen.selection(plan,ph,fh,scores,output,snapshot);stored=json.loads((output/'mechanism_selection.json').read_text())
 need(stored['selected_case_ids']==chosen['selected_case_ids'],'Frozen prefix differs')
 score_path=output/'judgments.jsonl'
 with score_path.open('rb')as handle:fcntl.flock(handle,fcntl.LOCK_SH);score_bytes=handle.read()
 need(not score_bytes or score_bytes.endswith(b'\n'),'Unsettled score snapshot')
 target=stored['judge_snapshot_sha256'];rolling=hashlib.sha256();prefix_rows=[];prefix_bytes=0;found=False
 for line in score_bytes.splitlines(keepends=True):
  rolling.update(line);prefix_bytes+=len(line);prefix_rows.append(json.loads(line))
  if rolling.hexdigest()==target:found=True;break
 need(found,'Frozen selection snapshot is not an exact append-file prefix')
 prefix_scores={}
 for row in prefix_rows:
  if row['replica']!=1:continue
  need(row['plan_sha256']==ph and row['judge_model']=='gpt-6-luna'and row['score']in(0,1)and not row['unresolved_judge'],'Invalid selection-prefix verdict')
  key=(row['sample_id'],row['arm']);need(key not in prefix_scores,'Duplicate selection-prefix verdict');prefix_scores[key]=row
 at_selection=frozen.selection(plan,ph,fh,prefix_scores,output,target)
 need(at_selection['selected_case_ids']==stored['selected_case_ids']and at_selection['selected']==stored['selected']and at_selection['final_selection']==stored['final_selection'],'Stored snapshot does not reproduce frozen selection')
 before_last=[]
 if stored['selected']:
  last_order=stored['selected'][-1]['frozen_order']
  for index,case in enumerate(plan['cases']):
   if index>last_order:break
   if case.get('analysis_input',case['input'])['answer']=='Not answerable':continue
   sid=case['sample_id'];need(all((sid,a)in prefix_scores for a in frozen.PRIMARY),'Earlier answerable primary score missing at selection');before_last.append(sid)
 selection_prefix_binding={'path':str(score_path),'sha256':target,'prefix_rows':len(prefix_rows),'prefix_bytes':prefix_bytes,'rolling_SHA_prefix_match':True,'earlier_answerable_primary_complete_case_ids':before_last,'earlier_answerable_primary_complete_cases':len(before_last),'all_preceding_answerable_primary_scores_complete':True,'recomputed_selected_case_ids':at_selection['selected_case_ids'],'recomputed_selected_records_equal':True,'no_selection_file_rewrite':True}
 need(partial or(chosen['final_selection']and len(chosen['selected_case_ids'])==12),'First12 not final')
 if partial:need('research/results'not in str(dest),'Partial proof must stay outside formal result directory')
 cases={c['sample_id']:c for c in plan['cases']};packets=[];proofs=[];combined=[];kindcounts=Counter();stagecounts=Counter();sourcefiles={};reqcache={};respcache={};oldrows={};journalcache={}
 def filehash(p):
  p=str(Path(p).resolve())
  if p not in sourcefiles:sourcefiles[p]=sha(p)
  return sourcefiles[p]
 def wire(spec):
  raw=Path(spec['path']).read_bytes();need(hashlib.sha256(raw).hexdigest()==spec['stored_sha256'],'Stored wire hash')
  body=gzip.decompress(raw);need(hashlib.sha256(body).hexdigest()==spec['sha256'],'Wire body hash');return json.loads(body)
 def response(spec):
  key=spec['sha256']
  if key not in respcache:
   v=wire(spec);c=(v.get('choices')or[{}])[0];respcache[key]=((c.get('message')or{}).get('content'),c.get('finish_reason'))
  return respcache[key]
 def request(spec):
  key=spec['sha256']
  if key not in reqcache:
   v=wire(spec);content=v['messages'][0]['content'];text=content if isinstance(content,str)else'\n'.join(z['text']for z in content if z['type']=='text');reqcache[key]=text
  return reqcache[key]
 def journal(path):
  path=str(Path(path).resolve());need(path==str((output/'judge_requests.jsonl').resolve()),'Judge evidence escapes fresh segment')
  if path not in journalcache:
   rows=frozen.rows(path);journalcache[path]=({v['label']:v for v in rows if v['event']=='request_start'},{v['request_id']:v for v in rows if v['event']=='request_end'})
  return journalcache[path]
 def score_source(sid,arm,j,actual,case):
  need(j==actual,'Packet verdict differs from current immutable verdict');need(j['predicted_answer']==case['arms'][arm]['result']['predicted_answer'],'Verdict final text differs')
  need(j['judge_model']=='gpt-6-luna'and j['score']in(0,1)and not j['unresolved_judge'],'Invalid fixed verdict')
  src=j['judgment_source'];kind=src['kind'];kindcounts[kind]+=1
  if kind=='execution_failure_zero':
   need(j['score']==0 and j['execution_failure']and j['execution_status']=='failed'and j['raw_result']is None,'Failure zero binding');return
  raw=j['raw_result'];gt=cases[sid].get('analysis_input',cases[sid]['input'])
  for key,expected in [('predicted_answer',j['predicted_answer']),('doc_id',gt['doc_id']),('question',gt['question']),('ground_truth',gt['answer']),('score',j['score'])]:need(raw[key]==expected,'Raw fixed judgment mismatch '+key)
  need(j['raw_judge_score']==j['score']and raw.get('error')is None and not j['judge_truncated'],'Invalid raw label')
  if kind in('new_judge','completed_journal_replay'):
   starts,ends=journal(src['path'])
   start=starts[src['label']]if kind=='new_judge'else next(z for z in starts.values()if z['request_id']==src['request_id'])
   end=ends[start['request_id']];payload=start['payload'];need(end['success'],'Physical judge failed')
   expected=f"Question: {gt['question']}\nPredicted Answer: {j['predicted_answer']}\nGround Truth Answer: {gt['answer']}\n"
   need(payload['messages'][0]['content'].startswith(expected),'Actual judge input differs')
   need(payload['model']=='gpt-6-luna'and payload['max_tokens']==512 and payload['temperature']==0,'Judge params differ')
   text=end['response']['choices'][0]['message']['content'];need(text==raw['explanation'],'Judge raw explanation differs')
   need(json.loads(text)['binary_correctness']==j['score'],'Raw binary differs');return
  if kind.endswith('_exact_same_case_answer'):
   path=str(Path(src['path']).resolve());need('/research/results/T029/'not in path,'Interrupted T029 label used')
   need(filehash(path)==src['file_sha256'],'Historical score file hash')
   if path not in oldrows:oldrows[path]=frozen.rows(path)
   previous=oldrows[path][src['line']-1];need(previous['sample_id']==sid and previous['predicted_answer']==j['predicted_answer'],'Historical case/final mismatch')
   need(previous['raw_result']==raw and digest(raw)==src['raw_result_sha256'],'Historical raw verdict mismatch')
   need(previous['generation_fingerprint']==src['generation_fingerprint'],'Historical generation binding')
   rp=src['results_path'];need(filehash(rp)==src['results_sha256'],'Historical results file hash')
   if rp not in oldrows:oldrows[rp]=frozen.rows(rp)
   originals=[v for v in oldrows[rp]if v['sample_id']==sid]
   need(len(originals)==1 and originals[0]['predicted_answer']==j['predicted_answer'],'Historical original final differs');return
  if kind=='T029_existing_same_case_answer':
   need(Path(src['path']).resolve()==(output/'judgments.jsonl').resolve(),'Existing label escapes fresh segment')
   need(digest(raw)==src['raw_result_sha256'],'Same-segment raw label mismatch');return
  raise AssertionError('Unrecognized verdict source '+kind)
 for sid in chosen['selected_case_ids']:
  pp=base/sid/'packet.json';packet=json.loads(pp.read_text());need(packet['plan_sha256']==ph and packet['freeze_sha256']==fh,'Packet plan/freeze mismatch')
  need(packet['sample_id']==sid,'Packet sample identity');need(packet['frozen_order']==next(z['frozen_order']for z in chosen['selected']if z['sample_id']==sid),'Packet order')
  rp=next((p for p in[base/sid/'review.json',base/sid/'reader_review.json']if p.exists()),None);need(rp is not None,'Missing factual review '+sid)
  need(filehash(packet['PDF']['path'])==packet['PDF']['sha256'],'Original PDF bytes differ')
  for v in packet['summaries'].values():need(filehash(v['path'])==v['sha256'],'Original summary bytes differ')
  proof=validator.validate_review(rp);review=json.loads(rp.read_text());visuals=review.get('visual_review',[]);visuals=visuals if isinstance(visuals,list)else[visuals]
  supplement_path=base/sid/'visual_fact_audit.json';supplement=None
  if supplement_path.exists():
   supplement=json.loads(supplement_path.read_text());need(supplement['packet_sha256']==sha(pp)and supplement['review_sha256']==sha(rp),'Visual supplement binding');visuals+=supplement['visual_review'];proof['visual_supplement_path']=str(supplement_path);proof['visual_supplement_sha256']=sha(supplement_path)
  for visual in visuals:
   if not visual:continue
   vp=visual['path'];h=visual.get('source_sha256',visual.get('sha256'));need(filehash(vp)==h,'Visual artifact bytes differ')
   page=visual.get('physical_page',visual.get('page'));seen=[]
   for a,v in packet['arms'].items():
    q=v['stages'].get('qa',{})
    for pg,img in zip(v['result']['pages_for_qa'],q.get('image_provenance',[])):
     if pg==page and img['original_png_sha256']==h:seen.append(a)
   need(bool(seen),'Visual fact image not in selected actual QA union')
  auxiliary_details=review.get('auxiliary_detail_view',[])
  detail_pdf=fitz.open(packet['PDF']['path'])if auxiliary_details else None
  for detail in auxiliary_details:
   need(detail['was_reader_input']is False,'Auxiliary detail mislabelled actual reader input')
   need(filehash(detail['path'])==detail['sha256'],'Auxiliary image hash differs')
   need(detail['source_PDF_path']==packet['PDF']['path']and detail['source_PDF_sha256']==packet['PDF']['sha256'],'Auxiliary PDF binding')
   need(detail['clip_coordinate_system']=='original PDF points, origin upper-left','Unknown auxiliary clip coordinates')
   with Image.open(detail['path'])as im:
    im=im.convert('RGB');need(im.size==(detail['width'],detail['height']),'Auxiliary dimensions differ');actual=im.tobytes()
   pix=detail_pdf[detail['physical_page']-1].get_pixmap(dpi=detail['render_dpi'],clip=fitz.Rect(detail['clip_rect_points']),alpha=False)
   need((pix.width,pix.height)==(detail['width'],detail['height'])and pix.samples==actual,'Auxiliary detail pixels do not replay original PDF clip')
  if detail_pdf:detail_pdf.close()
  proof['auxiliary_detail_images_replayed']=len(auxiliary_details)
  proof['auxiliary_detail_replay_method']='Same original PDF Document instance, ordered clip rendering as recorded list; RGB exact against stored PNG. Small-clipped glyph rendering can differ when reopening the PDF per crop.'if auxiliary_details else None
  for arm,v in packet['arms'].items():
   score_source(sid,arm,v['existing_judgment'],scores[sid,arm],packet)
   for stage,sv in v['stages'].items():
    rid=sv['physical_request_id'];need(rid in physical_starts and rid in physical_ends and rid not in old_physical_ids,'Actual physical source is not fresh settled generation')
    pe=physical_ends[rid];need(pe['plan_sha256']==ph and pe['sample_id']==sid and pe['stage']==stage and pe['replica']==1,'Physical generation scope differs')
    need(pe['request_wire']==sv['request_wire']and pe['response_wire']==sv['response_wire'],'Packet wire differs from fresh physical completion')
    need('/artifacts/T029_r2/wire/'in sv['response_wire']['path']and'/artifacts/T029_r2/wire/'in sv['request_wire']['path'],'Wire escapes fresh segment')
    content,finish=response(sv['response_wire']);need(content==sv['raw_content']and finish==sv['finish_reason'],'Packet raw response differs from actual wire')
    need(request(sv['request_wire'])==sv['actual_input_text'],'Packet actual input differs from actual wire');stagecounts[stage]+=1
  edges=[]
  for cube_name,cube in plan['cubes'].items():
   for bits,left_arm in cube['cells'].items():
    for position,factor in enumerate(cube['factors']):
     if bits[position]!='0':continue
     other=bits[:position]+'1'+bits[position+1:];right_arm=cube['cells'][other]
     left,right=packet['arms'][left_arm],packet['arms'][right_arm]
     get=lambda v,stage:v['stages'].get(stage,{}).get('request_sha256')
     edges.append({'cube':cube_name,'factor':factor,'arms':[left_arm,right_arm],'scores':[left['existing_judgment']['score'],right['existing_judgment']['score']],'high_minus_low':right['existing_judgment']['score']-left['existing_judgment']['score'],'navigation_full_payload_changed':get(left,'retrieval')!=get(right,'retrieval'),'QA_full_payload_changed':get(left,'qa')!=get(right,'qa'),'QA_pages_equal_in_order':left['result']['pages_for_qa']==right['result']['pages_for_qa'],'QA_pages_same_multiset':Counter(left['result']['pages_for_qa'])==Counter(right['result']['pages_for_qa']),'execution_status':[left['result']['execution_status'],right['result']['execution_status']]})
  need(len(edges)==56,'Frozen cube neighbor count differs')
  primary={a:packet['arms'][a]['existing_judgment']['score']for a in frozen.PRIMARY}
  if 'primary_scores'in review:need(review['primary_scores']==primary,'Manual review score snapshot differs')
  proof.update(cube_simple_edges_bound=56,primary_scores=primary,visual_artifacts_checked=len(visuals),all_29_verdict_sources_checked=True,all_stage_actual_wire_text_and_raw_checked=True,all_29_score_source_bindings=[{'arm':a,'score':z['existing_judgment']['score'],'predicted_answer_sha256':hashlib.sha256(z['result']['predicted_answer'].encode()).hexdigest(),'verdict_row_sha256':digest(z['existing_judgment']),'raw_verdict_sha256':digest(z['existing_judgment']['raw_result']),'source':z['existing_judgment']['judgment_source']}for a,z in packet['arms'].items()])
  proofs.append(proof);packets.append({'sample_id':sid,'packet_path':str(pp),'packet_sha256':sha(pp),'review_path':str(rp),'review_sha256':sha(rp)})
  combined.append({'sample_id':sid,'plan_sha256':ph,'freeze_sha256':fh,'packet_path':str(pp),'packet_sha256':sha(pp),'review_path':str(rp),'review_sha256':sha(rp),'review':review,'independent_visual_supplement':supplement,'all_56_simple_edges':edges})
 dest.mkdir(parents=True,exist_ok=True);jsonl=dest/'fact_reviews.jsonl';jsonl.write_bytes(b''.join(enc(v)+b'\n'for v in combined))
 audit={'passed':True,'scope':'Final frozen first12 primary-discordant factual review'if not partial else'PARTIAL frozen selected prefix only; not final first12','created_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':ph,'freeze_sha256':fh,'mechanism_spec_sha256':sha(output/'mechanism_review_spec.json'),'selection_sha256':sha(output/'mechanism_selection.json'),'judge_snapshot_sha256':snapshot,'frozen_selection_judgment_prefix_binding':selection_prefix_binding,'generation_physical_ledger_snapshot_rows_sha256':digest(physical_rows),'sealed_old_physical_ledger_sha256':sha(ROOT/'research/results/T029/physical_requests.jsonl'),'fresh_actual_physical_ID_exclusion_checked':True,'selected_case_ids':chosen['selected_case_ids'],'final_selection':chosen['final_selection'],'fact_reviews_path':str(jsonl),'fact_reviews_sha256':sha(jsonl),'reviews':proofs,'source_files':sourcefiles,'packets_and_reviews':packets,'literal_quotes':sum(v['literal_quotes']for v in proofs),'original_PDF_pages_reextracted':sum(v['PDF_pages_reextracted']for v in proofs),'logical_stage_text_and_raw_checks':dict(stagecounts),'distinct_actual_request_wires_rehashed':len(reqcache),'distinct_actual_response_wires_rehashed':len(respcache),'judge_journal_snapshot_rows_sha256':{p:digest(list(v[0].values())+list(v[1].values()))for p,v in journalcache.items()},'judgment_source_kind_counts':dict(kindcounts),'source_sha256':sha(__file__),'evidence_validator_source_sha256':sha(Path(__file__).with_name('validate_review_evidence.py')),'visual_scope':'Byte hashes and actual-QA binding verified here; image semantic observations are explicit manual factual review, not model answer rejudging. No all-PDF rerender is claimed.','old_interrupted_T029_generation_and_928_labels_used':False,'new_API_calls':0,'new_judge_calls':0,'scores_modified':False,'all_56_edges_per_case_bound_to_actual_wire_and_fixed_scores':True,'simple_edges_total':sum(v['cube_simple_edges_bound']for v in proofs),'population_effect_estimate':False}
 (dest/'mechanism_fact_audit.json').write_bytes(enc(audit)+b'\n');return audit

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
 v=audit(ROOT/'research/results/T029_r2',Path('/home/yzx/doct/artifacts/T029_r2/mechanism_packets'),a.destination.resolve(),a.partial)
 print(json.dumps({k:v[k]for k in['passed','scope','selected_case_ids','literal_quotes','original_PDF_pages_reextracted','judgment_source_kind_counts']}))
