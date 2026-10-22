"""Read-only historical DocMemo inventory; CPU-only recovery of lost score vectors."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,json,os,re,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/T029';ART=Path('/home/yzx/doct/artifacts')
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wire(e,kind):
 b=gzip.decompress(Path(e[kind+'_path']).read_bytes());assert hashlib.sha256(b).hexdigest()==e[kind+'_sha256'];return json.loads(b)
def main():
 OUT.mkdir(parents=True,exist_ok=True);cohort=rows(ROOT/'research/results/T021/cohort.jsonl');dm={r['sample_id']:r for r in rows(ROOT/'research/results/T021/revision_v2/formal/docmemo/results.jsonl')};sd={r['sample_id']:r for r in rows(ROOT/'research/results/T021/revision_v2/formal/sd/results.jsonl')}
 ev=rows(ROOT/'research/results/T021/formal/docmemo/requests.jsonl');starts={};ends={}
 for e in ev:
  (starts if e['event']=='start' else ends).setdefault(e['sample_id'],[]).append(e)
 cases={};missing=[];stats=Counter();t0=time.monotonic()
 for c in cohort:
  sid=c['sample_id'];r=dm[sid];p=Path(r['trace_path']);assert p.exists() and sha(p)==r['trace_sha256'];trace=json.loads(p.read_text());events=trace.get('trace',[]);ca=next((v for v in events if v['event']=='candidates'),None)
  requests=sorted(starts[sid],key=lambda x:x['started_unix']);nav=next(x for x in requests if x['image_count']==0);payload=wire(nav,'request');shown=[int(x) for x in re.findall(r'^Page (\d+):',payload['messages'][0]['content'],re.M)];response=next((e for e in ends[sid] if e['request_id']==nav['request_id'] and e.get('response_path')),None)
  if response:wire(response,'response')
  qa=next((x for x in requests if x['image_count']>0),None)
  memory=ART/'mmlb/qwen35_9b/summaries/doc_memory'/(c['input']['doc_id']+'.json');summary=ART/'mmlb/qwen35_9b/summaries'/(c['input']['doc_id']+'.json');memo=json.loads(memory.read_text()) if memory.exists() else {}
  item=dict(sample_id=sid,doc_id=c['input']['doc_id'],question=c['input']['question'],candidate_pages=ca['candidates'] if ca else None,colqwen_scores=ca.get('colqwen_scores') if ca else None,candidate_source='original_first_candidate_event' if ca else 'pending_CPU_recovery',score_source='original_first_candidate_event' if ca else None,shown_numeric_pages=shown,doc_memory_path=str(memory) if memory.exists() else None,doc_memory_sha256=sha(memory) if memory.exists() else None,doc_structure_present=bool(memo.get('doc_structure')),static_doc_summary_override=bool(memo.get('doc_summary')),summary_path=str(summary),summary_sha256=sha(summary),original_trace_path=str(p),original_trace_sha256=r['trace_sha256'],trace_recoverable=bool(events),first_nav_request_path=nav['request_path'],first_nav_request_sha256=nav['request_sha256'],first_nav_response_path=response.get('response_path') if response else None,first_nav_response_sha256=response.get('response_sha256') if response else None,first_qa_request_path=qa['request_path'] if qa else None,first_qa_request_sha256=qa['request_sha256'] if qa else None,docmemo_qa_pages=r.get('pages_for_qa',[]),old_final_status=r['execution_status'],physical_requests=len(requests),physical_response_files=sum(bool(x.get('response_path')) for x in ends[sid]),qa_calls=sum(x['image_count']>0 for x in requests),candidate_C0_rank_equal=(ca is not None and bool(sd[sid].get('candidates')) and ca['candidates']==sd[sid]['candidates'][0]['candidates']))
  for e in requests:assert Path(e['request_path']).exists()
  for e in ends[sid]:
   if e.get('response_path'):assert Path(e['response_path']).exists()
  if not ca or ca.get('colqwen_scores') is None:missing.append(c)
  cases[sid]=item;stats['trace_success' if events else 'trace_error_only']+=1;stats['doc_memory_exists']+=memory.exists();stats['static_doc_summary_override']+=bool(memo.get('doc_summary'));stats['doc_structure_present']+=bool(memo.get('doc_structure'))
 inventory_seconds=time.monotonic()-t0;cpu=[]
 if missing:
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU recovery must hide GPUs'
  from src.t021.baselines import _cpu_embedding
  import torch
  t0=time.monotonic();model,processor=_cpu_embedding();load_seconds=time.monotonic()-t0
  for c in missing:
   sid=c['sample_id'];t0=time.monotonic();embedding=ART/'data/MMLongBench/embeddings'/(Path(c['input']['doc_id']).stem+'.pt')
   if not embedding.exists():embedding=ROOT/'data/MMLongBench/embeddings'/(Path(c['input']['doc_id']).stem+'.pt')
   page_embeddings=torch.load(embedding,map_location='cpu',weights_only=True).to(dtype=next(model.parameters()).dtype)
   query=processor.process_queries([c['input']['question']]).to('cpu')
   with torch.no_grad():qemb=model(**query);scores=processor.score_multi_vector(qemb,page_embeddings).squeeze(0).tolist()
   scores=np.asarray(scores,dtype=float);norm=(scores-scores.min())/(scores.max()-scores.min()+1e-8);candidate=(np.argsort(norm)[::-1][:30]+1).tolist();item=cases[sid];item.update(candidate_pages=candidate,colqwen_scores=norm.tolist(),candidate_source='CPU_recovered_original_same_encoder_formula',score_source='CPU_recovered_Qwen_float32_original_T021_baselines_cpu_embedding',embedding_path=str(embedding.resolve()),embedding_sha256=sha(embedding));shown=[p for p in sorted(candidate) if str(p) in json.loads(Path(item['summary_path']).read_text())['pages'] and json.loads(Path(item['summary_path']).read_text())['pages'][str(p)].get('summary')];assert shown==item['shown_numeric_pages'],(sid,'Recovered candidates do not reproduce original navigation wire')
   cpu.append(dict(sample_id=sid,seconds=time.monotonic()-t0,shown_numeric_pages_match_old_wire=True))
 else:load_seconds=0
 for sid,item in cases.items():
  original=sd[sid].get('candidates',[])
  if original:other=original[0]['candidates'];item['candidate_C0_rank_equal']=other==item['candidate_pages'];item['candidate_C0_set_equal']=set(other)==set(item['candidate_pages'])
  elif sid=='mmlb-0561':
   import torch
   scores=torch.tensor(item['colqwen_scores'],dtype=torch.float32);fallback=(torch.topk(scores,k=min(30,len(scores))).indices+1).tolist();item['c0_fallback']=dict(candidate_pages=fallback,source='DocMemo original normalized first scorevector with torch.topk; SD failed before candidate exposure',old_SD_wire_exists=bool(list((ART/'T021/wire/sd'/sid).glob('*.request.json.gz'))));item['candidate_C0_rank_equal']=fallback==item['candidate_pages'];item['candidate_C0_set_equal']=set(fallback)==set(item['candidate_pages'])
  else:raise AssertionError(('Missing unexpected SD candidates',sid))
 value=dict(version='T029_DocMemo_full_resource_audit_v1',created_utc=datetime.now(timezone.utc).isoformat(),cases=cases,total_cases=len(cases),stats=dict(stats),missing_original_score_cases=[c['sample_id'] for c in missing],CPU_recovery=dict(model_load_seconds=load_seconds,query_seconds=sum(x['seconds'] for x in cpu),queries=cpu,environment_python=os.sys.executable,GPU_used=False,new_LLM_calls=0),candidate_comparison=dict(CD_vs_C0_rank_equal=sum(x['candidate_C0_rank_equal'] for x in cases.values()),CD_vs_C0_set_equal=sum(x['candidate_C0_set_equal'] for x in cases.values())),wire_inventory=dict(physical_requests=sum(x['physical_requests'] for x in cases.values()),physical_response_files=sum(x['physical_response_files'] for x in cases.values()),all_request_response_paths_exist=True,all_first_navigation_wire_hashes_verified=True,all_original_trace_hashes_verified=True),inventory_seconds=inventory_seconds,source_sha256=sha(__file__))
 target=OUT/'docmemo_resources.json';temp=target.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(target);print(json.dumps({k:v for k,v in value.items() if k!='cases'},ensure_ascii=False))
if __name__=='__main__':main()
