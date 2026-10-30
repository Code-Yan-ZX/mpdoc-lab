import sys,json,os,hashlib,gzip,time,builtins,io,base64
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
ROOT=Path('/home/yzx/doct/mpdoc-lab');sys.path.insert(0,str(ROOT))
from src.t051.common import load_frozen,read_wire,ARMS,require_server_identity
from src.t051.runner import validate_payload
from scripts.t051_serve import command,descendants,server_socket_owned,verify_prior_failure
OUT=ROOT/'research/results/T051';ART=Path('/home/yzx/doct/artifacts/T051');OLD=ROOT/'research/results/T047'
def check(x,m):
 if not x: raise ValueError(m)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def j(p):return json.loads(Path(p).read_text())
def main():
 start=time.time(); oldplan=j(OLD/'plan.json');oldpub=j(OLD/'public_freeze.json');oldpriv=j(OLD/'freeze.json');plan=j(OUT/'plan.json');public=j(OUT/'public_freeze.json');private=j(OUT/'freeze.json');ph=sha(OUT/'plan.json')
 check(ph==public['plan_sha256']==private['plan_sha256'],'plan hash mismatch')
 check(sha(OUT/'public_freeze.json')==private['public_freeze_sha256'],'public freeze SHA mismatch')
 check(plan['experiment']=='T051' and plan['predecessor_plan_sha256']==sha(OLD/'plan.json'),'predecessor mismatch')
 allowed={'experiment','predecessor_plan_sha256','frozen_unix','deadline_unix','service_configuration_difference','shared_server_identity'}
 check(all(oldplan.get(k)==plan.get(k) for k in set(plan)|set(oldplan) if k not in allowed),'plan fields differ')
 check(plan['artifacts']==oldplan['artifacts'] and plan['limits']=={'generation_http':332,'judge_http':400,'per_case_per_arm_generation_http':1},'artifact or bound differs')
 for category in ('sources','prepared_resources'):
  check(all(public[category].get(k)==v for k,v in oldpub[category].items()),'public predecessor binding dropped')
  check(all(private[category].get(k)==v for k,v in oldpriv[category].items()),'private predecessor binding dropped')
 prior=verify_prior_failure(); check(all(public['prepared_resources'].get(k)==v for k,v in prior.items()),'prior failure not frozen')
 ready=j(ART/'server_ready.json');server=j(ART/'server.json');weights=j(ART/'model_verification.json');pid=ready['pid']; engine=ready['engine_pid']
 check(plan['shared_server_identity']['service_ready_sha256']==sha(ART/'server_ready.json'),'ready hash unbound')
 check(ready['prior_t050_failure_sha256']==prior and ready['command']==server['command']==command(),'server command/prior differs')
 check([x.decode() for x in (Path('/proc')/str(pid)/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')]==ready['command'],'live argv differs')
 check(engine in descendants(pid) and server_socket_owned(pid),'engine/listener differs')
 check(b'CUDA_VISIBLE_DEVICES=2' in (Path('/proc')/str(pid)/'environ').read_bytes().split(b'\0'),'gpu environment differs')
 check(ready['gpu_memory_utilization']==.54 and ready['quantization'] is None and ready['health_status']==200 and ready['gpus']==[2],'GPU/ready differs')
 check(len([m for m in ready['models_response']['data'] if m['id']=='docmemo-model' and m['root']==plan['model_path'] and m['max_model_len']==131072])==1,'model listing differs')
 check(weights['status']=='PASS' and len(weights['checks'])==17 and ready['model_verification_sha256']==sha(ART/'model_verification.json'),'weight receipt differs')
 check(time.time()<plan['deadline_unix'],'plan deadline expired'); require_server_identity(plan)
 privpaths=set(private['prepared_resources'])-set(public['prepared_resources']);privpaths.update([str(OUT/'freeze.json'),str(OLD/'freeze.json'),private['private_artifacts_manifest']['path']]);privroots=[Path('/home/yzx/doct/artifacts/T047/private'),Path('/home/yzx/doct/artifacts/T045/judge_results'),Path('/home/yzx/doct/artifacts/T046/judge_results')]
 opened=[]; op,ob,oi,oo=Path.open,builtins.open,io.open,os.open
 def track(p):
  try:opened.append(str(Path(os.fspath(p)).absolute()))
  except (TypeError,ValueError):pass
 def fp(self,*a,**kw):track(self);return op(self,*a,**kw)
 def fb(p,*a,**kw):track(p);return ob(p,*a,**kw)
 def fi(p,*a,**kw):track(p);return oi(p,*a,**kw)
 def fo(p,*a,**kw):track(p);return oo(p,*a,**kw)
 with ExitStack() as stack:
  for obj,name,fn in [(Path,'open',fp),(builtins,'open',fb),(io,'open',fi),(os,'open',fo)]:stack.enter_context(patch.object(obj,name,fn))
  loaded,lph,cases=load_frozen(public_only=True)
  for c in cases:
   payloads=[]
   for arm in ARMS:
    spec=c['target_payloads'][arm]['spec'];raw=Path(spec['path']).read_bytes();check(hashlib.sha256(raw).hexdigest()==spec['sha256'],'wire compressed mismatch')
    data=gzip.decompress(raw);check(hashlib.sha256(data).hexdigest()==spec['decoded_sha256']==c['target_payloads'][arm]['sha256'],'wire decoded mismatch')
    payload=json.loads(data);validate_payload(payload,c,arm);payloads.append(payload)
   b,d=payloads;check({k:v for k,v in b.items() if k!='messages'}=={k:v for k,v in d.items() if k!='messages'},'arm settings differ')
   check(b['messages'][0]['content'][1:]==d['messages'][0]['content'][1:],'arm images/captions differ')
 check(lph==ph and len(cases)==166 and len({c['sample_id'] for c in cases})==166,'case count/hash mismatch')
 original=[json.loads(l) for l in Path(oldplan['artifacts']['public_cases']['path']).read_text().splitlines()];check(cases==original,'old cases/order differ')
 check(not any(x in privpaths or any(Path(x).is_relative_to(r) for r in privroots) for x in opened),'public opened private')
 check(all(x in opened for x in [str(OUT/'plan.json'),str(OUT/'public_freeze.json'),oldplan['artifacts']['public_cases']['path']]),'tracing missed mandatory paths')
 privateplan,privateph,privatecases=load_frozen(public_only=False);check(privateph==ph and privatecases==cases,'private plan/cases differ')
 check(not any((OUT/n).exists() for n in ('workflow_started.json','workflow_launch.json','generation_requests.jsonl','judge_requests.jsonl')),'experiment already started')
 check(not list((OUT/'arms').glob('*/results.jsonl')),'arm result exists')
 check(time.time()<plan['deadline_unix'],'deadline expired while reviewing');require_server_identity(plan)
 review=dict(status='PASS_INDEPENDENT_ACTUAL_FREEZE',plan_sha256=ph,public_freeze_sha256=sha(OUT/'public_freeze.json'),private_freeze_sha256=sha(OUT/'freeze.json'),ready_sha256=sha(ART/'server_ready.json'),live_server_pid=pid,live_engine_pid=engine,source_sha256={p:h for p,h in public['sources'].items() if '/src/t051/' in p or '/scripts/t051_' in p or '/protocols/T051_' in p},cases=166,payloads_independently_decompressed_and_checked=332,old_cases_order_identical=True,public_private_reads=0,public_read_count=len(opened),public_trace_hooks=['Path.open','builtins.open','io.open','os.open'],private_full_manifest_loaded=True,public_full_manifest_loaded=True,prior_failure_files_bound=len(prior),model_api_calls=0,judge_api_calls=0,service_starts=0,weight_receipt_17_pass=True,weights_not_rehashed_by_this_independent_review=True,limitations=['Python I/O trace covers exercised paths, not an OS sandbox.','Model weight bytes are rehashed by implementer postfreeze review; this audit checks receipt, not repeat weight hashing.','Same weights across new GPU runtime do not guarantee bitwise deterministic outputs.'],seconds=time.time()-start)
 out=OUT/'independent_actual_freeze_review.json';out.write_text(json.dumps(review,sort_keys=True,indent=2)+'\n');print(json.dumps(review,sort_keys=True),flush=True)
if __name__=='__main__':main()
