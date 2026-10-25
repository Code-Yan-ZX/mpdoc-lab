from pathlib import Path
import hashlib,json,time
from src.t037.runtime import session_totals,identity
from src.t037.common import OUT,ART,sha,save,rows
p=OUT/'attempts/scorer_v1/attempt_manifest.json'; v=json.loads(p.read_text()); checks={}
for section in ['sources','receipts','execution']:
 for original,b in v[section].items(): assert sha(b['path'])==b['sha256'],(section,original)
 checks[section+'_all_hashes']=True
for name,h in v['raw_probe_in_place'].items(): assert sha(name)==h,name
checks['all_original_raw_probe_hashes']=True
for name in ['preparation_plan.json','preparation_freeze.json','service_sessions.jsonl','prep_gpu_sessions.jsonl']:
 assert sha(OUT/name)==v['receipts'][str(OUT/name)]['sha256']
checks['original_plans_and_global_gpu_ledgers_unchanged']=True
prior=json.loads((OUT/'scorer_probe_prior_attempts.json').read_text()); assert prior['manifest_sha256']==sha(p)
for item in prior['attempts']:
 for key in ['receipt','journal','freeze','plan_snapshot']:
  assert sha(item[key+'_path'])==item[key+'_sha256']
probe_events=rows(prior['attempts'][0]['journal_path']); assert len(probe_events)==6
assert sum(e['event']=='start' for e in probe_events)==3
assert sum(e['event']=='end' and e.get('status_code')==200 for e in probe_events)==3
encoder,unknown1=session_totals(OUT/'prep_gpu_sessions.jsonl'); service,unknown2=session_totals(OUT/'service_sessions.jsonl'); assert not unknown1 and not unknown2
server=json.loads((OUT/'server.json').read_text()); assert server['state']=='released'
for key in ['pid','wrapper_pid']: assert not identity(server.get(key)),key
assert not (ART/'driver_events.jsonl').exists()
save(OUT/'scorer_v1_archive_review.json',dict(status='PASS',unix=time.time(),manifest_path=str(p),manifest_sha256=sha(p),checks=checks,known_physical_component_calls=3,formal_question_calls=0,summary_calls=0,encoder_gpu_seconds=encoder,v1_service_gpu_seconds=service,cumulative_gpu_seconds=encoder+service,all_owned_v1_processes_dead=True,script_path=str(Path(__file__).resolve())))
print('PASS: v1 immutable history and all costs preserved; GPU seconds',encoder+service)
