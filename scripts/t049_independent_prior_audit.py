"""Offline replay of the complete settled T048 judge prefix, with no API client."""
import collections, contextlib, gzip, hashlib, io, json, pathlib, sys
sys.path.insert(0, '/home/yzx/doct/mpdoc-lab')
from src.t048 import grade as g
from src.t048.common import digest, rows, sha

R=pathlib.Path('/home/yzx/doct/mpdoc-lab/research/results/T048')
P=pathlib.Path('/home/yzx/doct/artifacts/T048/private')
truth={x['sample_id']:x for x in rows(P/'truth_cases.jsonl')}
refs={x['sample_id']:x for x in rows(P/'reference_cases.jsonl')}
results={(x['arm'],x['sample_id']):x for a in g.ARMS for x in rows(R/'arms'/a/'results.jsonl')}
labels=rows(R/'judgments.jsonl')
events=rows(P/'original_judge_requests.jsonl')
starts={x['request_id']:x for x in events if x['event']=='start'}
ends={x['request_id']:x for x in events if x['event']=='end'}
assert len(events)==1254 and len(starts)==627 and starts.keys()==ends.keys()
mapping=collections.defaultdict(list)
for rid,s in starts.items():
 e=ends[rid]
 if not e.get('success') or e.get('finish_reason')!='stop' or not s['label'].startswith('grade:'): continue
 mapping[(s['label'].rsplit(':',1)[-1],s['payload_sha256'])].append((s,e))

def load_wire(w):
 assert sha(w['path'])==w['sha256']
 data=gzip.open(w['path'],'rb').read()
 assert hashlib.sha256(data).hexdigest()==w['decoded_sha256']
 return g.strict_json(data)

class OrigReplay:
 def __init__(self,sid,arm): self.sid=sid;self.arm=arm;self.matches=[]
 def create(self,**payload):
  options=mapping[(self.sid,digest(payload))]
  assert options,('missing_original_matching_payload',self.sid)
  own=[v for v in options if v[0]['label']==f'grade:{self.arm}:{self.sid}']
  if own: options=own
  # Within each original grading process the cache serialised identical identities.
  assert len(options)==1,('ambiguous_original_matching_payload',self.sid,len(options))
  s,e=options[0];assert load_wire(s['request'])==payload
  body=load_wire(e['response']); assert g.inspect_response(json.dumps(body).encode(),200)['valid']
  self.matches.append(s['request_id']);return g.objectify(body)

class NewReplayJournal:
 def __init__(self):
  ev=rows(R/'judge_requests.jsonl');self.starts={x['request_id']:x for x in ev if x['event']=='start'};self.ends={x['request_id']:x for x in ev if x['event']=='end'};self.labels=collections.defaultdict(list)
  for s in self.starts.values():self.labels[s['label']].append(s)
 def _read_response(self,end):
  p=end['response'];assert sha(p['path'])==p['sha256'];return g.inspect_response(pathlib.Path(p['path']).read_bytes(),end['status_code'])

j=NewReplayJournal();counts=collections.Counter();ids=[]
assert set(j.starts)==set(j.ends)=={1,2}
anchor=json.loads((R/'judge_budget.json').read_text())
assert anchor['reserved']==2 and anchor['journal_sha256']==sha(R/'judge_requests.jsonl')
for rid,s in j.starts.items():
 assert s['sdk_max_retries']==0 and digest(load_wire(s['request']))==s['payload_sha256']
 assert j.ends[rid]['label']==s['label'] and sha(j.ends[rid]['response']['path'])==j.ends[rid]['response']['sha256']
failed_start=j.starts[2];failed_end=j.ends[2]
assert failed_end['outcome']=='received' and failed_end['status_code']==429 and failed_end['valid_response'] is False
assert sha(failed_end['response']['path'])==failed_end['response']['sha256']
failure=g.strict_json(pathlib.Path(failed_end['response']['path']).read_bytes())
assert 'rate limit' in failure['error']['message'].lower()
old_request=load_wire(failed_start['request'])
assert digest(old_request)==failed_start['payload_sha256']
class Capture:
 def __init__(self):self.values=[]
 def create(self,**payload):
  self.values.append(payload)
  return g.objectify({'choices':[{'finish_reason':'stop','message':{'content':'{"binary_correctness":0}'}}]})
cap=Capture()
with contextlib.redirect_stdout(io.StringIO()):g.evaluate(truth['mmlb-0992'],results['B_doclens','mmlb-0992']['predicted_answer'],cap)
assert len(cap.values)==1 and cap.values[0]==old_request
assert len(labels)==101 and len({(x['arm'],x['sample_id']) for x in labels})==101
for label in labels:
 arm,sid=label['arm'],label['sample_id'];case=truth[sid];result=results[arm,sid]
 ref=g.reference_entry(case,refs[sid],arm)
 if label['unresolved_judge']:
  assert (arm,sid)==('B_doclens','mmlb-0992') and label['score'] is None and label['judge_request_ids']==[2]
  counts['expected_unresolved_429']+=1;continue
 with contextlib.redirect_stdout(io.StringIO()):g.validate_prior(label,result,case,label['plan_sha256'],reference=ref,journal=j)
 if label['judgment_source']=='reference_judgment_reuse' and result['execution_status']=='success':
  replay=OrigReplay(sid,arm)
  with contextlib.redirect_stdout(io.StringIO()):actual=g.evaluate(case,result['predicted_answer'],replay)
  assert digest(actual)==digest(label['raw_judgment']),('original_raw_replay_differs',arm,sid)
  assert len(replay.matches)==1;ids.extend(replay.matches);counts['original_raw_replayed']+=1
 elif label['judgment_source']=='reference_judgment_reuse':counts['original_known_failure']+=1
 elif label['judgment_source']=='standing_evaluator':counts['t048_raw_replayed']+=1
 else:raise AssertionError(label['judgment_source'])
receipt={'status':'PASS','counts':dict(counts),'unique_original_judge_requests':len(set(ids)),'api_calls':0,
 't048_judgments_sha256':sha(R/'judgments.jsonl'),'t048_judge_journal_sha256':sha(R/'judge_requests.jsonl'),
 't048_generation_audit_sha256':sha(R/'generation_audit.json'),
 'original_judge_journal_sha256':sha(P/'original_judge_requests.jsonl'),
 'evaluator_sha256':sha('/home/yzx/doct/mpdoc-lab/evaluation/evaluate_responses.py'),
 'independent_auditor_sha256':sha(__file__),
 'original_429_request_id':2,'original_429_exact_payload_rebuilt':True,
 'limitations':['This is a record and evaluator replay audit, not a claim that judgment labels are correct.',
  'The original 429 has no score and remains present in the T048 journal and judgments.',
  'No API client or request was created; no frozen source or original data was modified.']}
out=pathlib.Path('/home/yzx/doct/mpdoc-lab/research/results/T049/independent_prior_audit.json')
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(receipt,sort_keys=True,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(receipt,sort_keys=True))
