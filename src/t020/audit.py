"""Final no-generation audit: frozen identities, raw/score lineage, all image pixels and resources."""
import json,socket,time
from concurrent.futures import ThreadPoolExecutor
import fitz
from src.t020.common import *
from src.t020.reader import CONFIG,extract,public_row,payload
from src.t020.automatic import QUERY_PROMPT,Q_PROMPT,G_PROMPT,C_PROMPT,select_valid
from src.t018.runtime import proc

def main():
 cohort={r['sample_id']:r for r in read(OUT/'cohort.jsonl')};stage1=read(OUT/'stage1.jsonl');auto=read(OUT/'automatic.jsonl');generated=stage1+auto
 assert len(stage1)==140 and len(auto)==180 and len(generated)==320
 ss=read(OUT/'scores.jsonl');scores={(r['sample_id'],r['arm']):r for r in ss};assert len(scores)==len(ss)==320
 nav={r['sample_id']:r for r in read(OUT/'auto_navigation.jsonl')};assert len(nav)==60
 events=read(OUT/'generation_requests.jsonl');starts={r['request_id']:r for r in events if r['event']=='request_start'};ends={r['request_id']:r for r in events if r['event']=='request_end'}
 assert len(starts)==len([r for r in events if r['event']=='request_start'])<=900 and set(starts)==set(ends)
 assert count('judge')<=500
 oracle={r['sample_id']:r for r in read(OUT/'oracle.jsonl')}
 firsts={r['sample_id']:r for r in stage1 if r['arm']=='A'}
 assert {r['sample_id'] for r in firsts.values()}==set(cohort)
 pixeljobs={};perarm={}
 for r in generated:
  sid,a=r['sample_id'],r['arm'];row=cohort[sid];score=scores[sid,a];perarm[a]=perarm.get(a,0)+1
  assert r['config_sha256']==digest(CONFIG) and extract(r['raw_content'])=={k:r[k] for k in extract(r['raw_content'])}
  assert score['generation_request_id']==r['request_id'] and score['raw_result']['predicted_answer']==r['final_answer']
  assert not score['unresolved_judge'] and score['judge_model']=='gpt-6-luna' and score['judge_max_tokens']==512 and score['add_notanswerable']
  assert score['score']==(0 if r['execution_failure'] else score['raw_result']['score'])
  p=starts[r['request_id']]['payload'];assert p['structured_outputs']['regex']==r'<scratchpad>[^<]*</scratchpad>\s*(?:<answer>[^<]+</answer>|<not_answerable>[^<]+</not_answerable>)'
  reconstructed,_=payload(public_row(row),r['pages'],p['seed']);assert reconstructed==p,'QA field whitelist/prompt does not reproduce actual payload'
  assert p['max_tokens']==16384 and p['chat_template_kwargs']=={'enable_thinking':False} and p['temperature']==.1 and p['top_p']==.001 and p['repetition_penalty']==1.05
  assert r['payload_sha256']==digest(p) and starts[r['request_id']]['payload_sha256']==digest(p)
  assert r['pages']==sorted(set(r['pages'])) and len(r['pages'])<=13 and len(set(r['pages'])-set(row['initial_pages']))<=4
  assert [im['page'] for im in r['image_mapping']]==r['pages']
  imageparts=[c for c in p['messages'][0]['content'] if c['type']=='image_url']
  assert [x['image_url']['url'] for x in imageparts]==['sha256:'+im['sha256'] for im in r['image_mapping']]
  for im in r['image_mapping']:
   assert sha(im['path'])==im['sha256'] and im['pdf_sha256']==row['pdf_sha256']
   pixeljobs[(row['input']['doc_id'],im['page'],im['sha256'])]=im
  if a in ['Q','G','C']:
   assert r['pages']==sorted(set(row['initial_pages']+nav[sid]['selections'][a]['pages']))
  elif a in ['A','R']:assert r['pages']==row['initial_pages']
  elif a=='O':assert r['pages']==sorted(set(row['initial_pages']+oracle[sid]['oracle_pages']))
 assert perarm==dict(A=60,R=40,O=40,Q=60,G=60,C=60)
 for sid,n in nav.items():
  q=starts[n['query_call']['request_id']]['payload'];qtext=q['messages'][0]['content'];assert qtext.startswith(QUERY_PROMPT)
  context=json.loads(qtext[len(QUERY_PROMPT):]);assert set(context)=={'question','read_pages','reader_response'} and context['reader_response']==firsts[sid]['raw_content'] and context['question']==cohort[sid]['input']['question'] and context['read_pages']==cohort[sid]['initial_pages']
  for a,prefix in [('Q',Q_PROMPT),('G',G_PROMPT),('C',C_PROMPT)]:
   sel=n['selections'][a];record=starts[sel['selector_call']['request_id']]['payload'];assert record['max_tokens']==1600
   text=record['messages'][0]['content'];assert text.startswith(prefix);ctx=json.loads(text[len(prefix):]);assert set(ctx)=={'question','state','candidates'}
   candidates=n['Q_candidate_pool'] if a=='Q' else n['shared_candidate_pool'];assert ctx['candidates']==candidates and ctx['state']==n['query_state']
   pages,decisions=select_valid(sel['raw_decision'],a,[c['page'] for c in candidates]);assert pages==sel['pages'] and decisions==sel['decisions']
 def check(item):
  (doc,page,h),im=item
  with fitz.open(ROOT/'data/MMLongBench/documents'/doc) as pdf:b=pdf[page-1].get_pixmap(dpi=150).tobytes('png')
  assert __import__('hashlib').sha256(b).hexdigest()==h,(doc,page)
  return dict(doc_id=doc,physical_page=page,sha256=h,pdf_rerender_match=True)
 with ThreadPoolExecutor(max_workers=4) as pool:pixelchecks=list(pool.map(check,pixeljobs.items()))
 write(OUT/'image_rerender_checks.jsonl',pixelchecks)
 for p,h in read(OUT/'auto_freeze.json')['files'].items():assert sha(ROOT/p)==h,p
 assert sha(ROOT/'evaluation/evaluate_responses.py')==read(OUT/'reader_freeze.json')['files']['evaluation/evaluate_responses.py']
 for p,h in read(OUT/'manifest.json')['sources'].items():assert sha(ROOT/p)==h,p
 assert sha(OUT/'oracle.jsonl')==read(OUT/'oracle_freeze.json')['sha256']
 record=read(OUT/'server.json');now=proc(record['pid']);original_live=bool(now and now['start_ticks']==record['start_ticks'])
 with socket.socket() as s:port_live=s.connect_ex(('127.0.0.1',8043))==0
 group_members=[]
 for procpath in Path('/proc').iterdir():
  if not procpath.name.isdigit():continue
  info=proc(int(procpath.name))
  if info and info['pgid']==record['pgid']:group_members.append(int(procpath.name))
 assert not original_live and not port_live and not group_members,'Release own server and all process-group children before final audit'
 sessions=read(OUT/'server_sessions.jsonl');assert sum(s['occupied_seconds'] for s in sessions)<14400 and {s['gpu'] for s in sessions}=={1}
 write(OUT/'final_audit.json',dict(passed=True,unix=time.time(),formal_outputs=320,formal_scores=320,identities=60,arm_counts=perarm,unique_original_images_rerendered=len(pixelchecks),generation_requests=len(starts),judge_requests=count('judge'),failed_generation_requests=[i for i,r in ends.items() if not r['success']],unknown_generation_token_request_ids=[i for i,r in ends.items() if r.get('usage_unknown')],own_original_server_live=original_live,port8043_live=port_live,remaining_own_group_members=group_members,gpu_service_seconds=sum(s['occupied_seconds'] for s in sessions),all_frozen_sources_and_original_evaluator_unchanged=True))
 print(read(OUT/'final_audit.json'))
if __name__=='__main__':main()
