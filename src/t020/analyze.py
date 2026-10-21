"""Paired document-cluster diagnostic and actual physical-call accounting."""
import argparse,time
from collections import Counter,defaultdict
import numpy as np
from src.t020.common import *

def paired(scores,cohort,new,old,ids=None):
 ids=ids or sorted(set(sid for sid,a in scores if a==new)&set(sid for sid,a in scores if a==old))
 d=defaultdict(lambda:[0,0]);wins=loss=both=neither=0
 for sid in ids:
  a=scores[sid,new]['score']==1;b=scores[sid,old]['score']==1
  wins+=a and not b;loss+=b and not a;both+=a and b;neither+=not a and not b
  doc=cohort[sid]['input']['doc_id'];d[doc][0]+=int(a)-int(b);d[doc][1]+=1
 arr=np.array(list(d.values()));rng=np.random.default_rng(20261021);idx=rng.integers(0,len(arr),(10000,len(arr)));sample=arr[idx].sum(axis=1);delta=sample[:,0]/sample[:,1]*100
 return dict(n=len(ids),documents=len(d),wrong_to_right=int(wins),right_to_wrong=int(loss),both_right=int(both),both_wrong=int(neither),delta_pp=(wins-loss)/len(ids)*100,document_cluster_ci95_pp=np.percentile(delta,[2.5,97.5]).tolist(),seed=20261021,bootstrap=10000)

def main():
 cohort={r['sample_id']:r for r in read(OUT/'cohort.jsonl')};scores={(r['sample_id'],r['arm']):r for r in read(OUT/'scores.jsonl')}
 assert not any(r.get('unresolved_judge') for r in scores.values()),'Unresolved judge responses: do not report accuracy'
 gen=read(OUT/'stage1.jsonl')+(read(OUT/'automatic.jsonl') if (OUT/'automatic.jsonl').exists() else []);gg={(r['sample_id'],r['arm']):r for r in gen}
 arms=sorted({a for sid,a in scores});out=dict(arms={},paired={},scope='development, metadata frozen, no held-out generalization')
 for a in arms:
  rows=[(sid,r) for (sid,arm),r in scores.items() if arm==a];groups={}
  for group in ['all','answerable','NA','multi','single']:
   select=[(sid,r) for sid,r in rows if group=='all' or (group=='answerable' and cohort[sid]['group']!='NA') or cohort[sid]['group']==group]
   if select:groups[group]=dict(n=len(select),correct=sum(r['score']==1 for sid,r in select),execution_failures=sum(r['execution_failure'] for sid,r in select),refusals=sum(gg[sid,a]['answer_type']=='not_answerable' for sid,r in select),wrong_refusals=sum(gg[sid,a]['answer_type']=='not_answerable' and cohort[sid]['group']!='NA' for sid,r in select))
  out['arms'][a]=groups
 for new,old in [('R','A'),('O','A'),('O','R'),('Q','A'),('G','A'),('C','A'),('G','Q'),('C','G'),('C','Q')]:
  ids=sorted(set(sid for sid,a in scores if a==new)&set(sid for sid,a in scores if a==old))
  if ids:out['paired'][new+'-'+old]=paired(scores,cohort,new,old,ids)
 oracle={r['sample_id']:r for r in read(OUT/'oracle.jsonl')} if (OUT/'oracle.jsonl').exists() else {}
 if oracle and ('O','A'):
  recover=[sid for sid in oracle if (sid,'O') in scores and scores[sid,'A']['score']!=1 and scores[sid,'O']['score']==1]
  confirmed_missing=[sid for sid,r in oracle.items() if r['missing_status']=='missing' and r['sufficient_within_budget'] is True and not r.get('answer_convention_uncertain') and r.get('independent_review',{}).get('agreement')!='uncertain']
  missing_recover=[sid for sid in recover if sid in confirmed_missing]
  out['oracle']=dict(source_review_counts=dict(Counter(r['missing_status'] for r in oracle.values())),recoverable_ids=recover,true_missing_recovered_ids=missing_recover,automatic_recovery={a:dict(recovered=sum(scores.get((sid,a),{}).get('score')==1 for sid in recover),denominator=len(recover)) for a in ['Q','G','C'] if a in arms})
  oa=out['paired'].get('O-A',{});orr=out['paired'].get('O-R',{})
  gate=dict(continue_automatic=len(confirmed_missing)>=3 and oa.get('delta_pp',0)>0 and orr.get('delta_pp',0)>0 and len(missing_recover)>=2,criteria=dict(min_true_missing=3,O_minus_A_positive=True,O_minus_R_positive=True,min_true_missing_repairs=2),observed=dict(true_missing=len(confirmed_missing),confirmed_missing_ids=confirmed_missing,uncertain_missing_ids=[sid for sid,r in oracle.items() if r['missing_status']=='missing' and sid not in confirmed_missing],O_minus_A=oa,O_minus_R=orr,true_missing_repairs=missing_recover),not_significance_claim=True)
  write(OUT/'stage1_gate.json',gate)
 transitions=[]
 for sid,row in cohort.items():
  transitions.append(dict(sample_id=sid,group=row['group'],doc_id=row['input']['doc_id'],scores={a:scores[sid,a]['score'] for a in arms if (sid,a) in scores},answers={a:gg[sid,a]['final_answer'] for a in arms if (sid,a) in gg},pages={a:gg[sid,a]['pages'] for a in arms if (sid,a) in gg},oracle_missing=oracle.get(sid,{}).get('missing_status')))
 write(OUT/'metrics.json',out);write(OUT/'transitions.jsonl',transitions)
 costs={}
 for kind in ['generation','judge']:
  rows=read(OUT/f'{kind}_requests.jsonl');starts={r['request_id']:r for r in rows if r['event']=='request_start'};ends={r['request_id']:r for r in rows if r['event']=='request_end'}
  usages=[(r.get('response') or {}).get('usage') or {} for r in ends.values()]
  seconds=[r['seconds'] for r in ends.values()]
  costs[kind]=dict(requests=len(starts),successful=sum(r['success'] for r in ends.values()),failed=sum(not r['success'] for r in ends.values()),unresolved=sorted(set(starts)-set(ends)),tokens_are_known_response_lower_bound=any(r.get('usage_unknown') for r in ends.values()),unknown_token_request_ids=[rid for rid,r in ends.items() if r.get('usage_unknown') or (r.get('success') and not (r.get('response') or {}).get('usage'))],prompt_tokens=sum(u.get('prompt_tokens',0) for u in usages),completion_tokens=sum(u.get('completion_tokens',0) for u in usages),total_tokens=sum(u.get('total_tokens',0) for u in usages),request_latency_sum_seconds=sum(seconds),latency_p50_p95_seconds=np.percentile(seconds,[50,95]).tolist() if seconds else None,image_presentations=sum(sum(part.get('type')=='image_url' for m in r['payload'].get('messages',[]) for part in m['content']) for r in starts.values() if any(isinstance(m.get('content'),list) for m in r['payload'].get('messages',[]))),money='unknown: relay invoice and tariff not accessible')
 sessions=read(OUT/'server_sessions.jsonl') if (OUT/'server_sessions.jsonl').exists() else []
 costs['gpu_service_seconds']=sum(r['occupied_seconds'] for r in sessions)
 byarm={}
 for a in arms:
  rs=[r for r in gen if r['arm']==a]
  byarm[a]=dict(requests=len(rs),read_page_presentations=sum(len(r['pages']) for r in rs),new_page_instances=sum(len(set(r['pages'])-set(cohort[r['sample_id']]['initial_pages'])) for r in rs),prompt_tokens=sum((r.get('usage') or {}).get('prompt_tokens',0) for r in rs),completion_tokens=sum((r.get('usage') or {}).get('completion_tokens',0) for r in rs),latency_sum_seconds=sum(r['seconds'] for r in rs),length=sum(r['finish_reason']=='length' for r in rs))
 costs['answer_calls_by_arm']=byarm;write(OUT/'costs.json',costs)
 print(__import__('json').dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
