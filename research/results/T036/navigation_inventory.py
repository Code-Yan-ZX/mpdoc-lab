"""Read-only descriptive inventory of frozen T029 baseline. No inference/judging."""
from pathlib import Path
from collections import Counter, defaultdict
import json, csv, hashlib
ROOT=Path('/home/yzx/doct/mpdoc-lab/research/results/T029_r2')
FILES={'cohort':ROOT/'cohort.jsonl','results':ROOT/'arms/r1/s1c0p0/results.jsonl','scores':ROOT/'judging_final/per_case_contributions.csv'}
C={x['sample_id']:x for x in map(json.loads,FILES['cohort'].read_text().splitlines())}
R={x['sample_id']:x for x in map(json.loads,FILES['results'].read_text().splitlines())}
S={x['sample_id']:int(float(x['score:s1c0p0'])) for x in csv.DictReader(FILES['scores'].open())}
assert len(C)==len(R)==len(S)==1091 and C.keys()==R.keys()==S.keys()
stats=defaultdict(Counter);coverage=Counter();fail=Counter();fail_detail=Counter();finaltypes=Counter()
for sid,c in C.items():
 r=R[sid];s=S[sid];ok=r['execution_status']=='success';group=c['group'];e=set(c['analysis_input'].get('evidence_pages',[]));cand=set(r['candidate_pages']);qa=set(r['pages_for_qa'])
 assert cand==set(c['candidate_pages_by_level']['0'])
 answerability='NA' if group=='NA' else 'answerable'
 for label in ['all',answerability,'group:'+group,'score:'+str(s),'execution:'+str(ok),answerability+'|score:'+str(s)+'|execution:'+str(ok)]:
  z=stats[label];z['n']+=1;z['correct']+=s;z['wrong']+=not s;z['execution_failed']+=not ok
  if group=='NA':z['no_coverage_comparison_NA']+=1;continue
  if not e or min(e)<1:z['no_coverage_comparison_invalid_evidence_metadata']+=1;continue
  z['valid_evidence_metadata']+=1
  cp='full' if e<=cand else 'partial' if e&cand else 'none';qp='full' if e<=qa else 'partial' if e&qa else 'none'
  z['candidate_'+cp]+=1;z['QA_'+qp]+=1
  if cp=='full' and qp!='full':z['candidate_full_QA_incomplete']+=1
  if cp!='full' and qp=='full':z['QA_full_beyond_candidate']+=1
 if not ok:
  reason=r['final_extraction'].get('reason');fail[reason]+=1
  fail_detail[str((reason,r.get('logical_calls'),r.get('stage_calls')))]+=1
 finaltypes[str((group,r['final_extraction'].get('response_type'),s))]+=1
 if group!='NA' and e and min(e)>0:coverage[str((group,s,ok, 'full' if e<=cand else 'partial' if e&cand else 'none','full' if e<=qa else 'partial' if e&qa else 'none'))]+=1
out={'baseline':'T029 r1/s1c0p0','new_API_calls':0,'scope':'Full1091 descriptive read-only aggregate; evidence-page inclusion is annotation coverage only, not semantic sufficiency, causal attribution, or achievable accuracy. No individual case inspected or selected. Invalid evidence metadata are not counted as trivially complete. Candidate pages are checked against frozen C0.', 'sources':{k:{'path':str(v),'sha256':hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in FILES.items()}, 'stats':{k:dict(v) for k,v in stats.items()},'execution_failure_reasons':dict(fail),'failure_stage_calls':dict(fail_detail),'final_response_type_by_group_score':dict(finaltypes),'coverage_cross_tab':dict(coverage)}
print(json.dumps(out,indent=2,ensure_ascii=False))
