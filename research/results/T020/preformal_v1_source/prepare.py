"""Metadata-only stratified freeze; restore actual R2 first input using T017 semantics."""
import random,re
from collections import Counter
import fitz
from src.t020.common import *
from src.t014.common import identity,unique_index,read_rows
from src.t017.study import question_type

def main():
 assert not (OUT/'cohort.jsonl').exists()
 samples=read(ROOT/'data/MMLongBench/samples.json')
 legacy=unique_index(read_rows(ROOT/'research/results/T002/full_R2_results.json'),'legacy')
 logs=[];current=None
 for line in (ROOT/'research/results/T002/logs/full_R2.log').open():
  try:r=__import__('json').loads(line)
  except ValueError:continue
  if not isinstance(r,dict):continue
  if 'answer' in r and 'evidence_pages' in r:current=dict(input=r,retrievals=[],qa=[]);logs.append(current)
  elif current is not None and 'response_type' in r:current['qa'].append(r)
  elif current is not None and 'relevant_pages' in r:current['retrievals'].append(r)
 logs=unique_index(logs,'logs')
 old={}
 old['T015']=set(read(ROOT/'research/results/T015/manifest.json')['selected_sample_ids']);old['T017']=old['T015']
 old['T016']=set(r['sample_id'] for r in read(ROOT/'research/results/T016/cohort.jsonl')) if (ROOT/'research/results/T016/cohort.jsonl').exists() else old['T015']
 old['T019']=set(r['sample_id'] for r in read(ROOT/'research/results/T019/cohort.jsonl'))
 old['T018_controls']=set()
 for p in (ROOT/'research/results/T018/ablation').rglob('*cohort*.json*'):
  v=read(p)
  if isinstance(v,list):old['T018_controls'].update(r['sample_id'] for r in v if isinstance(r,dict) and 'sample_id' in r)
 known=set('mmlb-'+x for x in ['1041','0166','0111','1010','1023','0680','0581','0210','0036','0829','0796','0867','1004','0127','0008','0001','0022'])
 known.update(r['sample_id'] for r in read(ROOT/'research/results/T018/history/case_sources.json')['cases'])
 for p in [ROOT/'research/results/T019/case_checks.json']:
  text=p.read_text();known.update(re.findall(r'mmlb-\d{4}',text))
 excluded=set.union(known,*old.values())
 pool=[];pdfs={}
 for i,s in enumerate(samples):
  sid=f'mmlb-{i:04d}'
  group='NA' if s['answer']=='Not answerable' else 'multi' if len(set(s['evidence_pages']))>=2 else 'single'
  pool.append(dict(sample_id=sid,input=s,group=group,question_type=question_type(s['question']),prior_dev=sid in excluded))
 rng=random.Random(20261021);chosen=[];selection=[]
 for group,n,priority in [('multi',24,16),('single',16,8),('NA',20,8)]:
  eligible=[r for r in pool if r['group']==group and not r['prior_dev']]
  assert len(eligible)>=n,(group,len(eligible))
  target=[r for r in eligible if r['question_type']!='other' or re.search(r'page|between|all |each |total|only',r['input']['question'],re.I)]
  first=rng.sample(target,min(priority,len(target),n));rest=[r for r in eligible if r not in first]
  pick=first+rng.sample(rest,n-len(first));chosen+=pick
  selection.append(dict(group=group,eligible=len(eligible),priority_pool=len(target),priority_selected=len(first),n=n))
 def restore(r):
  s=r['input'];key=identity(s);log=logs[key];doc=s['doc_id']
  if doc not in pdfs:
   p=ROOT/'data/MMLongBench/documents'/doc
   with fitz.open(p) as f:pc=len(f)
   pdfs[doc]=(pc,sha(p))
  pc,h=pdfs[doc];assert len(log['qa'])==1
  pages=sorted(set(p for p in log['retrievals'][0]['relevant_pages'][:9] if isinstance(p,int) and 1<=p<=pc))
  assert legacy[key]['final_answer']==log['qa'][0]['final_answer']
  return dict(r,initial_pages=pages,initial_retrieval=log['retrievals'][0],historical_answer=legacy[key]['final_answer'],page_count=pc,pdf_sha256=h)
 chosen=[restore(r) for r in sorted(chosen,key=lambda r:r['sample_id'])]
 # Non-formal smoke fixed by metadata: 2 answerable, 1 NA, plus a max-page capacity input.
 smoke=[]
 for group in ['multi','single','NA']:
  candidates=[r for r in pool if r['group']==group and r['sample_id'] not in {x['sample_id'] for x in chosen} and r['sample_id'] not in known]
  smoke.append(restore(sorted(candidates,key=lambda r:digest(['T020smoke',r['sample_id']]))[0]))
 write(OUT/'cohort.jsonl',chosen);write(OUT/'smoke_cohort.jsonl',smoke)
 write(OUT/'manifest.json',dict(seed=20261021,n=60,strata=dict(Counter(r['group'] for r in chosen)),question_types=dict(Counter(r['question_type'] for r in chosen)),selection=selection,selected_sample_ids=[r['sample_id'] for r in chosen],overlap={k:sorted({r['sample_id'] for r in chosen}&v) for k,v in old.items()},known_case_overlap=sorted({r['sample_id'] for r in chosen}&known),T018_full_history_overlap=60,development_only=True,sources={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'data/MMLongBench/samples.json',ROOT/'research/results/T002/full_R2_results.json',ROOT/'research/results/T002/logs/full_R2.log']},cohort_sha256=sha(OUT/'cohort.jsonl')))
 # Agent source review only; full PDFs remain original source. No auto method imports these files.
 answerable=[r for r in chosen if r['group']!='NA']
 for chunk in range(2):write(OUT/f'oracle_review_queue_{chunk}.jsonl',answerable[chunk*20:(chunk+1)*20])
 print([(r['sample_id'],r['initial_pages'],r['input']['question']) for r in chosen]);print(read(OUT/'manifest.json'))
if __name__=='__main__':main()
