"""Independent CPU-only T020 cohort/legacy-source audit. Never calls a model."""
from pathlib import Path
import collections, datetime, hashlib, json, random, re
import fitz
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/results/T020'
def read(p):
 t=Path(p).read_text().strip()
 return json.loads(t) if not Path(p).name.endswith('.jsonl') else [json.loads(l) for l in t.splitlines() if l]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ident(r):
 s=r.get('input',r)
 return s['doc_id'],s['question'],tuple(sorted(map(int,s['evidence_pages'])))
def qtype(q):
 q=q.lower()
 if re.search(r'calculate|ratio|how many times|percentage.*(?:total|all)|average|difference|percent.*(?:change|increase|decrease)|turnover|sum of|combined|proportion',q):return 'calculation'
 if re.search(r'compar|higher|lower|highest|lowest|largest|smallest|more than|less than|most|least|between|versus',q):return 'comparison'
 return 'other'
def unique(rows):
 out={ident(r):r for r in rows}
 assert len(out)==len(rows)
 return out

def main():
 cohort=read(OUT/'cohort.jsonl');manifest=read(OUT/'manifest.json')
 samples=read(ROOT/'data/MMLongBench/samples.json')
 sourceidx={ident(r):f'mmlb-{i:04d}' for i,r in enumerate(samples)}
 ids={r['sample_id'] for r in cohort};keys={ident(r):r['sample_id'] for r in cohort}
 assert len(cohort)==len(ids)==len(keys)==60
 strata=collections.Counter('NA' if r['input']['answer']=='Not answerable' else 'multi' if len(set(r['input']['evidence_pages']))>=2 else 'single' for r in cohort)
 assert strata=={'multi':24,'single':16,'NA':20}
 assert all(r['input']==samples[int(r['sample_id'][5:])] for r in cohort)
 dev={}
 for name in ['T015','T016','T017']:
  m=read(ROOT/f'research/results/{name}/manifest.json')
  dev[name]=[dict(sample_id=s,input=samples[int(s[5:])]) for s in m['selected_sample_ids']]
 for name,p in [('T018_P1','T018/ablation/P1_cohort.jsonl'),('T018_P2','T018/ablation/P2_cohort.jsonl'),('T019','T019/cohort.jsonl'),('T019_capacity','T019/capacity_cohort.jsonl')]:dev[name]=read(ROOT/'research/results'/p)
 overlap={};docs={r['input']['doc_id'] for r in cohort}
 for name,rows in dev.items():
  overlap[name]=dict(n=len(rows),sample_id_overlap=sorted(ids&{r['sample_id'] for r in rows}),full_identity_overlap=sorted(keys[ident(r)] for r in rows if ident(r) in keys),identity_to_current_sample_id_mismatches=[r['sample_id'] for r in rows if sourceidx[ident(r)]!=r['sample_id']],document_overlap_n=len(docs&{r['input']['doc_id'] for r in rows}))
  assert overlap[name]['sample_id_overlap']==overlap[name]['full_identity_overlap']==[]
 # Reproduce metadata-only exclusion and seeded sampling without calling prepare.
 old={name:{r['sample_id'] for r in rows} for name,rows in dev.items() if name in ['T015','T016','T017','T019']}
 old['T018_controls']={r['sample_id'] for name in ['T018_P1','T018_P2'] for r in dev[name]}
 known={'mmlb-'+x for x in ['1041','0166','0111','1010','1023','0680','0581','0210','0036','0829','0796','0867','1004','0127','0008','0001','0022']}
 known.update(r['sample_id'] for r in read(ROOT/'research/results/T018/history/case_sources.json')['cases'])
 known.update(re.findall(r'mmlb-\d{4}',(ROOT/'research/results/T019/case_checks.json').read_text()))
 excluded=set.union(known,*old.values());pool=[]
 for i,s in enumerate(samples):
  sid=f'mmlb-{i:04d}';group='NA' if s['answer']=='Not answerable' else 'multi' if len(set(s['evidence_pages']))>=2 else 'single'
  pool.append(dict(sample_id=sid,input=s,group=group,question_type=qtype(s['question']),prior_dev=sid in excluded))
 rng=random.Random(20261021);chosen=[];selection=[]
 for group,n,priority in [('multi',24,16),('single',16,8),('NA',20,8)]:
  eligible=[r for r in pool if r['group']==group and not r['prior_dev']]
  target=[r for r in eligible if r['question_type']!='other' or re.search(r'page|between|all |each |total|only',r['input']['question'],re.I)]
  first=rng.sample(target,min(priority,len(target),n));rest=[r for r in eligible if r not in first]
  chosen+=first+rng.sample(rest,n-len(first))
  selection.append(dict(group=group,eligible=len(eligible),priority_pool=len(target),priority_selected=len(first),n=n))
 assert sorted(r['sample_id'] for r in chosen)==sorted(ids)
 assert selection==manifest['selection'] and dict(strata)==manifest['strata']
 assert manifest['cohort_sha256']==sha(OUT/'cohort.jsonl')
 assert all(sha(ROOT/p)==h for p,h in manifest['sources'].items())
 logs=[];cur=None
 for lineno,line in enumerate((ROOT/'research/results/T002/logs/full_R2.log').open(),1):
  try:r=json.loads(line)
  except ValueError:continue
  if not isinstance(r,dict):continue
  if 'answer' in r and 'evidence_pages' in r:
   cur=dict(input=r,input_line=lineno,retrievals=[],qa=[]);logs.append(cur)
  elif cur is not None and 'response_type' in r:cur['qa'].append((lineno,r))
  elif cur is not None and 'relevant_pages' in r:cur['retrievals'].append((lineno,r))
 logidx=unique(logs);legacyidx=unique(read(ROOT/'research/results/T002/full_R2_results.json'));bindings=[];pdfcache={}
 for r in cohort:
  k=ident(r);log=logidx[k];legacy=legacyidx[k];doc=r['input']['doc_id']
  if doc not in pdfcache:
   p=ROOT/'data/MMLongBench/documents'/doc
   with fitz.open(p) as f:pc=len(f)
   pdfcache[doc]=(pc,sha(p))
  pc,pdfhash=pdfcache[doc];retrieval_line,ret=log['retrievals'][0]
  assert len(log['qa'])==1
  qa_line,qa=log['qa'][0];rawpages=ret['relevant_pages'];actual=sorted({p for p in rawpages[:9] if isinstance(p,int) and 1<=p<=pc})
  assert actual==r['initial_pages'] and ret==r['initial_retrieval']
  assert legacy['final_answer']==qa['final_answer']==r['historical_answer']
  assert pc==r['page_count'] and pdfhash==r['pdf_sha256'] and log['input']==r['input']
  bindings.append(dict(sample_id=r['sample_id'],doc_id=doc,pdf_sha256=pdfhash,pdf_pages=pc,input_log_line=log['input_line'],first_retrieval_log_line=retrieval_line,only_qa_log_line=qa_line,qa_count=1,raw_first_retrieval_pages=rawpages,first_nine_then_renderer_pages=actual,page_filter_or_reorder_changed=rawpages[:9]!=actual,all_raw_pages_distinct_positive_ints=all(type(p)==int and p>0 for p in rawpages) and len(rawpages)==len(set(rawpages))))
 history=read(ROOT/'research/results/T018/inputs/official.jsonl')
 assert len(set(keys)&{ident(r) for r in history})==60
 discovery=set(read(ROOT/'research/results/T018/history/audit.json')['discovery_documents'])
 audit=dict(audit_version='T020_independent_cohort_v1',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),passed=True,scope='CPU-only metadata, deterministic cohort, legacy log/PDF source-binding audit; no model, GPU or accuracy judgment',n=60,strata=dict(strata),documents_n=len(docs),seed=20261021,selection_reproduced=True,selection=selection,selection_uses_new_method_scores=False,selection_answer_use='Only fixed answerability strata via exact Not answerable label; annotated evidence-page count only defines single/multi strata. Neither legacy answers nor accuracy labels determine selection.',prior_small_development_overlap=overlap,T018_full_history_identity_overlap_n=60,T018_discovery_document_overlap=sorted(docs&discovery),known_case_sample_overlap=sorted(ids&known),notes=['T016 has no cohort.jsonl; prepare.py falls back to T015 IDs for its T016 exclusion/overlap field. Independent audit uses the actual T016 manifest (80 rows). This does not change sampling because all T015 IDs are already excluded; true T016 overlap is also zero.','No sample overlap with prior small cohorts does not imply held-out independence. Six T018 discovery PDFs and the entire T018 historical corpus overlap; this is development diagnosis.','Page IDs are 1-based physical PDF positions; renderer uses load_page(p-1), sorted unique valid IDs. Printed page numbers may differ.','This audit binds planned/selected pages to source PDFs, not future HTTP image bytes. Per-request rendering/image mapping needs separate runtime audit.','Historical raw QA prompt/token usage is unavailable; matching persisted legacy final_answer to the single log QA is source binding, not proof the historical answer was clean.'],source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [OUT/'cohort.jsonl',OUT/'manifest.json',ROOT/'src/t020/prepare.py',ROOT/'src/t017/study.py',ROOT/'modules/step03_target_page_qa.py',Path(__file__).resolve()]},source_bindings=bindings,reproduce='/home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T020/independent_cohort_audit_source.py')
 (OUT/'independent_cohort_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:audit[k] for k in ['passed','n','strata','documents_n','selection_reproduced','T018_discovery_document_overlap']},ensure_ascii=False))
if __name__=='__main__':main()
