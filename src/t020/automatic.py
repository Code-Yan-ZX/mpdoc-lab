"""Blind Q/G/C navigation; imports no oracle and accepts public fields only."""
import argparse,re,json,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import fitz
from src.t020.common import *
from src.t020.io import call
from src.t020.reader import public_row,generate
from src.t017.engine import bm25_rank
FIELDS=['entity','year','metric','unit','scope']
QUERY_PROMPT='''Given the original question, currently read physical PDF pages, and the current reader response, identify missing information and rewrite a retrieval query preserving the question. Do not invent facts. Return JSON only: {"query":"...", "gaps":["..."], "requirements":{"entity":"...","year":"...","metric":"...","unit":"...","scope":"..."}}. At most 4 concise gaps. If none are apparent, search for independent confirming evidence.\n'''
Q_PROMPT='''Select up to four new physical PDF pages from retrieval candidates that best fill the stated information gaps. Candidate summaries are navigation clues, never original evidence. Return JSON {"selections":[{"page":1,"gap":"gap it fills","reason":"selection reason"}]}. Do not answer the question.\n'''
G_PROMPT='''Select up to four new physical PDF pages that best fill the stated gaps. Candidate summaries and edges are navigation clues, never original evidence. Use neighbor/table continuation relations where useful. Return JSON {"selections":[{"page":1,"gap":"gap it fills","reason":"selection reason"}]}. Do not answer the question.\n'''
C_PROMPT='''Select up to four new physical PDF pages to fill gaps, checking applicability before merging evidence. Navigation summaries/edges are clues only. For every considered selection give explicit compatibility for entity, year, metric, unit and scope, each one of compatible/unknown/incompatible; unknown is allowed for unavailable metadata. Reject a candidate with any incompatible field or no concrete gap contribution. Return JSON {"selections":[{"page":1,"gap":"concrete gap it fills","reason":"decision reason","compatibility":{"entity":"unknown","year":"unknown","metric":"unknown","unit":"unknown","scope":"unknown"},"decision":"pass"}]}. Include rejected candidates with decision=reject and reasons. Do not answer the question.\n'''

def textcall(label,prompt,max_tokens,schema):
 payload=dict(model='docmemo-model',messages=[dict(role='user',content=prompt)],max_tokens=max_tokens,temperature=.1,top_p=.001,repetition_penalty=1.05,seed=int(digest(label)[:8],16)%2147483647,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_schema',json_schema=dict(name='navigation',strict=True,schema=schema)))
 r=call(label,payload)
 choice=(r.get('response') or {}).get('choices',[{}])[0];raw=choice.get('message',{}).get('content') or ''
 try:v=json.loads(raw)
 except ValueError:v={}
 return v,dict(request_id=r['request_id'],raw=raw,finish_reason=choice.get('finish_reason'),usage=(r.get('response') or {}).get('usage'),seconds=r['seconds'],success=r['success'],payload_sha256=digest(payload))

def navigation(public,page_count):
 assert set(public)=={'sample_id','question','doc_id','pdf_sha256'}
 p=Path('/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries')/(public['doc_id']+'.json')
 cached=read(p).get('pages',{}) if p.exists() else {}
 summaries={};texts={}
 with fitz.open(ROOT/'data/MMLongBench/documents'/public['doc_id']) as pdf:
  for i,page in enumerate(pdf,1):
   text=page.get_text();texts[i]=text
   r=cached.get(str(i),'');s=r.get('summary','') if isinstance(r,dict) else str(r)
   summaries[i]=s[:650] if s else text[:650]
 assert len(summaries)==page_count
 return summaries,texts,dict(summary_path=str(p),summary_sha256=sha(p) if p.exists() else None,pdf_sha256=public['pdf_sha256'],scope='all physical pages; cached summary, PDF text fallback for navigation only')

def relation_pool(query,summaries,texts,initial):
 ranks=bm25_rank(query,summaries);score={r['page']:r['bm25_score'] for r in ranks};anchors=initial+[r['page'] for r in ranks[:8]]
 edges=[]
 for a in sorted(set(anchors)):
  for b in [a-1,a+1]:
   if b in summaries:edges.append(dict(source=a,target=b,type='physical_adjacent',verified_by='physical PDF order'))
  # Only explicit physical-page navigation links are admitted; printed-page links remain untrusted.
  for m in re.finditer(r'physical\s+(?:PDF\s+)?page\s+(\d+)',texts[a],re.I):
   b=int(m.group(1))
   if b in summaries:edges.append(dict(source=a,target=b,type='explicit_physical_page_reference',quote=m.group(0)))
  # Textual continuation is a navigation relation to the previous physical page, no semantic truth claim.
  if re.search(r'(?:table|statement|schedule).{0,80}continued',texts[a][:2000],re.I|re.S) and a-1 in summaries:
   edges.append(dict(source=a,target=a-1,type='continuation_heading',quote=re.search(r'(?:table|statement|schedule).{0,80}continued',texts[a][:2000],re.I|re.S).group(0)))
 ids={r['page'] for r in ranks[:20]}|{e['target'] for e in edges}
 ids=[p for p in ids if p not in initial];ids=sorted(ids,key=lambda p:(-score[p],p))[:40]
 for r in ranks:
  if len(ids)>=40:break
  if r['page'] not in initial and r['page'] not in ids:ids.append(r['page'])
 ids=sorted(ids,key=lambda p:(-score[p],p))
 rows=[dict(page=p,bm25_score=score[p],summary=summaries[p],relations=[e for e in edges if e['target']==p]) for p in ids]
 return ranks,rows,edges

def select_valid(obj,policy,allowed):
 accepted=[];decisions=[]
 for s in obj.get('selections',[]):
  p=s.get('page');why=[]
  if p not in allowed:why.append('not_in_shared_candidate_pool')
  if not str(s.get('gap','')).strip():why.append('no_gap_contribution')
  if policy=='C':
   comp=s.get('compatibility',{})
   if any(comp.get(k) not in ['compatible','unknown','incompatible'] for k in FIELDS):why.append('missing_or_invalid_compatibility')
   if any(comp.get(k)=='incompatible' for k in FIELDS):why.append('incompatible_field')
   if s.get('decision')!='pass':why.append('model_reject')
  if p in accepted:why.append('duplicate')
  if len(accepted)>=4:why.append('page_budget')
  if not why:accepted.append(p)
  decisions.append(dict(reported=s,accepted=not why,rule_reasons=why or ['gap_contribution_and_no_incompatible_field' if policy=='C' else 'candidate_and_gap_valid']))
 return accepted,decisions

def schema_query():
 req=dict(type='object',properties={k:dict(type='string') for k in FIELDS},required=FIELDS,additionalProperties=False)
 return dict(type='object',properties=dict(query=dict(type='string'),gaps=dict(type='array',items=dict(type='string')),requirements=req),required=['query','gaps','requirements'],additionalProperties=False)
def schema_select(policy):
 props=dict(page=dict(type='integer'),gap=dict(type='string'),reason=dict(type='string'))
 if policy=='C':props.update(compatibility=dict(type='object',properties={k:dict(type='string',enum=['compatible','unknown','incompatible']) for k in FIELDS},required=FIELDS,additionalProperties=False),decision=dict(type='string',enum=['pass','reject']))
 return dict(type='object',properties=dict(selections=dict(type='array',items=dict(type='object',properties=props,required=list(props),additionalProperties=False))),required=['selections'],additionalProperties=False)

def execute(public,initial,page_count,first,phase):
 assert set(public)=={'sample_id','question','doc_id','pdf_sha256'} and set(first)=={'raw_content','final_answer','execution_failure'}
 sid=public['sample_id'];summaries,texts,navmeta=navigation(public,page_count)
 context=dict(question=public['question'],read_pages=initial,reader_response=first['raw_content'])
 state,qcall=textcall(f'{phase}:{sid}:query',QUERY_PROMPT+json.dumps(context),1200,schema_query())
 query=state.get('query') or public['question'];ranks,pool,edges=relation_pool(query,summaries,texts,initial)
 qpool=[dict(page=r['page'],bm25_score=r['bm25_score'],summary=summaries[r['page']]) for r in ranks if r['page'] not in initial][:40]
 result=dict(sample_id=sid,query_state=state,query_call=qcall,query_used=query,query_changed=query!=public['question'],retrieval_query_sha256=digest(query),original_query_ranking=bm25_rank(public['question'],summaries)[:8],rewritten_ranking=ranks[:20],navigation=navmeta,shared_candidate_pool=pool,relations=edges,Q_candidate_pool=qpool,selections={})
 for policy,prompt in [('Q',Q_PROMPT),('G',G_PROMPT),('C',C_PROMPT)]:
  candidates=qpool if policy=='Q' else pool
  obj,rec=textcall(f'{phase}:{sid}:select:{policy}',prompt+json.dumps(dict(question=public['question'],state=state,candidates=candidates)),1600,schema_select(policy))
  pages,decisions=select_valid(obj,policy,[r['page'] for r in candidates])
  result['selections'][policy]=dict(pages=pages,decisions=decisions,selector_call=rec,raw_decision=obj)
 return result

def run(smoke=False,workers=4):
 source=OUT/('public_auto_smoke_cohort.jsonl' if smoke else 'public_cohort.jsonl');rows=read(source)
 firsts=read(OUT/('auto_smoke_first.jsonl' if smoke else 'stage1.jsonl'));firsts={r['sample_id']:r for r in firsts if smoke or r['arm']=='A'}
 phase='auto_smoke_v2' if smoke else 'auto_formal_v1';path=OUT/('auto_smoke_v2.jsonl' if smoke else 'auto_navigation.jsonl');anspath=OUT/('auto_smoke_v2_answers.jsonl' if smoke else 'automatic.jsonl')
 done={r['sample_id']:r for r in read(path)} if path.exists() else {};answerdone={(r['sample_id'],r['arm']) for r in read(anspath)} if anspath.exists() else set()
 if not smoke:
  frozen=read(OUT/'auto_freeze.json');assert read(OUT/'auto_authorization.json')['continue_automatic']
  for p,h in frozen['files'].items():assert sha(ROOT/p)==h,p
 def work(row):
  sid=row['sample_id'];public={k:row[k] for k in ['sample_id','question','doc_id','pdf_sha256']}
  if sid in done:nav=done[sid]
  else:
   nav=execute(public,row['initial_pages'],row['page_count'],{k:firsts[sid][k] for k in ['raw_content','final_answer','execution_failure']},phase);append(path,nav)
  for arm in ['Q','G','C']:
   if (sid,arm) in answerdone:continue
   pages=sorted(set(row['initial_pages']+nav['selections'][arm]['pages']))
   assert len(pages)<=13 and len(set(pages)-set(row['initial_pages']))<=4
   reader_row=dict(sample_id=sid,input=dict(question=row['question'],doc_id=row['doc_id']),pdf_sha256=row['pdf_sha256'])
   r=generate(reader_row,arm,pages,phase);append(anspath,r)
  print(sid,'auto done',flush=True)
 with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(work,rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=4);a=p.parse_args();run(a.smoke,a.workers)
