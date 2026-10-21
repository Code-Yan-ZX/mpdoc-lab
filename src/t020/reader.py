"""Common final-only reader. No GT, oracle notes or historical predictions are accepted."""
import base64,re
import fitz
from src.t020.common import *
from src.t020.io import call

CONTRACT='''\nAn external controller handles retrieval. In this call answer only from the supplied original page images. Keep scratchpad under 150 words. Finish with exactly one complete <answer>...</answer> or <not_answerable>...</not_answerable> block. If evidence is insufficient, state that in not_answerable. Do not issue query_update or request tools. Cite the attached physical PDF PAGE IDs, which can differ from printed page numbers. Generated navigation summaries are not evidence.\n'''
CONFIG=dict(version='T020-reader-v3-narrow-structured',model='docmemo-model',thinking=False,max_tokens=16384,temperature=.1,top_p=.001,repetition_penalty=1.05,dpi=150,parser='terminal_only_v1',document_summary='',page_text='',seed_base=20261021)

def extract(raw):
 raw=raw or '';repair=False
 # Explicit template-level thinking is disabled. Preserve the T019 structural typo repair.
 if raw.lstrip().startswith('<scratchpad>') and '<think>' not in raw and '</think>' in raw:
  head,tail=raw.rsplit('</think>',1)
  if head.rfind('<scratchpad>')>head.rfind('</scratchpad>'):
   raw=head+'</scratchpad>'+tail;repair=True
 clean=re.sub(r'<think>.*?</think>','',raw,flags=re.S|re.I)
 clean=re.sub(r'<think>.*$','',clean,flags=re.S|re.I)
 clean=re.sub(r'<scratchpad>.*?</scratchpad>','',clean,flags=re.S|re.I)
 clean=re.sub(r'<scratchpad>.*$','',clean,flags=re.S|re.I)
 clean=re.sub(r'<(?:query_update|notes|visual_query)>.*?</(?:query_update|notes|visual_query)>','',clean,flags=re.S|re.I)
 clean=re.sub(r'<(?:query_update|notes|visual_query)>.*$','',clean,flags=re.S|re.I)
 matches=[m for m in re.finditer(r'<(answer|not_answerable)>(.*?)</\1>',clean,re.S|re.I) if m.group(2).strip()]
 if not matches:return dict(final_answer='',execution_failure=True,answer_type='missing_terminal',delimiter_repair=repair)
 m=matches[-1]
 return dict(final_answer=m.group(2).strip(),execution_failure=False,answer_type=m.group(1).lower(),delimiter_repair=repair)

def assets(doc,pages,pdf_sha):
 result=[]
 with fitz.open(ROOT/'data/MMLongBench/documents'/doc) as pdf:
  assert pages==sorted(set(pages)) and all(1<=p<=len(pdf) for p in pages) and len(pages)<=13
  for p in pages:
   key=digest([pdf_sha,p,150]);index=ART/'image_index'/f'{key}.json'
   if index.exists():a=read(index);assert sha(a['path'])==a['sha256']
   else:
    b=pdf[p-1].get_pixmap(dpi=150).tobytes('png');h=__import__('hashlib').sha256(b).hexdigest();path=ART/'images'/f'{h}.png';path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
    a=dict(page=p,sha256=h,path=str(path),pdf_sha256=pdf_sha,dpi=150,bytes=len(b));write(index,a)
   result.append(a)
 return result

def payload(public,pages,seed):
 assert set(public)=={'sample_id','question','doc_id','pdf_sha256'},'Field whitelist violated'
 aa=assets(public['doc_id'],pages,public['pdf_sha256'])
 prompt=(ROOT/'prompts/doc_qa_prompt.txt').read_text().format(QUESTION=public['question'],DOCUMENT_SUMMARY='',RETRIEVED_PAGE_NUMBERS=', '.join(map(str,pages)),PAGE_TEXT='')+CONTRACT
 content=[dict(type='text',text=prompt)]
 for a in aa:content.extend([dict(type='text',text=f'PDF PAGE {a["page"]} (physical PDF page ID)'),dict(type='image_url',image_url=dict(url='sha256:'+a['sha256'],detail='high'))])
 return dict(model='docmemo-model',messages=[dict(role='user',content=content)],max_tokens=16384,temperature=.1,top_p=.001,repetition_penalty=1.05,seed=seed,chat_template_kwargs=dict(enable_thinking=False),structured_outputs=dict(regex=r'<scratchpad>[^<]*</scratchpad>\s*(?:<answer>[^<]+</answer>|<not_answerable>[^<]+</not_answerable>)')),aa

def public_row(row):return dict(sample_id=row['sample_id'],question=row['input']['question'],doc_id=row['input']['doc_id'],pdf_sha256=row['pdf_sha256'])

def generate(row,arm,pages,phase='formal_v3'):
 sid=row['sample_id'];offset={'A':0,'R':10000,'O':20000,'Q':30000,'G':40000,'C':50000,'smoke':60000}.get(arm,60000)
 p,aa=payload(public_row(row),sorted(set(pages)),20261021+int(sid[5:])+offset)
 r=call(f'{phase}:{sid}:{arm}',p)
 choice=r.get('response',{}).get('choices',[{}])[0] if r.get('success') else {}
 raw=choice.get('message',{}).get('content') or ''
 return dict(sample_id=sid,arm=arm,pages=sorted(set(pages)),image_mapping=aa,payload_sha256=digest(p),config_sha256=digest(CONFIG),request_id=r['request_id'],raw_content=raw,finish_reason=choice.get('finish_reason'),usage=(r.get('response') or {}).get('usage'),seconds=r['seconds'],transport_success=r['success'],**extract(raw))
