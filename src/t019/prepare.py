"""Freeze 80 by identity/input strata only; no scores used for selection."""
from collections import Counter
import math
import re
import shutil
from types import SimpleNamespace
import fitz
from transformers import AutoTokenizer
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from src.t019.common import *
from modules.step03_target_page_qa import query_llm_with_images

def base_payload(row,assets,texts):
    captured={}
    class Capture:
        def create(self,**kw):
            captured.update(kw)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='capture'))])
    query_llm_with_images(row['input']['question'],['sha256:'+a['sha256'] for a in assets],
       'docmemo-model',Capture(),2048,str(ROOT/'prompts/doc_qa_prompt.txt'),row['pages'],texts,row['document_summary'],args=SimpleNamespace(text_only=False))
    # query wrapper adds a data URL; replace only the placeholder with resolvable hash.
    for part in captured['messages'][0]['content']:
        if part['type']=='image_url':part['image_url']['url']=part['image_url']['url'].split(',',1)[1]
    captured.update(captured.pop('extra_body'))
    captured['seed']=20261019+row['original_index']
    return captured

def image(doc,page,pdf_sha):
    import hashlib
    key=hashlib.sha256((pdf_sha+f':{page}:150').encode()).hexdigest()
    old=Path('/home/yzx/doct/artifacts/T018/qa_images')/f'{key}.png'
    if old.exists():b=old.read_bytes()
    else:
        with fitz.open(ROOT/'data/MMLongBench/documents'/doc) as pdf:b=pdf[page-1].get_pixmap(dpi=150).tobytes('png')
    h=hashlib.sha256(b).hexdigest();path=ART/'images'/f'{h}.png';path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.write_bytes(b)
    return dict(page=page,sha256=h,path=str(path),bytes=len(b),dpi=150,pdf_sha256=pdf_sha)

def main():
    assert not (OUT/'cohort.jsonl').exists(),'Cohort already frozen'
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL))
    rows=read(ROOT/'research/results/T018/inputs/official.jsonl')
    source=ROOT/'research/results/T018/inputs/official.jsonl'
    dimensions={};pdf_hash={};pool=[];excluded=Counter()
    for r in rows:
        doc=r['input']['doc_id'];pages=r['relevant_pages']
        if doc not in dimensions:
            path=ROOT/'data/MMLongBench/documents'/doc
            with fitz.open(path) as pdf:dimensions[doc]=[(math.ceil(p.rect.width*150/72),math.ceil(p.rect.height*150/72)) for p in pdf]
            pdf_hash[doc]=sha(path)
        if not 1<=len(pages)<=13:excluded['page_count_outside_1_13']+=1;continue
        if len(pages)!=len(set(pages)) or any(not 1<=p<=len(dimensions[doc]) for p in pages):excluded['duplicate_or_invalid_page']+=1;continue
        textpath=ROOT/'data/MMLongBench/text_doc'/doc.replace('.pdf','.txt')
        try:
            text=read(textpath);texts=[str(text[p-1]) for p in pages];fallback=False
        except (FileNotFoundError,IndexError,KeyError,ValueError):texts=['' for _ in pages];fallback=True
        row=dict(sample_id=r['sample_id'],original_index=r['original_index'],source_index=r['source_index'],input=r['input'],pages=pages,document_summary=r['document_summary'],pdf_sha256=pdf_hash[doc],text_path=str(textpath),text_sha256=sha(textpath) if textpath.exists() else None,text_fallback=fallback,texts=texts)
        dummy=[dict(sha256='placeholder') for _ in pages]
        payload=base_payload(row,dummy,texts)
        # Template only sees image_url keys; its literal image_pad counts as 1, replace with grid count.
        total=0
        for p in pages:
            w,h=dimensions[doc][p-1];rh,rw=smart_resize(h,w,factor=32,min_pixels=65536,max_pixels=16777216);total+=(rh//32)*(rw//32)
        ids=tokenizer.apply_chat_template(payload['messages'],add_generation_prompt=True,enable_thinking=True,tokenize=True,return_dict=False)
        row['input_length_local']=len(ids)+total-len(pages)
        # Preserve the initially frozen selection rule as an explicit vision-length proxy.
        # The first run accidentally used len(BatchEncoding)==2; actual capacity uses service tokenize.
        row['selection_length_proxy']=2+total-len(pages)
        row['group']='NA' if row['input']['answer']=='Not answerable' else ('A_multi' if len(set(row['input']['evidence_pages']))>=2 else 'A_single')
        pool.append(row)
    cohort=[];strata=[]
    for group,quotas in [('A_single',[10,10,10]),('A_multi',[10,10,10]),('NA',[7,7,6])]:
        group_rows=sorted((r for r in pool if r['group']==group),key=lambda r:(r['selection_length_proxy'],r['sample_id']))
        for i,q in enumerate(quotas):
            subset=group_rows[len(group_rows)*i//3:len(group_rows)*(i+1)//3]
            assert len(subset)>=q
            for r in subset:r['length_stratum']=['low','middle','high'][i]
            chosen=sorted(subset,key=lambda r:__import__('hashlib').sha256(('T019:cohort:'+r['sample_id']).encode()).hexdigest())[:q]
            cohort+=chosen
            strata.append(dict(group=group,length=['low','middle','high'][i],pool=len(subset),selected=q,range=[min(r['selection_length_proxy'] for r in subset),max(r['selection_length_proxy'] for r in subset)]))
    assert len(cohort)==80
    cohort=sorted(cohort,key=lambda r:__import__('hashlib').sha256(('T019:execution:'+r['sample_id']).encode()).hexdigest())
    write(OUT/'selection_pool.jsonl',[{k:v for k,v in r.items() if k not in ['texts','input','document_summary']} for r in pool])
    selected={r['sample_id'] for r in cohort}
    # Fixed non-formal preflight: low/middle/high answerable + NA + 13-image capacity.
    checks=[]
    for label,condition in [('low',lambda r:r['group']!='NA' and r['length_stratum']=='low'),('middle',lambda r:r['group']!='NA' and r['length_stratum']=='middle'),('high',lambda r:r['group']!='NA' and r['length_stratum']=='high'),('NA',lambda r:r['group']=='NA'),('13images',lambda r:len(r['pages'])==13)]:
        candidates=[r for r in pool if r['sample_id'] not in selected and r['sample_id'] not in {x['sample_id'] for x in checks} and condition(r)]
        if not candidates and label=='13images':
            # Capacity input may use 13 original pages of an unselected source doc, not a formal identity.
            candidates=[dict(r,pages=list(range(1,14)),texts=['']*13,preflight_pages_override=True) for r in pool if r['sample_id'] not in selected and len(dimensions[r['input']['doc_id']])>=13]
        assert candidates,label
        r=sorted(candidates,key=lambda r:__import__('hashlib').sha256(('T019:preflight:'+label+':'+r['sample_id']).encode()).hexdigest())[0]
        checks.append(dict(r,preflight_label=label))
    for collection,name in [(cohort,'cohort'),(checks,'capacity_cohort')]:
        for i,r in enumerate(collection):
            assets=[image(r['input']['doc_id'],p,r['pdf_sha256']) for p in r['pages']]
            r['assets']=assets;r['base_payload']=base_payload(r,assets,r['texts']);r['input_sha256']=digest(r['base_payload']['messages'])
            print(json.dumps(dict(event='prepared',kind=name,done=i+1,sid=r['sample_id'])),flush=True)
        write(OUT/f'{name}.jsonl',collection)
    write(OUT/'cohort_freeze.json',dict(unix=time.time(),source=str(source.relative_to(ROOT)),source_sha256=sha(source),n=80,strata=strata,excluded=dict(excluded),eligible=len(pool),documents=len({r['input']['doc_id'] for r in cohort}),no_score_selection=True,development_only=True,cohort_sha256=sha(OUT/'cohort.jsonl'),capacity_cohort_sha256=sha(OUT/'capacity_cohort.jsonl'),protocol_sha256=sha(ROOT/'research/protocols/T019_thinking_budget.md'),formal_generation_started=False))
if __name__=='__main__':main()
