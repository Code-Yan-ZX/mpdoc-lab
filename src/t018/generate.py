"""Two fresh QA arms around unchanged SimpleDoc QA; physical limit 400."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace

import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletion

from src.t018.study import ROOT,OUT,read,write,sha
from src.t018.runtime import owned,used_seconds
from src.t018.cohort import cohort_for
from modules.step03_target_page_qa import convert_pdf_pages_to_base64_images,query_llm_with_images,postprocess_answer

ART=Path('/home/yzx/doct/artifacts/T018')
LOCK=threading.Lock()


def image(doc_id,p):
    pdf=ROOT/'data/MMLongBench/documents'/doc_id
    key=hashlib.sha256((sha(pdf)+f':{p}:150').encode()).hexdigest()
    path=ART/'qa_images'/f'{key}.png';path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        imgs,_=convert_pdf_pages_to_base64_images(str(pdf),[p],150,False)
        assert len(imgs)==1
        temp=path.with_suffix(f'.{threading.get_ident()}.tmp')
        temp.write_bytes(base64.b64decode(imgs[0]));temp.replace(path)
    data=path.read_bytes()
    return dict(page=p,path=str(path),sha256=hashlib.sha256(data).hexdigest(),
                base64=base64.b64encode(data).decode())


def inputs(row,factor,arm):
    labels=row['new_pages'] if factor=='P1' and arm=='new' else row['old_pages']
    rendered=sorted(set(p for p in labels if 1<=p<=row['pdf_pages']))
    image_order=labels if factor=='P2' and arm=='new' else rendered
    assert len(image_order)<=13
    assets=[image(row['input']['doc_id'],p) for p in image_order]
    path=ROOT/'data/MMLongBench/text_doc'/row['input']['doc_id'].replace('.pdf','.txt')
    try:
        text_data=read(path);texts=[str(text_data[int(p)-1]) for p in labels];fallback=False
    except (FileNotFoundError,IndexError,KeyError,ValueError):texts=['' for p in labels];fallback=True
    return labels,assets,texts,dict(text_path=str(path),text_sha256=sha(path) if path.exists() else None,
                                 text_all_fallback=fallback)


def payload_assets(kwargs,assets):
    data=copy.deepcopy(kwargs);j=0
    for msg in data['messages']:
        if not isinstance(msg['content'],list):continue
        for part in msg['content']:
            if part.get('type')=='image_url':
                raw=part['image_url']['url'].split(',',1)[1]
                assert hashlib.sha256(base64.b64decode(raw)).hexdigest()==assets[j]['sha256']
                part['image_url']['url']='sha256:'+assets[j]['sha256'];j+=1
    assert j==len(assets)
    return data


class IO:
    def __init__(self):
        self.path=OUT/'generation_requests.jsonl'
        previous=read(self.path) if self.path.exists() else []
        self.count=sum(r['event']=='request_start' for r in previous)
        self.recovered={}
        for r in previous:
            if r['event']=='request_end' and r['success']:
                self.recovered.setdefault(r['label'],r)
        self.handle=self.path.open('a')
        self.frozen={(r['factor'],r['sample_id'],r['arm']):r
            for r in read(OUT/'ablation/frozen_payloads.jsonl')}
        self.client=OpenAI(api_key='EMPTY',base_url='http://127.0.0.1:8041/v1',max_retries=0,
            timeout=1800,http_client=httpx.Client(trust_env=False,follow_redirects=False))

    def append(self,row):
        self.handle.write(json.dumps(row,ensure_ascii=False)+'\n');self.handle.flush();os.fsync(self.handle.fileno())

    def call(self,label,assets,kwargs):
        metadata=payload_assets(kwargs,assets)
        if not label.startswith('capacity'):
            name,sid,arm=label.split(':')
            expected=copy.deepcopy(self.frozen[name.replace('_rep',''),sid,arm]['payload'])
            if name.endswith('_rep'):expected['seed']+=10000
            assert expected==metadata,'Actual input differs from frozen intervention payload'
        with LOCK:
            if label in self.recovered:
                prior=self.recovered[label]
                self.append(dict(event='journal_response_recovery',label=label,source_request_id=prior['request_id'],unix=time.time()))
                return ChatCompletion.model_validate(prior['response'])
            assert self.count<400,'Generation budget exhausted'
            record=read(OUT/'server.json');assert owned(record)
            assert used_seconds()+time.time()-record['launched_unix']<21600,'GPU-time budget exhausted'
            from src.t018.active_time import enforce
            enforce()
            self.count+=1;rid=self.count
            self.append(dict(event='request_start',request_id=rid,label=label,unix=time.time(),
                payload=metadata,assets=[{k:v for k,v in a.items() if k!='base64'} for a in assets],
                payload_sha256=hashlib.sha256(json.dumps(kwargs,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                sdk_max_retries=0,code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
        start=time.time()
        try:
            response=self.client.chat.completions.create(**kwargs)
            with LOCK:self.append(dict(event='request_end',request_id=rid,label=label,unix=time.time(),
                seconds=time.time()-start,success=True,response=response.model_dump(mode='json')))
            return response
        except Exception as exc:
            with LOCK:self.append(dict(event='request_end',request_id=rid,label=label,unix=time.time(),
                seconds=time.time()-start,success=False,error_type=type(exc).__name__,status_code=getattr(exc,'status_code',None)))
            raise RuntimeError('T018 generation transport failed: '+type(exc).__name__) from None


def capacity(io,label='capacity'):
    assert label.startswith('capacity') and ':' not in label and '/' not in label
    path=OUT/f'ablation/{label}.json'
    if path.exists():return
    row=next(r for r in read(OUT/'ablation/P1_cohort.jsonl') if r['pdf_pages']>=13)
    assets=[image(row['input']['doc_id'],p) for p in range(1,14)]
    content=[dict(type='text',text='There are thirteen page images attached. Reply only with the number of images: 13.')]
    content += [dict(type='image_url',image_url=dict(url='data:image/png;base64,'+a['base64'],detail='high')) for a in assets]
    kwargs=dict(model='docmemo-model',messages=[dict(role='user',content=content)],max_tokens=32,temperature=0,
                extra_body={'chat_template_kwargs':{'enable_thinking':False}})
    response=io.call(label,assets,kwargs)
    write(path,dict(response=response.model_dump(mode='json'),assets=[{k:v for k,v in a.items() if k!='base64'} for a in assets],
                    expected_images=13,transport_success=True))
    assert '13' in (response.choices[0].message.content or ''),'Capacity probe did not return expected count'


def work(io,row,factor,arm,rep):
    name=factor+('_rep' if rep else '')
    labels,assets,texts,text_meta=inputs(row,factor,arm)
    seed=(20271018 if rep else 20261018)+row['original_index']
    raw_response=None;request_ids=[]
    class Wrapper:
        def create(self,**kwargs):
            kwargs['seed']=seed
            return io.call(f'{name}:{row["sample_id"]}:{arm}',assets,kwargs)
    for attempt in range(1,3):
        raw_response=query_llm_with_images(row['input']['question'],[a['base64'] for a in assets],
            'docmemo-model',Wrapper(),2048,str(ROOT/'prompts/doc_qa_prompt.txt'),labels,texts,
            row['document_summary'],args=SimpleNamespace(text_only=False),client_img=None)
        if raw_response is not None:break
    answer,response_type=postprocess_answer(raw_response) if raw_response else (None,'no_response')
    answer=json.loads(json.dumps(answer,ensure_ascii=False))
    return dict(sample_id=row['sample_id'],original_index=row['original_index'],source_index=row['source_index'],
        input=row['input'],final_answer=answer,response_type=response_type,
        raw_qa_response=raw_response,factor=factor,arm=arm,replication=rep,
        qa_labels=labels,image_assets=[{k:v for k,v in a.items() if k!='base64'} for a in assets],
        seed=seed,attempts=attempt,error=None if raw_response is not None else 'T018 generation failed',
        **text_meta)


def run(factor,rep=False,workers=4,smoke_only=False):
    meta=read(OUT/'ablation/manifest.json')
    assert sha(ROOT/meta['protocol'])==meta['protocol_sha256']
    for p,digest in meta['source_hashes'].items():assert sha(ROOT/p)==digest
    assert sha(OUT/f'ablation/{factor}_cohort.jsonl')==meta[factor]['sha256']
    cohort=cohort_for(factor,rep)
    name=factor+('_rep' if rep else '')
    target=OUT/f'ablation/{name}_generated.jsonl'
    existing=read(target) if target.exists() else []
    done={(r['sample_id'],r['arm']):r for r in existing}
    assert len(done)==len(existing)
    io=IO()
    todo=[(r,a) for r in cohort for a in ('old','new') if (r['sample_id'],a) not in done]
    assert io.count+len(todo)<=400,'Insufficient generation budget for complete branch'
    jobs=[]
    for row in cohort:
        order=['old','new'] if int(hashlib.sha256(row['sample_id'].encode()).hexdigest(),16)%2==0 else ['new','old']
        jobs += [(row,a) for a in order if (row['sample_id'],a) not in done]
    def commit(result,handle):
        handle.write(json.dumps(result,ensure_ascii=False)+'\n');handle.flush()
        done[result['sample_id'],result['arm']]=result
        print(json.dumps(dict(event='qa_done',factor=name,rows=len(done),generation_requests=io.count,
            sample_id=result['sample_id'],arm=result['arm'],error=result['error'])),flush=True)
    with target.open('a') as handle:
        smoke_ids={r['sample_id'] for r in cohort[:2]}
        smoke_jobs=[(r,a) for r,a in jobs if r['sample_id'] in smoke_ids]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(work,io,r,factor,a,rep) for r,a in smoke_jobs]
            for future in as_completed(futures):commit(future.result(),handle)
        assert not any(done[sid,a]['error'] for sid in smoke_ids for a in ('old','new')),'Mechanism smoke transport failed'
        if smoke_only:return
        rest=[(r,a) for r,a in jobs if r['sample_id'] not in smoke_ids]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(work,io,r,factor,a,rep) for r,a in rest]
            for future in as_completed(futures):commit(future.result(),handle)
    assert len(done)==2*len(cohort)
    for arm in ('old','new'):
        write(OUT/f'ablation/inputs/{name}_{arm}.jsonl',[done[r['sample_id'],arm] for r in cohort])


if __name__=='__main__':
    logging.getLogger('httpx').setLevel(logging.WARNING)
    p=argparse.ArgumentParser();p.add_argument('factor',choices=['P1','P2','capacity']);p.add_argument('--rep',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--smoke-only',action='store_true');p.add_argument('--capacity-label',default='capacity');a=p.parse_args()
    if a.factor=='capacity':capacity(IO(),a.capacity_label)
    else:run(a.factor,a.rep,a.workers,a.smoke_only)
