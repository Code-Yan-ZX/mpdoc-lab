"""T017 frozen cohort preparation and resumable real-model runner."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t014.common import identity, sha256, unique_index, write_json, write_jsonl, read_rows

ART = Path('/home/yzx/doct/artifacts')
DEST = ROOT/'research/results/T017'


def group(sample):
    return 'NA' if sample['answer']=='Not answerable' else 'multi' if len(sample['evidence_pages'])>=2 else 'single'


def question_type(question):
    q=question.lower()
    if re.search(r'calculate|ratio|how many times|percentage.*(?:total|all)|average|difference|percent.*(?:change|increase|decrease)|turnover|sum of|combined|proportion',q):
        return 'calculation'
    if re.search(r'compar|higher|lower|highest|lowest|largest|smallest|more than|less than|most|least|between|versus',q):
        return 'comparison'
    return 'other'


def prepare():
    import fitz
    DEST.mkdir(parents=True,exist_ok=True)
    samples_path=ROOT/'data/MMLongBench/samples.json'
    legacy_path=ROOT/'research/results/T002/full_R2_results.json'
    log_path=ROOT/'research/results/T002/logs/full_R2.log'
    manifest_path=ROOT/'research/results/T015/manifest.json'
    top_path=ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json'
    samples=json.loads(samples_path.read_text())
    legacy=unique_index(read_rows(legacy_path),'legacy')
    logs=[]; current=None
    for line in log_path.open():
        try: row=json.loads(line)
        except ValueError: continue
        if not isinstance(row,dict): continue
        if 'answer' in row and 'evidence_pages' in row:
            current=dict(input=row,retrievals=[],qa=[]); logs.append(current)
        elif current is not None and 'response_type' in row: current['qa'].append(row)
        elif current is not None and 'relevant_pages' in row: current['retrievals'].append(row)
    logs=unique_index(logs,'legacy logs')
    top=json.loads(top_path.read_text())['entries']
    candidates={(r['doc_id'],' '.join(r['question'].split())):list(map(int,r['top_pages'][:30])) for r in top.values()}
    selected=json.loads(manifest_path.read_text())['selected_sample_ids']
    cohort=[]
    for sid in selected:
        sample=samples[int(sid[5:])]; key=identity(sample)
        old=legacy[key]; log=logs[key]
        if len(log['qa'])!=1: raise ValueError('Unexpected legacy QA count')
        with fitz.open(ROOT/'data/MMLongBench/documents'/sample['doc_id']) as pdf: count=pdf.page_count
        rawpages=log['retrievals'][0]['relevant_pages']
        actual=sorted(set(p for p in rawpages[:9] if isinstance(p,int) and 1<=p<=count))
        if old['final_answer']!=log['qa'][0]['final_answer']: raise ValueError('Baseline/log answer differs')
        summary=ART/'mmlb/qwen35_9b/summaries'/f"{sample['doc_id']}.json"
        cohort.append(dict(sample_id=sid,input=sample,baseline_answer=old['final_answer'],
            legacy_qa=log['qa'][0],initial_retrieval=log['retrievals'][0],initial_pages=actual,
            candidate_pages=[p for p in candidates[(sample['doc_id'],' '.join(sample['question'].split()))] if 1<=p<=count],
            page_count=count,stratum=group(sample),question_type=question_type(sample['question']),
            summary_sha256=sha256(summary),pdf_sha256=sha256(ROOT/'data/MMLongBench/documents'/sample['doc_id'])))
    smoke=['mmlb-1041','mmlb-0166','mmlb-0111']
    for g in ['NA','single','multi']:
        smoke.append(next(r['sample_id'] for r in cohort if r['stratum']==g and r['sample_id'] not in smoke))
    manifest=dict(n_samples=len(cohort),selected_sample_ids=selected,smoke_ids=smoke,
        strata=dict(Counter(r['stratum'] for r in cohort)),question_types=dict(Counter(r['question_type'] for r in cohort)),
        sources={str(p.relative_to(ROOT)):sha256(p) for p in [samples_path,legacy_path,log_path,manifest_path,top_path]},
        scope='previously observed development data; no held-out claim',legacy_usage='not available, not zero',
        zero_initial_page_ids=[r['sample_id'] for r in cohort if not r['initial_pages']])
    for name,value,writer in [('cohort.jsonl',cohort,write_jsonl),('manifest.json',manifest,write_json)]:
        path=DEST/name
        if path.exists():
            old=read_rows(path) if name.endswith('jsonl') else json.loads(path.read_text())
            if old!=value: raise ValueError('Refusing cohort change')
        else: writer(path,value)
    write_jsonl(DEST/'A_predictions.jsonl',[dict(sample_id=r['sample_id'],input=r['input'],final_answer=r['baseline_answer']) for r in cohort])
    print(json.dumps(manifest,ensure_ascii=False))


def run(args):
    import httpx
    from openai import OpenAI
    from src.t015.run_t015 import images_for_pages
    from src.t017.model_io import call_model, FORMAT_VERSION
    from src.t017.engine import run as execute
    cohort=read_rows(DEST/'cohort.jsonl')
    allowed=(json.loads((DEST/'manifest.json').read_text())['smoke_ids'] if args.smoke else [r['sample_id'] for r in cohort])
    if args.sample_ids: allowed=args.sample_ids
    selected=[r for r in cohort if r['sample_id'] in allowed]
    if len(selected)!=len(allowed): raise ValueError('Unknown requested sample')
    output=args.output or (DEST/'smoke' if args.smoke else DEST/'study')
    output.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'src/t017/engine.py',ROOT/'src/t017/prompts.py',ROOT/'src/t017/model_io.py',ROOT/'src/t015/run_t015.py',
           ROOT/'research/protocols/T017_evidence_completion.md',DEST/'cohort.jsonl']
    config=dict(model='docmemo-model',base_url=args.base_url,selected_sample_ids=allowed,
        rounds=2,new_pages=2,dpi=150,thinking=False,temperature=0.1,top_p=0.001,repetition_penalty=1.05,
        policies=['generic','constraint'],tokens=dict(grounding=2400,selection=1000,final=2000),
        summary_chars=500,candidate_limit=50,sdk_max_retries=0,selection_format_version=FORMAT_VERSION,
        model_path=str(ART/'models/Qwen3.5-9B'),
        model_source_sha256={name:sha256(ART/'models/Qwen3.5-9B'/name) for name in ['config.json','preprocessor_config.json','tokenizer_config.json','chat_template.jinja']},
        serving_capacity=dict(max_model_len=131072,images=13),
        source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in paths})
    cp=output/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=config: raise ValueError('Config changed: preserve old attempt and use a new directory')
    write_json(cp,config)
    dest=output/'traces.jsonl'
    existing=read_rows(dest) if dest.exists() else []
    done={(r['sample_id'],r['policy']):r for r in existing}
    if len(done)!=len(existing): raise ValueError('Duplicate stored task')
    if any(r.get('error') for r in done.values()): raise ValueError('Preserved errors: use separate retry directory')
    client=OpenAI(api_key='EMPTY',base_url=args.base_url,timeout=1200,max_retries=0,http_client=httpx.Client(trust_env=False))
    def generate(row,policy):
        start=time.time(); doc_id=row['input']['doc_id']; calls=[]
        summary_path=ART/'mmlb/qwen35_9b/summaries'/f'{doc_id}.json'
        if sha256(summary_path)!=row['summary_sha256']: raise ValueError('Summary changed')
        summary=json.loads(summary_path.read_text()).get('pages',{})
        summaries={int(p):str(s.get('summary','') if isinstance(s,dict) else s) for p,s in summary.items() if str(p).isdigit() and 1<=int(p)<=row['page_count']}
        def images(pages,prompt):
            ordered,imgs,hashes=images_for_pages(doc_id,pages,ROOT/'data/MMLongBench/documents',ART/'pagecache/dpi150')
            content=[dict(type='text',text=prompt)]
            for p,img in zip(ordered,imgs):
                content.extend([dict(type='text',text=f'PDF PAGE {p} (physical PDF page ID):'),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+img,detail='high'))])
            return content,ordered,hashes
        def call(content,stage,max_tokens,pages=None,image_hashes=None):
            raw,record=call_model(client,'docmemo-model',content,stage,max_tokens,pages,image_hashes,
                cache_dir=ART/'t017/cache')
            calls.append(record)
            # Every successful logical call is durably journaled before the next one.
            journal=ART/'t017/call_journals'/f"{row['sample_id']}_{policy}.jsonl"
            journal.parent.mkdir(parents=True,exist_ok=True)
            with journal.open('a') as handle: handle.write(json.dumps(record,ensure_ascii=False)+'\n')
            return raw,record
        try:
            trace=execute(sample_id=row['sample_id'],question=row['input']['question'],doc_id=doc_id,
                baseline_answer=row['baseline_answer'],initial_pages=row['initial_pages'],summaries=summaries,
                page_count=row['page_count'],candidate_pages=row['candidate_pages'],policy=policy,
                call=call,image_content=images,rounds=2,new_pages=2)
            trace.update(error=None)
        except Exception as exc:
            trace=dict(sample_id=row['sample_id'],policy=policy,final_answer=row['baseline_answer'],calls=calls,
                error=f'{type(exc).__name__}: {exc}',calls_incomplete=True)
        trace.update(input=row['input'],seconds=round(time.time()-start,3),config_sha256=sha256(cp),
            summary_sha256=row['summary_sha256'],pdf_sha256=row['pdf_sha256'])
        return trace
    pending=[(r,p) for r in selected for p in ['generic','constraint'] if (r['sample_id'],p) not in done]
    with dest.open('a') as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(generate,r,p) for r,p in pending]
        for future in as_completed(futures):
            trace=future.result();handle.write(json.dumps(trace,ensure_ascii=False)+'\n');handle.flush()
            done[(trace['sample_id'],trace['policy'])]=trace
            print(json.dumps(dict(event='completed',sample_id=trace['sample_id'],policy=trace['policy'],error=trace['error'],completed=len(done),total=2*len(selected))),flush=True)
    if any(t.get('error') for t in done.values()): raise SystemExit('Errors retained, require diagnosis')
    for policy,arm in [('generic','B'),('constraint','C')]:
        traces=[done[(r['sample_id'],policy)] for r in selected]
        write_jsonl(output/f'{arm}_predictions.jsonl',[dict(sample_id=t['sample_id'],input=t['input'],final_answer=t['final_answer'],error=t['error']) for t in traces])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run'])
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--sample-ids',nargs='+')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--base-url',default='http://127.0.0.1:8040/v1')
    args=parser.parse_args()
    prepare() if args.command=='prepare' else run(args)
