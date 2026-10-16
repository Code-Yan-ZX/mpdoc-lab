"""Exploratory SimpleDoc-based complete-cycle runner, separate from frozen T015.

Default ColQwen top-30 pool; --candidate-scope all-summaries allows gap-driven
selection outside that pool. Neither mode refreshes embedding search or
establishes document-wide absence. Requires an already
running local Qwen endpoint. This runner never starts/stops GPU servers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t016.cycles import execute


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-cycles',type=int,choices=(1,3,5,8),required=True)
    parser.add_argument('--page-budget',type=int,default=9)
    parser.add_argument('--force-cycles',action='store_true',help='Ignore controller early-stop, but respect page/pool exhaustion')
    parser.add_argument('--policy',choices=('generic','operator'),default='generic')
    parser.add_argument('--candidate-scope',choices=('top30','all-summaries'),default='top30')
    parser.add_argument('--sample-ids',nargs='+',required=True,help='Explicit original row IDs, e.g. mmlb-0023')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--base-url',default='http://127.0.0.1:8030/v1')
    parser.add_argument('--model',default='docmemo-model')
    parser.add_argument('--summaries',type=Path,default=Path('/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries'))
    args=parser.parse_args()
    # Delay heavyweight dependencies so --help and execution-engine tests are CPU-only.
    import httpx
    from openai import OpenAI
    from src.t015.run_t015 import call_model, images_for_pages, page_count, parse_answer, validate_decision
    from src.t015.controllers import build_prompt, parse_decision

    if args.page_budget < 1:
        parser.error('--page-budget must be positive')
    if len(args.sample_ids)!=len(set(args.sample_ids)):
        parser.error('Duplicate sample IDs')
    samples_path=ROOT/'data/MMLongBench/samples.json'
    candidates_path=ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json'
    samples=json.loads(samples_path.read_text())
    entries=json.loads(candidates_path.read_text())['entries']
    cache={(r['doc_id'],' '.join(r['question'].split())):r['top_pages'] for r in entries.values()}
    qa_template=(ROOT/'prompts/doc_qa_prompt.txt').read_text()
    retrieval_template=(ROOT/'prompts/page_retrieval_prompt.txt').read_text()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    config=dict(vars(args), output_dir=str(args.output_dir), summaries=str(args.summaries),
        retrieval_scope_description='unread-summary reranking; optional full summary pool; no embedding refresh',
        summary_chars_per_page=500,
        reader_thinking=False,qa_tokens=2048,retrieval_tokens=1500,controller_tokens=1500,final_tokens=400,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [Path(__file__),Path(__file__).with_name('cycles.py'),
                                 ROOT/'src/t015/run_t015.py',ROOT/'src/t015/controllers.py',
                                 ROOT/'src/t015/prompts/common.txt',ROOT/f'src/t015/prompts/{args.policy}.txt',
                                 ROOT/'prompts/doc_qa_prompt.txt',ROOT/'prompts/page_retrieval_prompt.txt',
                                 samples_path,candidates_path]})
    config_path=args.output_dir/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('Configuration differs; use a new output directory')
    config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    dest=args.output_dir/'traces.jsonl'
    done={}
    if dest.exists():
        for line in dest.read_text().splitlines():
            row=json.loads(line)
            if row['sample_id'] in done:
                raise ValueError('Duplicate stored sample ID')
            if not row.get('error'):
                done[row['sample_id']]=row
            else:
                raise ValueError('An earlier error is preserved; use a separate retry directory')
    client=OpenAI(api_key='EMPTY',base_url=args.base_url,timeout=1200,max_retries=2,
                  http_client=httpx.Client(trust_env=False))
    for sid in args.sample_ids:
        if sid in done:
            continue
        if not re.fullmatch(r'mmlb-\d{4}',sid):
            raise ValueError('Invalid sample ID')
        sample=samples[int(sid.removeprefix('mmlb-'))]
        doc_id,question=sample['doc_id'],sample['question']
        count=page_count(str(ROOT/'data/MMLongBench/documents'/doc_id))
        pool=[int(p) for p in cache[(doc_id,' '.join(question.split()))] if 1<=int(p)<=count][:30]
        summary_file=args.summaries/f'{doc_id}.json'
        summaries=json.loads(summary_file.read_text()).get('pages',{})
        if args.candidate_scope=='all-summaries':
            pool=list(dict.fromkeys(pool+[int(p) for p in summaries if str(p).isdigit() and 1<=int(p)<=count]))
        def summary(page):
            value=summaries.get(str(page),{})
            return str(value.get('summary','') if isinstance(value,dict) else value)
        calls=[]
        def call(content,stage,budget,pages=None,hashes=None):
            raw,record=call_model(client,args.model,content,stage,budget,pages,hashes)
            calls.append(record)
            return raw
        def retrieve(query,visited,remaining,limit,previous):
            formatted='\n\n'.join(f'Page {p}: {summary(p)[:500]}' for p in remaining)
            prompt=retrieval_template.format(PAGE_SUMMARIES=formatted,USER_QUERY=query)
            prompt+=f'\nSelect at most {limit} unread pages from the list. Already inspected PDF pages: {visited}.'
            if previous:
                prompt+='\nPrevious feedback (reported observations, not verified facts): '+json.dumps(previous,ensure_ascii=False)
            raw=call(prompt,'retrieval',1500)
            # Parse the FINAL complete block; scratchpad mentions do not count.
            matches=list(re.finditer(r'<selected_pages>(.*?)</selected_pages>',raw,re.S|re.I))
            block=matches[-1].group(1).strip().strip('[]').strip() if matches else ''
            valid=bool(re.fullmatch(r'\d+(?:\s*,\s*\d+)*',block))
            selected=[int(p.strip()) for p in block.split(',')] if valid else []
            return dict(pages=selected,raw=raw,parse_valid=valid)
        def read(original,pages):
            ordered,images,hashes=images_for_pages(doc_id,pages,ROOT/'data/MMLongBench/documents',
                Path('/home/yzx/doct/artifacts/pagecache/dpi150'))
            prompt=qa_template.format(QUESTION=original,DOCUMENT_SUMMARY='',
                RETRIEVED_PAGE_NUMBERS=', '.join(map(str,ordered)),PAGE_TEXT='')
            prompt+=('\nUse the attached PDF PAGE IDs for citations, not printed page numbers. '
                     'An external controller handles retrieval. Finish with one complete <answer> or '
                     '<not_answerable> block; keep the scratchpad brief. '
                     'Insufficient evidence means uncertainty, not proof of document-wide absence.')
            content=[{'type':'text','text':prompt}]
            for page,img in zip(ordered,images):
                content.extend([{'type':'text','text':f'PDF PAGE {page}:'},
                    {'type':'image_url','image_url':{'url':'data:image/png;base64,'+img,'detail':'high'}}])
            raw=call(content,'qa',2048,ordered,hashes)
            answer,kind,valid=parse_answer(raw)
            return dict(raw=raw,answer=answer,response_type=kind,parse_valid=valid,
                        query_update=answer if kind=='query_update' else None)
        def decide(original,observation,visited,remaining,cycle,previous):
            raw=call(build_prompt(args.policy,original,observation['raw'],visited,
                [(p,summary(p)) for p in remaining],args.page_budget-len(visited),cycle,
                max_rounds=args.max_cycles,max_new_pages=2,previous_state=previous),'controller',1500)
            decision=parse_decision(raw,remaining,args.page_budget-len(visited),max_new_pages=2)
            return validate_decision(decision,visited,remaining,args.page_budget-len(visited))
        def finalize(original,state,reason):
            prompt=('Extract a concise answer using only the observed QA response below. Preserve uncertainty. '
                    'Do not add facts or infer document-wide absence from a depleted budget. '
                    'Return exactly <answer>...</answer>; use Not answerable if the response cannot establish '
                    'an answer.\nQuestion: '+original+'\nStop reason: '+reason+'\nObserved QA:\n'+
                    (state['observation']['raw'] if state else 'No page was read.'))
            raw=call(prompt,'finalization',400)
            answer,kind,valid=parse_answer(raw)
            return dict(answer=answer,raw=raw,response_type=kind,parse_valid=valid)
        try:
            result=execute(question,pool,max_cycles=args.max_cycles,page_budget=args.page_budget,
                retrieve=retrieve,read=read,decide=decide,finalize=finalize,stop_early=not args.force_cycles)
            result.update(sample_id=sid,input=sample,doc_id=doc_id,final_answer=result['final']['answer'],
                calls=calls,error=None,summary_sha256=hashlib.sha256(summary_file.read_bytes()).hexdigest())
        except Exception as exc:
            result=dict(sample_id=sid,input=sample,doc_id=doc_id,final_answer='',
                        calls=calls,error=f'{type(exc).__name__}: {exc}',calls_incomplete=True)
        with dest.open('a') as handle:
            handle.write(json.dumps(result,ensure_ascii=False)+'\n')
        print(json.dumps({k:result.get(k) for k in ['sample_id','completed_cycles','stop_reason','error']}),flush=True)
        if result.get('error'):
            raise SystemExit('Run failed; original error/calls preserved')


if __name__=='__main__':
    main()
