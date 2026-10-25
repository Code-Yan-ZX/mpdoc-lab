"""Question-blind summaries, shared source anchors and ColQwen candidates.

Separate commands make expensive preparation explicit. All data and wire files
live under ART; public receipts contain identities/hashes rather than datasets.
No ground-truth labels are read by this module.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import gzip
import io
import json
import os
from pathlib import Path
import re
import time

from src.t037.common import ART, OUT, ROOT, MODEL, ENCODER, append, digest, encoded, rows, save, sha, study

SUMMARY_PROMPT = Path('/home/yzx/doct/artifacts/DocMemo/prompts/general_summary_prompt.txt')
RULES = dict(candidate_count=30, image_dpi=150, summary_output_tokens=2048,
             summary_navigation_tokens=320, unit_tokens=96, units_per_page=2,
             source_prescreen='descending distinct query token overlap then PDF block order',
             source_extractor='PyMuPDF native text blocks; no inferred visual semantics')
SOURCE_GATE=dict(min_valid_units_per_confirmation_document=1,
                 min_valid_candidate_page_fraction=.5)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)


def prefix(text, limit, tok):
    """A literal prefix of the source, bounded using tokenizer character offsets."""
    info = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(info['input_ids']) <= limit:
        return text
    end=info['offset_mapping'][limit - 1][1]
    # Several byte-level tokens can share one Unicode character offset.
    # A literal character prefix must be re-encoded before accepting its cap.
    while end>0 and len(tok.encode(text[:end],add_special_tokens=False))>limit:
        end-=1
    return text[:end]


def tokens(text):
    return set(re.findall(r'[\w]+', text.casefold()))


def public_cases(path):
    data = rows(path)
    if len(data) != 50 or len({r['pdf_sha256'] for r in data}) != 50:
        raise ValueError('Preparation requires 48 confirmation plus two distinct interface PDFs')
    if any(any(k in row for k in ('answer', 'evidence_pages', 'prediction', 'score')) for row in data):
        raise ValueError('Labels must not enter public preparation input')
    for case in data:
        if sha(case['pdf_path']) != case['pdf_sha256']:
            raise ValueError('Physical PDF changed before preparation')
    return data


def extract_index(cases):
    import fitz
    began = time.monotonic()
    receipt = []
    for case in cases:
        target = ART / 'source' / f'{case["sample_id"]}.json'
        with fitz.open(case['pdf_path']) as document:
            pages = []
            for index, page in enumerate(document):
                units = []
                for block_index, block in enumerate(page.get_text('blocks', sort=True)):
                    if len(block) < 7 or block[6] != 0 or not block[4].strip():
                        continue
                    x0, y0, x1, y1 = block[:4]
                    valid = (bool(tokens(block[4])) and 0 <= x0 < x1 <= page.rect.width + .01
                             and 0 <= y0 < y1 <= page.rect.height + .01)
                    units.append(dict(unit_id=f'p{index+1}b{block_index}', page_id=index+1,
                                      text=block[4], bbox=list(block[:4]) if valid else None, source_valid=bool(valid),
                                      extraction='native_text_block', block_index=block_index))
                pages.append(dict(page_id=index+1, width=page.rect.width, height=page.rect.height,
                                  source_units=units, native_text=page.get_text(),
                                  extraction_status='ok' if any(u['source_valid'] for u in units) else 'unknown_no_valid_native_text'))
            record = dict(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'], pages=pages)
        if target.exists() and json.loads(target.read_text()) != record:
            raise ValueError('Existing source extraction differs; preserve original and investigate')
        save(target, record)
        receipt.append(dict(sample_id=case['sample_id'],split=case['split'],path=str(target),sha256=sha(target),
                            pages=len(pages),unknown_pages=sum(not any(u['source_valid'] for u in p['source_units']) for p in pages),
                            valid_units=sum(u['source_valid'] for p in pages for u in p['source_units'])))
    result = dict(stage='source_extraction', seconds=time.monotonic()-began, rules=RULES, cases=receipt)
    save(OUT / 'source_index.json', result)
    no_source=[r['sample_id'] for r in receipt if r['split']=='confirm' and r['valid_units']<1]
    save(OUT/'source_extraction_gate.json',dict(status='PASS' if not no_source else 'STOP_NO_SOURCE_ANCHORS',
                                              source_gate=SOURCE_GATE,confirmation_documents_without_source=no_source))
    if no_source:
        raise RuntimeError('Confirmation document lacks any valid native source anchor; no replacement or model calls')
    return result


def candidates(cases, gpu):
    """Same local ColQwen2.5, all physical pages, no oracle candidate pages."""
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    import fitz
    import torch
    from PIL import Image
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
    from src.t035.runtime import gpu_snapshot
    if time.time() >= study()['deadline_unix']:
        raise RuntimeError('Study deadline reached')
    before = gpu_snapshot(gpu)
    if before['free_mib'] < 16384:
        raise RuntimeError('ColQwen needs 12 GiB plus 4 GiB free reserve')
    snapshot=ART/'encoder_source_snapshot'
    snapshot.mkdir(parents=True,exist_ok=True)
    code_files=[Path(__file__).resolve(),ROOT/'src/t037/common.py']
    for source in code_files:
        target=snapshot/source.name
        if target.exists() and target.read_bytes()!=source.read_bytes():
            raise ValueError('Encoder source changed since its first preparation freeze')
        target.write_bytes(source.read_bytes())
    save(OUT/'encoder_preparation_freeze.json',dict(unix=time.time(),sources={str(p):sha(p) for p in code_files},
         rules=RULES,source_snapshot=str(snapshot),gpu_id=gpu,
         cases=[dict(sample_id=c['sample_id'],pdf_sha256=c['pdf_sha256'],question_sha256=digest(c['question'])) for c in cases]))
    journal = OUT / 'prep_gpu_sessions.jsonl'
    existing = rows(journal)
    if sum(r['event'] == 'start' for r in existing) != sum(r['event'] == 'end' for r in existing):
        raise RuntimeError('Unknown encoder session; settle before restart')
    from src.t037.runtime import session_totals
    service_occupied,service_unknown=session_totals(OUT/'service_sessions.jsonl')
    if service_unknown:
        raise RuntimeError('Unsettled service session; do not overlap/restart encoder')
    began = time.time()
    session = f'colqwen-{time.time_ns()}'
    encoder_plan_hash=digest(dict(cases=[dict(sample_id=c['sample_id'],pdf_sha256=c['pdf_sha256'],
                                  question_sha256=digest(c['question'])) for c in cases],rules=RULES))
    append(journal, dict(event='start', session_id=session, unix=began, gpu_id=gpu, pid=os.getpid(), before=before,
                         plan_sha256=encoder_plan_hash))
    count, queries, status = 0, 0, 'failed'
    try:
        processor = ColQwen2_5_Processor.from_pretrained(str(ENCODER), local_files_only=True)
        model = ColQwen2_5.from_pretrained(str(ENCODER), torch_dtype=torch.bfloat16,
                     trust_remote_code=True, local_files_only=True, attn_implementation='sdpa').to('cuda').eval()
        for case in cases:
            output = ART / 'candidates' / f'{case["sample_id"]}.json'
            if output.exists():
                saved = json.loads(output.read_text())
                if saved['pdf_sha256'] != case['pdf_sha256'] or saved['question_sha256'] != digest(case['question']):
                    raise ValueError('Existing candidate identity differs')
                continue
            values = []
            with fitz.open(case['pdf_path']) as document, torch.inference_mode():
                query = model(**processor.process_queries([case['question']]).to('cuda'))
                queries+=1
                for page_index, page in enumerate(document):
                    if time.time() >= study()['deadline_unix']:
                        raise RuntimeError('Absolute study deadline')
                    occupied = service_occupied+sum(r.get('occupied_seconds', 0) for r in existing) + time.time()-began
                    if occupied >= 28800:
                        raise RuntimeError('Study preparation GPU ceiling reached')
                    pix = page.get_pixmap(dpi=150, colorspace=fitz.csRGB, alpha=False)
                    im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                    embedding = model(**processor.process_images([im]).to('cuda'))
                    count += 1
                    score = processor.score_multi_vector(query, embedding).float().cpu().item()
                    values.append((page_index+1, score))
                    del embedding
                del query
            ordered = sorted(values, key=lambda x:(-x[1], x[0]))[:30]
            save(output, dict(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'],
                             question_sha256=digest(case['question']), encoder=str(ENCODER),
                             top_pages=[p for p, _ in ordered], scores=values, rules=RULES))
            print(json.dumps(dict(stage='candidates', sample_id=case['sample_id'], pages=len(values))), flush=True)
        status = 'complete'
    finally:
        append(journal, dict(event='end', session_id=session, unix=time.time(), status=status,plan_sha256=encoder_plan_hash,
                             occupied_seconds=time.time()-began, page_encoder_forwards=count,query_encoder_forwards=queries))
    receipt = dict(stage='colqwen_candidates', encoder=str(ENCODER),
                   resources={str(p):sha(p) for p in [ENCODER/'adapter_config.json', ENCODER/'config.json', ENCODER/'adapter_model.safetensors'] if p.exists()},
                   cases=[dict(sample_id=c['sample_id'],path=str(ART/'candidates'/f'{c["sample_id"]}.json'),
                               sha256=sha(ART/'candidates'/f'{c["sample_id"]}.json')) for c in cases])
    save(OUT / 'candidate_index.json', receipt)
    return dict(stage='candidates', complete=len(cases), page_encoder_forwards=count,query_encoder_forwards=queries)


def summary_jobs(cases):
    """Render unchanged full pages and freeze question-blind preparation jobs."""
    import fitz
    from PIL import Image
    from transformers import AutoImageProcessor
    began=time.monotonic()
    processor = AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True)
    prompt = SUMMARY_PROMPT.read_text()
    jobs, identities = [], []
    tok=tokenizer()
    for case in cases:
        ranking = json.loads((ART/'candidates'/f'{case["sample_id"]}.json').read_text())
        source = json.loads((ART/'source'/f'{case["sample_id"]}.json').read_text())
        with fitz.open(case['pdf_path']) as document:
            for page in sorted(ranking['top_pages']):
                image_path = ART / 'pages' / case['sample_id'] / f'p{page:04d}.png'
                image_path.parent.mkdir(parents=True, exist_ok=True)
                pix = document[page-1].get_pixmap(dpi=150, colorspace=fitz.csRGB, alpha=False)
                im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                im.save(image_path, format='PNG')
                patches = processor.get_number_of_image_patches(pix.height, pix.width)
                image = dict(page=page, path=str(image_path),sha256=sha(image_path), width=pix.width,height=pix.height,
                             visual_tokens=patches//(int(processor.merge_size)**2), dpi=150)
                native = source['pages'][page-1]['native_text']
                text = prompt + (f'\n\nExtracted page text:\n<page_text>\n{native}\n</page_text>' if native.strip() else '')
                text_tokens=len(tok.encode(text,add_special_tokens=False))
                if text_tokens+image['visual_tokens']+2048+128>131072:
                    raise ValueError('Offline page-summary input exceeds common model context; stop before calls')
                job = dict(job_id=f'{case["sample_id"]}:p{page}', sample_id=case['sample_id'], page=page,
                           pdf_sha256=case['pdf_sha256'], text=text, image=image, seed=2026103700+page)
                jobs.append(job)
                identities.append(dict(job_id=job['job_id'], sha256=digest(job), image_sha256=image['sha256']))
    path = ART / 'summary_jobs.jsonl'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(b''.join(encoded(j)+b'\n' for j in jobs))
    offline = sum(r.get('occupied_seconds',0) for r in rows(OUT/'prep_gpu_sessions.jsonl'))
    config = config_defaults()
    config.update(gpu_limit_seconds=28800, completion_marker='preparation_complete.json')
    plan = dict(experiment='T037_PREP', config=config, jobs_path=str(path),jobs_sha256=sha(path),
                summary_job_count=len(jobs), offline_gpu_seconds=offline)
    save(OUT/'preparation_plan.json',plan)
    sources = {str(p):sha(p) for p in [*sorted((ROOT/'src/t037').glob('*.py')),SUMMARY_PROMPT,
                                     ROOT/'src/t032/runner.py',OUT/'study_start.json'] if p.exists()}
    resources = {str(path):sha(path),str(OUT/'prep_gpu_sessions.jsonl'):sha(OUT/'prep_gpu_sessions.jsonl')}
    resources.update({j['image']['path']:j['image']['sha256'] for j in jobs})
    save(OUT/'preparation_freeze.json',dict(plan_sha256=sha(OUT/'preparation_plan.json'), sources=sources, resources=resources))
    save(OUT/'summary_job_index.json',dict(path=str(path),sha256=sha(path),jobs=len(jobs),identities=identities,
                                         rendering_and_job_seconds=time.monotonic()-began,
                                         prompt_path=str(SUMMARY_PROMPT),prompt_sha256=sha(SUMMARY_PROMPT),rules=RULES))
    return dict(stage='summary_jobs',jobs=len(jobs),offline_gpu_seconds=offline)


def capacity(cases):
    """Check bounded navigation inputs before paying for new page summaries."""
    from src.t037.runner import build_navigation_request,request_budget
    tok=tokenizer(); config=config_defaults(); checks=[]
    placeholder=prefix('summary '*500,320,tok)
    for case in cases:
        source=json.loads((ART/'source'/f'{case["sample_id"]}.json').read_text())
        candidate=json.loads((ART/'candidates'/f'{case["sample_id"]}.json').read_text())
        pages=[]; query=tokens(case['question'])
        for p in candidate['top_pages']:
            units=source['pages'][p-1]['source_units']
            ordered=sorted(units,key=lambda u:(u['source_valid'] is not True,-len(query&tokens(u['text'])),u['block_index']))
            pages.append(dict(page=p,summary=placeholder,source_units=[dict(u,text=prefix(u['text'],96,tok)) for u in ordered[:2]]))
        public=dict(sample_id=case['sample_id'],seed=3701,input=dict(question=case['question'],doc_id=case['doc_id']),pages=pages)
        budgets={stage:request_budget(build_navigation_request(public,stage,config),config)
                 for stage in ('A_navigation','shared_navigation')}
        checks.append(dict(sample_id=case['sample_id'],split=case['split'],budgets=budgets,
                           valid_source_units=sum(u['source_valid'] is True for p in pages for u in p['source_units']),
                           valid_pages=sum(any(u['source_valid'] is True for u in p['source_units']) for p in pages),
                           candidate_pages=len(pages),unknown_pages=sum(not any(u['source_valid'] is True for u in p['source_units']) for p in pages)))
    confirmation=[r for r in checks if r['split']=='confirm']
    total_pages=sum(r['candidate_pages'] for r in confirmation)
    fraction=sum(r['valid_pages'] for r in confirmation)/total_pages
    passed=all(r['valid_source_units']>=1 for r in confirmation) and fraction>=.5
    result=dict(status='PASS' if passed else 'STOP_INSUFFICIENT_SHARED_SOURCE',stage='prospective_capacity',
                source_gate=SOURCE_GATE,confirmation_valid_candidate_page_fraction=fraction,
                summary_placeholder_tokens=len(tok.encode(placeholder,add_special_tokens=False)),
                cases=checks,navigation_text_cap=config['nav_text_token_cap'],
                limitation='Static token placeholder; actual generated summary text checked again in final frozen preflight.')
    save(OUT/'capacity_pre_summary.json',result)
    if not passed:
        raise RuntimeError('Shared native source input fails registered feasibility gate; no summary/QA calls')
    return result


def config_defaults():
    return dict(endpoint='http://127.0.0.1:8037/v1',model='docmemo-model',model_path=str(MODEL),tokenizer_path=str(MODEL),
                gpu_id=0,gpu_memory_utilization=.55,max_num_seqs=2,gpu_reserve_mib=4096,gpu_limit_seconds=28800,
                deadline_unix=study()['deadline_unix'],context_tokens=131072,navigation_max_tokens=8192,nav_max_tokens=8192,
                final_max_tokens=8192,page_budget=8,max_images=8,max_visual_tokens=65536,nav_text_token_cap=20000,
                final_text_token_cap=20000,image_dpi=150,study_output_dir=str(OUT),
                study_run_dirs=[str(ART/'interface'),str(ART/'confirm')],
                generation_hard_cap=288,study_generation_hard_cap=300,native_thinking=False,
                selector=dict(page_budget=8,mmr_relevance_weight=.7,coverage_weight=.3),
                authorized_judge_limit=192,judge_hard_cap=200, rules=RULES)


def summarize():
    """No SDK retries, durable physical journal, and never resume uncertain calls."""
    import httpx
    plan_path=OUT/'preparation_plan.json'
    plan=json.loads(plan_path.read_text()); freeze=json.loads((OUT/'preparation_freeze.json').read_text())
    if freeze['plan_sha256'] != sha(plan_path):
        raise ValueError('Preparation plan changed')
    for name, expected in {**freeze['sources'],**freeze['resources']}.items():
        if sha(name)!=expected:
            raise ValueError(f'Frozen preparation input changed: {name}')
    from src.t037.runtime import owned
    server=json.loads((OUT/'server.json').read_text())
    if (server.get('state')!='running' or server.get('plan_sha256')!=sha(plan_path) or
            server.get('endpoint')!=plan['config']['endpoint'] or
            not owned(server.get('pid'),server.get('child_identity')) or
            not owned(server.get('wrapper_pid'),server.get('wrapper_identity'))):
        raise RuntimeError('No owned T037 preparation service, refusing to send summaries')
    journal=OUT/'summary_requests.jsonl'
    with (OUT/'.summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        events=rows(journal)
        starts={e['job_id']:e for e in events if e['event']=='start'}
        ends={e['job_id']:e for e in events if e['event']=='end'}
        if len(starts)!=sum(e['event']=='start' for e in events) or starts.keys()!=ends.keys():
            raise RuntimeError('Duplicate/unknown summary request, no automatic retry')
        if any(e['outcome']!='response_received' for e in ends.values()):
            raise RuntimeError('Failed summary transport, no automatic retry')
        jobs=rows(plan['jobs_path']); tok=tokenizer()
        with httpx.Client(trust_env=False,timeout=600) as client:
            for job in jobs:
                output=ART/'summaries'/f'{job["sample_id"]}_p{job["page"]}.json'
                if job['job_id'] in ends:
                    if not output.exists() or sha(output)!=ends[job['job_id']]['output_sha256']:
                        raise ValueError('Summary response exists but output missing/changed; replay manually')
                    continue
                remaining=study()['deadline_unix']-time.time()
                if remaining<=0:
                    raise RuntimeError('Absolute study deadline reached')
                if len(starts)>=1500:
                    raise RuntimeError('Maximum 50*30 physical summary requests exhausted')
                payload=dict(model='docmemo-model',max_tokens=2048,temperature=.1,top_p=.001,seed=job['seed'],
                     repetition_penalty=1.05,chat_template_kwargs=dict(enable_thinking=False),
                     messages=[dict(role='user',content=[dict(type='text',text=job['text']),
                     dict(type='image_url',image_url=dict(url='data:image/png;base64,'+
                          base64.b64encode(Path(job['image']['path']).read_bytes()).decode(),detail='high'))])])
                request_path=ART/'summary_wire'/f'{job["job_id"]}.request.json.gz'
                response_path=request_path.with_name(request_path.name.replace('.request.','.response.'))
                request_path.parent.mkdir(parents=True,exist_ok=True)
                with gzip.open(request_path,'wb') as handle:handle.write(encoded(payload))
                event=dict(event='start',job_id=job['job_id'],unix=time.time(),request_sha256=digest(payload),
                           request_wire=str(request_path),plan_sha256=sha(plan_path),seed=job['seed'])
                append(journal,event);starts[job['job_id']]=event;began=time.monotonic()
                response=None
                try:
                    response=client.post(plan['config']['endpoint']+'/chat/completions',json=payload,timeout=min(600,remaining))
                    with gzip.open(response_path,'xb') as handle:handle.write(response.content)
                    response.raise_for_status();body=response.json()
                    choice=body['choices'][0]
                    raw=choice['message'].get('content') or ''
                    result=dict(job_id=job['job_id'],sample_id=job['sample_id'],page=job['page'],raw=raw,
                                summary=prefix(raw,320,tok),finish_reason=choice.get('finish_reason'),usage=body.get('usage'),
                                output_cap=2048,model=body.get('model'),response_wire=str(response_path),response_sha256=digest(body))
                    save(output,result)
                    end=dict(event='end',job_id=job['job_id'],unix=time.time(),seconds=time.monotonic()-began,
                             outcome='response_received',status_code=response.status_code,output_path=str(output),
                             output_sha256=sha(output),response_wire=str(response_path),usage=body.get('usage'),
                             finish_reason=choice.get('finish_reason'))
                    append(journal,end);ends[job['job_id']]=end
                except BaseException as exc:
                    append(journal,dict(event='end',job_id=job['job_id'],unix=time.time(),outcome='transport_or_parse_failure',
                                        seconds=time.monotonic()-began,error_type=type(exc).__name__,usage=None,
                                        status_code=response.status_code if response is not None else None,
                                        response_wire=str(response_path) if response_path.exists() else None,
                                        response_wire_sha256=sha(response_path) if response_path.exists() else None))
                    raise RuntimeError('Summary request failed; no automatic retry') from exc
                print(json.dumps(dict(stage='summary',completed=len(ends),total=len(jobs))),flush=True)
    save(OUT/'preparation_complete.json',dict(plan_sha256=sha(plan_path),summary_calls=len(ends),unix=time.time()))
    return dict(stage='summaries',complete=len(ends))


def build_plan(cases):
    tok=tokenizer(); result=[]
    for index,case in enumerate(cases):
        candidates=json.loads((ART/'candidates'/f'{case["sample_id"]}.json').read_text())
        source=json.loads((ART/'source'/f'{case["sample_id"]}.json').read_text())
        jobs={j['page']:j for j in rows(ART/'summary_jobs.jsonl') if j['sample_id']==case['sample_id']}
        query=tokens(case['question']); pages=[]
        for p in candidates['top_pages']:
            summary=json.loads((ART/'summaries'/f'{case["sample_id"]}_p{p}.json').read_text())
            if summary['finish_reason']!='stop' or not summary['summary'].strip():
                raise ValueError('Unknown/truncated summary must not masquerade as a valid summary')
            if len(tok.encode(summary['summary'],add_special_tokens=False))>320:
                raise ValueError('Frozen navigation summary exceeds320tokens')
            all_units=source['pages'][p-1]['source_units']
            ordered=sorted(all_units,key=lambda u:(u['source_valid'] is not True,-len(query&tokens(u['text'])),u['block_index']))
            units=[dict(u,text=prefix(u['text'],96,tok)) for u in ordered[:2]]
            pages.append(dict(page=p,summary=summary['summary'],source_units=units,image=jobs[p]['image']))
        result.append(dict(sample_id=case['sample_id'],seed=2026103700+index,dataset_index=index,
                           split=case['split'],stratum=case['stratum'],question_type=case.get('question_type'),
                           task_tag=case.get('task_tag'),input=dict(doc_id=case['doc_id'],question=case['question']),
                           pdf_path=case['pdf_path'],pdf_sha256=case['pdf_sha256'],
                           candidate_pages=candidates['top_pages'],pages=pages))
    offline=sum(r.get('occupied_seconds',0) for r in rows(OUT/'prep_gpu_sessions.jsonl'))
    for split in ('interface','confirm'):
        selected=[r for r in result if r['split']==split]
        config=config_defaults();config.update(generation_hard_cap=6*len(selected),gpu_limit_seconds=28800)
        gates=dict(n=48,min_d_minus_c_net=4,max_c_correct_losses=1,min_verified_evidence_repairs=4,
                   min_verified_pdf_clusters=3,min_d_minus_b_net_exclusive=0,min_d_minus_a_net=0)
        plan=dict(experiment='T037',arms=['A','B','C','D'],config=config,cases=selected,registered_gates=gates)
        path=ART/split/'plan.json'
        save(path,plan)
    receipt=dict(stage='plans',rules=RULES,cases=len(result),
                 plans={split:dict(path=str(ART/split/'plan.json'),sha256=sha(ART/split/'plan.json')) for split in ('interface','confirm')})
    save(OUT/'prepared_index.json',receipt)
    return receipt


def freeze_plans():
    """Freeze exact inputs only after external identity and CPU capacity checks."""
    from src.t037.runner import load_plan,preflight
    data_audit=json.loads((OUT/'data_audit.json').read_text())
    if data_audit.get('passed') is not True:
        raise ValueError('External-data audit must pass before inference freeze')
    sources={str(p):sha(p) for p in [*sorted((ROOT/'src/t037').glob('*.py')),ROOT/'src/t032/runner.py',
                  ROOT/'src/t021_revision/response.py',ROOT/'prompts/page_retrieval_prompt.txt',
                  ROOT/'prompts/doc_qa_prompt.txt',ROOT/'research/protocols/T037_omission_navigation.md',
                  ROOT/'evaluation/evaluate_responses.py',ROOT/'src/t024/grade.py',ROOT/'src/t021/judge.py']}
    resources={str(OUT/'data_feasibility.json'):sha(OUT/'data_feasibility.json'),
               str(OUT/'data_audit.json'):sha(OUT/'data_audit.json')}
    for split in ('interface','confirm'):
        path=ART/split/'plan.json'
        plan,ph=load_plan(path,require_frozen=False)
        checks=preflight(plan)
        per_resources=dict(resources)
        for case in plan['cases']:
            per_resources[case['pdf_path']]=case['pdf_sha256']
            per_resources.update({p['image']['path']:p['image']['sha256'] for p in case['pages']})
        save(path.with_name('freeze.json'),dict(plan_sha256=ph,sources=sources,resources=per_resources,unix=time.time()))
        save(OUT/f'{split}_preflight.json',checks)
        labels=ART/'labels.jsonl'
        save(path.with_name('grading_freeze.json'),dict(plan_sha256=ph,labels_sha256=sha(labels),sources=sources))
    result=dict(status='FROZEN',plans={s:dict(path=str(ART/s/'plan.json'),sha256=sha(ART/s/'plan.json')) for s in ('interface','confirm')})
    save(OUT/'input_freeze_index.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('extract','candidates','capacity','summary-jobs','summarize','build-plan','freeze'))
    parser.add_argument('--manifest',type=Path,default=ART/'data_manifest.jsonl')
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args()
    if args.mode=='summarize': result=summarize()
    elif args.mode=='freeze':result=freeze_plans()
    else:
        cases=public_cases(args.manifest)
        if args.mode=='extract':result=extract_index(cases)
        elif args.mode=='candidates':result=candidates(cases,args.gpu)
        elif args.mode=='capacity':result=capacity(cases)
        elif args.mode=='summary-jobs':result=summary_jobs(cases)
        else:result=build_plan(cases)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
