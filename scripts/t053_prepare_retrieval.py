#!/usr/bin/env python3
"""T053 source-only retrieval preparation; never performs QA or judging.

inventory and check are CPU-only. run explicitly requires CUDA_VISIBLE_DEVICES
and a caller-selected device. Original PDF/page caches are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t053.selector import DEFAULTS, digest, official_identity, select, sha, tensor_digest

OUT = ROOT / 'research/results/T053'
ART = Path('/home/yzx/doct/artifacts/T053/retrieval')
UPSTREAM = Path('/home/yzx/doct/artifacts/ViSAR-T053')
COHORT = ROOT / 'research/results/T029/cohort.jsonl'
EMBEDDINGS = ROOT / 'data/MMLongBench/embeddings'
PDFS = ROOT / 'data/MMLongBench/documents'
ENCODER = Path('/home/yzx/doct/artifacts/models/colqwen2.5-v0.2')
BASE = Path('/home/yzx/doct/artifacts/models/colqwen2.5-base')


def utc():
    return datetime.now(timezone.utc).isoformat()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def source_cases():
    # Only this projection leaves the legacy artifact. Labels/results are never
    # passed to the selector, encoder, or their input hashes.
    projected = [dict(sample_id=row['sample_id'], dataset_index=row['dataset_index'],
                      doc_id=row['input']['doc_id'], question=row['input']['question'])
                 for row in read_rows(COHORT)]
    projected.sort(key=lambda row: row['dataset_index'])
    assert len(projected) == 1091 and len({x['sample_id'] for x in projected}) == 1091
    assert len({x['doc_id'] for x in projected}) == 135
    return projected


def inventory():
    if os.environ.get('CUDA_VISIBLE_DEVICES', ''):
        raise RuntimeError('Hide CUDA for CPU inventory: CUDA_VISIBLE_DEVICES=')
    import ast
    import torch
    import fitz
    torch.set_num_threads(4)
    started = time.perf_counter()
    cases = source_cases()
    ART.mkdir(parents=True, exist_ok=True)
    inputs = ART / 'source_inputs.jsonl'
    text = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in cases)
    if inputs.exists() and inputs.read_text() != text:
        raise RuntimeError('Source-only input projection changed')
    inputs.write_text(text)
    commit = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    upstream = UPSTREAM / 'pipeline/retrievers.py'
    source = ast.parse(upstream.read_text())
    original_class = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'ViSARSelector')
    local_path = ROOT / 'src/t053/official_adapter/retrievers.py'
    local_class = next(n for n in ast.parse(local_path.read_text()).body if isinstance(n, ast.ClassDef))
    assert ast.dump(original_class, include_attributes=False) == ast.dump(local_class, include_attributes=False)
    assert commit == official_identity()['commit']
    docs = {}
    for doc_id in sorted({c['doc_id'] for c in cases}):
        pdf = (PDFS / doc_id).resolve()
        embedding = (EMBEDDINGS / (Path(doc_id).stem + '.pt')).resolve()
        with fitz.open(pdf) as handle:
            n_pages = len(handle)
        values = torch.load(embedding, map_location='cpu', weights_only=True)
        pages = list(values)
        if not pages or any(p.ndim != 2 or p.shape[-1] != 128 for p in pages):
            raise RuntimeError('Not full 128D multi-vector page embeddings: ' + doc_id)
        finite = all(bool(torch.isfinite(p).all()) for p in pages)
        if not finite:
            raise RuntimeError('Nonfinite original page vectors: ' + doc_id)
        # Norm statistics describe the encoded cache; never change these values.
        norms = torch.cat([p.float().norm(dim=-1) for p in pages])
        nonzero = norms[norms > 0]
        docs[doc_id] = dict(pdf_path=str(pdf), pdf_sha256=sha(pdf), total_pages=n_pages,
            embedding_path=str(embedding), embedding_sha256=sha(embedding),
            embedding_bytes=embedding.stat().st_size, embedding_pages=len(pages),
            embedding_container=type(values).__name__, dtype=str(pages[0].dtype),
            shapes=sorted({tuple(p.shape) for p in pages}), finite=finite,
            zero_padding_vectors=int((norms == 0).sum()),
            nonzero_norm_min=float(nonzero.min()), nonzero_norm_max=float(nonzero.max()),
            nonzero_norm_mean=float(nonzero.mean()), page_count_matches_pdf=len(pages) == n_pages)
        del values, pages, norms, nonzero
    models = {}
    for directory in (ENCODER, BASE):
        for path in sorted(directory.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.safetensors', '.txt', '.jinja'):
                models[str(path.resolve())] = dict(sha256=sha(path), bytes=path.stat().st_size)
    result = dict(created_utc=utc(), source_cohort_path=str(COHORT), source_cohort_sha256=sha(COHORT),
        source_inputs_path=str(inputs), source_inputs_sha256=sha(inputs), questions=len(cases),
        unique_questions=len({c['question'] for c in cases}), documents=len(docs),
        physical_pages=sum(d['total_pages'] for d in docs.values()),
        embedding_pages=sum(d['embedding_pages'] for d in docs.values()),
        page_count_mismatches=[k for k,v in docs.items() if not v['page_count_matches_pdf']],
        original_page_vectors_unchanged=True, encoder=str(ENCODER), encoder_base=str(BASE),
        model_files=models, model_inventory_sha256=digest(models),
        documents_detail=docs, official=official_identity(),
        upstream_retrievers_sha256=sha(upstream), official_class_ast_identical=True,
        adaptations=['ColQwen2.5-v0.2 instead of official supported v0.1',
            'reuse historical full-page bf16 cached vectors with original padding',
            'fresh same-v0.2 query encoding; no per-query or per-page renormalization',
            'fixed and adaptive arms share exactly the same query/page tensors',
            'GPU/framework versions follow existing local docmemo environment'],
        CPU_seconds=time.perf_counter()-started, new_encoding_calls=0, QA_calls=0, judge_calls=0)
    write_json(OUT / 'retrieval_inventory.json', result)
    print(json.dumps({k: result[k] for k in ('questions','unique_questions','documents','physical_pages',
        'embedding_pages','page_count_mismatches','CPU_seconds')}), flush=True)
    return result


def check():
    if os.environ.get('CUDA_VISIBLE_DEVICES', ''):
        raise RuntimeError('Hide CUDA for CPU checks')
    import torch
    from src.t053.official_adapter.retrievers import ViSARSelector
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(53)
    q = torch.nn.functional.normalize(torch.rand(6, 16, generator=generator), dim=-1)
    pages = [torch.nn.functional.normalize(torch.rand(12+i%2, 16, generator=generator),dim=-1) for i in range(7)]
    detail, tensors = select(q, pages)
    direct = ViSARSelector().score_pages_and_find_k_star(q, pages)
    assert detail['visar_ranked_pages'] == [p+1 for p in direct['indexes']]
    assert detail['k_star'] == direct['k_star']
    assert detail['visar_ranked_scores'] == direct['scores']
    assert detail['arms']['visar5']['pages'] == detail['visar_ranked_pages'][:detail['k_star']][:5]
    assert detail['arms']['fixed5']['pages'] == detail['fixed_ranked_pages'][:5]
    assert tensor_digest(tensors['similarity_matrix']) == detail['similarity_matrix_sha256']
    # Homogeneous cache form is separately compared with the untouched class.
    homogeneous = [p[:12] for p in pages]
    d2, _ = select(q, homogeneous)
    r2 = ViSARSelector().score_pages_and_find_k_star(q, homogeneous)
    assert d2['visar_ranked_pages'] == [p+1 for p in r2['indexes']]
    assert d2['k_star'] == r2['k_star'] and d2['visar_ranked_scores'] == r2['scores']
    result = dict(created_utc=utc(), passed=True, direct_official_parity=['heterogeneous','homogeneous'],
        source_only_interface=True, caps_after_official_k_star=True, full_intermediate_hash_replay=True,
        official=official_identity(), QA_calls=0, judge_calls=0, encoding_calls=0)
    write_json(OUT / 'retrieval_cpu_check.json', result)
    print(json.dumps(dict(passed=True, comparisons=2)), flush=True)


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu):
        raise RuntimeError('Explicitly set CUDA_VISIBLE_DEVICES to the single selected physical GPU')
    inv_path = OUT / 'retrieval_inventory.json'
    inv = json.loads(inv_path.read_text())
    if inv['page_count_mismatches']:
        raise RuntimeError('PDF/page-cache identity mismatch; cannot select physical pages')
    if not json.loads((OUT/'retrieval_cpu_check.json').read_text())['passed']:
        raise RuntimeError('CPU check required')
    inputs = Path(inv['source_inputs_path'])
    assert sha(inputs) == inv['source_inputs_sha256']
    cases = read_rows(inputs)
    if args.limit:
        cases = cases[:args.limit]
    output = OUT / ('retrieval_smoke.jsonl' if args.smoke else 'retrieval.jsonl')
    session_path = OUT / ('retrieval_smoke_sessions.jsonl' if args.smoke else 'retrieval_sessions.jsonl')
    completed = {row['sample_id']: row for row in read_rows(output)} if output.exists() else {}
    if set(completed) - {c['sample_id'] for c in cases}:
        raise RuntimeError('Existing output contains identities outside this run')
    pending = [c for c in cases if c['sample_id'] not in completed]
    if not pending:
        print(json.dumps(dict(new_queries=0, completed=len(completed))), flush=True)
        return
    source_files=[Path(__file__).resolve(), ROOT/'src/t053/selector.py', ROOT/'src/t053/official_adapter/retrievers.py']
    freeze=dict(inventory_sha256=sha(inv_path), source_sha256={str(p):sha(p) for p in source_files},
        official=official_identity(), max_gpu_seconds=args.max_gpu_seconds,
        physical_gpu=args.physical_gpu, requested_cases=[c['sample_id'] for c in cases])
    freeze_path=OUT/('retrieval_smoke_freeze.json' if args.smoke else 'retrieval_freeze.json')
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise RuntimeError('Frozen source/config changed; do not resume over existing work')
    write_json(freeze_path,freeze)
    started=time.perf_counter(); count=0; new_encodes=0; model=None; status='error'
    prior_gpu_seconds=0.0
    for ledger in (OUT/'retrieval_smoke_sessions.jsonl', OUT/'retrieval_sessions.jsonl'):
        events=read_rows(ledger) if ledger.exists() else []
        starts={e['session_id'] for e in events if e['event']=='start'}
        ends={e['session_id'] for e in events if e['event']=='end'}
        if starts != ends:
            raise RuntimeError('An earlier retrieval GPU session is unresolved')
        prior_gpu_seconds += sum(e['seconds'] for e in events if e['event']=='end')
    session_id=str(time.time_ns())
    before=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,memory.free','--format=csv'],text=True)
    append(session_path,dict(event='start',session_id=session_id,created_utc=utc(),pid=os.getpid(),
        physical_gpu=args.physical_gpu,device='cuda:0',gpu_snapshot=before,freeze_sha256=sha(freeze_path)))
    import torch
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()

    def budget():
        if prior_gpu_seconds+time.perf_counter()-started >= args.max_gpu_seconds:
            raise RuntimeError('GPU time budget exhausted')
        free,_=torch.cuda.mem_get_info()
        if free < 4*1024**3:
            raise RuntimeError('GPU has less than required 4GiB free memory')

    try:
        budget()
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
        processor=ColQwen2_5_Processor.from_pretrained(str(ENCODER),local_files_only=True)
        model=ColQwen2_5.from_pretrained(str(ENCODER),torch_dtype=torch.bfloat16,
            local_files_only=True,trust_remote_code=True,attn_implementation='eager').to('cuda:0').eval()
        budget()
        last_doc=None; pages=None
        for case in pending:
            budget()
            doc=inv['documents_detail'][case['doc_id']]
            if last_doc != case['doc_id']:
                pages=None; gc.collect(); torch.cuda.empty_cache()
                assert sha(doc['embedding_path']) == doc['embedding_sha256']
                values=torch.load(doc['embedding_path'],map_location='cpu',weights_only=True)
                pages=[p.to(device='cuda:0',dtype=torch.bfloat16) for p in values]
                del values
                last_doc=case['doc_id']
            qkey=digest(case['question'])
            qpath=ART/'queries'/(qkey+'.pt')
            qreceipt=qpath.with_suffix('.json')
            qpath.parent.mkdir(parents=True,exist_ok=True)
            processing=processor.process_queries([case['question']])
            input_hash=digest({k:tensor_digest(v) for k,v in processing.items()})
            if qpath.exists():
                receipt=json.loads(qreceipt.read_text())
                assert receipt['model_inventory_sha256']==inv['model_inventory_sha256']
                assert receipt['question_sha256']==qkey and receipt['processor_input_sha256']==input_hash
                assert receipt['file_sha256']==sha(qpath)
                query=torch.load(qpath,map_location='cpu',weights_only=True).to('cuda:0')
            else:
                t=time.perf_counter()
                with torch.inference_mode():
                    query=model(**processing.to('cuda:0'))
                torch.cuda.synchronize()
                torch.save(query.detach().cpu(),qpath)
                receipt=dict(question_sha256=qkey,processor_input_sha256=input_hash,
                    tensor_sha256=tensor_digest(query),file_sha256=sha(qpath),
                    model_inventory_sha256=inv['model_inventory_sha256'],
                    shape=list(query.shape),dtype=str(query.dtype),encoding_seconds=time.perf_counter()-t,
                    created_utc=utc(),session_id=session_id)
                write_json(qreceipt,receipt);new_encodes+=1
            tick=time.perf_counter()
            with torch.inference_mode():
                fixed_scores=processor.score_multi_vector(query,pages,device='cuda:0')[0].tolist()
                detail,tensors=select(query,pages,fixed_scores=fixed_scores)
            torch.cuda.synchronize()
            tensor_path=ART/'intermediates'/(case['sample_id']+'.pt')
            if args.smoke:
                tensor_path=ART/'smoke_intermediates'/(case['sample_id']+'.pt')
            tensor_path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(tensors,tensor_path)
            row=dict(case,**detail,question_sha256=qkey,pdf_sha256=doc['pdf_sha256'],
                page_embeddings_sha256=doc['embedding_sha256'],query_embedding_sha256=receipt['tensor_sha256'],
                query_cache_path=str(qpath),query_cache_file_sha256=receipt['file_sha256'],
                processor_input_sha256=input_hash,model_inventory_sha256=inv['model_inventory_sha256'],
                intermediate_path=str(tensor_path),intermediate_file_sha256=sha(tensor_path),
                selection_seconds=time.perf_counter()-tick,session_id=session_id,
                freeze_sha256=sha(freeze_path),official_commit=inv['official']['commit'])
            append(output,row);count+=1
            print(json.dumps(dict(completed=len(completed)+count,sample_id=case['sample_id'],
                k_star=detail['k_star'],selected=len(detail['arms']['visar10']['pages']),
                seconds=time.perf_counter()-started)),flush=True)
            del query,processing,tensors
        status='complete'
    finally:
        peak=torch.cuda.max_memory_allocated(); reserved=torch.cuda.max_memory_reserved()
        model=None; pages=None; gc.collect(); torch.cuda.empty_cache()
        append(session_path,dict(event='end',session_id=session_id,created_utc=utc(),pid=os.getpid(),
            physical_gpu=args.physical_gpu,status=status,seconds=time.perf_counter()-started,
            new_query_encodings=new_encodes,new_case_selections=count,peak_allocated_bytes=peak,
            prior_gpu_seconds=prior_gpu_seconds,cumulative_gpu_seconds=prior_gpu_seconds+time.perf_counter()-started,
            peak_reserved_bytes=reserved,free_bytes_after_release=torch.cuda.mem_get_info()[0],
            QA_calls=0,judge_calls=0))
    allrows=read_rows(output)
    write_json(OUT/('retrieval_smoke_summary.json' if args.smoke else 'retrieval_summary.json'),
        dict(created_utc=utc(),cases=len(allrows),documents=len({r['doc_id'] for r in allrows}),
            output_path=str(output),output_sha256=sha(output),
            k_star_counts=dict(Counter(r['k_star'] for r in allrows)),
            arms={a:dict(mean_pages=sum(len(r['arms'][a]['pages']) for r in allrows)/len(allrows),
                maximum_pages=max(len(r['arms'][a]['pages']) for r in allrows))
                for a in ('fixed5','fixed10','visar5','visar10')},
            different_fixed10_visar10=sum(r['arms']['fixed10']['pages']!=r['arms']['visar10']['pages'] for r in allrows),
            QA_calls=0,judge_calls=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('inventory','check','run'))
    parser.add_argument('--physical-gpu',type=int,default=2)
    parser.add_argument('--max-gpu-seconds',type=int,default=2700)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.command=='inventory':inventory()
    elif args.command=='check':check()
    else:run(args)


if __name__=='__main__':main()
