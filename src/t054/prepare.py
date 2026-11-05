"""CPU resource conversion, with no generation and no ground-truth exposure."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .common import ART, OUT, ROOT, UPSTREAM, COMMIT, PYTHON, encoded, sha, immutable, save, rows

MINERU = Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents')


def link(source, destination):
    source, destination = Path(source).resolve(), Path(destination)
    if destination.is_symlink() or destination.exists():
        if destination.resolve() != source:
            raise ValueError(f'Conflicting resource mapping: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source, target_is_directory=source.is_dir())


def prepare():
    import pymupdf
    source = ART.parent / 'T045/cases.jsonl'
    original = rows(source)
    public = []
    resources = {}
    docs = {}
    for case in original:
        # This projection is the only source data passed to inference.
        doc_id, question = case['input']['doc_id'], case['input']['question']
        pdf = Path(case['pdf_path'])
        if sha(pdf) != case['pdf_sha256']:
            raise ValueError(f'PDF changed: {doc_id}')
        resources[str(pdf)] = case['pdf_sha256']
        public.append(dict(sample_id=case['sample_id'], split=case['split'],
                           seed=case['seed'], input={'doc_id': doc_id, 'question': question},
                           pdf_path=str(pdf), pdf_sha256=case['pdf_sha256']))
        if doc_id in docs:
            continue
        stem = Path(doc_id).stem
        directory = MINERU / stem
        with pymupdf.open(pdf) as opened:
            page_count = len(opened)
        n_crops, n_markdown_images = 0, 0
        for page in range(1, page_count + 1):
            page_dir = directory / f'MinerU_Page{page}'
            md = page_dir / f'{page}.md'
            content = page_dir / f'{page}_content_list.json'
            if not md.is_file() or not content.is_file():
                raise FileNotFoundError(f'Missing legacy MinerU page: {doc_id}/{page}')
            target = ART / 'markdown' / stem / f'{stem}_page{page - 1}' / 'vlm'
            link(md, target / f'{stem}_page{page - 1}.md')
            images = page_dir / 'images'
            if images.is_dir():
                link(images, target / 'images')
                for crop in images.iterdir():
                    if crop.is_file():
                        resources[str(crop.resolve())] = sha(crop)
                        n_crops += 1
            for resource in (md, content):
                resources[str(resource.resolve())] = sha(resource)
            n_markdown_images += md.read_text().count('![')
        docs[doc_id] = dict(doc_id=doc_id, doc_stem=stem, pdf_path=str(pdf),
                            pdf_sha256=case['pdf_sha256'], pages=page_count,
                            crops=n_crops, markdown_image_placeholders=n_markdown_images,
                            markdown_root=str(ART / 'markdown'),
                            tree_path=str(ART / 'trees' / f'{stem}_structure.json'))
    ART.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    body = b''.join(encoded(case) + b'\n' for case in public)
    case_path = ART / 'public_cases.jsonl'
    if case_path.exists() and case_path.read_bytes() != body:
        raise ValueError('Public cohort identity changed')
    case_path.write_bytes(body)
    immutable(ART / 'documents.json', docs)
    immutable(OUT / 'source_resources.json', resources)
    upstream_files = {str(p): sha(p) for p in sorted(UPSTREAM.rglob('*'))
                      if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts}
    immutable(OUT / 'upstream.json', dict(url='https://github.com/microsoft/DocAtlas-Harness',
              commit=COMMIT, clone_path=str(UPSTREAM), files=upstream_files,
              local_source_modifications=False))
    configuration = dict(experiment='T054', method='DocAtlas-MinerU-same9B-port',
        cohort_source=str(source), cohort_source_sha256=sha(source),
        cases_path=str(case_path), cases_sha256=sha(case_path),
        docs_path=str(ART / 'documents.json'), docs_sha256=sha(ART / 'documents.json'),
        source_resources_sha256=sha(OUT / 'source_resources.json'), upstream_commit=COMMIT,
        interface_questions=6, formal_questions=160, historical_exposure='internal development',
        endpoint=None, model_alias='docmemo-model', model='Qwen3.5-9B',
        model_path='/home/yzx/doct/artifacts/models/Qwen3.5-9B',
        dtype='bfloat16', thinking=False, context_tokens=65536, max_input_images=32,
        max_read_pages=3, max_turns=16, max_online_calls_per_sample=32,
        online_output_tokens=16384, aux_output_tokens=2000, tree_output_tokens=4096,
        max_tree_calls_per_document=128, max_generation_requests=14000,
        timeout_seconds=600, wall_seconds=43200, worker_concurrency=1,
        online_temperature=0, seed_base=20261105,
        tree_config=dict(toc_check_page_num=20, toc_batch_size=8,
                         max_page_num_each_node=10, max_token_num_each_node=20000,
                         max_concurrency=1, vision='no', if_add_node_id='yes',
                         if_add_node_summary='yes', if_add_doc_description='no', if_add_node_text='no'),
        memory=True, tree_annotate=True, figure_min_size=100, figure_min_bytes=2048,
        benchmark_mode=True, retries=0,
        deviations=['Azure Responses replaced with local Chat Completions',
                    'all generation roles including PageIndex use same frozen Qwen3.5-9B',
                    'legacy MinerU2.5 per-page files mapped to upstream directory schema',
                    'PageIndex reads existing MinerU markdown instead of native PDF text',
                    '3 pages per Read; 32-image FIFO cap; 64k context; finite request budgets',
                    '16 main turns; 32 online physical calls incl auxiliary; no automatic retries',
                    'existing Python3.10 runtime port rather than official Python>=3.11 environment'])
    immutable(OUT / 'plan.json', configuration)
    receipt = dict(questions=len(public), documents=len(docs),
                   pages=sum(d['pages'] for d in docs.values()),
                   crops=sum(d['crops'] for d in docs.values()), resource_files=len(resources),
                   model_calls=0, source_md_and_crops_read_only=True,
                   source_cases_sha256=sha(source), public_cases_sha256=sha(case_path))
    immutable(OUT / 'preparation.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


def freeze():
    from .common import plan
    configuration = plan()
    files = {}
    for base in (ROOT / 'src/t054',):
        for path in sorted(base.rglob('*.py')):
            files[str(path)] = sha(path)
    for path in sorted((ROOT / 'scripts').glob('t054*')):
        if path.is_file():
            files[str(path)] = sha(path)
    for path in sorted((ROOT / 'research/protocols').glob('T054*')):
        if path.is_file():
            files[str(path)] = sha(path)
    from .service import SERVICE_HELPERS, MODEL_MANIFEST
    for path in SERVICE_HELPERS:
        files[str(path)] = sha(path)
    files[str(MODEL_MANIFEST)] = sha(MODEL_MANIFEST)
    for path in sorted(OUT.glob('*.json')):
        # Independent review is generated after freezing. Its archived,
        # versioned predecessors remain bound in this input snapshot.
        if path.name not in {'freeze.json', 'cpu_smoke.json', 'runtime.json', 'independent_cpu_review.json'}:
            files[str(path)] = sha(path)
    for name in ('plan.json', 'documents.json', 'public_cases.jsonl'):
        path = OUT / name if name == 'plan.json' else ART / name
        files[str(path)] = sha(path)
    model = Path(configuration['model_path'])
    # Reuse already verified immutable model manifest, and bind small configs here.
    model_configs = {str(p): sha(p) for p in model.iterdir() if p.is_file() and p.suffix in {'.json', '.jinja'}}
    receipt = dict(files=files, model_configs=model_configs,
                   source_resource_manifest_sha256=sha(OUT / 'source_resources.json'),
                   plan_sha256=sha(OUT / 'plan.json'), frozen_before_first_model_request=True)
    immutable(OUT / 'freeze.json', receipt)
    print(json.dumps({'frozen_files': len(files), 'plan_sha256': receipt['plan_sha256']}))
