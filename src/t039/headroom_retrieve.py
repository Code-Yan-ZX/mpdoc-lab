"""Owned, resumable full-PDF BM25/ColQwen retrieval for T039 headroom.

Importing this module performs no GPU, model, API or artifact operation. Its
CLI is only an encoder child of headroom_runtime: it checks ownership, the
externally frozen plan and C>=4 before importing an encoder. It never opens
labels, oracle records, mined cases or QA results. Inputs are question-only
cases plus the separately bound, source-only mine.extract_pdf native indexes.

The parent runtime alone owns GPU reservations/settlements. Large model files
were hashed by that parent before launch; the child verifies the exact freeze,
small sources/configuration, input/native/PDF hashes and all physical pages.
All per-page scores and original PNGs live in artifact-side retrieval output.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import threading
import time
import uuid

from src.t039 import mine


ROOT = Path(__file__).resolve().parents[2]
ENCODER = Path('/home/yzx/doct/artifacts/models/colqwen2.5-v0.2')
ENCODER_BASE = Path('/home/yzx/doct/artifacts/models/colqwen2.5-base')
RULES = dict(version='t039_headroom_fullsource_rrf60_v1',
    bm25=dict(mine.RULES['bm25']), tokenizer=mine.RULES['tokenizer'],
    stopwords=sorted(mine.STOPWORDS), native_text='entire_native_page_no_prefix_or_summary',
    unknown_native_text='explicit_status_and_zero_BM25_text',
    image=dict(dpi=150, colorspace='RGB', alpha=False, complete_original_page=True),
    encoder=str(ENCODER), encoder_base=str(ENCODER_BASE),
    encoder_dtype='bfloat16', attn_implementation='sdpa',
    query='entire_original_question', query_batch_size=1, image_batch_size=1,
    fusion=dict(method='equal_weight_reciprocal_rank', constant=60, first_rank=1),
    tie_break='score_descending_then_physical_page_ascending',
    selection='top_min_8_total_pages', model_load='at_most_one_per_owned_invocation',
    cache='strict_identity_bound_contiguous_per_page_journal_v1')
_HASH = re.compile(r'[0-9a-f]{64}')
_ID = re.compile(r'[A-Za-z0-9_.-]+')
_FORBIDDEN = frozenset(('answer', 'native_answer', 'answer_sha256', 'evidence_pages',
    'evidence_pages_1based', 'detailed_evidences', 'oracle', 'support_pages', 'positive_support_pages',
    'candidates', 'prediction', 'predicted_answer', 'correctness', 'score', 'scores', 'judgments'))
_CASE_KEYS = frozenset(('sample_id', 'question_id', 'doc_id', 'pdf_path', 'pdf_sha256',
    'total_pages', 'question', 'question_sha256', 'question_type', 'task_tag', 'eligibility',
    'selection_rank', 'prior_machine_fingerprint_exposure', 'source_revision',
    'source_metadata_sha256', 'source_split_role', 'split', 'native_index_path', 'native_index_sha256'))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf8')


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


RULES_SHA256 = digest(RULES)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _absolute(value):
    _need(isinstance(value, str) and Path(value).is_absolute(), 'Artifact paths must be absolute')
    return Path(value).resolve()


def _hash(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def _reject_labels(value):
    if isinstance(value, dict):
        _need(not _FORBIDDEN.intersection(value), 'Labels/oracle/mining/prediction fields cannot enter retrieval input')
        for child in value.values():
            _reject_labels(child)
    elif isinstance(value, list):
        for child in value:
            _reject_labels(child)


def validate_case(case):
    _need(isinstance(case, dict) and not set(case) - _CASE_KEYS, 'Unregistered question-only case fields')
    _reject_labels(case)
    _need(isinstance(case.get('sample_id'), str) and _ID.fullmatch(case['sample_id']), 'Invalid sample identity')
    _need(all(isinstance(case.get(k), str) and case[k].strip() for k in ('question', 'doc_id')), 'Missing full question/document identity')
    _need(_hash(case.get('pdf_sha256')) and _hash(case.get('question_sha256')) and
          _hash(case.get('native_index_sha256')) and _hash(case.get('selection_rank')), 'Missing frozen input hashes/rank')
    _need(digest(case['question']) == case['question_sha256'], 'Question SHA differs')
    _need(type(case.get('total_pages')) is int and case['total_pages'] > 0, 'Invalid total physical pages')
    _need(case.get('split') in ('formal', 'interface'), 'Use formal/interface development roles')
    _absolute(case.get('pdf_path')); _absolute(case.get('native_index_path'))
    return case


def validate_native_index(case, index):
    _need(isinstance(index, dict) and not set(index) - {'pdf_path', 'pdf_sha256', 'pages', 'extraction'},
          'Expected source-only mine.extract_pdf index, never a mined case')
    _reject_labels(index)
    _need(index.get('pdf_sha256') == case['pdf_sha256'] and
          _absolute(index.get('pdf_path')) == _absolute(case['pdf_path']), 'Native index PDF binding differs')
    pages = index.get('pages')
    _need(isinstance(pages, list) and len(pages) == case['total_pages'] and
          [p.get('page_1based') for p in pages] == list(range(1, case['total_pages'] + 1)), 'Native index skips/duplicates/reorders physical pages')
    for page in pages:
        _need(isinstance(page.get('text'), str) and page.get('native_text_status') in
              ('available', 'unknown_no_valid_native_text'), 'Missing native page text/explicit status')
    return pages


def load_cases(path, expected_sha256):
    _need(sha(path) == expected_sha256, 'Question-only cohort SHA differs')
    cases = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for case in cases:
        validate_case(case)
    _need(len(cases) == len({c['sample_id'] for c in cases}) == len({c['pdf_sha256'] for c in cases}) == 50,
          'Require48 formal plus2 interface distinct samples and physical PDFs')
    _need(Counter(c['split'] for c in cases) == Counter(formal=48, interface=2), 'Unexpected development split counts')
    return cases


def full_bm25_scores(pages, question):
    """Use the frozen BM25 function on every entire available source page."""
    documents = [dict(page_1based=p['page_1based'],
        text=p['text'] if p['native_text_status'] == 'available' else '') for p in pages]
    return mine.bm25_scores(documents, question)


def fuse_scores(bm25, colqwen, total_pages):
    """One-based full rankings; no top-pool restriction or missing-score fill."""
    _need(type(total_pages) is int and total_pages > 0, 'Total physical pages must be positive')
    required = set(range(1, total_pages + 1))
    for name, scores in (('BM25', bm25), ('ColQwen', colqwen)):
        _need(isinstance(scores, dict) and set(scores) == required and
              all(type(p) is int for p in scores), f'{name} must score every physical page exactly once')
        _need(all(type(v) in (int, float) and math.isfinite(v) for v in scores.values()), f'{name} score is unknown/nonfinite')
    bm_order = sorted(required, key=lambda p: (-bm25[p], p))
    col_order = sorted(required, key=lambda p: (-colqwen[p], p))
    bm_rank = {p: i for i, p in enumerate(bm_order, 1)}
    col_rank = {p: i for i, p in enumerate(col_order, 1)}
    scores = {p: 1 / (60 + bm_rank[p]) + 1 / (60 + col_rank[p]) for p in required}
    order = sorted(required, key=lambda p: (-scores[p], p))
    ranks = {p: i for i, p in enumerate(order, 1)}
    selected = order[:min(8, total_pages)]
    return dict(bm25_ranked_pages=bm_order, colqwen_ranked_pages=col_order,
        rrf_ranked_pages=order, selected_ranked_pages=selected, selected_reader_pages=sorted(selected),
        pages=[dict(page_1based=p, bm25_score=float(bm25[p]), colqwen_score=float(colqwen[p]),
            bm25_rank=bm_rank[p], colqwen_rank=col_rank[p], rrf_score=scores[p], rrf_rank=ranks[p])
            for p in sorted(required)])


def case_identity(case, plan_sha256, model_resources_sha256):
    return dict(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'],
        question_sha256=case['question_sha256'], total_pages=case['total_pages'], split=case['split'],
        native_index_sha256=case['native_index_sha256'], case_sha256=digest(case),
        rules_sha256=RULES_SHA256, model_resources_sha256=model_resources_sha256, plan_sha256=plan_sha256)


def _save_once(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    body = encoded(value) + b'\n'
    if path.exists():
        _need(path.read_bytes() == body, 'Existing frozen retrieval artifact differs')
        return
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(body); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _append(path, value):
    with Path(path).open('ab') as stream:
        stream.write(encoded(value) + b'\n'); stream.flush(); os.fsync(stream.fileno())


def _seal(value):
    return dict(value, record_sha256=digest(value))


def _check_page_record(record, identity, native, bm25, output):
    allowed = {'identity_sha256', 'page_1based', 'bm25_score', 'colqwen_score',
               'native_text_status', 'native_text_sha256', 'native_text_characters', 'render', 'record_sha256'}
    _need(isinstance(record, dict) and set(record) == allowed, 'Invalid cached page schema')
    _need(record['record_sha256'] == digest({k: v for k, v in record.items() if k != 'record_sha256'}), 'Cached page record SHA differs')
    p = record['page_1based']
    _need(type(p) is int and 1 <= p <= identity['total_pages'] and record['identity_sha256'] == digest(identity), 'Cached page identity differs')
    source = native[p - 1]
    _need(record['bm25_score'] == bm25[p] and type(record['bm25_score']) in (int, float) and
          type(record['colqwen_score']) in (int, float) and math.isfinite(record['colqwen_score']), 'Invalid cached BM25/ColQwen score')
    _need(record['native_text_status'] == source['native_text_status'] and
          record['native_text_sha256'] == digest(source['text']) and
          record['native_text_characters'] == len(source['text']), 'Cached source measurement differs')
    render = record['render']
    expected_path = Path(output) / 'pages' / identity['pdf_sha256'] / f'p{p:05d}.png'
    _need(render.get('path') == str(expected_path.resolve()) and render.get('dpi') == 150 and
          render.get('colorspace') == 'RGB' and render.get('alpha') is False and
          render.get('complete_original_page') is True and
          all(type(render.get(k)) is int and render[k] > 0 for k in ('width', 'height')), 'Cached original-page render metadata differs')
    body = expected_path.read_bytes()
    _need(len(body) >= 24 and body[:8] == b'\x89PNG\r\n\x1a\n' and
          struct.unpack('>II', body[16:24]) == (render['width'], render['height']) and
          hashlib.sha256(body).hexdigest() == render.get('sha256'), 'Cached original PNG bytes differ')


def load_progress(path, identity, native, bm25, output):
    path = Path(path)
    if not path.exists():
        return []
    body = path.read_bytes()
    _need(bool(body) and body.endswith(b'\n'), 'Truncated/empty encoder cache; never silently discard')
    records = [json.loads(line) for line in body.splitlines()]
    _need(records[0] == dict(event='identity', identity=identity, identity_sha256=digest(identity)), 'Cached question/PDF/model/plan/rules identity differs')
    pages = records[1:]
    _need(len(pages) <= identity['total_pages'] and [r.get('page_1based') for r in pages] == list(range(1, len(pages) + 1)),
          'Cached pages skip, duplicate or reorder physical page forwards')
    for record in pages:
        _check_page_record(record, identity, native, bm25, output)
    return pages


def _result(identity, records):
    fused = fuse_scores({r['page_1based']: r['bm25_score'] for r in records},
        {r['page_1based']: r['colqwen_score'] for r in records}, identity['total_pages'])
    return _seal(dict(schema_version=1, status='complete', identity=identity,
        identity_sha256=digest(identity), rules=deepcopy(RULES), source_measurements=records, **fused))


def validate_result(result, identity, native, bm25, output):
    _need(isinstance(result, dict) and result.get('identity') == identity and result.get('status') == 'complete', 'Completed retrieval cache identity/status differs')
    records = result.get('source_measurements')
    _need(isinstance(records, list) and len(records) == identity['total_pages'] and
          [r.get('page_1based') for r in records] == list(range(1, identity['total_pages'] + 1)), 'Completed cache lacks full physical-page coverage')
    for record in records:
        _check_page_record(record, identity, native, bm25, output)
    _need(result == _result(identity, records), 'Cached full ranking/selection/rules/score SHA differs')
    return result


def load_ranking_result(case, index_path, expected_index_sha256, expected_plan_sha256):
    """CPU-only verification for later B/R/O preparation; no owned GPU needed.

    ROOT supplies the captured index SHA and frozen encoder plan SHA. This
    verifies a case's original PDF/native source, full cached rankings and all
    original PNG hashes. It does not open a label/oracle or certify any source
    support. Returned renders still need reader-processor visual-token counts.
    """
    validate_case(case)
    index_path = Path(index_path).resolve()
    _need(index_path.name == 'retrieval_index.json' and sha(index_path) == expected_index_sha256,
          'Frozen retrieval index SHA/path differs')
    index = json.loads(index_path.read_text())
    entries = index.get('cases')
    _need(index.get('status') == 'FULLSOURCE_RANKINGS_COMPLETE' and
          index.get('plan_sha256') == expected_plan_sha256 and index.get('rules_sha256') == RULES_SHA256 and
          _hash(index.get('model_resources_sha256')), 'Frozen fullsource ranking identity differs')
    _need(isinstance(entries, list) and index.get('case_count') == len(entries) == 50 and
          len({r['sample_id'] for r in entries}) == len({r['pdf_sha256'] for r in entries}) == 50 and
          Counter(r['split'] for r in entries) == Counter(formal=48, interface=2),
          'Frozen fullsource ranking denominator differs')
    _need(index.get('formal_cases') == 48 and index.get('interface_cases') == 2 and
          all(type(r.get('total_pages')) is int and r['total_pages'] > 0 for r in entries) and
          index.get('physical_pages') == sum(r['total_pages'] for r in entries),
          'Frozen all-page source measurement count differs')
    matches = [r for r in entries if r['sample_id'] == case['sample_id']]
    _need(len(matches) == 1, 'Case missing from fullsource ranking index')
    entry = matches[0]
    _need(all(entry.get(k) == case[k] for k in ('split', 'pdf_sha256', 'question_sha256', 'total_pages')),
          'Ranking index question/PDF identity differs')
    output = index_path.parent
    expected_path = output / 'cases' / (case['sample_id'] + '.json')
    _need(entry.get('path') == str(expected_path) and sha(expected_path) == entry.get('sha256'),
          'Frozen per-case ranking SHA/path differs')
    _need(sha(case['native_index_path']) == case['native_index_sha256'] and
          sha(case['pdf_path']) == case['pdf_sha256'], 'Original PDF/native source SHA differs')
    native = validate_native_index(case, json.loads(Path(case['native_index_path']).read_text()))
    import pymupdf
    with pymupdf.open(case['pdf_path']) as document:
        _need(len(document) == case['total_pages'], 'Frozen original physical page count differs')
    identity = case_identity(case, expected_plan_sha256, index['model_resources_sha256'])
    result = validate_result(json.loads(expected_path.read_text()), identity, native,
        full_bm25_scores(native, case['question']), output)
    _need(sha(expected_path) == entry['sha256'] and sha(case['pdf_path']) == case['pdf_sha256'] and
          sha(case['native_index_path']) == case['native_index_sha256'], 'Frozen inputs changed during CPU ranking verification')
    return result


def process_case(case, native, identity, output, backend_factory, guard):
    """Score all pages once, resuming only an exact contiguous valid cache.

    backend_factory is lazy/shared by the caller; tests use a fake CPU backend.
    The actual backend accepts PIL full-page images and a full-question query.
    """
    import pymupdf
    from PIL import Image
    validate_case(case)
    _need(identity == case_identity(case, identity['plan_sha256'], identity['model_resources_sha256']),
          'Supplied cache identity differs from question/PDF/rules')
    output = Path(output).resolve()
    native = validate_native_index(case, native)
    _need(sha(case['pdf_path']) == case['pdf_sha256'], 'Frozen source PDF changed')
    _need(sha(case['native_index_path']) == case['native_index_sha256'], 'Frozen source-only native index changed')
    with pymupdf.open(case['pdf_path']) as document:
        _need(len(document) == case['total_pages'], 'Original PDF physical page count differs')
    bm25 = full_bm25_scores(native, case['question'])
    directory = output / 'cases'; directory.mkdir(parents=True, exist_ok=True)
    progress_path = directory / (case['sample_id'] + '.pages.jsonl')
    result_path = directory / (case['sample_id'] + '.json')
    records = load_progress(progress_path, identity, native, bm25, output)
    if result_path.exists():
        result = validate_result(json.loads(result_path.read_text()), identity, native, bm25, output)
        _need(records == result['source_measurements'], 'Completed cache and durable per-page journal differ')
        _need(sha(case['pdf_path']) == case['pdf_sha256'] and
              sha(case['native_index_path']) == case['native_index_sha256'], 'Source changed during cached ranking verification')
        return result_path, result, dict(page_encoder_forwards=0, query_encoder_forwards=0, cached_pages=len(records))
    if not progress_path.exists():
        _append(progress_path, dict(event='identity', identity=identity, identity_sha256=digest(identity)))
    count = queries = 0
    if len(records) < case['total_pages']:
        guard(); backend = backend_factory(); query = backend.query(case['question']); queries += 1
        with pymupdf.open(case['pdf_path']) as document:
            _need(len(document) == case['total_pages'], 'Original PDF physical page count differs')
            for p in range(len(records) + 1, case['total_pages'] + 1):
                guard()
                pix = document[p - 1].get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
                body = pix.tobytes('png')
                png = output / 'pages' / case['pdf_sha256'] / f'p{p:05d}.png'
                png.parent.mkdir(parents=True, exist_ok=True)
                if png.exists():
                    _need(png.read_bytes() == body, 'Existing complete original render differs')
                else:
                    temporary = png.with_name(png.name + '.' + uuid.uuid4().hex + '.tmp')
                    temporary.write_bytes(body); os.replace(temporary, png)
                image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                score = backend.score(query, image); count += 1
                _need(type(score) in (int, float) and math.isfinite(score), 'ColQwen returned a nonfinite/unknown score')
                source = native[p - 1]
                record = _seal(dict(identity_sha256=digest(identity), page_1based=p,
                    bm25_score=bm25[p], colqwen_score=float(score), native_text_status=source['native_text_status'],
                    native_text_sha256=digest(source['text']), native_text_characters=len(source['text']),
                    render=dict(path=str(png), sha256=hashlib.sha256(body).hexdigest(), width=pix.width, height=pix.height,
                        dpi=150, colorspace='RGB', alpha=False, complete_original_page=True)))
                _append(progress_path, record); records.append(record)
                image.close()
            del query
    guard()
    _need(sha(case['pdf_path']) == case['pdf_sha256'] and
          sha(case['native_index_path']) == case['native_index_sha256'], 'Source PDF/native index changed during encoding')
    result = _result(identity, records); _save_once(result_path, result)
    return result_path, result, dict(page_encoder_forwards=count, query_encoder_forwards=queries,
                                    cached_pages=case['total_pages'] - count)


class ColQwenBackend:
    """Actual model construction is deliberately confined to the owned CLI."""
    def __init__(self):
        import torch
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
        self.torch = torch
        self.processor = ColQwen2_5_Processor.from_pretrained(str(ENCODER), local_files_only=True)
        self.model = ColQwen2_5.from_pretrained(str(ENCODER), torch_dtype=torch.bfloat16,
            trust_remote_code=True, local_files_only=True, attn_implementation='sdpa').to('cuda').eval()
        self.query_scoring_attempts = self.page_scoring_attempts = 0

    def query(self, question):
        self.query_scoring_attempts += 1
        with self.torch.inference_mode():
            return self.model(**self.processor.process_queries([question]).to('cuda'))

    def score(self, query, image):
        self.page_scoring_attempts += 1
        with self.torch.inference_mode():
            embedding = self.model(**self.processor.process_images([image]).to('cuda'))
            value = self.processor.score_multi_vector(query, embedding).float().cpu().item()
            del embedding
            return value


def load_owned_plan(path, *, startup_wait_seconds=5):
    """No full weight rehash, model imports or GPU operation in this check."""
    from src.t039 import headroom_runtime as runtime
    path = Path(path).resolve()
    plan, plan_hash = runtime._basic_plan(path)
    freeze_path = runtime.freeze_path(path); frozen = json.loads(freeze_path.read_text())
    freeze_hash = sha(freeze_path)
    _need(frozen.get('plan_sha256') == plan_hash and frozen.get('experiment') == 'T039_HEADROOM' and
          frozen.get('schema_version') == 1, 'Child plan/freeze identity differs')
    cfg = plan['config']; worker_path = Path(cfg['runtime_dir']) / 'worker.json'
    command = [cfg['python_path'], '-m', 'src.t039.headroom_retrieve', '--plan', str(path)]
    _need(plan.get('encoder', {}).get('argv') == command, 'Unexpected encoder child command')
    began = time.monotonic(); record = {}
    while True:
        if worker_path.exists():
            record = json.loads(worker_path.read_text())
        if record.get('state') == 'running' and record.get('child_pid') == os.getpid():
            break
        if time.monotonic() - began >= startup_wait_seconds:
            raise RuntimeError('Not a running owned encoder child; do not launch directly')
        time.sleep(.05)
    _need(record.get('kind') == 'encoder' and record.get('plan_sha256') == plan_hash and
          record.get('freeze_sha256') == freeze_hash and record.get('command') == command and
          runtime.owned(os.getpid(), record.get('child_identity')) and
          runtime.owned(record.get('wrapper_pid'), record.get('wrapper_identity')), 'Encoder child ownership/plan/freeze differs')
    _need(os.environ.get('CUDA_VISIBLE_DEVICES') == '1', 'Owned encoder must use only physical CUDA1')
    config = plan.get('retrieval')
    _need(isinstance(config, dict) and config.get('rules_sha256') == RULES_SHA256 and
          config.get('encoder_path') == str(ENCODER) and config.get('encoder_base_path') == str(ENCODER_BASE), 'Retrieval rules/local models differ')
    _need(type(config.get('source_certified_cases')) is int and 4 <= config['source_certified_cases'] <= 48,
          'Frozen source-only coverage count C>=4 is required before encoder loading')
    _need(_absolute(config.get('output_dir')) == Path(cfg['artifact_dir']).resolve() / 'retrieval', 'Retrieval output cannot move outside owned artifact stage')
    resources, sources = frozen.get('resources'), frozen.get('sources')
    _need(isinstance(resources, dict) and isinstance(sources, dict), 'Missing externally frozen inputs/sources')
    for name, expected in sources.items():
        _need(Path(name).stat().st_size <= 4 * 1024 * 1024 and sha(name) == expected, 'Frozen small source changed')
    for source in (Path(__file__).resolve(), ROOT / 'src/t039/mine.py', Path(runtime.__file__).resolve()):
        _need(sources.get(str(source)) == sha(source), 'Encoder/frozen BM25/runtime source not bound')
    cases_path = _absolute(config.get('cases_path'))
    _need(resources.get(str(cases_path)) == config.get('cases_sha256') and _hash(config.get('cases_sha256')), 'Question-only case input is not externally bound')
    # Enumerate names only. The parent checked every model byte before reserving
    # this GPU session. Never hash these weights again while occupying the GPU.
    model_files = sorted({str(p.resolve()) for folder in (ENCODER, ENCODER_BASE)
        for p in folder.rglob('*') if p.is_file() and p.suffix in ('.json', '.txt', '.model', '.safetensors', '.bin', '.py', '.tiktoken')})
    _need(model_files and all(_hash(resources.get(name)) for name in model_files), 'Local encoder/base resource inventory is not fully frozen')
    for name in model_files:
        p = Path(name)
        if p.name.endswith('config.json') or p.name == 'model.safetensors.index.json':
            _need(p.stat().st_size <= 4 * 1024 * 1024 and sha(p) == resources[name], 'Small model/processor configuration changed')
    adapter = json.loads((ENCODER / 'adapter_config.json').read_text())
    _need(Path(adapter['base_model_name_or_path']).resolve() == ENCODER_BASE.resolve(), 'Adapter references an unexpected base')
    model_resources_sha = digest({name: resources[name] for name in model_files})
    cases = load_cases(cases_path, config['cases_sha256'])
    for case in cases:
        for key, hash_key in (('pdf_path', 'pdf_sha256'), ('native_index_path', 'native_index_sha256')):
            _need(resources.get(str(_absolute(case[key]))) == case[hash_key], 'PDF/native source input is not frozen')
    return plan, plan_hash, freeze_hash, record, cases, model_resources_sha


def owned_guard(plan, plan_hash, freeze_hash, owner, abort):
    from src.t039 import headroom_runtime as runtime
    if abort.is_set():
        raise RuntimeError('Owned encoder stop requested')
    worker = json.loads((Path(plan['config']['runtime_dir']) / 'worker.json').read_text())
    _need(worker.get('state') == 'running' and worker.get('kind') == 'encoder' and
          worker.get('session_id') == owner['session_id'] and worker.get('child_pid') == os.getpid() and
          worker.get('plan_sha256') == plan_hash and worker.get('freeze_sha256') == freeze_hash and
          runtime.owned(os.getpid(), owner.get('child_identity')) and
          runtime.owned(owner.get('wrapper_pid'), owner.get('wrapper_identity')),
          'Encoder ownership changed during processing')
    _need(sha(owner['plan_path']) == plan_hash and sha(runtime.freeze_path(owner['plan_path'])) == freeze_hash,
          'Frozen plan changed while encoder was running')
    totals = runtime.session_totals(Path(plan['config']['runtime_dir']) / 'gpu_sessions.jsonl')
    active = totals['unresolved_sessions']
    _need(len(active) == 1 and active[0]['session_id'] == owner['session_id'] and
          active[0]['plan_sha256'] == plan_hash and active[0]['kind'] == 'encoder' and
          active[0].get('wrapper_pid') == owner.get('wrapper_pid') and
          active[0].get('wrapper_identity') == owner.get('wrapper_identity'), 'Shared encoder occupancy ledger differs')
    elapsed = max(0., time.time() - active[0]['unix'])
    runtime.remaining_budget(plan['config'], totals['occupied_seconds'] + elapsed, time.time())


def execute(plan_path):
    plan, ph, fh, owner, cases, model_hash = load_owned_plan(plan_path)
    output = Path(plan['retrieval']['output_dir']); output.mkdir(parents=True, exist_ok=True)
    abort = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: abort.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    backend = None
    model_load_attempts = 0
    def guard():
        owned_guard(plan, ph, fh, owner, abort)
    def get_backend():
        nonlocal backend, model_load_attempts
        guard()
        if backend is None:
            model_load_attempts += 1
            backend = ColQwenBackend()
        return backend
    entries, case_counts = [], []
    began = time.time()
    status, result_index = 'failed_or_stopped', None
    invocation_path = output / 'invocations' / (owner['session_id'] + '.json')
    try:
        with (output / '.encoder.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for case in cases:
                guard()
                _need(sha(case['native_index_path']) == case['native_index_sha256'], 'Native source index bytes changed')
                native = json.loads(Path(case['native_index_path']).read_text())
                identity = case_identity(case, ph, model_hash)
                path, result, counts = process_case(case, native, identity, output, get_backend, guard)
                entries.append(dict(sample_id=case['sample_id'], split=case['split'],
                    pdf_sha256=case['pdf_sha256'], question_sha256=case['question_sha256'],
                    total_pages=case['total_pages'], path=str(path), sha256=sha(path)))
                case_counts.append(dict(sample_id=case['sample_id'], **counts))
                print(json.dumps(dict(stage='fullsource_retrieval', sample_id=case['sample_id'],
                    physical_pages=case['total_pages'], **counts)), flush=True)
            guard()
            # Immutable scientific output is independent of cache hits and the
            # particular resumed session. Physical work belongs in its separate
            # invocation receipt and the parent's cumulative GPU ledger.
            result_index = dict(schema_version=1, experiment='T039_HEADROOM', status='FULLSOURCE_RANKINGS_COMPLETE',
                plan_sha256=ph, freeze_sha256=fh, rules_sha256=RULES_SHA256,
                cases=entries, case_count=50, formal_cases=48, interface_cases=2,
                physical_pages=sum(c['total_pages'] for c in cases),
                model_resources_sha256=model_hash,
                qa_calls=0, judge_calls=0, training_calls=0)
            _save_once(output / 'retrieval_index.json', result_index)
            status = 'complete'
            return dict(result_index, invocation_receipt_path=str(invocation_path))
    finally:
        invocation = dict(schema_version=1, experiment='T039_HEADROOM', session_id=owner['session_id'],
            plan_sha256=ph, freeze_sha256=fh, status=status,
            started_unix=began, ended_unix=time.time(),
            encoder_model_load_attempts=model_load_attempts,
            page_scoring_attempts=backend.page_scoring_attempts if backend is not None else 0,
            query_scoring_attempts=backend.query_scoring_attempts if backend is not None else 0,
            completed_case_counts=case_counts,
            retrieval_index_sha256=sha(output / 'retrieval_index.json') if result_index is not None else None,
            gpu_occupancy_settlement_owner='headroom_runtime', qa_calls=0, judge_calls=0, training_calls=0)
        try:
            _save_once(invocation_path, invocation)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    args = parser.parse_args(argv)
    report = execute(args.plan)
    print(json.dumps(dict(status=report['status'], cases=report['case_count'],
        physical_pages=report['physical_pages'], rules_sha256=RULES_SHA256)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
