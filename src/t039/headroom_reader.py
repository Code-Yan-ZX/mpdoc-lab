"""T039 fixed-cohort reader preparation and owned, single-attempt execution.

Importing this module performs no model, GPU, HTTP or artifact operation.
Preparation loads only local tokenizer/image-processor resources on CPU. It
consumes externally certified source mappings; it never opens native GT or
turns official annotations into an oracle. Runtime commands require a separate
externally frozen reader plan and an already owned headroom service.

Every wire reservation precedes HTTP and every received body precedes parsing.
Unknown transport state blocks resume. Formal failures remain in all144
logical outcomes; exact full-payload aliases share the same physical response.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import threading
import time
import uuid

from src.t039 import headroom_prepare as prep
from src.t039 import headroom_retrieve as retrieval
from src.t039 import headroom_runtime as runtime


ROOT = Path(__file__).resolve().parents[2]
MODEL = Path(runtime.MODEL)
SEEDS = dict(B=39101, R=39102, O=39102)
EXPECTED = dict(interface=4, formal=144)
CAPS = dict(interface=6, formal=144)
EVALUATOR_SHA256 = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
RULES = dict(version='t039_headroom_reader_v1', seeds=SEEDS,
    budget=vars(prep.ReaderBudget()), reader_page_order='ascending_physical_page_id',
    formal_questions=48, interface_questions=2, formal_arms=['B', 'R', 'O'],
    interface_arms=['B', 'R'], physical_caps=CAPS, concurrency=1,
    request_timeout_seconds=300, unknown_transport='block_resume_no_retry',
    formal_retry=False, smoke_retry='known_settled_technical_failure_only', smoke_max_technical_retries=2,
    deduplication='canonical_complete_payload_including_seed_image_bytes',
    instruction_sha256=hashlib.sha256(prep.FINAL_INSTRUCTION.encode()).hexdigest())


def encoded(value):
    return prep.canonical_bytes(value)


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


RULES_SHA256 = digest(RULES)


def sha(path):
    return runtime.sha(path)


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_bytes())


def _rows(path):
    path = Path(path)
    if not path.exists():
        return []
    body = path.read_bytes()
    _need(not body or body.endswith(b'\n'), 'Truncated durable JSONL file')
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def _save_bytes_once(path, body):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _need(path.read_bytes() == body, 'Existing immutable reader artifact differs')
        return
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(body); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _save_once(path, value):
    _save_bytes_once(path, encoded(value) + b'\n')


def _append(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab') as stream:
        stream.write(encoded(value) + b'\n'); stream.flush(); os.fsync(stream.fileno())


def _manifest_hash(manifest):
    return hashlib.sha256(encoded(manifest) + b'\n').hexdigest()


def _bound_file(path, expected):
    path = retrieval._absolute(str(path))
    _need(retrieval._hash(expected) and sha(path) == expected, 'Frozen input SHA differs')
    return path


def _oracle_rows(cases, receipt_path, receipt_sha256):
    """Read only the source-map projection, never receipt label/packet inputs."""
    path = _bound_file(receipt_path, receipt_sha256); receipt = _read(path)
    _need(receipt.get('experiment') == 'T039_HEADROOM' and
          receipt.get('kind') == 'dual_source_positive_mapping_with_ROOT_original_replay' and
          receipt.get('formal_cases') == 48, 'Require the fixed48 externally certified mapping receipt')
    mapping_path = _bound_file(receipt.get('mapping_path'), receipt.get('mapping_sha256'))
    rows = _rows(mapping_path); formal = [c for c in cases if c['split'] == 'formal']
    _need([r.get('sample_id') for r in rows] == [c['sample_id'] for c in formal],
          'Oracle mapping differs from fixed48 order/denominator')
    bindings = {str(path): receipt_sha256, str(mapping_path): receipt['mapping_sha256']}
    for case, row in zip(formal, rows):
        prep._bound_record(row, case, 'Source-only oracle mapping')
        _need(row.get('status') in ('SOURCE_CERTIFIED', 'UNRESOLVED_NEUTRAL_CONTROL'),
              'Unrecognized source mapping status')
        certificate_sha = row.get('certification_receipt_sha256') if row['status'] == 'SOURCE_CERTIFIED' else row.get('source_review_receipt_sha256')
        certificate = _bound_file(row.get('source_certificate_path'), certificate_sha)
        bindings[str(certificate)] = certificate_sha
        cert = _read(certificate)
        prep._bound_record(cert, case, 'Source-only support certificate')
        _need(cert.get('status') == row['status'], 'Source map/certificate status differs')
        allowed = {'sample_id','pdf_sha256','question_sha256','status','source_certificate_path'}
        if row['status'] == 'SOURCE_CERTIFIED':
            allowed |= {'certification_level','support_pages','reviewer_ids','certification_receipt_sha256'}
            _need(row.get('certification_level') == 'complete_support_set' and
                  isinstance(row.get('reviewer_ids'), list) and len(row['reviewer_ids']) == 2 and
                  len(set(row['reviewer_ids'])) == 2 and all(isinstance(x, str) and x for x in row['reviewer_ids']),
                  'Certified support requires two distinct external source reviewers')
            pages = prep._pages(row.get('support_pages'), case['total_pages'],
                                maximum=min(8, case['total_pages']), name='Certified support')
            _need(pages == sorted(pages), 'Certified support must be canonical ascending physical pages')
            _need(cert.get('support_pages') == pages and cert.get('reviewer_ids') == row['reviewer_ids'],
                  'Source map/certificate complete support differs')
        else:
            allowed |= {'reason','source_review_receipt_sha256'}
            _need(isinstance(row.get('reason'), str) and row['reason'].strip(), 'Unresolved source reason is required')
            _need(cert.get('support_pages') is None, 'Neutral certificate cannot assert source support')
        _need(set(row) == allowed, 'Unregistered source mapping fields; no native labels enter reader preparation')
    c = sum(r['status'] == 'SOURCE_CERTIFIED' for r in rows)
    _need(receipt.get('source_certified_cases') == c and receipt.get('unresolved_neutral_cases') == 48 - c,
          'Source receipt coverage counts differ')
    return rows, bindings


def _page_sets(case, ranking, source):
    ranked = ranking['selected_ranked_pages']
    _need(len(ranked) == min(8, case['total_pages']), 'Fullsource selection changed K')
    oracle = list(ranked)
    if source is not None and source['status'] == 'SOURCE_CERTIFIED':
        oracle = list(source['support_pages'])
        for page in ranked:
            if len(oracle) == len(ranked):
                break
            if page not in oracle:
                oracle.append(page)
    return dict(B=sorted(ranked), R=sorted(ranked), O=sorted(oracle))


def _opportunity_inputs(cases_path, cases_sha256, oracle_receipt_path, oracle_receipt_sha256,
                        retrieval_index_path, retrieval_index_sha256, retrieval_plan_sha256):
    cases_path = _bound_file(cases_path, cases_sha256)
    cases = retrieval.load_cases(cases_path, cases_sha256)
    mappings, bindings = _oracle_rows(cases, oracle_receipt_path, oracle_receipt_sha256)
    index_path = _bound_file(retrieval_index_path, retrieval_index_sha256)
    _need(retrieval._hash(retrieval_plan_sha256), 'Require the frozen encoder plan SHA')
    bindings.update({str(cases_path): cases_sha256, str(index_path): retrieval_index_sha256})
    by_id = {r['sample_id']: r for r in mappings}; rankings, details = {}, []
    for case in cases:
        ranking = retrieval.load_ranking_result(case, index_path, retrieval_index_sha256, retrieval_plan_sha256)
        rankings[case['sample_id']] = ranking
        result_path = index_path.parent / 'cases' / (case['sample_id'] + '.json')
        bindings[str(result_path)] = sha(result_path)
        source = by_id.get(case['sample_id']); pages = _page_sets(case, ranking, source)
        if case['split'] == 'formal':
            details.append(dict(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'],
                question_sha256=case['question_sha256'], status=source['status'],
                baseline_k=len(pages['B']), baseline_ranked_pages=ranking['selected_ranked_pages'],
                B_pages=pages['B'], R_pages=pages['R'], O_pages=pages['O'],
                support_pages=source.get('support_pages'),
                source_swap_opportunity=source['status'] == 'SOURCE_CERTIFIED' and pages['O'] != pages['R']))
    c = sum(r['status'] == 'SOURCE_CERTIFIED' for r in details)
    p = sum(r['source_swap_opportunity'] for r in details)
    report = dict(schema_version=1, experiment='T039_HEADROOM', formal_cases=48, interface_cases=2,
        source_certified_cases=c, unresolved_neutral_cases=48-c, source_swap_opportunities=p,
        status=('SOURCE_COVERAGE_INSUFFICIENT' if c < 4 else
                'SOURCE_SWAP_OPPORTUNITY_INSUFFICIENT' if p < 4 else 'READER_PREPARATION_ELIGIBLE'),
        reader_necessary_conditions_passed=c >= 4 and p >= 4,
        interpretation='Necessary source-coverage/page-swap opportunity only; no QA effects measured.',
        rules_sha256=RULES_SHA256, retrieval_rules_sha256=retrieval.RULES_SHA256,
        retrieval_plan_sha256=retrieval_plan_sha256, input_sha256=bindings,
        cases=details, qa_calls=0, judge_calls=0, training_calls=0)
    return report, cases, by_id, rankings


def opportunity(*, cases_path, cases_sha256, oracle_receipt_path, oracle_receipt_sha256,
                retrieval_index_path, retrieval_index_sha256, retrieval_plan_sha256, output_path):
    """CPU-only C/P report. P<4 still writes a complete fixed48 report."""
    report, *_ = _opportunity_inputs(cases_path, cases_sha256, oracle_receipt_path,
        oracle_receipt_sha256, retrieval_index_path, retrieval_index_sha256, retrieval_plan_sha256)
    _save_once(output_path, report)
    return report


class LocalReaderMeasurements:
    """Actual frozen local CPU tokenizer/processor; no model/encoder loading."""
    def __init__(self):
        from transformers import AutoImageProcessor, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=True)
        self.processor = AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True)

    def visual_tokens(self, height, width):
        patches = self.processor.get_number_of_image_patches(height, width)
        merge = int(self.processor.merge_size) ** 2
        _need(type(patches) is int and patches > 0 and merge > 0 and patches % merge == 0,
              'Unknown/nonintegral local image-processor visual count')
        return patches // merge

    def text_tokens(self, payload):
        ids = self.tokenizer.apply_chat_template(payload['messages'], tokenize=True,
            add_generation_prompt=True, **payload['chat_template_kwargs'])
        ids = ids['input_ids'] if hasattr(ids, 'keys') else ids
        _need(isinstance(ids, list) and all(type(x) is int for x in ids), 'Unexpected local tokenizer output')
        return len(ids)


def prepare_requests(*, cases_path, cases_sha256, oracle_receipt_path, oracle_receipt_sha256,
                     retrieval_index_path, retrieval_index_sha256, retrieval_plan_sha256,
                     output_dir, measurements=None):
    """Pure preparation plus artifact writes; never sends a generation request.

    The optional measurement adapter is for synthetic CPU tests. Production
    callers omit it, using the actual local reader tokenizer/image processor.
    No GT/source-packet path in the oracle receipt is traversed.
    """
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    report, cases, mappings, rankings = _opportunity_inputs(cases_path, cases_sha256,
        oracle_receipt_path, oracle_receipt_sha256, retrieval_index_path,
        retrieval_index_sha256, retrieval_plan_sha256)
    report_path = output / 'opportunity.json'; _save_once(report_path, report)
    if not report['reader_necessary_conditions_passed']:
        _need(not (output / 'prepared_manifest.json').exists(), 'Ineligible preparation already has a QA manifest')
        return dict(status=report['status'], opportunity_path=str(report_path), prepared_manifest_path=None)
    measurements = measurements or LocalReaderMeasurements()
    logical, physical, audits = [], {}, []
    for case in cases:
        ranking = rankings[case['sample_id']]; source = mappings.get(case['sample_id'])
        page_sets = _page_sets(case, ranking, source)
        needed = set(page_sets['B']) | (set(page_sets['O']) if source is not None else set())
        records = {r['page_1based']: r for r in ranking['source_measurements']}
        images = {}
        for p in sorted(needed):
            render = records[p]['render']; body = Path(render['path']).read_bytes()
            _need(hashlib.sha256(body).hexdigest() == render['sha256'] and
                  render.get('dpi') == 150 and render.get('colorspace') == 'RGB' and
                  render.get('alpha') is False and render.get('complete_original_page') is True,
                  'Selected render is not a bound complete150dpi RGB page')
            images[p] = dict(page=p, pdf_sha256=case['pdf_sha256'], dpi=150, whole_page=True,
                width=render['width'], height=render['height'], sha256=render['sha256'], png_bytes=body,
                visual_tokens=measurements.visual_tokens(render['height'], render['width']))
        baseline = {k: case[k] for k in ('sample_id', 'pdf_sha256', 'question_sha256')}
        baseline.update(ranked_pages=ranking['selected_ranked_pages'],
                        selection_receipt_sha256=retrieval_index_sha256)
        kwargs = dict(baseline_seed=SEEDS['B'], paired_seed=SEEDS['R'], token_counter=measurements.text_tokens)
        if source is not None:
            built = (prep.build_arm_requests(case, baseline, source, images, **kwargs)
                if source['status'] == 'SOURCE_CERTIFIED' else
                prep.build_neutral_requests(case, baseline, source, images, **kwargs))
            jobs = built['logical_requests']; audits.append(dict(sample_id=case['sample_id'], **built['audit']))
        else:
            # Interface has no oracle assertion or invented source certificate.
            jobs = []
            for arm in ('B', 'R'):
                pages = page_sets[arm]; payload = prep._reader_payload(case, pages, images, SEEDS[arm], prep.ReaderBudget())
                ims = [prep._image(images[p], p, case) for p in pages]
                jobs.append(dict(job_id=f"{case['sample_id']}:{arm}", sample_id=case['sample_id'], arm=arm,
                    pages=pages, seed=SEEDS[arm], payload=payload, request_sha256=digest(payload),
                    budget=prep.check_request_budget(payload, ims, measurements.text_tokens), image_measurements=ims))
        for job in jobs:
            payload = job.pop('payload'); request_sha = job['request_sha256']
            payload_path = output / 'payloads' / (request_sha + '.json')
            _save_bytes_once(payload_path, encoded(payload))
            if request_sha not in physical:
                physical[request_sha] = dict(physical_request_id=request_sha, request_sha256=request_sha,
                    payload_path=str(payload_path), split=case['split'], logical_job_ids=[])
            _need(physical[request_sha]['split'] == case['split'], 'Cannot alias interface and formal requests')
            physical[request_sha]['logical_job_ids'].append(job['job_id'])
            logical.append(dict(job_id=job['job_id'], sample_id=case['sample_id'], split=case['split'],
                arm=job['arm'], input=dict(doc_id=case['doc_id'], question=case['question']),
                pdf_sha256=case['pdf_sha256'], question_sha256=case['question_sha256'], seed=job['seed'],
                pages_for_qa=job['pages'], request_sha256=request_sha, physical_request_id=request_sha,
                payload_path=str(payload_path), budget=job['budget'], image_measurements=job['image_measurements']))
    source_paths = [Path(__file__).resolve(), Path(prep.__file__).resolve(), Path(retrieval.__file__).resolve(),
                    ROOT / 'src/t035/runner.py']
    manifest = dict(schema_version=1, experiment='T039_HEADROOM', status='REQUESTS_PREPARED_ZERO_GENERATIONS',
        rules=deepcopy(RULES), rules_sha256=RULES_SHA256, reader_model_path=str(MODEL),
        prepared_manifest_path=str(output / 'prepared_manifest.json'),
        opportunity_path=str(report_path), opportunity_sha256=sha(report_path),
        formal_logical_requests=144, interface_logical_requests=4,
        source_certified_cases=report['source_certified_cases'], source_swap_opportunities=report['source_swap_opportunities'],
        logical_requests=logical, physical_requests=list(physical.values()),
        physical_request_count=len(physical), input_sha256=report['input_sha256'],
        source_sha256={str(p): sha(p) for p in source_paths}, preparation_audits=audits,
        measurement_method='local_AutoTokenizer_chat_template_and_AutoImageProcessor',
        qa_calls=0, judge_calls=0, training_calls=0)
    validate_manifest(manifest, verify_payloads=True)
    _save_once(output / 'prepared_manifest.json', manifest)
    return manifest


def _payload(job):
    path = retrieval._absolute(job['payload_path']); body = path.read_bytes()
    _need(hashlib.sha256(body).hexdigest() == job['request_sha256'], 'Prepared payload bytes/SHA differ')
    payload = json.loads(body)
    _need(encoded(payload) == body, 'Payload must use exact frozen canonical wire bytes')
    _need(payload.get('model') == 'docmemo-model' and payload.get('seed') == job['seed'] and
          payload.get('max_tokens') == 8192 and payload.get('temperature') == .1 and payload.get('top_p') == .001 and
          payload.get('chat_template_kwargs') == dict(enable_thinking=False), 'Reader decode/model/seed changed')
    _need(set(payload) == {'model', 'messages', 'max_tokens', 'temperature', 'top_p', 'seed', 'chat_template_kwargs'},
          'Unregistered reader payload fields')
    messages = payload.get('messages'); ims = job['image_measurements']; pages = job['pages_for_qa']
    public = dict(question=job['input']['question'], doc_id=job['input']['doc_id'], physical_pages=pages, navigation_overview='')
    text = prep.FINAL_INSTRUCTION + '\nINPUT:\n' + encoded(public).decode() + '\nLOCAL_DOCUMENT_TEXT:\n'
    _need(isinstance(messages, list) and len(messages) == 1 and set(messages[0]) == {'role', 'content'} and
          messages[0]['role'] == 'user', 'Reader conversation differs from unchanged T035 convention')
    parts = messages[0]['content']
    _need(isinstance(parts, list) and len(parts) == 1 + 2 * len(pages) and parts[0] == dict(type='text', text=text),
          'Reader prompt/public input/page count changed')
    for i, (p, im) in enumerate(zip(pages, ims)):
        label = dict(type='text', text=f"Physical PDF page {p}; image size ({im['width']}, {im['height']}).")
        part = parts[2*i+2]
        _need(parts[2*i+1] == label and set(part) == {'type', 'image_url'} and part['type'] == 'image_url' and
              set(part['image_url']) == {'url', 'detail'} and part['image_url']['detail'] == 'high', 'Reader image label/type changed')
        url = part['image_url']['url']; prefix = 'data:image/png;base64,'
        _need(isinstance(url, str) and url.startswith(prefix), 'Whole-page PNG data URL is required')
        png = base64.b64decode(url[len(prefix):], validate=True)
        prep._image(dict(im, png_bytes=png), p, dict(pdf_sha256=job['pdf_sha256']))
    return body


def validate_manifest(manifest, *, verify_payloads):
    _need(manifest.get('schema_version') == 1 and manifest.get('experiment') == 'T039_HEADROOM' and
          manifest.get('rules') == RULES and manifest.get('rules_sha256') == RULES_SHA256 and
          manifest.get('reader_model_path') == str(MODEL), 'Foreign prepared manifest/rules')
    _need(manifest.get('formal_logical_requests') == 144 and manifest.get('interface_logical_requests') == 4 and
          type(manifest.get('source_swap_opportunities')) is int and 4 <= manifest['source_swap_opportunities'] <= 48,
          'Fixed denominator or P>=4 preparation gate differs')
    jobs = manifest.get('logical_requests'); physical = manifest.get('physical_requests')
    _need(isinstance(jobs, list) and len(jobs) == len({j['job_id'] for j in jobs}) == 148,
          'Prepared logical requests must retain all48*3+2*2')
    counts = Counter((j['split'], j['arm']) for j in jobs)
    _need(counts == Counter({('formal', a):48 for a in ('B','R','O')}) + Counter({('interface',a):2 for a in ('B','R')}),
          'Prepared arm/split counts differ')
    samples = {}
    for job in jobs:
        _need(job['job_id'] == job['sample_id'] + ':' + job['arm'] and job['seed'] == SEEDS[job['arm']] and
              job['physical_request_id'] == job['request_sha256'] and retrieval._hash(job['request_sha256']), 'Logical request identity/seed differs')
        _need(digest(job['input']['question']) == job['question_sha256'] and retrieval._hash(job['pdf_sha256']) and
              set(job['input']) == {'question', 'doc_id'}, 'Question/PDF identity or reader input differs')
        samples.setdefault(job['sample_id'], []).append(job)
        pages = job['pages_for_qa']; ims = job['image_measurements']; budget = job['budget']
        _need(isinstance(pages, list) and 1 <= len(pages) <= 8 and pages == sorted(set(pages)) and
              all(type(p) is int and p > 0 for p in pages) and [im['page'] for im in ims] == pages,
              'Reader physical page order/count/measurements differ')
        _need(budget.get('image_count') == len(pages) and budget.get('visual_tokens') == sum(im['visual_tokens'] for im in ims) and
              type(budget.get('text_tokens')) is int and len(pages) <= budget['text_tokens'] <= 20000 and
              0 < budget['visual_tokens'] <= 65536 and budget.get('output_token_ceiling') == 8192 and
              budget.get('input_tokens') == budget['text_tokens'] + budget['visual_tokens'] - len(pages) and
              budget['input_tokens'] + 8192 <= 131072, 'Prepared common budget invalid')
        if verify_payloads:
            _payload(job)
    _need(len(samples) == 50 and len({js[0]['pdf_sha256'] for js in samples.values()}) == 50,
          'Prepared distinct sample/PDF denominator differs')
    for js in samples.values():
        _need(len({(j['split'], j['pdf_sha256'], j['question_sha256'], digest(j['input'])) for j in js}) == 1,
              'A sample mixes input/split/PDF identities')
        arms = {j['arm']: j for j in js}
        _need(arms['B']['pages_for_qa'] == arms['R']['pages_for_qa'] and
              len({len(j['pages_for_qa']) for j in js}) == 1, 'Same-page reread/equal K violated')
        if 'O' in arms and arms['O']['pages_for_qa'] == arms['R']['pages_for_qa']:
            _need(arms['O']['request_sha256'] == arms['R']['request_sha256'], 'Unchanged O/R must share exact payload')
    _need(isinstance(physical, list) and len(physical) == manifest.get('physical_request_count') ==
          len({p['physical_request_id'] for p in physical}), 'Prepared physical mapping count differs')
    expected = {}
    for job in jobs:
        expected.setdefault(job['physical_request_id'], []).append(job)
    _need(set(expected) == {p['physical_request_id'] for p in physical}, 'Missing/extra physical payload mapping')
    for row in physical:
        js = expected[row['physical_request_id']]
        _need(row['logical_job_ids'] == [j['job_id'] for j in js] and
              all(j['request_sha256'] == row['request_sha256'] and j['payload_path'] == row['payload_path'] and
                  j['split'] == row['split'] for j in js), 'Logical/physical full-payload alias differs')
    return manifest


def load_plan(path, *, verify_payloads=True):
    """CPU validation with small frozen resources; no repeated weight hashing.

    The owned runtime is responsible for full model inventory verification
    before launch. This reader binds its exact freeze and sources and verifies
    all prepared provenance/payloads in check mode; live execution checks each
    wire payload just before reservation.
    """
    path = Path(path).resolve(); plan, ph = runtime._basic_plan(path)
    frozen = _read(runtime.freeze_path(path))
    _need(frozen.get('experiment') == 'T039_HEADROOM' and frozen.get('schema_version') == 1 and
          frozen.get('plan_sha256') == ph, 'Reader external freeze/plan differs')
    resources, sources = frozen.get('resources'), frozen.get('sources')
    _need(isinstance(resources, dict) and isinstance(sources, dict), 'Missing reader external bindings')
    for name, expected in sources.items():
        _need(Path(name).stat().st_size <= 4*1024*1024 and sha(name) == expected, 'Frozen small source changed')
    for required in (Path(__file__).resolve(), Path(prep.__file__).resolve(), Path(runtime.__file__).resolve(),
                     Path(retrieval.__file__).resolve(), ROOT / 'src/t035/runner.py'):
        _need(sources.get(str(required)) == sha(required), 'Reader/helper/runtime source is not externally frozen')
    reader = plan.get('reader')
    _need(isinstance(reader, dict) and retrieval._absolute(reader.get('output_dir')) ==
          Path(plan['config']['artifact_dir']).resolve() / 'reader', 'Reader output cannot move/reset')
    mp = retrieval._absolute(reader.get('prepared_manifest_path'))
    _need(mp == Path(reader['output_dir']) / 'prepared_manifest.json' and
          resources.get(str(mp)) == reader.get('prepared_manifest_sha256') and sha(mp) == reader['prepared_manifest_sha256'],
          'Prepared manifest is not bound by the exact runtime plan')
    manifest = _read(mp)
    _need(_manifest_hash(manifest) == reader['prepared_manifest_sha256'] and
          manifest.get('prepared_manifest_path') == str(mp), 'Manifest serialization/path changed')
    validate_manifest(manifest, verify_payloads=verify_payloads)
    for name, expected in manifest['source_sha256'].items():
        _need(sources.get(name) == expected and sha(name) == expected, 'Prepared source differs from runtime freeze')
    for field in ('protocol', 'data_gate', 'source_mapping_receipt'):
        ref = plan.get(field)
        _need(isinstance(ref, dict) and resources.get(ref.get('path'), sources.get(ref.get('path'))) == ref.get('sha256') and
              sha(ref['path']) == ref['sha256'], 'Protocol/data/source receipt binding differs')
    for name, expected in manifest['input_sha256'].items():
        _need(retrieval._hash(expected) and Path(name).is_file() and sha(name) == expected, 'Prepared input provenance changed')
    _need(sha(manifest['opportunity_path']) == manifest['opportunity_sha256'], 'C/P opportunity report changed')
    return plan, ph, manifest


def normal_response(response_bytes, status_code):
    """Format/execution only. This function never judges answer correctness."""
    result = dict(execution_status='failed', predicted_answer='', answer_type=None,
                  final_finish_reason=None, reason=None, usage=None)
    try:
        raw = json.loads(response_bytes)
    except (ValueError, UnicodeError, TypeError):
        result['reason'] = 'invalid_response_json'; return result
    if isinstance(raw, dict):
        usage = raw.get('usage')
        if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in
                ('prompt_tokens','completion_tokens','total_tokens')) and usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens']:
            result['usage'] = usage
    if type(status_code) is not int or status_code != 200:
        result['reason'] = 'http_status_not_200'; return result
    if not isinstance(raw, dict) or raw.get('model') != 'docmemo-model':
        result['reason'] = 'response_model_identity'; return result
    choices = raw.get('choices')
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        result['reason'] = 'response_choice_count'; return result
    choice = choices[0]; result['final_finish_reason'] = choice.get('finish_reason')
    if choice.get('finish_reason') != 'stop':
        result['reason'] = 'finish_reason_not_stop'; return result
    message = choice.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    if not isinstance(content, str):
        result['reason'] = 'missing_text_content'; return result
    if re.search(r'<\s*/?\s*query_update\b', content, flags=re.I):
        result['reason'] = 'query_update_is_not_a_final_response'; return result
    tags = re.findall(r'<\s*/?\s*(?:answer|not_answerable)\b[^>]*>', content, flags=re.I)
    matched = re.findall(r'<(answer|not_answerable)>(.*?)</\1>', content, flags=re.S)
    if len(tags) != 2 or len(matched) != 1 or not matched[0][1].strip():
        result['reason'] = 'nonunique_or_empty_terminal_answer'; return result
    answer_type, answer = matched[0]
    result.update(execution_status='success', predicted_answer=answer.strip(), answer_type=answer_type, reason=None)
    return result


def _physical_map(manifest):
    return {row['physical_request_id']: row for row in manifest['physical_requests']}


def checked_journal(output_dir, plan_sha256, manifest):
    """Validate all physical reservations, settlement, raw bytes and hard caps.

    Any unmatched start or unknown transport end raises, even when it belongs
    to another split. A known received failure is settled and remains visible.
    """
    output = Path(output_dir).resolve(); starts, ends, attempts = {}, {}, Counter()
    physical = _physical_map(manifest); counts = Counter(); last_unix = None; smoke_retries = 0
    jobs = {j['job_id']:j for j in manifest['logical_requests']}
    mh = _manifest_hash(manifest); preconditions_hash = None
    for event in _rows(output / 'requests.jsonl'):
        rid = event.get('request_id'); pid = event.get('physical_request_id'); split = event.get('split')
        _need(event.get('experiment') == 'T039_HEADROOM' and event.get('reader_plan_sha256') == plan_sha256 and
              event.get('prepared_manifest_sha256') == mh and pid in physical and
              physical[pid]['split'] == split and event.get('request_sha256') == pid and
              runtime._finite(event.get('unix')) and (last_unix is None or event['unix'] >= last_unix),
              'Foreign/malformed reader reservation identity/time')
        last_unix = event['unix']
        if event.get('event') == 'start':
            _need(not (set(starts)-set(ends)) and isinstance(rid, str) and
                  re.fullmatch(r'reader-[0-9a-f]{32}', rid) is not None and rid not in starts,
                  'Concurrent/duplicate physical reservation')
            prior = [r for r in starts if starts[r]['physical_request_id'] == pid]
            if prior:
                _need(split == 'interface' and all(ends[r].get('outcome') == 'response' and
                      normal_response(Path(ends[r]['response_path']).read_bytes(), ends[r]['status_code'])['execution_status'] == 'failed'
                      for r in prior), 'Only settled failed interface requests may be retried')
            attempts[pid] += 1; counts[split] += 1
            smoke_retries += int(split == 'interface' and attempts[pid] > 1)
            _need(event.get('attempt') == attempts[pid] and event.get('seed') == jobs[physical[pid]['logical_job_ids'][0]]['seed'] and
                  isinstance(event.get('service_session_id'), str) and bool(event['service_session_id']) and
                  runtime._finite(event.get('timeout_seconds')) and 0 < event['timeout_seconds'] <= 300 and
                  counts[split] <= CAPS[split] and smoke_retries <= 2 and (split != 'formal' or attempts[pid] == 1),
                  'Reader attempt/seed or global split cap differs')
            if split == 'formal':
                preconditions = output / 'formal_preconditions.json'
                if preconditions_hash is None:
                    _need(preconditions.exists() and _read(preconditions) ==
                          _precondition_value(output, plan_sha256, manifest, manifest_sha256=mh),
                          'Formal reservation is missing its immutable reader/judge smoke preconditions')
                    preconditions_hash = sha(preconditions)
                _need(event.get('formal_preconditions_sha256') == preconditions_hash,
                      'Formal reservation is missing its immutable reader/judge smoke preconditions')
            starts[rid] = event
        elif event.get('event') == 'end':
            _need(rid in starts and rid not in ends and starts[rid]['physical_request_id'] == pid and
                  event.get('attempt') == starts[rid]['attempt'] and event['unix'] >= starts[rid]['unix'] and
                  all(event.get(k) == starts[rid].get(k) for k in ('seed', 'service_session_id', 'timeout_seconds',
                        'formal_preconditions_sha256')),
                  'Unmatched/duplicate reader settlement')
            _need(event.get('outcome') == 'response', 'Unknown HTTP state blocks resume; never retry automatically')
            raw_path = output / 'raw' / (rid + '.response.bin')
            _need(event.get('response_path') == str(raw_path) and retrieval._hash(event.get('response_sha256')) and
                  sha(raw_path) == event['response_sha256'] and type(event.get('status_code')) is int and
                  runtime._finite(event.get('elapsed_seconds')) and event['elapsed_seconds'] >= 0,
                  'Durable raw response/settlement differs')
            parsed = normal_response(raw_path.read_bytes(), event['status_code'])
            _need(event.get('usage') == parsed['usage'] and event.get('final_finish_reason') == parsed['final_finish_reason'],
                  'Journal usage/finish metadata differs from raw response')
            ends[rid] = event
        else:
            raise ValueError('Unknown reader journal event')
    _need(set(starts) == set(ends), 'Unsettled HTTP reservation blocks resume; do not resend')
    return starts, ends


def _latest_ends(starts, ends):
    latest = {}
    for rid, start in starts.items():
        latest[start['physical_request_id']] = ends[rid]
    return latest


def _result(job, end, manifest, plan_sha256, *, manifest_sha256=None):
    parsed = normal_response(Path(end['response_path']).read_bytes(), end['status_code'])
    owner = _physical_map(manifest)[job['physical_request_id']]['logical_job_ids'][0]
    return dict(**{k:deepcopy(job[k]) for k in ('job_id','sample_id','split','arm','input','pdf_sha256',
        'question_sha256','seed','pages_for_qa','request_sha256','physical_request_id')},
        reader_plan_sha256=plan_sha256, prepared_manifest_sha256=manifest_sha256 or _manifest_hash(manifest),
        request_id=end['request_id'], response_path=end['response_path'], response_sha256=end['response_sha256'],
        source_job_id=owner, physical_request=job['job_id'] == owner,
        elapsed_seconds=end['elapsed_seconds'], **parsed)


def collect_results(output_dir, plan_sha256, manifest):
    """Return validated durable logical rows, without synthesizing missing rows."""
    starts, ends = checked_journal(output_dir, plan_sha256, manifest)
    latest = _latest_ends(starts, ends); jobs = {j['job_id']:j for j in manifest['logical_requests']}; result = {}
    mh = _manifest_hash(manifest)
    for row in _rows(Path(output_dir) / 'logical_results.jsonl'):
        jid = row.get('job_id')
        _need(jid in jobs and jid not in result and jobs[jid]['physical_request_id'] in latest,
              'Unknown/duplicate/unsettled logical result')
        _need(row == _result(jobs[jid], latest[jobs[jid]['physical_request_id']], manifest, plan_sha256, manifest_sha256=mh),
              'Logical response/alias differs from durable raw response')
        result[jid] = row
    return result


def _stage_projection(output_dir, split, plan_sha256, manifest):
    starts, ends = checked_journal(output_dir, plan_sha256, manifest)
    result = collect_results(output_dir, plan_sha256, manifest)
    expected = [j['job_id'] for j in manifest['logical_requests'] if j['split'] == split]
    actual = [jid for jid in expected if jid in result]
    _need(len(expected) == EXPECTED[split] and actual == expected, 'Stage is missing fixed logical outcomes')
    rows = [result[jid] for jid in sorted(expected)]
    events = [e for e in _rows(Path(output_dir) / 'requests.jsonl') if e['split'] == split]
    return dict(experiment='T039_HEADROOM', split=split, reader_plan_sha256=plan_sha256,
        prepared_manifest_sha256=_manifest_hash(manifest), expected_logical_requests=EXPECTED[split],
        job_ids_sha256=digest(sorted(expected)), logical_results_path=str(Path(output_dir).resolve() / 'logical_results.jsonl'),
        journal_path=str(Path(output_dir).resolve() / 'requests.jsonl'),
        logical_results_projection_sha256=digest(rows), journal_projection_sha256=digest(events),
        normal_logical_completions=sum(r['execution_status']=='success' for r in rows),
        failed_logical_completions=sum(r['execution_status']!='success' for r in rows),
        physical_requests=sum(e['event']=='start' for e in events),
        physical_usage=[e['usage'] for e in events if e['event']=='end'],
        http_seconds=sum(e['elapsed_seconds'] for e in events if e['event']=='end'))


def verify_completion(output_dir, split, plan_sha256, manifest):
    _need(split in EXPECTED, 'Unknown reader split')
    path = Path(output_dir) / ('smoke_complete.json' if split == 'interface' else 'formal_complete.json')
    marker = _read(path); projection = _stage_projection(output_dir, split, plan_sha256, manifest)
    _need(marker == projection, 'Reader completion marker differs from durable stage projection')
    if split == 'interface':
        _need(marker['normal_logical_completions'] == 4, 'All4 smoke logical outcomes must complete normally')
    else:
        verify_completion(output_dir, 'interface', plan_sha256, manifest)
        _need(_read(Path(output_dir)/'formal_preconditions.json') ==
              _precondition_value(Path(output_dir).resolve(), plan_sha256, manifest),
              'Formal completion lacks the frozen smoke/judge prerequisite')
    return marker


def _precondition_value(output, plan_sha256, manifest, *, manifest_sha256=None):
    mh = manifest_sha256 or _manifest_hash(manifest)
    receipt_path = output.parent / 'grading' / 'smoke_complete.json'; receipt = _read(receipt_path)
    expected = dict(passed=True, reader_plan_sha256=plan_sha256,
        prepared_manifest_sha256=mh, smoke_completion_sha256=sha(output/'smoke_complete.json'),
        logical_items=4, valid_judge_outputs=4, evaluator_sha256=EVALUATOR_SHA256, model='gpt-6-luna')
    _need(all(type(receipt.get(k)) is type(v) and receipt[k] == v for k,v in expected.items()),
          'Formal requires the bound4-output standing-judge interface receipt, irrespective of correctness')
    return dict(experiment='T039_HEADROOM', reader_plan_sha256=plan_sha256,
        prepared_manifest_sha256=mh, smoke_completion_sha256=sha(output/'smoke_complete.json'),
        smoke_judge_receipt_path=str(receipt_path), smoke_judge_receipt_sha256=sha(receipt_path))


def formal_preconditions(output_dir, plan_sha256, manifest):
    """A format smoke and a valid standing-judge smoke precede formal HTTP."""
    output = Path(output_dir).resolve()
    verify_completion(output, 'interface', plan_sha256, manifest)
    value = _precondition_value(output, plan_sha256, manifest)
    _save_once(output / 'formal_preconditions.json', value)
    return value


def _owned_service(plan_path, plan, plan_sha256, freeze_sha256, *, abort=None):
    """Verify exact live service ownership and return a bounded HTTP timeout."""
    if abort is not None and abort.is_set():
        raise RuntimeError('Reader stop requested; no new reservations')
    cfg = plan['config']; directory = Path(cfg['runtime_dir']); worker = _read(directory/'worker.json')
    _need(worker.get('state') == 'running' and worker.get('kind') == 'service' and
          worker.get('plan_path') == str(Path(plan_path).resolve()) and worker.get('plan_sha256') == plan_sha256 and
          worker.get('freeze_sha256') == freeze_sha256 and worker.get('command') == runtime.service_command(cfg) and
          runtime.owned(worker.get('child_pid'), worker.get('child_identity')) and
          runtime.owned(worker.get('wrapper_pid'), worker.get('wrapper_identity')),
          'Reader needs the exact live owned service; it never adopts another endpoint')
    _need(sha(plan_path) == plan_sha256 and sha(runtime.freeze_path(plan_path)) == freeze_sha256,
          'Reader plan/freeze changed while service was live')
    totals = runtime.session_totals(directory/'gpu_sessions.jsonl'); active = totals['unresolved_sessions']
    _need(len(active)==1 and active[0]['session_id']==worker.get('session_id') and
          active[0]['plan_sha256']==plan_sha256 and active[0]['kind']=='service' and
          active[0].get('wrapper_pid')==worker.get('wrapper_pid') and
          active[0].get('wrapper_identity')==worker.get('wrapper_identity'), 'Owned service shared GPU ledger differs')
    now=time.time(); elapsed=max(0.,now-active[0]['unix'])
    remaining=runtime.remaining_budget(cfg, totals['occupied_seconds']+elapsed, now)
    timeout=min(300., remaining-runtime.RELEASE_RESERVE_SECONDS-2.)
    _need(timeout > 0, 'No bounded HTTP time remains before owned release')
    return timeout, worker['session_id']


@contextmanager
def _reader_lock(output):
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.reader.lock').open('a') as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another single-concurrency reader owns the journal') from error
        try:
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)


def _settled_rows(output, split, plan_sha256, manifest):
    starts, ends = checked_journal(output,plan_sha256,manifest)
    latest = _latest_ends(starts,ends); existing=collect_results(output,plan_sha256,manifest)
    mh = _manifest_hash(manifest)
    for job in manifest['logical_requests']:
        pid=job['physical_request_id']
        if job['split']!=split or job['job_id'] in existing or pid not in latest:
            continue
        end=latest[pid]; row=_result(job,end,manifest,plan_sha256,manifest_sha256=mh)
        # Failed smoke attempts are not logical completion. Retry the exact
        # request only while the global6-call smoke cap permits it.
        if split=='interface' and row['execution_status']!='success':
            continue
        _append(output/'logical_results.jsonl',row)
    return collect_results(output,plan_sha256,manifest)


def _wire(output, job, split, attempt, plan_sha256, manifest, client, endpoint, timeout, session_id, *, abort=None):
    body=_payload(job); rid='reader-'+uuid.uuid4().hex
    if abort is not None and abort.is_set():
        raise RuntimeError('Reader stop requested before reservation')
    start=dict(event='start',experiment='T039_HEADROOM',request_id=rid,
        physical_request_id=job['physical_request_id'], request_sha256=job['request_sha256'],
        reader_plan_sha256=plan_sha256,prepared_manifest_sha256=_manifest_hash(manifest),
        split=split,attempt=attempt,seed=job['seed'],service_session_id=session_id,
        timeout_seconds=timeout,unix=time.time())
    if split == 'formal':
        start['formal_preconditions_sha256'] = sha(output/'formal_preconditions.json')
    _append(output/'requests.jsonl',start); began=time.monotonic()
    try:
        # httpx timeouts bound individual socket operations. Also impose the
        # frozen total wall-clock ceiling, so a slowly streaming response
        # cannot consume several independent300-second read windows. CLI
        # execution is deliberately single-threaded on this Linux host.
        def expired(*_):
            raise TimeoutError('Frozen total HTTP deadline reached')
        _need(threading.current_thread() is threading.main_thread(), 'Reader HTTP must run in its single main thread')
        old_handler=signal.getsignal(signal.SIGALRM)
        _need(signal.getitimer(signal.ITIMER_REAL)==(0.,0.), 'Another wall-clock alarm is active')
        signal.signal(signal.SIGALRM,expired)
        try:
            signal.setitimer(signal.ITIMER_REAL,timeout)
            response=client.post(endpoint+'/chat/completions',content=body,
                headers={'Content-Type':'application/json'},timeout=timeout)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,old_handler)
        raw=response.content; status=response.status_code
    except Exception as error:
        _append(output/'requests.jsonl',dict(start,event='end',outcome='unknown',unix=time.time(),
            elapsed_seconds=time.monotonic()-began,error_type=type(error).__name__,error=str(error)))
        raise RuntimeError('Unknown HTTP state recorded; inspect without automatic retry') from error
    raw_path=output/'raw'/(rid+'.response.bin'); _save_bytes_once(raw_path,raw)
    parsed=normal_response(raw,status)
    end=dict(start,event='end',outcome='response',unix=time.time(),elapsed_seconds=time.monotonic()-began,
        status_code=status,response_path=str(raw_path),response_sha256=hashlib.sha256(raw).hexdigest(),
        usage=parsed['usage'],final_finish_reason=parsed['final_finish_reason'])
    _append(output/'requests.jsonl',end)
    return end


def _runtime_completion(plan, plan_sha256, formal_marker_path):
    _save_once(Path(plan['config']['runtime_dir'])/plan['config']['completion_marker'],
        dict(experiment='T039_HEADROOM',plan_sha256=plan_sha256,
             formal_completion_sha256=sha(formal_marker_path)))


def execute(plan_path, split):
    """Only actual HTTP entry point; requires an externally frozen owned service."""
    _need(split in EXPECTED,'Unknown reader split')
    plan,ph,manifest=load_plan(plan_path,verify_payloads=False)
    output=Path(plan['reader']['output_dir']).resolve(); fh=sha(runtime.freeze_path(plan_path))
    abort=threading.Event()
    previous={sig:signal.signal(sig,lambda *_:abort.set()) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
        with _reader_lock(output):
            checked_journal(output,ph,manifest)
            marker_path=output/('smoke_complete.json' if split=='interface' else 'formal_complete.json')
            if marker_path.exists():
                marker=verify_completion(output,split,ph,manifest)
                if split=='formal':
                    _runtime_completion(plan,ph,marker_path)
                return marker
            if split=='formal':
                formal_preconditions(output,ph,manifest)
            _owned_service(plan_path,plan,ph,fh,abort=abort)
            import httpx
            with httpx.Client(trust_env=False,follow_redirects=False,transport=httpx.HTTPTransport(retries=0)) as client:
                while True:
                    rows=_settled_rows(output,split,ph,manifest)
                    pending=[j for j in manifest['logical_requests'] if j['split']==split and j['job_id'] not in rows]
                    if not pending:
                        break
                    starts,ends=checked_journal(output,ph,manifest)
                    split_count=sum(s['split']==split for s in starts.values())
                    _need(split_count < CAPS[split], 'Reader physical hard cap reached; retain incomplete interface/outcomes')
                    job=pending[0]; attempt=1+sum(s['physical_request_id']==job['physical_request_id'] for s in starts.values())
                    _need(split=='interface' or attempt==1,'Formal physical payload may only be attempted once')
                    if split=='interface' and attempt>1:
                        _need(sum(s['split']=='interface' and s['attempt']>1 for s in starts.values()) < 2,
                              'The two total settled technical smoke retries are exhausted')
                    timeout,sid=_owned_service(plan_path,plan,ph,fh,abort=abort)
                    _wire(output,job,split,attempt,ph,manifest,client,plan['config']['endpoint'],timeout,sid,abort=abort)
                    if abort.is_set():
                        raise RuntimeError('Reader stopped after settling its reserved response')
            marker=_stage_projection(output,split,ph,manifest)
            if split=='interface':
                _need(marker['normal_logical_completions']==4,'Smoke requires4 normal formats')
            _save_once(marker_path,marker)
            if split=='formal':
                _runtime_completion(plan,ph,marker_path)
            return marker
    finally:
        for sig,handler in previous.items():
            signal.signal(sig,handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','smoke','formal'])
    parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    if args.action=='check':
        plan,ph,manifest=load_plan(args.plan)
        rows=collect_results(plan['reader']['output_dir'],ph,manifest)
        result=dict(experiment='T039_HEADROOM',reader_plan_sha256=ph,
            prepared_manifest_sha256=_manifest_hash(manifest),logical_outcomes=len(rows),
            formal_logical_requests=144,interface_logical_requests=4,
            source_swap_opportunities=manifest['source_swap_opportunities'],api_calls=0,gpu_queries=0)
    else:
        result=execute(args.plan,'interface' if args.action=='smoke' else 'formal')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
