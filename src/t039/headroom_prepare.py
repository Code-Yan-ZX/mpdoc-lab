"""Pure CPU adapters for a possible later reader-headroom diagnostic.

This module does not start or authorize a study. It has no CLI, file access,
HTTP, service, model, tokenizer-loading, retrieval or rendering entry point.
Callers supply already frozen selections, source-certified complete support
sets, original page bytes and a local token-counting function. No annotation or
answer is used to create an oracle. The certification receipt is a required
external trust boundary: checking its shape is not source certification.

Returned material contains private questions/labels/images and belongs on the
artifact side. A later protocol must bind the cohort, mappings, receipts,
original renders, tokenizer and these helpers before any inference. These
preparation helpers do not establish QA accuracy or training/algorithm value.
"""
from __future__ import annotations

import base64
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import re
import struct
from typing import Callable, Mapping

from src.t035.runner import FINAL_INSTRUCTION


ARMS = ('B', 'R', 'O')
SERIALIZER = 'native-scalar-or-flat-list-to-judge-text-v1'
SELECTION_RULE = 'frozen_selection_rank_then_sample_id_first_48_distinct_physical_pdf'
_SHA = re.compile(r'[0-9a-f]{64}')
_LABEL_KEYS = frozenset(('answer', 'answer_sha256', 'evidence_pages',
                         'evidence_pages_1based', 'prediction', 'correctness'))


def canonical_bytes(value):
    """Finite native JSON; hashes distinguish 0, 0.0, "0" and false."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf8')


def value_sha256(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _sha(value, name):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f'{name} must be a lowercase SHA256')
    return value


def _identity(case):
    if not isinstance(case, dict):
        raise ValueError('Case must be a dictionary')
    for key in ('sample_id', 'doc_id', 'question'):
        if not isinstance(case.get(key), str) or not case[key].strip():
            raise ValueError(f'Missing case {key}')
    _sha(case.get('pdf_sha256'), 'pdf_sha256')
    _sha(case.get('question_sha256'), 'question_sha256')
    if value_sha256(case['question']) != case['question_sha256']:
        raise ValueError('Question differs from its native JSON SHA256')
    if type(case.get('total_pages')) is not int or case['total_pages'] < 1:
        raise ValueError('Case needs a positive physical page count')


def _bound_record(record, case, name):
    if not isinstance(record, dict) or any(record.get(k) != case[k] for k in
            ('sample_id', 'pdf_sha256', 'question_sha256')):
        raise ValueError(f'{name} differs from case physical/question identity')


def _pages(value, total, *, maximum=None, name='pages'):
    if (not isinstance(value, list) or not value or
            any(type(p) is not int or not 1 <= p <= total for p in value) or
            len(set(value)) != len(value) or
            maximum is not None and len(value) > maximum):
        raise ValueError(f'{name} must be distinct, nonempty physical page IDs within budget')
    return list(value)


def select_cases(cohort, *, limit=48):
    """Choose from the original frozen cohort before looking at labels/oracles.

    All cohort entries stay in the input receipt; no case is replaced because a
    later label, baseline, image, budget or oracle is unavailable. Fewer than48
    distinct physical PDFs raises an explicit preparation failure.
    """
    if limit != 48 or not isinstance(cohort, list) or not 1 <= len(cohort) <= 80:
        raise ValueError('Preparation expects the frozen <=80 cohort and exactly48 target PDFs')
    seen = set()
    for case in cohort:
        _identity(case)
        if case['sample_id'] in seen:
            raise ValueError('Duplicate cohort sample identity')
        seen.add(case['sample_id'])
        _sha(case.get('selection_rank'), 'selection_rank')
        if _LABEL_KEYS.intersection(case):
            raise ValueError('Selection received labels or predictions')
    counts = Counter(c['pdf_sha256'] for c in cohort)
    if len(counts) < 40 or max(counts.values()) > 2:
        raise ValueError('Input differs from the frozen >=40PDF/max2-per-PDF cohort contract')
    ordered = sorted(cohort, key=lambda c: (c['selection_rank'], c['sample_id']))
    selected, used, duplicate_skips = [], set(), []
    for case in ordered:
        if case['pdf_sha256'] in used:
            duplicate_skips.append(case['sample_id'])
        else:
            used.add(case['pdf_sha256'])
            if len(selected) < limit:
                selected.append(deepcopy(case))
    if len(selected) != limit:
        raise ValueError('Fewer than48 distinct frozen physical PDFs; no replacement cohort')
    return dict(cases=selected, audit=dict(rule=SELECTION_RULE,
        cohort_sha256=value_sha256(cohort), cohort_questions=len(cohort),
        cohort_physical_pdfs=len(counts), selected_questions=len(selected),
        selected_physical_pdfs=len({c['pdf_sha256'] for c in selected}),
        selected_sample_ids=[c['sample_id'] for c in selected],
        duplicate_pdf_sample_ids_skipped=duplicate_skips,
        selected_identity_sha256=value_sha256([{k: c[k] for k in
            ('sample_id', 'pdf_sha256', 'question_sha256', 'selection_rank')} for c in selected])))


def serialize_judge_answer(answer):
    """Serialize supported native GT without the old evaluator's falsey-0 bug.

    Strings retain exact content. Numeric scalars use finite JSON. Nonempty flat
    lists retain every scalar, order, spelling/type and duplicate via JSON; no
    component is selected as an easier target. Empty/complex/unknown GT fails,
    retaining the original sample in the diagnostic denominator externally.
    """
    def scalar(value):
        if type(value) is str:
            if not value.strip():
                raise ValueError('Blank native GT is not a supported judge target')
        elif type(value) is int:
            pass
        elif type(value) is float:
            if not math.isfinite(value):
                raise ValueError('Nonfinite native GT is not a supported judge target')
        else:
            raise ValueError('Native GT requires str/int/finite float or a flat scalar list')

    if type(answer) is list:
        if not answer:
            raise ValueError('Empty native GT list is not a supported judge target')
        for member in answer:
            scalar(member)
    else:
        scalar(answer)
    return answer if type(answer) is str else canonical_bytes(answer).decode('utf8')


def adapt_native_label(case, label):
    """Keep the entire original label and expose a distinct audited judge row.

    Official physical evidence IDs are passed through exactly, with no +1 or
    substitution by selected/oracle pages. This function never invokes or edits
    the standing evaluator. Native annotation validity is a separate concern.
    """
    _identity(case)
    _bound_record(label, case, 'Native label')
    if 'question_id' in case and label.get('question_id') != case['question_id']:
        raise ValueError('Native label official question identity differs')
    if 'answer' not in label or 'evidence_pages_1based' not in label:
        raise ValueError('Native answer and original annotation must both be preserved')
    answer = label['answer']
    native_sha = value_sha256(answer)
    if label.get('answer_sha256') != native_sha:
        raise ValueError('Native answer differs from its type-sensitive SHA256')
    text = serialize_judge_answer(answer)
    return dict(native_label=deepcopy(label), native_label_sha256=value_sha256(label),
        native_answer=deepcopy(answer), native_answer_sha256=native_sha,
        native_answer_type=type(answer).__name__, serializer=SERIALIZER,
        judge_answer_text=text, judge_answer_text_sha256=value_sha256(text),
        judge_ground_truth_row=dict(doc_id=case['doc_id'], question=case['question'],
            evidence_pages=deepcopy(label['evidence_pages_1based']), answer=text))


@dataclass(frozen=True)
class ReaderBudget:
    """Conservative existing reader ceilings; not a next-stage protocol freeze."""
    page_budget: int = 8
    max_visual_tokens: int = 65536
    final_text_token_cap: int = 20000
    context_tokens: int = 131072
    final_max_tokens: int = 8192

    def __post_init__(self):
        ceilings = dict(page_budget=8, max_visual_tokens=65536,
            final_text_token_cap=20000, context_tokens=131072, final_max_tokens=8192)
        for key, ceiling in ceilings.items():
            value = getattr(self, key)
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError(f'{key} exceeds the existing conservative ceiling')
        if self.final_max_tokens != 8192:
            raise ValueError('The unchanged reader output ceiling is8192')


def check_request_budget(payload, images, token_counter: Callable, *, config=ReaderBudget()):
    """Count with a caller-supplied local frozen chat-template tokenizer.

    ``token_counter(payload)`` returns the tokenized chat-template length with
    one image placeholder per image, like T037 request_budget. It must not load
    a model or call an API. Visual counts are supplied processor measurements;
    this helper never invents a zero count when one is missing.
    """
    if not callable(token_counter):
        raise ValueError('An explicit local token counter is required')
    if not isinstance(images, list) or not images:
        raise ValueError('Budget requires complete image measurements')
    parts = [part for message in payload['messages'] for part in message['content']]
    image_count = sum(part.get('type') == 'image_url' for part in parts)
    if image_count != len(images) or image_count > config.page_budget:
        raise ValueError('Image count differs from supplied measurements or exceeds page budget')
    if any(type(im.get('visual_tokens')) is not int or im['visual_tokens'] <= 0 for im in images):
        raise ValueError('Every image needs a positive measured visual-token count')
    visual_tokens = sum(im['visual_tokens'] for im in images)
    text_tokens = token_counter(deepcopy(payload))
    if type(text_tokens) is not int or text_tokens < image_count:
        raise ValueError('Token counter must include every image placeholder')
    input_tokens = text_tokens + visual_tokens - image_count
    if (payload.get('max_tokens') != config.final_max_tokens or
            text_tokens > config.final_text_token_cap or
            visual_tokens > config.max_visual_tokens or
            input_tokens + config.final_max_tokens > config.context_tokens):
        raise ValueError('Request exceeds the common text/visual/output/context budget')
    return dict(text_tokens=text_tokens, image_count=image_count,
        visual_tokens=visual_tokens, input_tokens=input_tokens,
        output_token_ceiling=config.final_max_tokens)


def _image(image, page, case):
    if (not isinstance(image, dict) or image.get('page') != page or
            image.get('pdf_sha256') != case['pdf_sha256'] or
            image.get('dpi') != 150 or image.get('whole_page') is not True or
            image.get('bbox_normalized') is not None or
            any(type(image.get(k)) is not int or image[k] < 1 for k in
                ('width', 'height', 'visual_tokens'))):
        raise ValueError('Require a bound complete original150dpi page with measured tokens')
    png = image.get('png_bytes')
    if (type(png) is not bytes or len(png) < 33 or
            png[:8] != b'\x89PNG\r\n\x1a\n' or png[8:16] != b'\x00\x00\x00\rIHDR'):
        raise ValueError('Original image bytes must have a PNG IHDR')
    if struct.unpack('>II', png[16:24]) != (image['width'], image['height']):
        raise ValueError('Image header dimensions differ from the frozen measurement')
    if hashlib.sha256(png).hexdigest() != _sha(image.get('sha256'), 'image sha256'):
        raise ValueError('Original page bytes differ from their SHA256')
    # These mechanical checks cannot prove that pixels depict the declared PDF
    # page. The independently verified original-render manifest must do that.
    return {k: image[k] for k in ('page', 'pdf_sha256', 'dpi', 'whole_page',
                                  'width', 'height', 'visual_tokens', 'sha256')}


def _reader_payload(case, pages, images, seed, config):
    public = dict(question=case['question'], doc_id=case['doc_id'],
        physical_pages=pages, navigation_overview='')
    instruction = FINAL_INSTRUCTION + '\nINPUT:\n' + canonical_bytes(public).decode('utf8')
    instruction += '\nLOCAL_DOCUMENT_TEXT:\n'
    content = [dict(type='text', text=instruction)]
    for page in pages:
        image = images[page]
        content.append(dict(type='text', text=f"Physical PDF page {page}; image size ({image['width']}, {image['height']})."))
        content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,' +
            base64.b64encode(image['png_bytes']).decode('ascii'), detail='high')))
    # Exact T035 request convention, including decode parameters. Arm names,
    # source certificates, native labels and official question IDs never enter.
    return dict(model='docmemo-model', messages=[dict(role='user', content=content)],
        max_tokens=config.final_max_tokens, temperature=.1, top_p=.001, seed=seed,
        chat_template_kwargs=dict(enable_thinking=False))


def build_arm_requests(case, frozen_selection, certified_oracle, images, *,
                       baseline_seed, paired_seed, token_counter,
                       config=ReaderBudget()):
    """Prepare B, same-pages reread R, and source-certified-support oracle O.

    The supplied baseline is an already frozen ranked selection, not a scorer
    implemented here. O includes the externally certified complete support set
    then fills to B's actual page count in baseline rank order. All three reader
    orders are ascending physical page IDs. Oversize/missing/unverified oracle
    input fails rather than truncating or substituting official annotations.
    Seeds are explicit future-protocol inputs; R/O must share one seed and B's
    seed must differ to make R a genuine same-page reread control.
    """
    _identity(case)
    if any(type(s) is not int or not 0 <= s < 2**32 for s in (baseline_seed, paired_seed)):
        raise ValueError('Both predeclared seeds must be unsigned32-bit integers')
    if baseline_seed == paired_seed:
        raise ValueError('R must reread the same pages with a different seed from B')
    _bound_record(frozen_selection, case, 'Frozen baseline selection')
    _sha(frozen_selection.get('selection_receipt_sha256'), 'selection receipt')
    ranked = _pages(frozen_selection.get('ranked_pages'), case['total_pages'],
        maximum=config.page_budget, name='Frozen baseline ranked_pages')
    _bound_record(certified_oracle, case, 'Certified oracle')
    _sha(certified_oracle.get('certification_receipt_sha256'), 'source certification receipt')
    reviewers = certified_oracle.get('reviewer_ids')
    if (certified_oracle.get('certification_level') != 'complete_support_set' or
            not isinstance(reviewers, list) or len(reviewers) != 2 or
            any(not isinstance(r, str) or not r.strip() for r in reviewers) or
            len(set(reviewers)) != 2):
        raise ValueError('Oracle requires an external complete-support certificate by two reviewers')
    support = _pages(certified_oracle.get('support_pages'), case['total_pages'],
        maximum=len(ranked), name='Certified complete oracle support_pages')
    oracle_pages = list(support)
    for page in ranked:
        if len(oracle_pages) == len(ranked):
            break
        if page not in oracle_pages:
            oracle_pages.append(page)
    page_sets = dict(B=sorted(ranked), R=sorted(ranked), O=sorted(oracle_pages))
    if not isinstance(images, Mapping):
        raise ValueError('Complete original page bytes must be supplied explicitly')
    needed = sorted(set().union(*map(set, page_sets.values())))
    if any(p not in images for p in needed):
        raise ValueError('A selected original page is unavailable; do not replace the case')
    measurements = {p: _image(images[p], p, case) for p in needed}
    requests = []
    for arm in ARMS:
        pages = page_sets[arm]
        seed = baseline_seed if arm == 'B' else paired_seed
        payload = _reader_payload(case, pages, images, seed, config)
        budget = check_request_budget(payload, [measurements[p] for p in pages],
            token_counter, config=config)
        requests.append(dict(job_id=f"{case['sample_id']}:{arm}", sample_id=case['sample_id'],
            arm=arm, pages=pages, seed=seed, payload=payload,
            request_sha256=value_sha256(payload), budget=budget,
            image_measurements=[deepcopy(measurements[p]) for p in pages]))
    return dict(logical_requests=requests, audit=dict(
        baseline_selection_sha256=value_sha256(frozen_selection),
        oracle_mapping_sha256=value_sha256(certified_oracle),
        selection_receipt_sha256=frozen_selection['selection_receipt_sha256'],
        certification_receipt_sha256=certified_oracle['certification_receipt_sha256'],
        baseline_ranked_pages=ranked, certified_support_pages=support,
        reader_page_order='ascending_physical_page_id', page_count=len(ranked),
        navigation_overview='', local_document_text='',
        final_instruction_sha256=hashlib.sha256(FINAL_INSTRUCTION.encode('utf8')).hexdigest()))


def build_neutral_requests(case, frozen_selection, unresolved_source, images, *,
                          baseline_seed, paired_seed, token_counter,
                          config=ReaderBudget()):
    """Keep an uncertified case in all arms without inventing an oracle.

    O is exactly the R request. The unresolved source receipt is retained only
    in audit metadata; it cannot enter reader content or be called a support
    certificate. Callers must also reuse R's physical response and judge result.
    """
    _identity(case)
    _bound_record(unresolved_source, case, 'Unresolved source record')
    if (unresolved_source.get('status') != 'UNRESOLVED_NEUTRAL_CONTROL' or
            not isinstance(unresolved_source.get('reason'), str) or
            not unresolved_source['reason'].strip()):
        raise ValueError('Neutral control requires an explicit unresolved-source reason')
    _sha(unresolved_source.get('source_review_receipt_sha256'), 'source review receipt')
    if (any(type(s) is not int or not 0 <= s < 2**32 for s in (baseline_seed, paired_seed))
            or baseline_seed == paired_seed):
        raise ValueError('Neutral control requires distinct unsigned32-bit B/R seeds')
    _bound_record(frozen_selection, case, 'Frozen baseline selection')
    _sha(frozen_selection.get('selection_receipt_sha256'), 'selection receipt')
    ranked = _pages(frozen_selection.get('ranked_pages'), case['total_pages'],
                    maximum=config.page_budget, name='Frozen baseline ranked_pages')
    pages = sorted(ranked)
    if not isinstance(images, Mapping) or any(p not in images for p in pages):
        raise ValueError('A baseline original page is unavailable; do not replace the case')
    measurements = [_image(images[p], p, case) for p in pages]
    requests = []
    for arm in ARMS:
        seed = baseline_seed if arm == 'B' else paired_seed
        payload = _reader_payload(case, pages, images, seed, config)
        budget = check_request_budget(payload, measurements, token_counter, config=config)
        requests.append(dict(job_id=f"{case['sample_id']}:{arm}", sample_id=case['sample_id'],
            arm=arm, pages=list(pages), seed=seed, payload=payload,
            request_sha256=value_sha256(payload), budget=budget,
            image_measurements=deepcopy(measurements)))
    assert requests[1]['request_sha256'] == requests[2]['request_sha256']
    return dict(logical_requests=requests, audit=dict(
        status='UNRESOLVED_NEUTRAL_CONTROL', certified_support_pages=None,
        baseline_selection_sha256=value_sha256(frozen_selection),
        unresolved_source_sha256=value_sha256(unresolved_source),
        source_review_receipt_sha256=unresolved_source['source_review_receipt_sha256'],
        selection_receipt_sha256=frozen_selection['selection_receipt_sha256'],
        baseline_ranked_pages=ranked, reader_page_order='ascending_physical_page_id',
        page_count=len(ranked), oracle_alias='R', navigation_overview='', local_document_text='',
        final_instruction_sha256=hashlib.sha256(FINAL_INSTRUCTION.encode('utf8')).hexdigest()))


def deduplicate_requests(logical_requests):
    """Map logical arms to exact full canonical-payload physical requests.

    Seeds, instruction text, model/decode options, image bytes and page labels
    are all part of the key. Same page sets alone never permit sharing. This
    prepares a mapping only; it never generates a response or reserves a call.
    """
    physical, mapping, seen_jobs = {}, [], set()
    for job in logical_requests:
        if (not isinstance(job, dict) or not isinstance(job.get('job_id'), str) or
                not job['job_id'] or job['job_id'] in seen_jobs or
                job.get('arm') not in ARMS or not isinstance(job.get('sample_id'), str) or
                not isinstance(job.get('payload'), dict)):
            raise ValueError('Duplicate or invalid logical request identity')
        seen_jobs.add(job['job_id'])
        body = canonical_bytes(job['payload'])
        request_sha = hashlib.sha256(body).hexdigest()
        if job.get('request_sha256') != request_sha or job.get('seed') != job['payload'].get('seed'):
            raise ValueError('Logical request differs from its full payload SHA256/seed')
        if request_sha in physical:
            if canonical_bytes(physical[request_sha]['payload']) != body:
                raise ValueError('Hash collision between different physical payload bytes')
        else:
            physical[request_sha] = dict(physical_request_id=request_sha,
                request_sha256=request_sha, payload=deepcopy(job['payload']), logical_job_ids=[])
        physical[request_sha]['logical_job_ids'].append(job['job_id'])
        mapping.append(dict(job_id=job['job_id'], sample_id=job['sample_id'], arm=job['arm'],
            physical_request_id=request_sha, request_sha256=request_sha))
    return dict(logical_request_count=len(mapping), physical_request_count=len(physical),
        physical_requests=list(physical.values()), logical_to_physical=mapping)
