"""CPU preparation of both actual T047 payloads and isolated private proofs.

--check only checks completed reference identities. --freeze is an explicit
later action: it builds every target request before binding immutable plans.
No path in this module constructs an API client or controls a model service.
"""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import gzip
import io
import json
import logging
from pathlib import Path
import time
from types import SimpleNamespace

from src.t047.common import (ROOT, ART, OUT, ARMS, REFERENCE_ARMS, EXPECTED,
    COST_FIELDS, PUBLIC_REFERENCE_FIELDS, FINAL_EXTRACTION_FIELDS, digest, encoded,
    sha, rows, immutable, immutable_bytes, wire, read_wire, process_identity,
    require_server_identity, usage_cost)
from src.t047.prompts import prompt_text

T045_ART = Path('/home/yzx/doct/artifacts/T045')
T045_OUT = ROOT / 'research/results/T045'
T046_ART = Path('/home/yzx/doct/artifacts/T046')
T046_OUT = ROOT / 'research/results/T046'
RECOVERY_ART = Path('/home/yzx/doct/artifacts/T048')
EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
ORIGINAL_DEADLINE = 1793310344
SEED_BASE = 20261028047
OVERVIEW_LIMIT = 4000


def require(value, message):
    if not value:
        raise ValueError(message)


def evaluator_functions():
    path = ROOT / 'evaluation/evaluate_responses.py'
    require(sha(path) == EVALUATOR_SHA, 'Standing evaluator changed')
    names = {'normalize_pages', 'get_item_doc_question', 'get_item_evidence_pages',
             'resolve_ground_truth_row', 'evaluate_response', 'extract_answer_from_original', 'process_item'}
    selected = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in selected} == names, 'Evaluator function set changed')
    ns = dict(ast=ast, json=json, logger=logging.getLogger('t047.prepare'))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def bind_pdf_sources(case, original_freeze, *, documents_dir=None):
    """Bind exactly this original canonical path, rejecting same-byte aliases."""
    directory = Path(documents_dir) if documents_dir is not None else ROOT / 'data/MMLongBench/documents'
    doc_id = case['input']['doc_id']
    require(Path(doc_id).name == doc_id, 'Original PDF doc_id must be a direct filename')
    canonical = Path(case['pdf_path'])
    alias = directory / doc_id
    require(canonical.is_absolute() and canonical.resolve(strict=True) == canonical, 'Original PDF path is not canonical')
    require(alias.resolve(strict=True) == canonical, 'QA alias resolves outside this original PDF')
    expected = original_freeze['resources'].get(str(canonical))
    require(expected == case['pdf_sha256'], 'Original canonical PDF resource binding differs')
    require(sha(canonical) == expected and sha(alias) == expected, 'Original PDF bytes changed')
    require(alias.resolve(strict=True) == canonical, 'PDF alias changed during verification')
    return ({str(canonical): expected, str(alias): expected},
        dict(sample_id=case['sample_id'], alias_path=str(alias), canonical_path=str(canonical),
             resolved_path=str(canonical), pdf_sha256=expected,
             reference_resource_key=str(canonical), reference_resource_sha256=expected))


def public_reference_generation(result):
    """Explicit projection excludes labels, groups, GT fingerprints, and traces."""
    projected = {key: deepcopy(result[key]) for key in PUBLIC_REFERENCE_FIELDS if key in result}
    if isinstance(projected.get('final_extraction'), dict):
        projected['final_extraction'] = {key: deepcopy(projected['final_extraction'][key])
            for key in FINAL_EXTRACTION_FIELDS if key in projected['final_extraction']}
    return dict(projection_sha256=digest(projected), generation=projected)


def candidate_projection(sample_id, references):
    """Only sample identity chooses X/Y; scores and truth are not arguments."""
    require(set(references) == set(REFERENCE_ARMS), 'Both fixed source candidates are required')
    order = list(REFERENCE_ARMS)
    if hashlib.sha256(sample_id.encode()).digest()[0] & 1:
        order.reverse()
    candidates = []
    for label, arm in zip(('X', 'Y'), order):
        result = references[arm]
        require(result['execution_status'] in ('success', 'failed'), 'Unknown source outcome')
        available = result['execution_status'] == 'success'
        candidates.append(dict(label=label, status='available' if available else 'unavailable',
                               answer=result['predicted_answer'] if available else ''))
    return candidates, dict(zip(('X', 'Y'), order))


def union_pages(references):
    pages = sorted({page for result in references.values() for page in result['pages_for_qa']})
    require(all(type(page) is int and page >= 1 for page in pages), 'Invalid source physical page')
    require(len(pages) <= 30, 'Source page union exceeds the prespecified 30-page maximum')
    return pages


def image_parts(payload, pages):
    require(len(payload.get('messages', [])) == 1 and payload['messages'][0].get('role') == 'user', 'Reference QA message shape')
    content = payload['messages'][0]['content']
    require(isinstance(content, list), 'Reference QA content must be multimodal blocks')
    images = [part for part in content if part.get('type') == 'image_url']
    require(len(images) == len(pages), 'Reference physical page/image count mismatch')
    result = {}
    for page, part in zip(pages, images):
        url = part['image_url']['url']
        require(url.startswith('data:image/png;base64,') and part['image_url'].get('detail') == 'high', 'Reference must use high-detail PNG')
        body = base64.b64decode(url.split(',', 1)[1], validate=True)
        require(page not in result, 'Duplicate reference physical page')
        result[page] = body
    return result


def verify_original_qa_content(public, pages, overview, actual_content, *, requested_pages=None):
    """Rebuild each original reader in its own original rendering page order.

    MuPDF can retain different decoded image representations after prior pages
    in the same PDF handle. The sorted cross-reader union is not the original
    reader sequence and cannot replace that reconstruction.
    """
    from src.t029.bridge import build_qa
    require(set(public) == {'doc_id', 'question'}, 'Private input reached original QA reconstruction')
    requested = list(pages if requested_pages is None else requested_pages)
    rebuilt = build_qa(public, requested, overview, 'c0n0o0q0', {})
    require(rebuilt['pages'] == pages, 'Original QA reconstruction changed its physical page sequence')
    require(encoded(rebuilt['content']) == encoded(actual_content),
            'Original QA content/images differ from the actual wire under its original page sequence')
    return dict(requested_pages=requested, pages=list(pages), content_sha256=digest(rebuilt['content']), image_sha256=rebuilt['image_sha256'])


def cache_actual_png(pdf_sha256, page, body, *, artifact_root=ART):
    """Retain exact original variants; never equate PDF/page with PNG identity."""
    require(type(page) is int and page >= 1 and body.startswith(b'\x89PNG\r\n\x1a\n'), 'Invalid original PNG page artifact')
    image_sha256 = hashlib.sha256(body).hexdigest()
    path = Path(artifact_root) / 'pages' / pdf_sha256 / f'{page}.{image_sha256}.png'
    immutable_bytes(path, body)
    require(sha(path) == image_sha256, 'Original PNG variant cache bytes changed')
    return path


def build_payload(public, arm, image_by_page):
    """Only public projections and already verified PNG bytes enter generation."""
    allowed = {'sample_id', 'split', 'doc_id', 'question', 'pdf_sha256', 'input_sha256', 'seed',
               'selected_reader_pages', 'candidates', 'overview'}
    require(set(public) <= allowed and {'question', 'seed', 'selected_reader_pages', 'candidates', 'overview'} <= set(public),
            'Private or unknown fields reached target payload builder')
    require(len(public['overview']) <= OVERVIEW_LIMIT, 'Generated overview exceeds fixed character bound')
    require([c['label'] for c in public['candidates']] == ['X', 'Y'] and
            all(set(c) == {'label', 'status', 'answer'} and c['status'] in ('available', 'unavailable')
                and isinstance(c['answer'], str) and (c['status'] != 'unavailable' or c['answer'] == '')
                for c in public['candidates']), 'Candidate projection contains private or invalid fields')
    pages = public['selected_reader_pages']
    require(pages == sorted(set(pages)) and len(pages) <= 30 and set(image_by_page) == set(pages), 'Target image page selection drift')
    content = [dict(type='text', text=prompt_text(arm, public))]
    for page in pages:
        content.append(dict(type='text', text=f'Physical PDF page {page}'))
        content.append(dict(type='image_url', image_url=dict(
            url='data:image/png;base64,' + base64.b64encode(image_by_page[page]).decode(), detail='high')))
    return dict(messages=[dict(role='user', content=content)], temperature=.1, top_p=.001,
        repetition_penalty=1.05, model='docmemo-model', max_tokens=16384, seed=public['seed'],
        stream=False, n=1, chat_template_kwargs={'enable_thinking': False})


def readiness(cases, generations, judgments, plan_hashes):
    expected = {c['sample_id']: c for c in cases}
    require(len(expected) == len(cases) == 166 and dict(Counter(c['split'] for c in cases)) == EXPECTED, 'Original cohort must be 6+160 unique cases')
    gs, js, missing = {}, {}, {}
    for arm in REFERENCE_ARMS:
        gg, jj = {}, {}
        for row in generations[arm]:
            require(row['sample_id'] not in gg and row['sample_id'] in expected and row['arm'] == arm, 'Duplicate/foreign reference generation')
            gg[row['sample_id']] = row
        for row in judgments[arm]:
            require(row['sample_id'] not in jj and row['sample_id'] in expected and row['arm'] == arm, 'Duplicate/foreign reference judgment')
            jj[row['sample_id']] = row
        unsettled = []
        for sid in gg.keys() & jj.keys():
            case, result, label = expected[sid], gg[sid], jj[sid]
            require(result['plan_sha256'] == plan_hashes[arm] and result['split'] == case['split']
                and result['pdf_sha256'] == case['pdf_sha256'] and result['input_sha256'] == digest(case['input'])
                and result['calls'] == (2 if arm == 'A_sd' else 1), 'Reference generation identity/call count differs')
            if label.get('unresolved_judge') is not False:
                unsettled.append(sid)
                continue
            fixed = dict(arm=arm, plan_sha256=plan_hashes[arm], split=case['split'], pdf_sha256=case['pdf_sha256'],
                evaluator_sha256=EVALUATOR_SHA, judge_model='gpt-6-luna', judge_max_tokens=512,
                judge_temperature=0, add_notanswerable=True, predicted_answer=result['predicted_answer'],
                generation_fingerprint=digest(dict(result=result, input=case['input'], pdf_sha256=case['pdf_sha256'])))
            require(all(label.get(k) == v for k, v in fixed.items()) and type(label.get('score')) is int
                    and label['score'] in (0, 1) and label.get('execution_failure') is (result['execution_status'] == 'failed'),
                    'Invalid reference judgment binding: ' + sid)
        missing[arm] = dict(generations=sorted(expected.keys() - gg.keys()), labels=sorted(expected.keys() - jj.keys()),
                            unresolved_labels=sorted(unsettled))
        gs[arm], js[arm] = gg, jj
    ready = not any(any(value for value in item.values()) for item in missing.values())
    return dict(status='READY_FOR_CPU_FREEZE' if ready else 'NOT_READY', required=EXPECTED,
        generation_counts={arm: len(gs[arm]) for arm in REFERENCE_ARMS},
        settled_label_counts={arm: len(js[arm]) - len(missing[arm]['unresolved_labels']) for arm in REFERENCE_ARMS},
        missing=missing, model_api_calls=0, judge_api_calls=0), gs, js


def index_events(events):
    starts, ends = {}, {}
    for event in events:
        require(event['event'] in ('start', 'end'), 'Unknown source journal event')
        target = starts if event['event'] == 'start' else ends
        require(event['request_id'] not in target, 'Duplicate source physical event')
        target[event['request_id']] = event
    return starts, ends


def read_receipt(spec):
    """Read source wire bytes, including the T046 judge's raw response.bin.

    Generation payloads remain canonical gzip. Judge server response bytes are
    preserved as received, so JSON whitespace/key order need not be canonical.
    """
    path = Path(spec['path'])
    require(sha(path) == spec['sha256'], 'Reference receipt bytes changed')
    body = path.read_bytes()
    data = gzip.decompress(body) if body.startswith(b'\x1f\x8b') else body
    if spec.get('decoded_sha256'):
        require(hashlib.sha256(data).hexdigest() == spec['decoded_sha256'], 'Reference decoded receipt hash changed')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate reference JSON key')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Nonfinite reference JSON: ' + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def cost_from_events(events):
    values = []
    for start, end, body in events:
        values.append(dict(calls=1, **usage_cost(body.get('usage')), image_exposures=start['image_count'] * start['n'],
            model_http_seconds=end['seconds'], length_choices=sum(c.get('finish_reason') == 'length' for c in body.get('choices', [])),
            request_ids=[start['request_id']], requested_candidates=start['n'], generated_candidates=len(body.get('choices', [])),
            image_blocks_sent=start['image_count']))
    return sum_cost(values)


def sum_cost(values):
    return {key: ([rid for value in values for rid in value[key]] if key == 'request_ids' else
                  sum(value[key] for value in values)) for key in COST_FIELDS}


def reference_wires(case, result, starts, ends):
    from src.t021_revision.response import extract_final
    pairs = []
    for rid in result['request_ids']:
        require(rid in starts and rid in ends, 'Reference call lacks a settled physical receipt')
        start, end = starts[rid], ends[rid]
        require(end['outcome'] == 'received' and end['status_code'] == 200 and start['n'] == 1,
                'Reference inference is not a known single-candidate HTTP200 outcome')
        require(start['sample_id'] == case['sample_id'] and start['split'] == case['split'], 'Reference wire identity differs')
        require(all(end.get(k) == value for k, value in start.items() if k not in ('event', 'unix')), 'Reference end changed request identity')
        request, response = read_wire(start['request']), read_wire(end['response'])
        require(digest(request) == start['payload_sha256'] and response.get('usage') == end.get('usage')
                and request.get('model') == 'docmemo-model' and request.get('max_tokens') == 16384
                and request.get('chat_template_kwargs') == {'enable_thinking': False}
                and request.get('seed') == case['seed'], 'Reference actual payload/usage/configuration changed')
        require(isinstance(response.get('choices'), list) and len(response['choices']) == 1, 'Reference completion count differs')
        actual_image_count = sum(part.get('type') == 'image_url'
            for message in request['messages'] if isinstance(message.get('content'), list)
            for part in message['content'])
        require(start['image_count'] == actual_image_count and end.get('choices_count') == 1
                and end.get('finish_reasons') == [response['choices'][0].get('finish_reason')]
                and start.get('seed') == request['seed'], 'Reference image/candidate/finish/seed accounting differs')
        expected_arm = ('A_sd' if result['arm'] == 'A_sd' else
            'C_hybrid' if result.get('generation_source') == 'reference_reuse' else 'C2_zero_bm25_fallback')
        require(start['arm'] == expected_arm, 'Reference call comes from a different source method')
        if expected_arm == result['arm']:
            require(start['plan_sha256'] == result['plan_sha256'], 'Reference generation plan identity drift')
        pairs.append((start, end, response))
    cost = cost_from_events(pairs)
    require(all(result.get(key) == cost[key] for key in COST_FIELDS if key in result), 'Reference attributed cost differs from actual response')
    qa = [(start, end, body) for start, end, body in pairs if start['stage'] == 'qa']
    require(len(qa) == 1, 'Reference must have one actual terminal QA')
    start, end, body = qa[0]
    choice = body['choices'][0]
    final = extract_final(choice['message'].get('content') or '', finish_reason=choice.get('finish_reason'))
    require(result['final_extraction'] == final and result['predicted_answer'] == final['answer']
            and result['final_finish_reason'] == choice.get('finish_reason')
            and result['execution_status'] == ('success' if final['status'] == 'success' else 'failed'), 'Reference extracted final does not match actual reply')
    request = read_wire(start['request'])
    require(request.get('temperature') == .1 and request.get('top_p') == .001 and request.get('repetition_penalty') == 1.05,
            'Reference reader decoding differs')
    return cost, request, pairs


def bind_original_reader_resources(case, old_freeze, source_hashes, absent):
    path = ROOT / 'data/MMLongBench/text_doc' / case['input']['doc_id'].replace('.pdf', '.txt')
    if path.exists():
        expected = old_freeze['resources'].get(str(path), old_freeze['prepared_resources'].get(str(path)))
        require(expected == sha(path), 'Original optional QA text source was not frozen or changed')
        source_hashes[str(path)] = expected
    else:
        require(str(path) in old_freeze['absent_paths'], 'Unexpected missing old QA text source')
        absent.add(str(path))
    template = ROOT / 'prompts/doc_qa_prompt.txt'
    require(old_freeze['sources'].get(str(template)) == sha(template), 'Original QA template source drift')


class ReplayMismatch(BaseException):
    pass


class Replay:
    def __init__(self, mapping, explanation):
        self.mapping, self.explanation, self.calls = mapping, explanation, []
    def create(self, **payload):
        key = digest(payload)
        if key not in self.mapping:
            raise ReplayMismatch('No actual persisted judge payload equals the unchanged evaluator request')
        values = self.mapping[key]
        matching = [value for value in values if value['body']['choices'][0]['message'].get('content', '').strip() == self.explanation]
        if not matching:
            raise ReplayMismatch('No matching actual raw judge response for the exact payload')
        value = matching[0]
        self.calls.append(value)
        body = value['body']
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c['message'].get('content')),
            finish_reason=c.get('finish_reason')) for c in body['choices']])


def judge_mapping(events):
    starts, ends = index_events(events)
    mapping = {}
    for rid, end in ends.items():
        start = starts[rid]
        if not (end.get('success') is True or (end.get('outcome') == 'received' and end.get('status_code') == 200)):
            continue
        payload, body = read_wire(start['request']), read_receipt(end['response'])
        require(digest(payload) == start['payload_sha256'], 'Reference judge actual payload hash drift')
        choices = body.get('choices', [])
        if len(choices) != 1 or choices[0].get('finish_reason') != 'stop':
            continue
        mapping.setdefault(digest(payload), []).append(dict(start=start, end=end, body=body))
    return mapping


def prove_judgment(case, result, label, mapping, functions):
    if result['execution_status'] == 'failed':
        source = label.get('judgment_source')
        valid_overlay = source == 'execution_failure_zero' or (
            result['arm'] == 'C2_zero_bm25_fallback' and result.get('generation_source') == 'reference_reuse'
            and source == 'reference_judgment_reuse'
            and label.get('reference_generation_sha256') == result.get('reference_generation_sha256')
            and isinstance(label.get('reference_generation_sha256'), str))
        require(label['score'] == 0 and label['execution_failure'] is True
                and valid_overlay and label.get('raw_judgment') is None,
                'Known source failure zero overlay differs')
        return None, []
    raw = label.get('raw_judgment')
    if raw is None:
        raw = read_wire(dict(path=label['raw_result_path'], sha256=label['raw_result_sha256']))
    source = case['input']
    require(raw.get('ground_truth') == source['answer'] and raw.get('predicted_answer') == result['predicted_answer']
            and type(raw.get('score')) is int and raw['score'] == label['score'] and not raw.get('error'), 'Source raw judge identity differs')
    key = (source['doc_id'], source['question'])
    exact = {(*key, functions['normalize_pages'](source.get('evidence_pages', []))): source}
    replay = Replay(mapping, raw['explanation'])
    with redirect_stdout(io.StringIO()):
        reproduced = functions['process_item'](dict(input=source, final_answer=result['predicted_answer'],
            processed_response=result['predicted_answer']), replay, 'gpt-6-luna', exact, {key: [source]}, 512, 0, True)
    require(len(replay.calls) == 1 and encoded(reproduced) == encoded(raw), 'Source raw judgment not reproduced by exact actual evaluator request')
    value = json.loads(raw['explanation']).get('binary_correctness')
    require(type(value) in (int, float) and value in (0, 1) and value == raw['score'], 'Source judge label is not strict numeric binary')
    return raw, [replay.calls[0]['start'], replay.calls[0]['end']]


def _write_rows(artifacts, name, path, values):
    immutable_bytes(path, b''.join(encoded(value) + b'\n' for value in values))
    artifacts[name] = dict(path=str(path), sha256=sha(path))


def context_bound(tokenizer, text, original_qa_prompt_tokens):
    require(set(original_qa_prompt_tokens) == set(REFERENCE_ARMS) and
            all(type(value) is int and value > 0 for value in original_qa_prompt_tokens.values()),
            'Conservative context check requires complete actual original QA prompt usage')
    count = len(tokenizer.encode(text, add_special_tokens=False))
    upper = sum(original_qa_prompt_tokens.values()) + count + 16384
    require(upper < 131072, 'Conservative context upper bound exceeds fixed context; do not trim or change the experiment')
    return dict(original_qa_prompt_tokens=original_qa_prompt_tokens, new_text_tokens=count,
        max_output_tokens=16384, conservative_total_upper_bound=upper, context_tokens=131072,
        passed=True, exact_processor_tokenization=False)


def context_preflight():
    """No API, freeze, or writes: inspect actual receipts and local text tokens."""
    old_plan = json.loads((T045_OUT / 'plan.json').read_text())
    cases = rows(old_plan['cases_path'])
    hashes = dict(A_sd=sha(T045_OUT / 'plan.json'), C2_zero_bm25_fallback=sha(T046_OUT / 'plan.json'))
    generations = dict(A_sd=rows(T045_OUT / 'arms/A_sd/results.jsonl'), C2_zero_bm25_fallback=rows(T046_OUT / 'results.jsonl'))
    judgments = dict(A_sd=[j for j in rows(T045_OUT / 'judgments.jsonl') if j['arm'] == 'A_sd'],
                     C2_zero_bm25_fallback=rows(T046_OUT / 'judgments.jsonl'))
    status, gs, _ = readiness(cases, generations, judgments, hashes)
    require(status['status'] == 'READY_FOR_CPU_FREEZE', 'Both fixed references must first settle all 166 cases')
    starts, ends = index_events(rows(T045_OUT / 'generation_requests.jsonl') + rows(T046_OUT / 'generation_requests.jsonl'))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(old_plan['model_path'], local_files_only=True, trust_remote_code=True)
    checks = []
    for case in cases:
        by_arm = {arm: gs[arm][case['sample_id']] for arm in REFERENCE_ARMS}
        candidates, _ = candidate_projection(case['sample_id'], by_arm)
        trace_path = Path(by_arm['A_sd']['trace_path'])
        require(sha(trace_path) == by_arm['A_sd']['trace_sha256'], 'Original A trace changed')
        trace = json.loads(trace_path.read_text())
        nav_rid = next(rid for rid in by_arm['A_sd']['request_ids'] if starts[rid]['stage'] == 'navigation')
        nav = read_wire(ends[nav_rid]['response'])['choices'][0]
        from src.t029.bridge import parse_navigation
        selected, overview = parse_navigation(nav['message'].get('content') or '', 0, nav.get('finish_reason'))
        require(trace['trace']['document_summary'] == overview and trace['trace']['raw_selected_pages'] == selected,
                'Actual generated overview differs from source trace')
        public = dict(question=case['input']['question'], candidates=candidates, overview=overview[:OVERVIEW_LIMIT])
        pages = union_pages(by_arm)
        prompt_tokens = {}
        for arm in REFERENCE_ARMS:
            rid = next(rid for rid in by_arm[arm]['request_ids'] if starts[rid]['stage'] == 'qa')
            end = ends[rid]
            body = read_wire(end['response'])
            require(end.get('usage') == body.get('usage') and end.get('outcome') == 'received'
                    and end.get('status_code') == 200, 'Actual QA usage receipt differs')
            usage = usage_cost(body.get('usage'))
            require(usage['unknown_usage_calls'] == 0, 'Original QA token usage is not completely known')
            prompt_tokens[arm] = usage['prompt_tokens']
        for arm in ARMS:
            text = '\n'.join([prompt_text(arm, public)] + [f'Physical PDF page {page}' for page in pages])
            checks.append(dict(sample_id=case['sample_id'], split=case['split'], arm=arm, union_pages=len(pages),
                               **context_bound(tokenizer, text, prompt_tokens)))
    return dict(status='CPU_CONTEXT_PREFLIGHT_PASS', model_api_calls=0, judge_api_calls=0,
        immutable_freeze_created=False, cases=166, actual_target_prompt_checks=len(checks),
        max_union_pages=max(check['union_pages'] for check in checks),
        max_conservative_total_upper_bound=max(check['conservative_total_upper_bound'] for check in checks),
        context_tokens=131072, checks=checks,
        method='Actual old A QA + C2 QA prompt usage, including duplicated images, plus local tokenizer count of every new text/caption and max16384 output; conservative accounting, not exact processor tokenization')


def reference_judge_preflight():
    """Offline, exact unchanged-evaluator replay of both settled source judges."""
    original_plan = json.loads((T045_OUT / 'plan.json').read_text())
    cases = rows(original_plan['cases_path'])
    hashes = dict(A_sd=sha(T045_OUT / 'plan.json'), C2_zero_bm25_fallback=sha(T046_OUT / 'plan.json'))
    generations = dict(A_sd=rows(T045_OUT / 'arms/A_sd/results.jsonl'), C2_zero_bm25_fallback=rows(T046_OUT / 'results.jsonl'))
    judgments = dict(A_sd=[j for j in rows(T045_OUT / 'judgments.jsonl') if j['arm'] == 'A_sd'],
                     C2_zero_bm25_fallback=rows(T046_OUT / 'judgments.jsonl'))
    status, gs, js = readiness(cases, generations, judgments, hashes)
    require(status['status'] == 'READY_FOR_CPU_FREEZE', 'Reference labels must all be settled')
    mapping = judge_mapping(rows(T045_OUT / 'judge_requests.jsonl'))
    for key, values in judge_mapping(rows(T046_OUT / 'judge_requests.jsonl')).items():
        mapping.setdefault(key, []).extend(values)
    functions = evaluator_functions()
    count, failures, proved_requests = 0, 0, set()
    for case in cases:
        for arm in REFERENCE_ARMS:
            result = gs[arm][case['sample_id']]
            raw, proof = prove_judgment(case, result, js[arm][case['sample_id']], mapping, functions)
            count += 1
            failures += int(raw is None)
            for row in proof:
                if row['event'] == 'start':
                    proved_requests.add(row['request']['path'])
    return dict(status='CPU_REFERENCE_JUDGE_PREFLIGHT_PASS', model_api_calls=0, judge_api_calls=0,
        immutable_freeze_created=False, reference_cases_checked=count, known_execution_failure_overlays=failures,
        distinct_actual_judge_requests_replayed=len(proved_requests),
        no_accuracy_or_method_effect_computed=True, evaluator_sha256=EVALUATOR_SHA)


def prepare(freeze=False):
    if (OUT / 'freeze.json').exists():
        from src.t047.common import load_frozen
        plan, ph, _ = load_frozen()
        return dict(status='ALREADY_FROZEN', plan_sha256=ph, deadline_unix=plan['deadline_unix'], model_api_calls=0, judge_api_calls=0)
    require(not (OUT / 'generation_requests.jsonl').exists() and not (OUT / 'judge_requests.jsonl').exists(), 'Requests exist before freeze')
    old_plan_path, old_freeze_path = T045_OUT / 'plan.json', T045_OUT / 'freeze.json'
    old_plan, old_freeze = json.loads(old_plan_path.read_text()), json.loads(old_freeze_path.read_text())
    require(old_freeze['plan_sha256'] == sha(old_plan_path) and sha(old_plan['cases_path']) == old_plan['cases_sha256'], 'Original frozen cohort changed')
    cases = rows(old_plan['cases_path'])
    c2_plan = json.loads((T046_OUT / 'plan.json').read_text())
    hashes = dict(A_sd=sha(old_plan_path), C2_zero_bm25_fallback=sha(T046_OUT / 'plan.json'))
    generations = dict(A_sd=rows(T045_OUT / 'arms/A_sd/results.jsonl'), C2_zero_bm25_fallback=rows(T046_OUT / 'results.jsonl'))
    judgments = dict(A_sd=[j for j in rows(T045_OUT / 'judgments.jsonl') if j['arm'] == 'A_sd'],
                     C2_zero_bm25_fallback=rows(T046_OUT / 'judgments.jsonl'))
    status, gs, js = readiness(cases, generations, judgments, hashes)
    if not freeze or status['status'] != 'READY_FOR_CPU_FREEZE':
        return status
    render_receipt_path = OUT / 'render_order_source_receipt.json'
    render_receipt = json.loads(render_receipt_path.read_text())
    require(render_receipt.get('status') == 'CPU_RENDER_ORDER_VARIANTS_REPRODUCED'
            and render_receipt.get('model_api_calls') == render_receipt.get('judge_api_calls') == 0
            and render_receipt.get('diagnostic_source_sha256') == sha(ROOT / 'src/t047/render_diagnostic.py'),
            'The source rendering-order diagnostic must be reproducible and bound before freeze')
    require(time.time() < ORIGINAL_DEADLINE and old_plan['deadline_unix'] == ORIGINAL_DEADLINE, 'Original scientific deadline reached or changed')
    audit_path = T046_OUT / 'independent_final_audit.json'
    audit = json.loads(audit_path.read_text())
    require(audit.get('status') == 'PASS' and audit.get('errors') == [] and audit['plan_sha256'] == hashes['C2_zero_bm25_fallback'], 'C2 independent final audit not settled PASS')
    require(all(sha(path) == expected for path, expected in audit['snapshot_SHA256'].items()), 'C2 audited snapshot changed')
    from src.t046.common import load_frozen as load_c2
    load_c2()
    server_path = RECOVERY_ART / 'server_ready.json'
    server = json.loads(server_path.read_text())
    original_release = RECOVERY_ART / 'original_server_released.json'
    require(sha(original_release) == '6f6eb6188c779c24c0ddd6c794bf4d06ce01608a8d4c8fa2e14edfe7205f439b', 'Original incident release anchor changed')
    original = json.loads(original_release.read_text())
    require(server['pid'] == server['pgid'] == 941311 and server['engine_pid'] == 943126
            and server['gpus'] == [2] and server.get('quantization') is None
            and server['command'] == original['command'] and server['health_status'] == 200,
            'Shared recovery server identity/configuration differs')
    command = (Path('/proc') / str(server['pid']) / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    require([part.decode() for part in command] == server['command'], 'Actual shared server command differs')
    weight_verification = ROOT / 'research/results/T048/model_manifest_verification.json'
    require(json.loads(weight_verification.read_text())['status'] == 'PASS'
            and server['model_verification_sha256'] == sha(weight_verification),
            'Recovery model historical manifest verification changed')
    shared = dict(processes=[process_identity(pid) for pid in (941311, 943126)],
        recovery_server_receipt_sha256=sha(server_path), original_server_pid=595227,
        model_config_sha256={str(path): sha(path) for path in Path(old_plan['model_path']).glob('*.json')},
        note='Same unquantized weights and original command, new recovery process after recorded operator interruption; client has no authority to control the service')
    shared['model_config_sha256'].update({str(path): sha(path) for path in
        (server_path, original_release, weight_verification, RECOVERY_ART / 'server.json')})
    old_events = rows(T045_OUT / 'generation_requests.jsonl')
    new_events = rows(T046_OUT / 'generation_requests.jsonl')
    starts, ends = index_events(old_events + new_events)
    mapping = judge_mapping(rows(T045_OUT / 'judge_requests.jsonl'))
    for key, values in judge_mapping(rows(T046_OUT / 'judge_requests.jsonl')).items():
        mapping.setdefault(key, []).extend(values)
    functions = evaluator_functions()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(old_plan['model_path'], local_files_only=True, trust_remote_code=True)
    source_hashes, private_hashes, absent, bindings = {}, {}, set(), []
    public_cases, truths, references, public_references, generation_proofs, judge_proofs, context_checks = [], [], [], [], {}, {}, []
    for case in cases:
        sid = case['sample_id']
        source_pdf_hashes, binding = bind_pdf_sources(case, old_freeze)
        source_hashes.update(source_pdf_hashes)
        bindings.append(binding)
        by_arm = {arm: gs[arm][sid] for arm in REFERENCE_ARMS}
        pages = union_pages(by_arm)
        candidates, candidate_sources = candidate_projection(sid, by_arm)
        qa_inputs, source_costs, per_reference, prompt_counts, overview = {}, {}, {}, {}, None
        for arm in REFERENCE_ARMS:
            result, label = by_arm[arm], js[arm][sid]
            cost, qa, pairs = reference_wires(case, result, starts, ends)
            source_costs[arm], qa_inputs[arm] = cost, qa
            qa_usage = next(usage_cost(body.get('usage')) for start, _, body in pairs if start['stage'] == 'qa')
            require(qa_usage['unknown_usage_calls'] == 0, 'Actual original QA context usage must be complete')
            prompt_counts[arm] = qa_usage['prompt_tokens']
            if arm == 'A_sd':
                trace_path = Path(result['trace_path'])
                require(sha(trace_path) == result['trace_sha256'], 'Original A trace changed')
                private_hashes[str(trace_path)] = sha(trace_path)
                trace = json.loads(trace_path.read_text())
                nav = [(start, body) for start, _, body in pairs if start['stage'] == 'navigation']
                require(len(nav) == 1, 'A must retain its actual single navigation call')
                nav_choice = nav[0][1]['choices'][0]
                from src.t029.bridge import parse_navigation
                selected, generated_overview = parse_navigation(nav_choice['message'].get('content') or '', 0, nav_choice.get('finish_reason'))
                require(trace['trace']['navigation_raw'] == (nav_choice['message'].get('content') or '')
                        and trace['trace']['document_summary'] == generated_overview
                        and trace['trace']['raw_selected_pages'] == selected
                        and trace['pages_for_qa'] == result['pages_for_qa'], 'A generated overview/page trace differs from actual navigation response')
                overview = generated_overview[:OVERVIEW_LIMIT]
                original_overview = generated_overview
                original_requested_pages = selected
            else:
                original_overview = ''
                original_requested_pages = result['pages_for_qa']
            bind_original_reader_resources(case, old_freeze, source_hashes, absent)
            qa_reconstruction = verify_original_qa_content(
                {key: case['input'][key] for key in ('doc_id', 'question')},
                result['pages_for_qa'], original_overview, qa['messages'][0]['content'],
                requested_pages=original_requested_pages)
            raw, judge_pair = prove_judgment(case, result, label, mapping, functions)
            provenance = dict(original_plan_sha256=hashes[arm], original_generation_sha256=digest(result),
                original_judgment_sha256=digest(label), generation_request_ids=result['request_ids'],
                judge_request_ids=[row['request_id'] for row in judge_pair if row['event'] == 'start'],
                generation_events_sha256=digest([row for pair in pairs for row in pair[:2]]),
                original_qa_reconstruction=qa_reconstruction)
            per_reference[arm] = dict(generation=deepcopy(result), judgment=deepcopy(label), raw_judgment=raw,
                                     reference_provenance=provenance)
            for start, end, _ in pairs:
                for row in (start, end):
                    generation_proofs[(row['request_id'], row['event'])] = row
                    for key in ('request', 'response'):
                        if key in row:
                            private_hashes[row[key]['path']] = row[key]['sha256']
            for row in judge_pair:
                judge_proofs[(str(row['request_id']), row['event'], (row.get('request') or row['response'])['path'])] = row
                for key in ('request', 'response'):
                    if key in row:
                        private_hashes[row[key]['path']] = row[key]['sha256']
            if label.get('raw_result_path'):
                private_hashes[label['raw_result_path']] = label['raw_result_sha256']
        require(overview is not None, 'Missing verified generated A overview')
        actual_images = {}
        for arm in REFERENCE_ARMS:
            for page, body in image_parts(qa_inputs[arm], by_arm[arm]['pages_for_qa']).items():
                if page in actual_images:
                    require(actual_images[page] == body, 'A/C2 disagree on the same physical page PNG bytes')
                actual_images[page] = body
        require(set(actual_images) == set(pages), 'Actual source page union mismatch')
        images = {}
        for page in pages:
            page_path = cache_actual_png(case['pdf_sha256'], page, actual_images[page])
            source_hashes[str(page_path)] = sha(page_path)
            images[page] = actual_images[page]
        public = dict(sample_id=sid, split=case['split'], doc_id=case['input']['doc_id'], question=case['input']['question'],
            pdf_sha256=case['pdf_sha256'], input_sha256=digest({key: case['input'][key] for key in ('doc_id', 'question')}),
            seed=SEED_BASE + case['dataset_index'], selected_reader_pages=pages, candidates=candidates, overview=overview)
        targets = {}
        for arm in ARMS:
            payload = build_payload(public, arm, images)
            text = '\n'.join(part['text'] for part in payload['messages'][0]['content'] if part['type'] == 'text')
            check = context_bound(tokenizer, text, prompt_counts)
            spec = wire(ART / 'payloads' / arm / f'{sid}.json.gz', payload)
            targets[arm] = dict(spec=spec, sha256=digest(payload))
            context_checks.append(dict(sample_id=sid, arm=arm, **check))
        reference_cost = sum_cost(list(source_costs.values()))
        require(reference_cost['calls'] == 3, 'Both arbitration methods must attribute the same three prior calls')
        public.update(target_payloads=targets, reference_cost=reference_cost,
            reference_public_sha256={arm: public_reference_generation(by_arm[arm])['projection_sha256'] for arm in REFERENCE_ARMS},
            candidate_projection_sha256=digest(candidates), overview_sha256=digest(overview),
            page_image_sha256={str(page): hashlib.sha256(images[page]).hexdigest() for page in pages})
        public_cases.append(public)
        truth = {key: deepcopy(case[key]) for key in ('sample_id', 'split', 'group', 'pdf_sha256', 'input')}
        truths.append(truth)
        references.append(dict(truth, references=per_reference, candidate_source_binding=candidate_sources))
        public_references.append(dict(sample_id=sid, split=case['split'], references={arm: public_reference_generation(by_arm[arm]) for arm in REFERENCE_ARMS},
                                      source_costs=source_costs, reference_cost=reference_cost))
        print(json.dumps(dict(prepared=sid, split=case['split'], union_pages=len(pages), new_payloads=2)), flush=True)
    # Different old methods may still append labels; the frozen A/C2 subsets may not drift.
    _, gs_after, js_after = readiness(cases,
        dict(A_sd=rows(T045_OUT / 'arms/A_sd/results.jsonl'), C2_zero_bm25_fallback=rows(T046_OUT / 'results.jsonl')),
        dict(A_sd=[j for j in rows(T045_OUT / 'judgments.jsonl') if j['arm'] == 'A_sd'], C2_zero_bm25_fallback=rows(T046_OUT / 'judgments.jsonl')),
        hashes)
    require(encoded(gs_after) == encoded(gs) and encoded(js_after) == encoded(js), 'Original reference subset changed during preparation')
    artifacts, private_artifacts = {}, {}
    artifacts['render_order_source_receipt'] = dict(path=str(render_receipt_path), sha256=sha(render_receipt_path))
    _write_rows(artifacts, 'public_cases', ART / 'public_cases.jsonl', public_cases)
    _write_rows(artifacts, 'reference_public_generations', ART / 'reference/public_generations.jsonl', public_references)
    _write_rows(private_artifacts, 'reference_generation_requests', ART / 'private/reference_generation_requests.jsonl', generation_proofs.values())
    _write_rows(artifacts, 'context_preflight', ART / 'context_preflight.jsonl', context_checks)
    _write_rows(private_artifacts, 'truth_cases', ART / 'private/truth_cases.jsonl', truths)
    _write_rows(private_artifacts, 'reference_cases', ART / 'private/reference_cases.jsonl', references)
    _write_rows(private_artifacts, 'reference_judge_requests', ART / 'private/reference_judge_requests.jsonl', judge_proofs.values())
    for name, path in [('original_cases', Path(old_plan['cases_path'])), ('original_plan', old_plan_path),
            ('original_freeze', old_freeze_path), ('c2_plan', T046_OUT / 'plan.json'),
            ('c2_freeze', T046_OUT / 'freeze.json'), ('c2_independent_final_audit', audit_path)]:
        target = ART / 'private/reference' / (name + path.suffix)
        immutable_bytes(target, path.read_bytes())
        private_artifacts[name] = dict(path=str(target), sha256=sha(target))
    private_manifest = ART / 'private/judge_plan.json'
    immutable(private_manifest, dict(artifacts=private_artifacts))
    frozen_time = time.time()
    plan = dict(version=1, experiment='T047', arms=list(ARMS), reference_arms=list(REFERENCE_ARMS),
        design='Same-backbone strong ordinary dual-view arbitration versus explicit condition-to-evidence organization; internal development only',
        primary_comparison=ARMS[1] + ' minus ' + ARMS[0], formal_questions=160, interface_questions=6,
        original_formal_outcomes_already_exposed=True, innovation_claim=False, sota_claim=False,
        input_sha256_projection=['doc_id', 'question'], expected_new_generations=332,
        expected_prior_calls_per_case_per_method=3, expected_total_calls_per_case_per_method=4,
        prior_calls_are_attributed_not_free=True, model=old_plan['model'], model_alias=old_plan['model_alias'],
        model_path=old_plan['model_path'], endpoint=old_plan['endpoint'], context_tokens=131072,
        max_output_tokens=16384, enable_thinking=False, n=1, sdk_max_retries=0,
        decoding=dict(temperature=.1, top_p=.001, repetition_penalty=1.05), seed_base=SEED_BASE,
        judge=deepcopy(old_plan['judge']), evaluator_sha256=EVALUATOR_SHA,
        frozen_unix=frozen_time, deadline_unix=min(frozen_time + 21600, ORIGINAL_DEADLINE),
        limits=dict(generation_http=332, per_case_per_arm_generation_http=1, judge_http=400),
        max_generation_requests=332, max_judge_requests=400, artifacts=artifacts,
        candidate_order_rule='Reverse A/C2 order iff low bit of first SHA256(sample_id UTF8) byte is one; labels X/Y only',
        overview_policy=dict(source='Actual A navigation response, trace checked', max_characters=OVERVIEW_LIMIT, verified_document_text=False),
        image_policy='Deduplicated union of actual A and C2 QA pages, physical ascending, <=30; preserve actual wire PNG bytes after exact original-reader page-order reconstruction; cache PDF/page/PNG-SHA variants; explicit per-image physical labels',
        context_preflight='Original A QA plus C2 QA actual prompt tokens, including duplicate image allowance, plus new local text tokens and 16384 output; conservative accounting, not exact processor tokenization',
        automatic_full1091_or_training=False, resolved_pdf_bindings=bindings, shared_server_identity=shared)
    require(plan['model'] == 'Qwen3.5-9B' and plan['model_alias'] == 'docmemo-model'
            and plan['endpoint'] == 'http://127.0.0.1:8045/v1', 'Model/server configuration drift')
    protocol = ROOT / 'research/protocols/T047_evidence_arbitration.md'
    require(protocol.exists(), 'Reviewed T047 protocol must exist before freeze')
    sources = list((ROOT / 'src/t047').glob('*.py')) + [ROOT / 'src/t029/bridge.py',
        ROOT / 'src/t021_revision/response.py', ROOT / 'prompts/doc_qa_prompt.txt',
        ROOT / 'evaluation/evaluate_responses.py', ROOT / 'src/t046/common.py', ROOT / 'src/t046/prepare.py',
        ROOT / 'scripts/t047_study.py', protocol]
    source_files = {str(path): sha(path) for path in sources if path.name not in ('analysis.py', 'test_analysis.py')}
    reporting_sources = {str(path): sha(path) for path in
        [ROOT / 'src/t047/analysis.py', ROOT / 'src/t047/test_analysis.py',
         ROOT / 'src/t045/analysis.py', ROOT / 'src/t045/common.py'] if path.exists()}
    public_resources = {str(path): sha(path) for path in ART.rglob('*') if path.is_file() and ART / 'private' not in path.parents}
    public_resources.update(source_hashes)
    public_resources[str(render_receipt_path)] = sha(render_receipt_path)
    public_resources.update(shared['model_config_sha256'])
    for path in Path(old_plan['model_path']).glob('tokenizer*'):
        if path.is_file():
            public_resources[str(path)] = sha(path)
    require_server_identity(plan)
    immutable(OUT / 'plan.json', plan)
    public_freeze = dict(plan_sha256=sha(OUT / 'plan.json'), sources=source_files,
        prepared_resources=public_resources, absent_paths=sorted(absent),
        required_counts=EXPECTED, actual_target_payload_count=332, reference_full_result_sha_separate_from_projection=True)
    immutable(OUT / 'public_freeze.json', public_freeze)
    full_resources = dict(public_resources, **private_hashes)
    full_resources.update({str(path): sha(path) for path in (ART / 'private').rglob('*') if path.is_file()})
    immutable(OUT / 'freeze.json', dict(public_freeze, sources=dict(source_files, **reporting_sources), prepared_resources=full_resources,
        public_freeze_sha256=sha(OUT / 'public_freeze.json'),
        private_artifacts_manifest=dict(path=str(private_manifest), sha256=sha(private_manifest))))
    return dict(status='FROZEN', plan_sha256=sha(OUT / 'plan.json'), deadline_unix=plan['deadline_unix'],
                actual_target_payloads=332, model_api_calls=0, judge_api_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--context-preflight', action='store_true')
    mode.add_argument('--reference-judge-preflight', action='store_true')
    mode.add_argument('--freeze', action='store_true')
    parser.add_argument('--output', type=Path, help='CPU preflight receipt only; does not freeze')
    args = parser.parse_args()
    result = (context_preflight() if args.context_preflight else
              reference_judge_preflight() if args.reference_judge_preflight else prepare(freeze=args.freeze))
    if args.output:
        require(args.context_preflight or args.reference_judge_preflight, '--output is only for CPU preflight')
        immutable(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != 'checks'}, ensure_ascii=False), flush=True)
    return 0 if result['status'] != 'NOT_READY' else 2


if __name__ == '__main__':
    raise SystemExit(main())
