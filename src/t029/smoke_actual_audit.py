"""Independent, read-only reconstruction of the real T029 smoke inputs.

No bridge constructor, model transport, answer labels, or judge is called.
The passing gate is published atomically only after all frozen smoke jobs end.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import gzip
import hashlib
from io import BytesIO
import importlib.util
import json
from pathlib import Path
import re
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T029'


class PendingSmoke(Exception):
    pass


def require(value, message):
    if not value:
        raise AssertionError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def rows(value):
    value = Path(value)
    if not value.exists():
        return []
    with value.open('rb') as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        body = handle.read()
    if body and not body.endswith(b'\n'):
        raise PendingSmoke(f'Unsettled journal: {value}')
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def save(value, result):
    temporary = value.with_name(value.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_bytes(encoded(result) + b'\n')
    temporary.replace(value)


def arm_factors(arm):
    match = re.fullmatch(r's([01])c([01])p([01])', arm)
    if match:
        s, c, p = map(int, match.groups())
        return dict(S=s, C=c, N=0, O=0, T=0, I=0, A=0, cap=9 if p else 0)
    if arm == 'docmemo_native':
        return dict(S=1, C='D', N=1, O=1, T=1, I=1, A=1, cap=9)
    match = re.fullmatch(r'c([01])n([01])o([01])q([01])', arm)
    if match:
        c, n, o, q = map(int, match.groups())
        return dict(S=1, C=c, N=n, O=o, T=q, I=q, A=q, cap=9)
    match = re.fullmatch(r'qa_t([01])i([01])a([01])', arm)
    require(match is not None, f'Unknown frozen arm: {arm}')
    t, i, a = map(int, match.groups())
    return dict(S=1, C=0, N=1, O=1, T=t, I=i, A=a, cap=9)


def parse_navigation(raw, finish, n):
    if not n and finish == 'length':
        return [], ''
    if n:
        def tag(name):
            found = re.search(rf'<{name}>(.*?)</{name}>', raw, re.S)
            return found.group(1).strip() if found else ''
        return list(map(int, re.findall(r'\d+', tag('selected_pages')))), tag('document_summary')
    start, end = raw.find('<selected_pages>'), raw.find('</selected_pages>')
    selected = list(map(int, re.findall(r'\d+', raw[start + len('<selected_pages>'):end].strip()))) if start != -1 else []
    start, end = raw.find('<document_summary>'), raw.find('</document_summary>')
    summary = raw[start + len('<document_summary>'):end].strip() if start != -1 and end != -1 else ''
    return selected, summary


class Auditor:
    def __init__(self, output):
        self.output = output
        self.plan_bytes = (output / 'plan.json').read_bytes()
        self.freeze_bytes = (output / 'freeze.json').read_bytes()
        self.plan, self.freeze = json.loads(self.plan_bytes), json.loads(self.freeze_bytes)
        self.ph, self.fh = digest(self.plan_bytes), digest(self.freeze_bytes)
        self.config = self.plan['config']
        self.ids = self.plan['smoke_ids']
        require(len(self.ids) == 4 and len(self.plan['arms']) == 29, 'Smoke design changed')
        require(self.freeze['plan_sha256'] == self.ph, 'Plan/freeze binding changed')
        cohort_bytes = (output / 'cohort.jsonl').read_bytes()
        require(digest(cohort_bytes) == self.freeze['cohort_sha256'], 'Cohort/freeze changed')
        self.cases = {value['sample_id']: value for value in map(json.loads, cohort_bytes.splitlines())}
        self.bound = dict(self.freeze['resources'], **self.freeze['sources'])
        self.checked_resources = {}
        self.request_cache = {}
        self.response_cache = {}

    def frozen(self, value):
        value = path(value).resolve()
        name = str(value)
        require(name in self.bound, f'Actual resource is outside freeze: {name}')
        if name not in self.checked_resources:
            actual = digest(value.read_bytes())
            require(actual == self.bound[name], f'Frozen resource changed: {name}')
            self.checked_resources[name] = actual
        return value

    def ready(self):
        result = {}
        for arm in self.plan['arms']:
            destination = self.output / 'arms/r1' / arm
            values = rows(destination / 'results.jsonl')
            require(len({v['sample_id'] for v in values}) == len(values), 'Duplicate result')
            ended = {v['sample_id'] for v in rows(destination / 'samples.jsonl') if v['event'] == 'end'}
            by_id = {v['sample_id']: v for v in values}
            for sid in self.ids:
                if sid not in by_id or sid not in ended:
                    raise PendingSmoke(f'Waiting for real terminal job r1:{arm}:{sid}')
                result[(sid, arm)] = by_id[sid]
        require(len(result) == 116, 'Incomplete real smoke jobs')
        return result

    @staticmethod
    def read_wire(spec):
        stored = path(spec['path']).read_bytes()
        require(digest(stored) == spec['stored_sha256'], 'Stored real wire changed')
        body = gzip.decompress(stored)
        require(digest(body) == spec['sha256'], 'Uncompressed real wire changed')
        return body

    def request(self, spec):
        if spec['sha256'] not in self.request_cache:
            body = self.read_wire(spec)
            value = json.loads(body)
            require(encoded(value) == body, 'Wire is not the recorded canonical request')
            messages = value.pop('messages')
            require(len(messages) == 1 and messages[0]['role'] == 'user', 'Unexpected generation messages')
            content = messages[0]['content']
            if isinstance(content, str):
                text, images, types = content, [], ['string']
            else:
                require(isinstance(content, list), 'Unexpected multimodal content')
                types = [part['type'] for part in content]
                require(types.count('text') == 1 and types[0] == 'text'
                        and set(types) <= {'text', 'image_url'}, 'Unexpected QA content parts')
                text = content[0]['text']
                images = []
                from PIL import Image
                for part in content[1:]:
                    require(part['image_url'].get('detail') == 'high', 'Image detail changed')
                    url = part['image_url']['url']
                    require(url.startswith('data:image/png;base64,'), 'Nonlocal/non-PNG image')
                    png = base64.b64decode(url.split(',', 1)[1], validate=True)
                    with Image.open(BytesIO(png)) as image:
                        require(image.format == 'PNG' and image.mode == 'RGB', 'Actual image mode changed')
                        image.load(); size, pixels = image.size, image.tobytes()
                    clean = BytesIO(); Image.frombytes('RGB', size, pixels).save(clean, format='PNG', optimize=False, compress_level=6)
                    require(clean.getvalue() == png, 'Actual PNG is not the declared lossless canonical encoding')
                    images.append(dict(canonical_png_sha256=digest(png), decoded_rgb_sha256=digest(pixels),
                                       width=size[0], height=size[1], canonical_png_bytes=len(png)))
            self.request_cache[spec['sha256']] = dict(parameters=value, text=text, images=images, types=types)
        return self.request_cache[spec['sha256']]

    def response(self, spec):
        key = (spec['path'], spec['sha256'], spec['stored_sha256'])
        if key not in self.response_cache:
            self.response_cache[key] = json.loads(self.read_wire(spec))
        return self.response_cache[key]

    @lru_cache(maxsize=256)
    def pdf_count(self, doc_id):
        import fitz
        with fitz.open(self.frozen(ROOT / 'data/MMLongBench/documents' / doc_id)) as pdf:
            return pdf.page_count

    @lru_cache(maxsize=1)
    def original_dm_pdf(self):
        original = self.frozen(Path(self.config['docmemo_source']) / 'utils/pdf.py')
        spec = importlib.util.spec_from_file_location('_t029_smoke_original_dm_pdf', original)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module

    @lru_cache(maxsize=512)
    def expected_image(self, doc_id, page, i):
        from PIL import Image
        import fitz
        pdf_path = self.frozen(ROOT / 'data/MMLongBench/documents' / doc_id)
        if i:
            original = base64.b64decode(self.original_dm_pdf().render_pages_base64(pdf_path, [page], 150)[0])
        else:
            with fitz.open(pdf_path) as pdf:
                original = pdf.load_page(page - 1).get_pixmap(dpi=150).tobytes('png')
        with Image.open(BytesIO(original)) as image:
            require(image.mode == 'RGB', 'Original renderer image is not RGB')
            image.load(); size, pixels = image.size, image.tobytes()
        buffer = BytesIO(); Image.frombytes('RGB', size, pixels).save(buffer, format='PNG', optimize=False, compress_level=6)
        canonical = buffer.getvalue()
        return dict(original_png_sha256=digest(original), canonical_png_sha256=digest(canonical),
                    decoded_rgb_sha256=digest(pixels), decodedRGBpixelhash=digest(pixels),
                    width=size[0], height=size[1], mode='RGB', original_png_bytes=len(original),
                    canonical_png_bytes=len(canonical))

    def navigation(self, public, case, f):
        candidate = case['docmemo_candidate_pages'] if f['C'] == 'D' else case['candidate_pages_by_level'][str(f['C'])]
        summaries = self.frozen(path(self.config['summary_dirs_by_level'][str(f['S'])]) / (public['doc_id'] + '.json'))
        pages = json.loads(summaries.read_text())['pages']
        shown = [page for page in candidate if str(page) in pages]
        values = [(str(page), pages[str(page)].get('summary', '')) for page in sorted(shown)]
        memory = json.loads(self.frozen(case['doc_memory_path']).read_text()) if f['N'] else {}
        if f['N']:
            prompt = self.frozen(Path(self.config['docmemo_source']) / 'prompts/page_retrieval_prompt.txt').read_text()
            structure = memory.get('doc_structure', '')
            block = ('Use the following document structure as a navigation aid:\n<document_structure>\n'
                     + structure + '\n</document_structure>\n\n') if structure else ''
            text = prompt.format(PAGE_SUMMARIES='\n\n'.join(f'Page {p}: {text}' for p, text in values if text),
                                 USER_QUERY=public['question'], DOC_STRUCTURE=block)
        else:
            prompt = self.frozen(self.config['retrieval_prompt']).read_text()
            text = prompt.format(PAGE_SUMMARIES=''.join(f'Page {p}: {text}\n\n' for p, text in values if text),
                                 USER_QUERY=public['question'])
        return candidate, shown, text, memory

    def reader(self, public, case, f, raw, finish, candidate, memory):
        import numpy as np
        selected, query_summary = parse_navigation(raw, finish, f['N'])
        values = list(selected)
        if not values and f['N']:
            values = list(candidate[:9])
        if f['O']:
            scores = np.asarray(case['docmemo_colqwen_scores'], dtype=float)
            require(len(scores) == self.pdf_count(public['doc_id']), 'Embedding/PDF count mismatch is not silently repairable')
            alpha, beta = scores * 5.0 + 1.0, (1.0 - scores) * 5.0 + 1.0
            means = alpha / (alpha + beta)
            values = sorted((p for p in values if 1 <= p <= len(scores)), key=lambda p: means[p - 1], reverse=True)
            requested = sorted(values[:9]); pages = list(requested); indices = list(range(len(requested)))
        else:
            requested = values[:f['cap']] if f['cap'] else values
            seen, indices = set(), []
            for j, p in enumerate(requested):
                if 1 <= p <= self.pdf_count(public['doc_id']) and p not in seen:
                    seen.add(p); indices.append(j)
            pages = [requested[j] for j in indices]
        summary = (memory.get('doc_summary', '') or query_summary) if f['N'] else query_summary
        pdf_path = ROOT / 'data/MMLongBench/documents' / public['doc_id']
        if f['T']:
            limit = max(1000, 65536 // max(len(pages), 1))
            texts = [text[:limit] for text in self.original_dm_pdf().extract_page_texts(pdf_path, pages)]
        else:
            text_path = ROOT / 'data/MMLongBench/text_doc' / public['doc_id'].replace('.pdf', '.txt')
            if text_path.exists():
                self.frozen(text_path)
            try:
                data = json.loads(text_path.read_bytes()); old = [str(data[int(p) - 1]) for p in requested]
            except Exception:
                old = ['' for _ in requested]
            texts = [old[j] if j < len(old) else '' for j in indices]
        template = (Path(self.config['docmemo_source']) / 'prompts/doc_qa_prompt.txt') if f['A'] else self.config['qa_prompt']
        sections = '\n\n'.join(f'--- Page {p} Text ---\n{text}' for p, text in zip(pages, texts) if text.strip())
        qa_prompt = self.frozen(template).read_text().format(QUESTION=public['question'], DOCUMENT_SUMMARY=summary if f['A'] else summary.strip(),
                                                          RETRIEVED_PAGE_NUMBERS=', '.join(map(str, pages)), PAGE_TEXT=sections)
        return dict(selected=selected, requested=requested, pages=pages, summary=summary, query_summary=query_summary,
                    text=qa_prompt, text_lengths=list(map(len, texts)))

    def parameters(self, seed, stage, f):
        value = dict(model=self.config['model'], max_tokens=self.config['max_tokens'], seed=seed,
                     chat_template_kwargs=dict(enable_thinking=False),
                     temperature=.6 if stage == 'retrieval' else .1, top_p=.95 if stage == 'retrieval' else .001)
        value.update(dict(top_k=20, min_p=0) if stage == 'retrieval' else dict(repetition_penalty=1.05))
        if not (f['N'] if stage == 'retrieval' else f['A']):
            value['stream'] = False
        return value

    def audit(self, results):
        from src.t021_revision.response import extract_final
        for source in self.freeze['sources']:
            self.frozen(source)
        physical_rows = rows(self.output / 'physical_requests.jsonl')
        starts = {v['request_id']: v for v in physical_rows if v['event'] == 'start'}
        ends = {v['request_id']: v for v in physical_rows if v['event'] == 'end'}
        require(len(starts) + len(ends) == len(physical_rows) and starts.keys() == ends.keys(), 'Duplicate/unsettled physical calls')
        require(all(v['outcome'] == 'response_received' for v in ends.values()), 'Unknown outcome cannot pass')
        for value in physical_rows:
            require(value['plan_sha256'] == self.ph and value['sample_id'] in self.ids and value['replica'] == 1,
                    'Unexpected pre-gate physical call scope')
        exposures, proof, lookup, groups = [], [], {}, defaultdict(list)
        for (sid, arm), result in results.items():
            case = self.cases[sid]; public = {k: case['input'][k] for k in ('doc_id', 'question')}; f = arm_factors(arm)
            gpu = case['gpu_assignment']; endpoint = self.config['endpoints_by_gpu'][str(gpu)]
            seed = self.config['seed_base'] + case['dataset_index']
            require(result['plan_sha256'] == self.ph and result['replica'] == 1 and result['arm'] == arm, 'Result binding changed')
            require(result['input'] == public and set(result['input']) == {'doc_id', 'question'}, 'Private annotations entered model input')
            require(result['gpu_id'] == gpu and result['endpoint'] == endpoint and result['seed'] == seed, 'Card/seed budget differs')
            trace_path = path(result['trace_path']); trace_bytes = trace_path.read_bytes()
            require(digest(trace_bytes) == result['trace_sha256'], 'Real trace hash changed')
            trace = json.loads(trace_bytes); require(trace['actual_online_encoder_executed'] is False, 'Unexpected fresh query encoder')
            require(trace['input'] == public and trace['max_pages'] == f['cap'], 'Trace public input/cap differs')
            events = trace['trace']; candidate, shown, nav_text, memory = self.navigation(public, case, f)
            require(result['candidate_pages'] == candidate, 'Candidate factor is not frozen list')
            candidate_events = [event for event in events if event['event'] == 'candidates']
            require(len(candidate_events) == 1 and candidate_events[0]['candidates'] == shown, 'Actual candidates differ')
            journal = [v for v in rows(self.output / 'arms/r1' / arm / 'requests.jsonl') if v['sample_id'] == sid]
            ls = {v['logical_id']: v for v in journal if v['event'] == 'start'}
            le = {v['logical_id']: v for v in journal if v['event'] == 'end'}
            require(len(ls) + len(le) == len(journal) and ls.keys() == le.keys(), 'Unsettled/duplicate logical exposure')
            records = list(le.values()); counts = Counter(v['stage'] for v in records)
            require(counts['retrieval'] == 1 and counts['qa'] <= 1 and set(counts) <= {'retrieval', 'qa'}, 'Stage retries/extra QA')
            require(result['logical_calls'] == len(records), 'Logical accounting differs')
            require(result['physical_calls'] == sum(v['physical'] for v in records), 'Physical accounting differs')
            for record in records:
                require(record['seed'] == seed and record['gpu_id'] == gpu and record['endpoint'] == endpoint
                        and record['replica'] == 1 and record['plan_sha256'] == self.ph, 'Request scope/seed differs')
                rid = record['physical_request_id']; require(rid in ends, 'Logical response has no settled physical generation')
                pe = ends[rid]
                require(pe['request_sha256'] == record['request_sha256'] and pe['response_wire'] == record['response_wire']
                        and pe['request_wire'] == record['request_wire'], 'Cache points to another request/response')
                require((record['physical'], record['reused']) in ((True, False), (False, True)), 'Invalid cache flags')
                expected_key = digest(encoded(dict(plan=self.ph, replica=1, sample=sid, gpu_id=gpu, stage=record['stage'],
                                                   endpoint=endpoint, body_sha256=record['request_sha256'])))
                require(expected_key == record['payload_cache_key'], 'Cache key escapes case/replica/card/full request scope')
                cached = json.loads((self.output / 'response_cache' / (expected_key + '.json')).read_text())
                require(cached['physical_request_id'] == rid and cached['request_sha256'] == record['request_sha256'], 'Published cache binding differs')
                actual = self.request(record['request_wire'])
                require(actual['parameters'] == self.parameters(seed, record['stage'], f), 'Actual model/sampling/budget fields differ')
                response = self.response(record['response_wire'])
                require(response.get('choices') == record.get('choices'), 'Actual response differs from logical trace')
                groups[(sid, record['stage'], record['request_sha256'])].append((arm, rid, record['physical']))
                lookup[(sid, arm, record['stage'])] = (record, actual, response)
                exposures.append(record)
            nav_record, nav_actual, nav_response = lookup[(sid, arm, 'retrieval')]
            require(nav_actual['text'] == nav_text and nav_actual['types'] == ['string'] and not nav_actual['images'], 'N/S/C navigation input differs')
            choices = nav_response.get('choices') or []
            ch = choices[0] if choices else {}; raw = (ch.get('message') or {}).get('content') or ''; finish = ch.get('finish_reason')
            reader = self.reader(public, case, f, raw, finish, candidate, memory)
            qa_tuple = lookup.get((sid, arm, 'qa'))
            if qa_tuple:
                record, actual, response = qa_tuple
                require(actual['text'] == reader['text'], 'QA public text/summary/prompt differs from original policy')
                require(result['pages_for_qa'] == reader['pages'], 'Actual QA page order differs from O/P')
                qa_events = [event for event in events if event['event'] == 'qa_input']
                image_events = [event for event in events if event['event'] == 'qa_images']
                require(len(qa_events) == len(image_events) == 1, 'QA input/image tracing differs')
                require(qa_events[0]['pages_for_qa'] == reader['pages'] and image_events[0]['requested_pages'] == reader['requested'], 'Trace page policy differs')
                images = [self.expected_image(public['doc_id'], page, f['I']) for page in reader['pages']]
                require(record['image_provenance'] == images, 'Original renderer/canonical provenance differs')
                require(image_events[0]['image_sha256'] == [i['original_png_sha256'] for i in images], 'Trace original PNG hashes differ')
                require(len(actual['images']) == len(images) == record['image_count'], 'Physical QA image count differs')
                for image, expected in zip(actual['images'], images):
                    require(all(image[k] == expected[k] for k in image), 'Actual decoded image geometry/pixels/order differ')
                qa_choices = response.get('choices') or []; qa_choice = qa_choices[0] if qa_choices else {}
                qa_raw = (qa_choice.get('message') or {}).get('content') or ''
                require(result['final_extraction'] == extract_final(qa_raw, finish_reason=qa_choice.get('finish_reason')), 'Terminal v2 extraction differs')
            else:
                require(result.get('error') or nav_record['status_code'] >= 400, 'Missing QA without recorded construction/transport failure')
            proof.append(dict(sample_id=sid, arm=arm, factors=f, selected_pages=reader['selected'],
                              requested_pages=reader['requested'], QA_pages=reader['pages'] if qa_tuple else [],
                              stage_calls=dict(counts), QA_text_lengths=reader['text_lengths'],
                              navigation_request_id=nav_record['physical_request_id'],
                              QA_request_id=qa_tuple[0]['physical_request_id'] if qa_tuple else None,
                              recorded_execution_status=result['execution_status'], execution_error_present=bool(result.get('error'))))
        require(all(len({rid for _, rid, _ in values}) == 1 and sum(physical for _, _, physical in values) == 1
                    for values in groups.values()), 'Identical full requests generated more than once or cache lacks one owner')
        require({v['physical_request_id'] for v in exposures} == ends.keys(), 'Physical generation without a logical smoke binding')
        fixed, native, aliases = [], [], []
        tia_arms = ['c0n1o1q0', 'c0n1o1q1', 'qa_t0i0a1', 'qa_t0i1a0', 'qa_t0i1a1', 'qa_t1i0a0', 'qa_t1i0a1', 'qa_t1i1a0']
        by_job = {(v['sample_id'], v['arm']): v for v in proof}
        for sid in self.ids:
            selected = [by_job[(sid, arm)] for arm in tia_arms]
            require(len({tuple(v['requested_pages']) for v in selected}) == 1
                    and len({tuple(v['QA_pages']) for v in selected}) == 1
                    and len({v['navigation_request_id'] for v in selected}) == 1, 'TIA changes selected pages/navigation response')
            fixed.append(dict(sample_id=sid, arms=tia_arms, identical_requested_pages=selected[0]['requested_pages'],
                              identical_QA_pages=selected[0]['QA_pages'], common_navigation_request_id=selected[0]['navigation_request_id']))
            for stage in ('retrieval', 'qa'):
                left = lookup.get((sid, 'docmemo_native', stage)); right = lookup.get((sid, 'c0n1o1q1', stage))
                if left and right:
                    same_input = stage == 'retrieval' or by_job[(sid,'docmemo_native')]['QA_pages'] == by_job[(sid,'c0n1o1q1')]['QA_pages']
                    if same_input:
                        require(left[0]['request_sha256'] == right[0]['request_sha256'] and left[0]['physical_request_id'] == right[0]['physical_request_id'], 'Native endpoint/common C0 bridge alias did not share exact full request')
                    native.append(dict(sample_id=sid, stage=stage, expected_input_equal=same_input,
                                       shared_physical_request_id=left[0]['physical_request_id'] if same_input else None,
                                       difference_policy=None if same_input else 'Original candidate rank affects empty-selection fallback'))
            for c in (0, 1):
                # These are frozen logical endpoint names, never extra runs.
                endpoint = f's1c{c}p1'; require((sid, endpoint) in by_job, 'Missing cube/bridge logical endpoint')
                aliases.append(dict(sample_id=sid, bridge_alias=f'c{c}n0o0q0', executed_arm=endpoint,
                                    navigation_request_id=by_job[(sid, endpoint)]['navigation_request_id'],
                                    QA_request_id=by_job[(sid, endpoint)]['QA_request_id'], extra_generation=False))
        require((self.output / 'plan.json').read_bytes() == self.plan_bytes and (self.output / 'freeze.json').read_bytes() == self.freeze_bytes, 'Plan/freeze changed during audit')
        return dict(passed=True, version='T029_independent_real_smoke_inputs_v1',
                    created_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=self.ph, freeze_sha256=self.fh,
                    checked_case_ids=self.ids, logical_jobs=len(results), logical_calls=len(exposures),
                    physical_calls=len(ends), reused_calls=sum(v['reused'] for v in exposures),
                    full_request_scope_groups=len(groups), source_sha256=digest(Path(__file__).read_bytes()),
                    bridge_sha256=digest((ROOT / 'src/t029/bridge.py').read_bytes()),
                    independent_reconstruction=True, bridge_builders_called=False, new_API_calls=0, new_judge_calls=0,
                    answer_correctness_assessed=False, public_input_only=True, candidate_injection_no_fresh_encoder=True,
                    original_renderers_and_actual_canonical_pixels_verified=True, all_stage_attempts_at_most_one=True,
                    TIA_fixed_pages=fixed, native_commonC0_physical_aliases=native, cube_bridge_endpoint_aliases=aliases,
                    QA_split_aliases={'qa_t0i0a0':'c0n1o1q0','qa_t1i1a1':'c0n1o1q1'},
                    checked_frozen_inputs=self.checked_resources,
                    reuse_groups=[dict(sample_id=sid,stage=stage,request_sha256=body,
                                       physical_request_id=values[0][1], arms=[v[0] for v in values])
                                  for (sid,stage,body),values in groups.items() if len(values)>1], jobs=proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args(); started = time.monotonic(); auditor = Auditor(args.output.resolve())
    while True:
        try:
            results = auditor.ready(); break
        except PendingSmoke as exc:
            if not args.wait or time.monotonic()-started > args.timeout:
                raise
            print(str(exc), flush=True); time.sleep(15)
    try:
        result = auditor.audit(results)
    except Exception as exc:
        save(auditor.output / 'smoke_actual_audit.json', dict(passed=False, plan_sha256=auditor.ph,
             freeze_sha256=auditor.fh, checked_case_ids=auditor.ids, error=repr(exc),
             source_sha256=digest(Path(__file__).read_bytes()), new_API_calls=0))
        raise
    save(auditor.output / 'smoke_actual_audit.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'jobs','reuse_groups','checked_frozen_inputs'}}), flush=True)


if __name__ == '__main__':
    main()
