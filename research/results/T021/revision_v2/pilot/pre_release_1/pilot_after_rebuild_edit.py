"""Independent, frozen QA diagnostics; plan/verify never contact a model service.

Six budget cases (four truncated, two normal controls) and six navigation-boundary
cases produce at most sixteen new QA requests. Old raw outputs remain references;
new generations never enter the same-raw extraction revision. No accuracy judge
or automatic full-run expansion is implemented here.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

from src.t021.prepare import ROOT, read_rows, verify_freeze
from src.t021.transport import Recorder, _images, append

ART = Path('/home/yzx/doct/artifacts/T021_revision/pilot_v1')
OUT = ROOT/'research/results/T021/revision_v2/pilot'
METHODS = ('sd', 'sdp', 'docmemo')
PARSER = 'src.t021_revision.response:extract_final'
RULE = 'sha256(T021-revision-pilot-v1:purpose:method:sample_id), ascending; no score files read'
_LOCK = threading.Lock()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_parser(spec=PARSER):
    module, name = spec.split(':')
    imported = importlib.import_module(module)
    return getattr(imported, name), Path(imported.__file__)


def raw_json(path, expected=None):
    data = gzip.open(path, 'rb').read() if str(path).endswith('.gz') else Path(path).read_bytes()
    if expected:
        require(hashlib.sha256(data).hexdigest() == expected, f'Source content hash differs: {path}')
    return json.loads(data)


def rank(row, purpose):
    return digest(['T021-revision-pilot-v1', purpose, row['method'], row['sample_id']])


def trace(row):
    require(sha(row['trace_path']) == row['trace_sha256'], 'Original trace changed')
    return raw_json(row['trace_path'])


def qa_raw(row):
    events = [event for event in trace(row).get('trace', []) if event.get('event') == 'qa_raw']
    require(bool(events), 'No original QA raw')
    return events[-1].get('raw_content') or ''


def visible_query(parsed):
    return (parsed.get('navigation_response_type') == 'query_update'
            and parsed.get('query_visible_outside_analysis') is True)


def original_qa(row, journal):
    found = []
    original_raw = qa_raw(row)
    for rid in row['request_ids']:
        event = journal[rid]
        if event.get('status_code') != 200 or not event.get('choices'):
            continue
        if event['choices'][0]['message'].get('content') != original_raw:
            continue
        payload = raw_json(event['request_path'], event['request_sha256'])
        if not any(isinstance(message.get('content'), list) for message in payload.get('messages', [])):
            continue
        response = raw_json(event['response_path'], event['response_sha256'])
        require(response['choices'][0]['message'].get('content') == original_raw, 'Original raw/wire mismatch')
        require(payload['max_tokens'] == 16384 and payload['chat_template_kwargs']['enable_thinking'] is False,
                'Original QA is outside the declared off16k source')
        found.append((payload, event))
    require(bool(found), 'Cannot bind original QA to physical request')
    return found[-1]


def next_state(row):
    saved = trace(row)
    retrieval = [json.loads(message['content']) for message in saved['retriever_messages']]
    require(len(retrieval) >= 2, 'No already-computed second selection')
    reasoning = json.loads(saved['reasoning_messages'][-1]['content'])
    update = reasoning.get('final_answer')
    require(reasoning.get('response_type') == 'query_update' and isinstance(update, list) and update,
            'Historical controller did not actually receive a query update')
    last = retrieval[-1]
    question_used = last['question']
    return dict(second_selection=last, actual_query_update=update[0], actual_notes=update[1] if len(update)>1 else '',
                second_selection_question=question_used,
                second_selection_used_updated_query=question_used == update[0],
                second_selection_used_original_question=question_used == row['input']['question'],
                original_qa_pages=row['pages_for_qa'])


def rebuild_qa(row, original, selection, question):
    """Reproduce the frozen method's prompt, text, image bytes and page order."""
    saved = trace(row)
    config = saved['config']
    prompt_path = Path(config['qa_prompt_file'])
    frozen_source = read_rows(ROOT/'research/results/T021/run_freeze.json')['config']['dependencies']['sources'][row['method']]
    prompt_relative = str(prompt_path.relative_to(frozen_source['root']))
    require(sha(prompt_path)==frozen_source['files'][prompt_relative]['sha256'], 'Original method QA prompt changed')
    selected = selection['relevant_pages']
    if row['method'] != 'sd':
        selected = selected[:config['max_pages']]
    code = r'''
import base64,io,json,sys
from pathlib import Path
import fitz
from PIL import Image
x=json.load(sys.stdin);method=x['method'];requested=x['selected'];filename=x['pdf'];images=[]
with fitz.open(filename) as pdf:
 if method=='docmemo':pages=sorted(requested)
 else:pages=list(dict.fromkeys(p for p in requested if isinstance(p,int) and 1<=p<=pdf.page_count))
 if method=='docmemo':
  limit=max(1000,65536//max(len(pages),1));texts=[pdf[p-1].get_text()[:limit] for p in pages]
 else:
  textfile=Path(filename.replace('.pdf','.txt').replace('/documents/','/text_doc/'))
  try:cache=json.loads(textfile.read_bytes());texts=[str(cache[p-1]) for p in pages]
  except Exception:texts=['' for p in pages]
 for page in pages:
  image=pdf[page-1].get_pixmap(dpi=150)
  if method=='docmemo':
   if max(image.width,image.height)>1800:
    dpi=max(36,int(150*1800/max(image.width,image.height)));image=pdf[page-1].get_pixmap(dpi=dpi)
   picture=Image.open(io.BytesIO(image.tobytes('png'))).convert('RGB')
   stream=io.BytesIO();picture.save(stream,format='PNG');data=stream.getvalue()
  else:data=image.tobytes('png')
  images.append(base64.b64encode(data).decode())
print(json.dumps({'pages':pages,'texts':texts,'images':images}))
'''
    env = 'mpdoc' if row['method'] == 'sdp' else 'docmemo'
    executable = f'/home/yzx/doct/artifacts/envs/{env}/bin/python'
    rendered = subprocess.run([executable, '-c', code], text=True, capture_output=True, check=True,
                              input=json.dumps(dict(method=row['method'], selected=selected,
                                                    pdf=str(ROOT/'data/MMLongBench/documents'/row['input']['doc_id']))), timeout=180)
    rendered = json.loads(rendered.stdout.strip().splitlines()[-1])
    pages = rendered['pages']
    require(bool(pages), 'Selection gives no readable pages')
    text = '\n\n'.join(f'--- Page {page} Text ---\n{value}' for page, value in zip(pages, rendered['texts']) if value.strip())
    summary = selection.get('document_summary', '')
    if row['method'] != 'docmemo':
        summary = summary.strip()
    prompt = prompt_path.read_text().format(QUESTION=question,
                DOCUMENT_SUMMARY=summary,
                RETRIEVED_PAGE_NUMBERS=', '.join(map(str, pages)), PAGE_TEXT=text)
    payload = copy.deepcopy(original)
    user = [message for message in payload['messages'] if message['role'] == 'user']
    require(len(user) == 1 and isinstance(user[0]['content'], list), 'Unexpected original QA message shape')
    user[0]['content'] = [dict(type='text', text=prompt)]+[
        dict(type='image_url', image_url=dict(url='data:image/png;base64,'+image, detail='high'))
        for image in rendered['images']]
    state = dict(pages=pages, qa_question=question, prompt_path=str(prompt_path), prompt_sha256=sha(prompt_path),
                 message_sha256=digest(payload['messages']), image_hashes=_images(payload),
                 configured_max_pages=config['max_pages'],
                 effective_page_cap=config['max_pages'] if row['method'] != 'sd' else None,
                 sd_cap_note='Official SD never uses configured max_pages' if row['method']=='sd' else None)
    pdf_path=ROOT/'data/MMLongBench/documents'/row['input']['doc_id']
    state.update(pdf_path=str(pdf_path),pdf_sha256=sha(pdf_path))
    text_path=Path(str(pdf_path).replace('.pdf','.txt').replace('/documents/','/text_doc/'))
    state.update(text_cache_path=str(text_path),text_cache_sha256=sha(text_path) if text_path.exists() else None)
    return payload, state


def original_rebuild_proof(row, original):
    saved = trace(row)
    qa_inputs = [event for event in saved['trace'] if event['event']=='qa_input']
    require(len(qa_inputs)==1, 'Pilot assumes one historical QA, refuse ambiguous reconstruction')
    selection = json.loads(saved['retriever_messages'][0]['content'])
    rebuilt, proof = rebuild_qa(row, original, selection, qa_inputs[0]['question_used'])
    require(rebuilt==original, f'Original QA reconstruction is not byte-identical: {row["method"]}/{row["sample_id"]}')
    require(proof['pages']==row['pages_for_qa'], 'Rebuilt historical physical pages differ')
    proof.update(full_payload_equal=True, messages_equal=True, images_equal=True,
                 original_payload_semantic_sha256=digest(original),
                 original_message_sha256=digest(original['messages']))
    return proof


def continuation_payload(row, original):
    """One QA on the already-saved second selection; this does not fix the loop."""
    state = next_state(row)
    payload, source = rebuild_qa(row, original, state['second_selection'], row['input']['question'])
    state.update(source, pages_for_continuation=source['pages'],
                 new_physical_pages=sorted(set(source['pages'])-set(row['pages_for_qa'])),
                 local_continuation_only=True, full_loop_repair=False)
    return payload, state


def plan(output=OUT, artifact=ART, parser_spec=PARSER):
    output, artifact = Path(output), Path(artifact)
    if (output/'plan.json').exists():
        return verify(output, parser_spec)
    verify_freeze()
    parser, parser_path = load_parser(parser_spec)
    navigation_parser = getattr(importlib.import_module(parser_spec.split(':')[0]), 'postprocess_answer')
    exclusions = {row['sample_id'] for path in (ROOT/'research/results/T020/cohort.jsonl',
                                               ROOT/'research/results/T021/smoke.jsonl') for row in read_rows(path)}
    all_rows = {method: read_rows(ROOT/f'research/results/T021/formal/{method}/results.jsonl') for method in METHODS}
    journals = {method: {event['request_id']: event for event in read_rows(ROOT/f'research/results/T021/formal/{method}/requests.jsonl')
                         if event['event'] == 'end'} for method in METHODS}
    selected, reserved, selected_ids = [], [], set()

    def take(method, purpose, count, predicate):
        candidates = sorted((row for row in all_rows[method] if row['sample_id'] not in exclusions|selected_ids),
                            key=lambda row: rank(row, purpose))
        found = []
        for row in candidates:
            try:
                if not predicate(row):
                    continue
                raw = qa_raw(row)
                parsed = parser(raw, finish_reason=row.get('final_finish_reason'))
                _, navigation_type = navigation_parser(raw, finish_reason=row.get('final_finish_reason'))
                parsed = dict(parsed, navigation_response_type=navigation_type,
                              query_visible_outside_analysis=navigation_type=='query_update')
                payload, event = original_qa(row, journals[method])
                if purpose == 'length':
                    if parsed.get('status') == 'success' or event['usage']['prompt_tokens']+32768>131072:
                        continue
                elif purpose == 'control' and parsed.get('status') != 'success':
                    continue
                elif purpose.startswith('query'):
                    if not visible_query(parsed):
                        continue
                    next_state(row)
                found.append(dict(row=row, purpose=purpose, old_parse=parsed,
                                  old_payload=payload, old_event=event))
                selected_ids.add(row['sample_id'])
                if len(found) == count:
                    return found
            except (ValueError, KeyError):
                continue
        raise RuntimeError(f'Insufficient eligible {method}/{purpose}: {len(found)}/{count}')

    for method, count in (('sd', 1), ('sdp', 2), ('docmemo', 1)):
        selected += take(method, 'length', count, lambda row: row.get('final_finish_reason') == 'length')
    for method in ('sd', 'docmemo'):
        selected += take(method, 'control', 1, lambda row: row.get('final_finish_reason') == 'stop' and row['execution_status']=='success')
    for method in METHODS:
        for group in ('answerable', 'NA'):
            selected += take(method, 'query_'+group, 1, lambda row, group=group:
                row.get('method_response_type') == 'query_update' and row.get('final_finish_reason') == 'stop'
                and (row['input']['answer']=='Not answerable') == (group=='NA'))
    for method in METHODS:
        pool = sorted((row for row in all_rows[method] if row['sample_id'] not in exclusions|selected_ids),
                      key=lambda row: rank(row, 'heldout_reserved'))
        for row in pool[:2]:
            reserved.append(dict(method=method, sample_id=row['sample_id'], input=row['input'],
                                 role='reserved_only_no_payload_or_generation'))
            selected_ids.add(row['sample_id'])

    output.mkdir(parents=True, exist_ok=True)
    artifact.mkdir(parents=True, exist_ok=True)
    cases, jobs = [], []
    for chosen in selected:
        row, original, event = chosen['row'], chosen['old_payload'], chosen['old_event']
        purpose = chosen['purpose']
        case_id = f'{purpose}-{row["method"]}-{row["sample_id"]}'
        case = dict(case_id=case_id, purpose=purpose, method=row['method'], sample_id=row['sample_id'],
                    input=row['input'], old_execution_status=row['execution_status'], old_final_extraction=chosen['old_parse'],
                    old_finish_reason=row['final_finish_reason'], old_request_id=event['request_id'],
                    old_request_path=event['request_path'], old_request_sha256=event['request_sha256'],
                    old_response_path=event['response_path'], old_response_sha256=event['response_sha256'],
                    old_trace_path=row['trace_path'], old_trace_sha256=row['trace_sha256'],
                    old_usage=event['usage'], old_pages=row['pages_for_qa'],
                    original_rebuild=original_rebuild_proof(row, original))
        if purpose.startswith('query'):
            payload, case['continuation'] = continuation_payload(row, original)
            variants = [('continuation16k', payload)]
        else:
            large = copy.deepcopy(original); large['max_tokens'] = 32768
            if purpose == 'length':
                fixed_seed = 20261022+int(row['sample_id'].split('-')[1])
                small = copy.deepcopy(original); small['seed'] = fixed_seed
                large['seed'] = fixed_seed
                case['fresh_pair_seed'] = fixed_seed
                case['old_seed'] = original.get('seed')
                case['old_seed_present'] = 'seed' in original
                variants = [('fresh16k', small), ('fresh32k', large)]
            else:
                variants = [('control32k', large)]
        for arm, payload in variants:
            job_id = case_id+'-'+arm
            body = encoded(payload)
            path = artifact/'prepared_requests'/(job_id+'.json.gz')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                require(gzip.open(path, 'rb').read() == body, 'Conflicting prepared request')
            else:
                with gzip.open(path, 'xb') as handle:
                    handle.write(body)
            jobs.append(dict(job_id=job_id, case_id=case_id, sample_id=row['sample_id'], method=row['method'],
                             arm=arm, max_tokens=payload['max_tokens'], payload_path=str(path),
                             payload_sha256=hashlib.sha256(body).hexdigest(), images=_images(payload),
                             changed_top_level_fields=sorted(key for key in set(payload)|set(original)
                                                             if payload.get(key)!=original.get(key))))
        cases.append(case)
    require(len(cases)==12 and len(jobs)==16, 'Unexpected pilot scope')
    result = dict(version='T021_revision_pilot_v1', created_unix=time.time(), selection_rule=RULE,
                  parser=parser_spec, parser_path=str(parser_path), parser_sha256=sha(parser_path),
                  pilot_source_sha256=sha(__file__), original_freeze_sha256=sha(ROOT/'research/results/T021/run_freeze.json'),
                  cohort_freeze_sha256=sha(ROOT/'research/results/T021/freeze.json'),
                  artifact_dir=str(artifact), cases=cases, jobs=jobs, heldout_reserved=reserved,
                  planned_new_qa_requests=16, maximum_new_completion_tokens=sum(job['max_tokens'] for job in jobs),
                  planned_capacity_http_requests=16,
                  model='Qwen3.5-9B', native_thinking=False, context=131072,
                  notes=['No historical grade files read; metadata NA labels stratify navigation cases only.',
                         'Original16k raw outputs are references; fresh16k/32k length pairs share one newly fixed seed.',
                         'Control32k has no fresh16k counterpart; it is only a generation/extraction regression check.',
                         'Navigation cases read the already-computed second selection using the original question; no new retrieval, no claim of complete loop repair.',
                         'No results enter same-raw revision_v2; no full-data accuracy, promotion or heldout generation is automatic.'])
    require(result['maximum_new_completion_tokens']==360448, 'Unexpected worst-case generation budget')
    with (output/'plan.json').open('x') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2);handle.write('\n')
    return verify(output, parser_spec)


def verify(output=OUT, parser_spec=PARSER):
    output = Path(output)
    result = read_rows(output/'plan.json')
    parser, parser_path = load_parser(parser_spec)
    require(result['parser']==parser_spec and result['parser_sha256']==sha(parser_path), 'Pilot parser changed after freeze')
    require(result['pilot_source_sha256']==sha(__file__), 'Pilot source changed after freeze')
    require(result['original_freeze_sha256']==sha(ROOT/'research/results/T021/run_freeze.json'), 'Original run freeze changed')
    require(result['cohort_freeze_sha256']==sha(ROOT/'research/results/T021/freeze.json'), 'Original cohort freeze changed')
    for case in result['cases']:
        original = raw_json(case['old_request_path'], case['old_request_sha256'])
        raw_json(case['old_response_path'], case['old_response_sha256'])
        require(sha(case['old_trace_path'])==case['old_trace_sha256'], 'Original trace changed')
        proof = case['original_rebuild']
        require(proof['full_payload_equal'] and proof['messages_equal'] and proof['images_equal']
                and proof['original_payload_semantic_sha256']==digest(original)
                and proof['original_message_sha256']==digest(original['messages']), 'Historical rebuild proof differs')
        for state in [proof]+([case['continuation']] if case.get('continuation') else []):
            require(sha(state['prompt_path'])==state['prompt_sha256'] and sha(state['pdf_path'])==state['pdf_sha256'],
                    'QA reconstruction prompt/PDF source changed')
            text_path=Path(state['text_cache_path'])
            require((sha(text_path) if text_path.exists() else None)==state['text_cache_sha256'],
                    'QA reconstruction text cache changed')
    for job in result['jobs']:
        payload = raw_json(job['payload_path'], job['payload_sha256'])
        require(payload['max_tokens']==job['max_tokens'] and payload['chat_template_kwargs']['enable_thinking'] is False,
                'Prepared request budget/thinking mismatch')
        require(_images(payload)==job['images'], 'Prepared page-image hashes changed')
        case=next(case for case in result['cases'] if case['case_id']==job['case_id'])
        original=raw_json(case['old_request_path'],case['old_request_sha256'])
        changed={key for key in set(payload)|set(original) if payload.get(key)!=original.get(key)}
        allowed={'max_tokens','seed'} if case['purpose']=='length' else {'max_tokens'} if case['purpose']=='control' else {'messages'}
        require(changed<=allowed, f'Unexpected pilot factor changes: {sorted(changed-allowed)}')
        if case['purpose']=='length':require(payload['seed']==case['fresh_pair_seed'],'Fresh pair seed differs')
    for case in result['cases']:
        if case['purpose']!='length':
            continue
        pair = [job for job in result['jobs'] if job['case_id']==case['case_id']]
        require(len(pair)==2 and {job['max_tokens'] for job in pair}=={16384,32768}, 'Length pair arms differ')
        left, right = [raw_json(job['payload_path'],job['payload_sha256']) for job in pair]
        changed={key for key in set(left)|set(right) if left.get(key)!=right.get(key)}
        require(changed=={'max_tokens'}, f'Fresh budget pair differs beyond max_tokens: {sorted(changed)}')
    require(len(result['jobs'])==16 and sum(job['max_tokens'] for job in result['jobs'])==360448,
            'Frozen request count/budget differs')
    return result


class PilotRecorder(Recorder):
    """Own wire recorder: does not install the original hardcoded16k interceptor."""
    def __init__(self, job, output, artifact):
        super().__init__(job['method'], job['sample_id'], output)
        self.job, self.artifact = job, Path(artifact)

    def start(self, request):
        body = request.content
        payload = json.loads(body)
        require(hashlib.sha256(body).hexdigest()==self.job['payload_sha256'], 'HTTP differs from frozen payload')
        require(payload['max_tokens']==self.job['max_tokens'], 'HTTP output budget was overridden')
        require(payload['chat_template_kwargs']['enable_thinking'] is False, 'HTTP native thinking enabled')
        rid = self.job['job_id']
        path = self.artifact/'wire'/(rid+'.request.json.gz');path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, 'xb') as handle:
            handle.write(body)
        row = dict(request_id=rid, job_id=rid, method=self.method, sample_id=self.sample_id,
                   started_unix=time.time(), url=str(request.url), request_path=str(path),
                   request_sha256=hashlib.sha256(body).hexdigest(), max_tokens=payload['max_tokens'],
                   enable_thinking=False, images=_images(payload), image_count=len(_images(payload)), n=payload.get('n',1))
        append(self.output_dir/'requests.jsonl', dict(event='start', **row))
        return request, row

    def finish(self, row, response=None, error=None):
        record = dict(row, event='end', elapsed_seconds=time.time()-row['started_unix'])
        if response is not None:
            path = self.artifact/'wire'/(row['request_id']+'.response.json.gz')
            with gzip.open(path, 'xb') as handle:
                handle.write(response.content)
            record.update(response_path=str(path), response_sha256=hashlib.sha256(response.content).hexdigest(),
                          status_code=response.status_code)
            try:
                data = response.json()
                record.update(usage=data.get('usage'), choices=data.get('choices', []), server_error=data.get('error'))
            except ValueError:
                record['non_json_response'] = True
        if error is not None:
            record['error'] = repr(error)
        self.records.append(record)
        append(self.output_dir/'requests.jsonl', record)


def run(output=OUT, endpoint='http://127.0.0.1:8046/v1', concurrency=2, parser_spec=PARSER):
    import httpx
    require(1<=concurrency<=3, 'Pilot concurrency must be1–3')
    output = Path(output)
    frozen = verify(output, parser_spec)
    parser, _ = load_parser(parser_spec)
    prior = read_rows(output/'results.jsonl')
    done = {row['job_id'] for row in prior}
    require(len(done)==len(prior), 'Duplicate pilot result')
    events = read_rows(output/'requests.jsonl')
    starts = {event['request_id'] for event in events if event['event']=='start'}
    ends = {event['request_id'] for event in events if event['event']=='end'}
    require(starts==ends and starts<=done, 'Unsettled pilot calls/results; inspect before resuming')
    # This read-only service endpoint tokenizes images/text but does not decode
    # model answers. Record these HTTP calls separately from the16 planned QA.
    capacity = {row['job_id']:row for row in read_rows(output/'capacity_checks.jsonl')}
    with httpx.Client(trust_env=False, timeout=180, follow_redirects=False) as client:
        for job in frozen['jobs']:
            if job['job_id'] in done:
                continue
            if job['job_id'] in capacity:
                require(capacity[job['job_id']]['payload_sha256']==job['payload_sha256']
                        and capacity[job['job_id']]['fits_context'], 'Incompatible prior capacity check')
                continue
            body = gzip.open(job['payload_path'],'rb').read()
            url = endpoint.rstrip('/').removesuffix('/v1')+'/tokenize'
            started = time.time()
            response = client.post(url,content=body,headers={'Content-Type':'application/json'})
            path = Path(frozen['artifact_dir'])/'capacity'/(job['job_id']+'.response.json.gz')
            path.parent.mkdir(parents=True,exist_ok=True)
            with gzip.open(path,'xb') as handle:handle.write(response.content)
            data = response.json() if response.status_code==200 else {}
            count = data.get('count')
            check = dict(job_id=job['job_id'],url=url,started_unix=started,
                         seconds=time.time()-started,status_code=response.status_code,
                         payload_sha256=job['payload_sha256'],response_path=str(path),
                         response_sha256=hashlib.sha256(response.content).hexdigest(),
                         prompt_tokens=count,max_tokens=job['max_tokens'],context=131072,
                         fits_context=isinstance(count,int) and count+job['max_tokens']<=131072,
                         generated_model_answers=0)
            append(output/'capacity_checks.jsonl',check)
            require(response.status_code==200 and check['fits_context'],
                    'Pilot request does not fit declared context; no QA jobs launched')

    def execute(job):
        body = gzip.open(job['payload_path'], 'rb').read()
        recorder = PilotRecorder(job, output, frozen['artifact_dir'])
        with httpx.Client(trust_env=False, timeout=1800, follow_redirects=False) as client:
            request = client.build_request('POST', endpoint.rstrip('/')+'/chat/completions', content=body,
                                           headers={'Content-Type':'application/json','Authorization':'Bearer EMPTY'})
            request, start = recorder.start(request)
            try:
                response = client.send(request);response.read();recorder.finish(start, response=response)
            except Exception as exc:
                recorder.finish(start, error=exc)
        physical = recorder.records[-1]
        choices = physical.get('choices', [])
        choice = choices[0] if choices else {}
        raw = choice.get('message', {}).get('content') or ''
        finish = choice.get('finish_reason')
        parsed = parser(raw, finish_reason=finish)
        result = dict(job_id=job['job_id'], case_id=job['case_id'], method=job['method'], sample_id=job['sample_id'],
                      arm=job['arm'], max_tokens=job['max_tokens'], raw_content=raw, finish_reason=finish,
                      final_extraction=parsed, payload_sha256=job['payload_sha256'],
                      transport_success=physical.get('status_code')==200 and not physical.get('error'),
                      **recorder.summary())
        append(output/'results.jsonl', result)
        print(json.dumps(dict(job_id=job['job_id'], transport_success=result['transport_success'],
                              finish_reason=finish, extraction_status=parsed.get('status'))), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for future in as_completed([pool.submit(execute, job) for job in frozen['jobs'] if job['job_id'] not in done]):
            future.result()
    summary(output, parser_spec)


def summary(output=OUT, parser_spec=PARSER):
    output = Path(output);frozen = verify(output, parser_spec)
    rows = read_rows(output/'results.jsonl')
    result = dict(scope='Exploratory execution diagnostic only; no accuracy judgments or automatic expansion',
                  planned_qa_requests=16, completed_qa_requests=len(rows),
                  complete={row['job_id'] for row in rows}=={job['job_id'] for job in frozen['jobs']},
                  maximum_completion_tokens=360448,
                  capacity_http_requests=len(read_rows(output/'capacity_checks.jsonl')),
                  actual_completion_tokens=sum(row.get('completion_tokens',0) for row in rows),
                  length_requests=sum(row['finish_reason']=='length' for row in rows),
                  explicit_final_requests=sum(row['final_extraction'].get('status')=='success' for row in rows),
                  transport_failures=sum(not row['transport_success'] for row in rows),
                  cases=[dict(case_id=case['case_id'], purpose=case['purpose'],
                              old_final=case['old_final_extraction'],
                              new=[row for row in rows if row['case_id']==case['case_id']]) for case in frozen['cases']])
    (output/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('plan','verify','run','summary'))
    cli.add_argument('--output-dir', type=Path, default=OUT)
    cli.add_argument('--artifact-dir', type=Path, default=ART)
    cli.add_argument('--parser', default=PARSER)
    cli.add_argument('--endpoint', default='http://127.0.0.1:8046/v1')
    cli.add_argument('--concurrency', type=int, default=2)
    args = cli.parse_args()
    if args.action=='plan':
        result=plan(args.output_dir,args.artifact_dir,args.parser)
    elif args.action=='verify':
        result=verify(args.output_dir,args.parser)
    elif args.action=='summary':
        result=summary(args.output_dir,args.parser)
    else:
        run(args.output_dir,args.endpoint,args.concurrency,args.parser);return
    print(json.dumps(dict(action=args.action, cases=[dict(case_id=case['case_id'], purpose=case['purpose'])
                     for case in result.get('cases',[])], jobs=len(result.get('jobs',[])),
                          maximum_completion_tokens=result.get('maximum_new_completion_tokens'), passed=True), ensure_ascii=False))


if __name__=='__main__':
    main()
