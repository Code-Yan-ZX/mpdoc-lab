"""Bounded source-grounded adjudication using immutable T057 DocLens wires.

No scorer or service is started here. A durable journal records each HTTP start
and end. An uncertain physical request stops the entire run without retry.
"""
from __future__ import annotations

import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from src.t021_revision.response import extract_final
from src.t053.runtime import listener_owned, process_start_ticks
from src.t059.source import load_case, image_inventory, rows

OLD_SENTENCE = ('Despite we are tackling document understanding, the target document will only be presented to the previous agents, but not you. So your primary objective is not to solve the problem from scratch yourself, but to examine the existing analyses, and find the correct answer.')
NEW_SENTENCE = ('The provided document pages are available to you. Examine the existing analyses alongside the provided source pages, and find the correct answer.')
PLANNER = {
    'C': 'Select one page for an ordinary reread relevant to the question. State a concise general question to guide rereading that page.',
    'D': 'Compare the candidate answers and their reasoning. Select one page and formulate a concrete visual or textual check that could distinguish a disagreement, or test a shared premise if candidates agree. Do not treat an unmentioned observation as a contradiction.',
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def data_spec(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as file:
        file.write(data); file.flush(); os.fsync(file.fileno())
    return {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()}


def read_spec(spec, compressed=False):
    data = Path(spec['path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec['sha256']:
        raise RuntimeError('Wire hash mismatch')
    try:
        return json.loads(gzip.decompress(data) if compressed else data)
    except (UnicodeDecodeError, ValueError):
        if compressed:
            raise
        return None


def append(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as file:
        file.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n')
        file.flush(); os.fsync(file.fileno())


def base_payload(case, plan, max_tokens):
    request = case['historical_adjudicator_request']
    payload = {k: copy.deepcopy(v) for k,v in request.items() if k != 'messages'}
    payload.update(model=plan['model_alias'], n=1, max_tokens=max_tokens, temperature=0,
                   stream=False, seed=case['historical_seed'],
                   chat_template_kwargs={'enable_thinking': False})
    return payload


def candidate_messages(case):
    messages = case['historical_adjudicator_request']['messages']
    system = next(m['content'] for m in messages if m['role']=='system')
    user = copy.deepcopy(next(m['content'] for m in messages if m['role']=='user'))
    if system.count(OLD_SENTENCE) != 1 or not isinstance(user, list):
        raise ValueError('Historical original prompt shape changed')
    return system.replace(OLD_SENTENCE, NEW_SENTENCE), user


def planner_payload(case, plan, arm):
    _, candidates = candidate_messages(case)
    pages = [p['page'] for p in case['page_pool']]
    text = (PLANNER[arm] + '\nAvailable physical pages: ' + ', '.join(map(str, pages)) +
            '\nChoose exactly one page from this list. Do not assume you have seen the page. '
            'Return only JSON: {"page": integer, "check": "concise question"}.')
    payload = base_payload(case, plan, plan['limits']['planner_max_tokens'])
    payload['messages'] = [dict(role='system', content='You plan one follow-up page inspection for document question answering.'),
                           dict(role='user', content=candidates + [dict(type='text', text=text)])]
    return payload


def choose_page(body, pool):
    fallback = pool[0]['page']
    try:
        choice = body['choices'][0]
        value = json.loads(choice['message']['content'])
        page, check = value['page'], value['check']
        if type(page) is not int or page not in {x['page'] for x in pool}:
            raise ValueError('page outside original sampler pool')
        if not isinstance(check, str) or not check.strip() or len(check) > 500:
            raise ValueError('invalid check')
        return dict(page=page, check=check.strip(), fallback=False, fallback_reason=None)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return dict(page=fallback, check='Reread this page for evidence relevant to the question and candidates.',
                    fallback=True, fallback_reason=str(exc))


def adjudication_payload(case, plan, arm, selected=None):
    system, candidates = candidate_messages(case)
    pool = case['page_pool']
    if arm == 'B':
        selected_pages = pool
        instruction = 'Use the following original document pages and their extracted Markdown in your adjudication.'
    elif arm in ('C', 'D') and selected:
        selected_pages = [next(p for p in pool if p['page']==selected['page'])]
        instruction = 'Use this original document page and its extracted Markdown. Check: ' + selected['check']
    else:
        raise ValueError('Invalid final adjudication arm/selection')
    parts = candidates + [dict(type='text', text=instruction)]
    for page in selected_pages:
        parts.extend(copy.deepcopy(page['parts']))
    payload = base_payload(case, plan, plan['limits']['final_max_tokens'])
    payload['messages'] = [dict(role='system',content=system), dict(role='user',content=parts)]
    if len(image_inventory(parts)) > plan['limits']['max_images']:
        raise ValueError('Original full-page images exceed frozen image budget')
    return payload


def inspect_case(case):
    return dict(sample_id=case['sample_id'], split=case['split'], pdf_sha256=case['pdf_sha256'],
                physical_pages=[p['page'] for p in case['page_pool']],
                full_page_images=[image_inventory(p['parts'])[0] for p in case['page_pool']],
                original_sampler_images=case['image_inventory'],
                original_sampler_request=case['historical_sampler_request'],
                original_adjudicator_request=case['historical_adjudicator_request_spec'])


def check_service(plan, plan_sha, art):
    service = plan['service']
    ready_path = Path(art) / 'services/reader/server_ready.json'
    ready = ready_path.read_bytes()
    receipt = json.loads(ready)
    if receipt['plan_sha256'] != plan_sha or receipt['config'] != service:
        raise RuntimeError('Ready receipt does not match the frozen plan')
    models = receipt['models_response']['data']
    if not any(m.get('id') == service['model_alias'] and m.get('root') == service['model_path'] for m in models):
        raise RuntimeError('Ready receipt has a different model alias or model root')
    if process_start_ticks(receipt['pid']) != receipt['proc_start_ticks'] or not listener_owned(receipt['pid'], service['port']):
        raise RuntimeError('Owned model service no longer live')
    if plan['endpoint'] != f"http://127.0.0.1:{service['port']}/v1/chat/completions":
        raise RuntimeError('Unexpected endpoint')
    return dict(pid=receipt['pid'], proc_start_ticks=receipt['proc_start_ticks'],
                ready_path=str(ready_path), ready_sha256=hashlib.sha256(ready).hexdigest())


def checked_http(body, end):
    """Same rules for a new physical response and a resumed response."""
    status = end['status_code']
    if status != 200 or not isinstance(body, dict):
        raise RuntimeError('Non-200 or invalid response received; stop without assigning a score')
    usage = body.get('usage')
    if (not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0
            for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
            or usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']):
        raise RuntimeError('Missing or inconsistent usage; stop with raw response retained')
    return body


class Journal:
    def __init__(self, plan, plan_sha, out, art):
        self.plan, self.plan_sha = plan, plan_sha
        self.out, self.art = Path(out), Path(art)
        self.path = self.out / 'generation_requests.jsonl'
        events = rows(self.path) if self.path.exists() else []
        self.starts, self.ends = {}, {}
        for event in events:
            if event['plan_sha256'] != plan_sha or event['event'] not in ('start', 'end'):
                raise RuntimeError('Foreign or invalid journal event')
            target = self.starts if event['event']=='start' else self.ends
            if event['request_id'] in target: raise RuntimeError('Duplicate journal event')
            target[event['request_id']] = event
        if self.starts.keys() != self.ends.keys() or any(x['outcome'] != 'received' for x in self.ends.values()):
            raise RuntimeError('Unresolved physical request; stop without automatic retry')
        self.by_key = {}
        for rid, start in self.starts.items():
            key = (start['sample_id'], start['arm'], start['stage'])
            if key in self.by_key: raise RuntimeError('Duplicate request stage')
            self.by_key[key] = (start, self.ends[rid])
            end = self.ends[rid]
            if any(end.get(k) != start.get(k) for k in
                   ('request_id','sample_id','arm','stage','payload_sha256','plan_sha256')):
                raise RuntimeError('Journal start/end identity mismatch')
            if digest(read_spec(start['request'], True)) != start['payload_sha256']:
                raise RuntimeError('Journal request identity mismatch')
            checked_http(read_spec(end['response']), end)

    def call(self, case, arm, stage, payload):
        key = (case['sample_id'], arm, stage)
        if key in self.by_key:
            start, end = self.by_key[key]
            if start['payload_sha256'] != digest(payload): raise RuntimeError('Replay payload differs')
            return checked_http(read_spec(end['response']),end), end
        if len(self.starts) >= self.plan['limits']['generation_http'] or time.time() >= self.plan['deadline_unix']:
            raise RuntimeError('Frozen physical-request budget or deadline exhausted')
        identity = check_service(self.plan,self.plan_sha,self.art)
        rid=uuid.uuid4().hex
        location = self.art / 'wire' / case['sample_id'] / arm / rid
        request_bytes = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
        spec = data_spec(location.with_suffix('.request.json.gz'), gzip.compress(request_bytes, mtime=0))
        images = image_inventory([part for msg in payload['messages'] if isinstance(msg['content'], list) for part in msg['content']])
        start = dict(event='start', request_id=rid, plan_sha256=self.plan_sha, sample_id=case['sample_id'],
                     split=case['split'], arm=arm, stage=stage, payload_sha256=digest(payload),
                     request=spec, images=images, service_identity=identity, unix=time.time())
        append(self.path, start); self.starts[rid]=start
        began=time.monotonic()
        try:
            import httpx
            remaining = self.plan['deadline_unix'] - time.time()
            with httpx.Client(timeout=httpx.Timeout(min(1800,remaining),connect=min(30,remaining)),trust_env=False) as client:
                response=client.post(self.plan['endpoint'],json=payload)
            raw = response.content
            response_spec=data_spec(location.with_suffix('.response.bin'),raw)
            try: body=json.loads(raw)
            except ValueError: body=None
            end=dict(start,event='end',outcome='received',status_code=response.status_code,
                     response=response_spec, seconds=time.monotonic()-began, unix=time.time(),
                     usage=body.get('usage') if isinstance(body,dict) else None,
                     finish_reasons=[x.get('finish_reason') for x in (body.get('choices',[]) if isinstance(body,dict) else [])])
            append(self.path,end); self.ends[rid]=end; self.by_key[key]=(start,end)
            return checked_http(body,end),end
        except BaseException as exc:
            if rid not in self.ends:
                end=dict(start,event='end',outcome='unknown',error_type=type(exc).__name__,
                         seconds=time.monotonic()-began,unix=time.time())
                append(self.path,end); self.ends[rid]=end
            raise


def final_result(case, arm, body, end, selected, plan_sha):
    try:
        choice=body['choices'][0]; raw=choice['message']['content']
        parsed=extract_final(raw,finish_reason=choice.get('finish_reason'))
    except (KeyError, IndexError, TypeError):
        raw=''; parsed=extract_final('')
        choice={}
    return dict(sample_id=case['sample_id'], split=case['split'], pdf_sha256=case['pdf_sha256'], arm=arm,
                plan_sha256=plan_sha, predicted_answer=parsed['answer'],
                execution_status='success' if parsed['status']=='success' else 'failed',
                known_execution_failure=parsed['status']!='success', outcome_known=True,
                final_extraction=parsed, final_finish_reason=choice.get('finish_reason'),
                source_pages=[p['page'] for p in case['page_pool']] if arm=='B' else [selected['page']],
                selection=selected, final_request_id=end['request_id'], raw_final_response=raw)


def require_interface_gate(plan, plan_sha, out, results):
    """Require complete interface observations plus an explicit reviewer gate."""
    interface = plan['samples']['interface']
    if len(interface) != 2 or len(set(interface)) != 2:
        raise RuntimeError('Frozen plan must contain two distinct interface cases')
    wanted = {(sid, arm) for sid in interface for arm in ('B', 'C', 'D')}
    observed = [r for r in results if (r.get('sample_id'), r.get('arm')) in wanted]
    if len(observed) != 6 or {(r['sample_id'],r['arm']) for r in observed} != wanted:
        raise RuntimeError('Interface requires exactly six unique completed result records')
    if any(r.get('plan_sha256') != plan_sha or r.get('split') != 'interface' for r in observed):
        raise RuntimeError('Interface result plan or split mismatch')
    if sum(r.get('execution_status') == 'success' for r in observed) < 5:
        raise RuntimeError('At least five interface results must have a successful terminal')
    for row in observed:
        if row['arm'] in ('C','D'):
            selection = row.get('selection')
            if (not isinstance(selection,dict) or type(selection.get('fallback')) is not bool
                    or type(selection.get('page')) is not int
                    or not selection.get('request_id')):
                raise RuntimeError('Interface selected page or fallback record is missing')
    path = Path(out)/'interface_gate.json'
    if not path.exists():
        raise RuntimeError('Manual interface gate is missing')
    gate = json.loads(path.read_text())
    if gate.get('plan_sha256') != plan_sha or gate.get('passed') is not True:
        raise RuntimeError('Manual interface gate does not pass the current frozen plan')


def run(plan_path, split, out, art):
    raw=Path(plan_path).read_bytes(); plan=json.loads(raw); plan_sha=hashlib.sha256(raw).hexdigest()
    if plan['schema'] != 't059-v1' or split not in ('interface','formal'):
        raise ValueError('Plan schema or split invalid')
    if plan['model_alias'] != plan['service']['model_alias']:
        raise ValueError('Model alias does not match frozen service')
    manifest=plan.get('manifest')
    if not isinstance(manifest,dict) or not manifest:
        raise ValueError('Frozen source manifest is required')
    for path, expected in manifest.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Frozen source manifest mismatch: ' + path)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        journal=Journal(plan,plan_sha,out,art)
        result_file=out/'results.jsonl'
        result_rows=rows(result_file) if result_file.exists() else []
        existing={(r['sample_id'],r['arm']):r for r in result_rows}
        if len(existing) != len(result_rows): raise RuntimeError('Duplicate result record')
        if any(r['plan_sha256'] != plan_sha for r in existing.values()): raise RuntimeError('Foreign result')
        if split == 'formal': require_interface_gate(plan,plan_sha,out,result_rows)
        identity=check_service(plan,plan_sha,art)
        bound=out/'services/reader/bound.json'
        value=dict(plan_sha256=plan_sha,service_identity=identity)
        if bound.exists():
            if json.loads(bound.read_text()) != value:
                raise RuntimeError('Experiment already bound to a different service identity')
        else:
            bound.parent.mkdir(parents=True,exist_ok=True)
            temp=bound.with_suffix('.tmp')
            temp.write_text(json.dumps(value,sort_keys=True)+'\n')
            os.replace(temp,bound)
        for sid in plan['samples'][split]:
            case=load_case(sid)
            if case['split'] != split: raise RuntimeError('Plan split differs from public case')
            for arm in ('B','C','D'):
                if (sid,arm) in existing: continue
                selected=None
                if arm in ('C','D'):
                    body,event=journal.call(case,arm,'plan',planner_payload(case,plan,arm))
                    selected=choose_page(body,case['page_pool']); selected['request_id']=event['request_id']
                body,event=journal.call(case,arm,'final',adjudication_payload(case,plan,arm,selected))
                result=final_result(case,arm,body,event,selected,plan_sha)
                append(result_file,result); existing[(sid,arm)]=result
                print(json.dumps(dict(completed=sid,arm=arm,status=result['execution_status']),ensure_ascii=False),flush=True)
