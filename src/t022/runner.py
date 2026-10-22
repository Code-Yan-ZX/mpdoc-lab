"""Execute only the frozen T022 paired pilot; no baseline generation or retries.

The caller starts the owned runtime separately. Every HTTP generation has an
immutable request/response wire artifact and a start/end journal. Interrupted
requests or results require explicit inspection before any resume.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid

from src.t021_revision.response import extract_final

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'research/results/T022/pilot'
ART = Path('/home/yzx/doct/artifacts/T022/pilot')
_LOCK = threading.Lock()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, path.open('a', encoding='utf-8') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n')
        handle.flush()
        import os
        os.fsync(handle.fileno())
        fcntl.flock(handle, fcntl.LOCK_UN)


def rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT/p


def load_payload(path, expected):
    path = resolve(path)
    stored = path.read_bytes()
    body = gzip.decompress(stored) if str(path).endswith('.gz') else stored
    # Both conventions occur in old manifests; explicitly record which hash was
    # bound, and always hash actual uncompressed HTTP bytes separately.
    scope = 'http_bytes' if sha(body) == expected else 'stored_file_bytes'
    require(sha(body) == expected or sha(stored) == expected, f'Frozen payload hash changed: {path}')
    return json.loads(body), {'path':str(path), 'stored_sha256':sha(stored),
                              'body_sha256':sha(body), 'expected_sha256':expected, 'expected_scope':scope}


def flatten(payload):
    result = copy.deepcopy(payload)
    extra = result.pop('extra_body', {})
    require(isinstance(extra, dict), 'extra_body must be an object')
    for key, value in extra.items():
        require(key not in result or result[key] == value, f'Ambiguous extra_body field: {key}')
        result[key] = value
    return result


def validate_payload(payload, seed):
    require(payload.get('max_tokens') == 4096, 'Pilot must use max_tokens=4096')
    require(payload.get('temperature') == 0, 'Pilot must use temperature=0')
    require(payload.get('seed') == seed, 'Frozen seed differs from job identity')
    require(payload.get('chat_template_kwargs', {}).get('enable_thinking') is False,
            'Native thinking must explicitly be disabled')
    require(not payload.get('stream'), 'Streaming is not a frozen pilot mode')
    require(payload.get('n', 1) == 1, 'Each physical request must return one completion')
    require(isinstance(payload.get('messages'), list) and payload['messages'], 'No frozen messages')


def image_hashes(payload):
    values = []
    for message in payload.get('messages', []):
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get('type') != 'image_url':
                continue
            url = part.get('image_url', {}).get('url', '')
            require(url.startswith('data:') and ';base64,' in url, 'Only frozen inline images are allowed')
            values.append(sha(base64.b64decode(url.split(';base64,', 1)[1], validate=True)))
    return values


def substitute(template, raw):
    """Replace the unique literal marker anywhere in the chat text, verbatim."""
    result = copy.deepcopy(template)
    require(encoded(template).count(b'{SUPPLEMENT}') == 1,
            'Stage2 payload must contain exactly one {SUPPLEMENT} placeholder')
    count = 0
    for message in result['messages']:
        content = message.get('content')
        if isinstance(content, str):
            count += content.count('{SUPPLEMENT}')
            message['content'] = content.replace('{SUPPLEMENT}', raw)
        elif isinstance(content, list):
            for part in content:
                if part.get('type') == 'text':
                    count += part.get('text', '').count('{SUPPLEMENT}')
                    part['text'] = part.get('text', '').replace('{SUPPLEMENT}', raw)
    require(count == 1, 'Stage2 marker must be in a message text field')
    return result


def generation_limit(plan):
    return plan.get('config', {}).get('budgets', {}).get('max_generation_requests', 144)


def source_bindings(plan):
    bindings = []
    for value in (plan.get('source_sha256'), plan.get('config', {}).get('source_sha256'), plan.get('sources')):
        if isinstance(value, dict):
            for path, spec in value.items():
                expected = spec.get('sha256') if isinstance(spec, dict) else spec
                if isinstance(expected, str):
                    bindings.append((path, expected))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and item.get('path') and item.get('sha256'):
                    bindings.append((item['path'], item['sha256']))
    return bindings


def verify(output=OUT):
    output = Path(output)
    plan_path = output/'plan.json'
    plan = json.loads(plan_path.read_text())
    plan_hash = sha(plan_path.read_bytes())
    config = plan.get('config', {})
    endpoint = config.get('endpoint', 'http://127.0.0.1:8047/v1').rstrip('/')
    require(endpoint == 'http://127.0.0.1:8047/v1', 'Only frozen owned GPU2/8047 endpoint is allowed')
    require(config.get('context', config.get('budgets', {}).get('context', 131072)) == 131072, 'Unexpected context budget')
    frozen = json.loads((output/'freeze.json').read_text())
    require(frozen.get('plan_sha256') == plan_hash, 'Independent freeze does not bind this plan')
    bindings = source_bindings(frozen)
    require(bool(bindings), 'Independent freeze has no source hash bindings')
    for path, expected in bindings:
        require(sha(resolve(path).read_bytes()) == expected, f'Frozen source changed: {path}')
    cases = {case['sample_id']:case for case in plan['cases']}
    require(len(cases) == len(plan['cases']), 'Duplicate frozen case identity')
    for case in cases.values():
        for path_key, hash_key in (('pdf_path','pdf_sha256'), ('baseline_trace_path','baseline_trace_sha256')):
            if case.get(path_key) and case.get(hash_key):
                require(sha(resolve(case[path_key]).read_bytes()) == case[hash_key], f'Frozen evidence changed: {case[path_key]}')
        for record in case.get('page_images', []):
            require(sha(resolve(record['path']).read_bytes()) == record['sha256'], 'Frozen page image changed')
    jobs = plan['jobs']
    require(len({job['job_id'] for job in jobs}) == len(jobs), 'Duplicate frozen job_id')
    require(len({(job['sample_id'], job['arm']) for job in jobs}) == len(jobs), 'Duplicate sample/arm job')
    require(len(jobs)*2 <= generation_limit(plan), 'Frozen jobs exceed generation budget')
    per_case = {}
    paired_arms = {}
    for job in jobs:
        require(job['sample_id'] in cases, 'Job has no frozen evidence case')
        require(job['arm'] in ('ordinary','fact_first'), 'Unknown pilot arm')
        require(job['split'] in ('dev','confirm'), 'Unknown pilot split')
        first, _ = load_payload(job['stage1_payload_path'], job['stage1_payload_sha256'])
        second, _ = load_payload(job['stage2_template_path'], job['stage2_template_sha256'])
        first, second = flatten(first), flatten(second)
        validate_payload(first, job['seed']); validate_payload(second, job['seed'])
        require(image_hashes(first) == job['image_sha256'], 'Actual stage1 images differ from evidence identity')
        substitute(second, '')
        fingerprint = {'pages':job['pages'], 'image_sha256':job['image_sha256'], 'seed':job['seed'], 'split':job['split'],
                       'stage2_template_sha256':sha(encoded(second))}
        paired_arms.setdefault(job['sample_id'],set()).add(job['arm'])
        if job['sample_id'] in per_case:
            require(per_case[job['sample_id']] == fingerprint, 'Paired arms use different evidence or seed')
        per_case[job['sample_id']] = fingerprint
    require(all(arms == {'ordinary','fact_first'} for arms in paired_arms.values()), 'Every case must retain both paired arms')
    prior = rows(output/'results.jsonl')
    require(len({v['job_id'] for v in prior}) == len(prior), 'Duplicate result rows')
    allowed = {j['job_id'] for j in jobs}
    require(all(v['job_id'] in allowed and v.get('plan_sha256') == plan_hash for v in prior), 'Prior result identity/plan mismatch')
    events = rows(output/'requests.jsonl')
    starts = {v['request_id']:v for v in events if v['event']=='start'}
    ends = {v['request_id']:v for v in events if v['event']=='end'}
    require(len(starts) == sum(v['event']=='start' for v in events), 'Duplicate physical request start')
    require(len(ends) == sum(v['event']=='end' for v in events), 'Duplicate physical request end')
    require(starts.keys() == ends.keys(), 'Unfinished physical request; inspect ledger before resume')
    done = {v['job_id'] for v in prior}
    require(all(v['job_id'] in done for v in starts.values()), 'Completed physical call lacks final job result; inspect before resume')
    require(all(v.get('plan_sha256') == plan_hash for v in events), 'Request ledger plan mismatch')
    return plan, plan_hash


def wire(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'xb') as handle:
        handle.write(data)
    return {'path':str(path), 'sha256':sha(data), 'stored_sha256':sha(path.read_bytes())}


def capacity(client, payload, job, stage, output, artifact, plan_hash):
    body = encoded(payload)
    started = time.time()
    url = 'http://127.0.0.1:8047/tokenize'
    record = {'job_id':job['job_id'],'sample_id':job['sample_id'],'arm':job['arm'],'split':job['split'],
              'stage':stage,'plan_sha256':plan_hash,'payload_sha256':sha(body),'url':url,
              'unix':started,'context':131072,'max_tokens':4096,'generated_model_answers':0}
    try:
        response = client.post(url, content=body, headers={'Content-Type':'application/json'})
        saved = wire(artifact/'capacity'/(uuid.uuid4().hex+'.response.json.gz'), response.content)
        data = response.json() if response.status_code == 200 else {}
        count = data.get('count')
        fits = type(count) is int and count+4096 <= 131072
        record.update(status_code=response.status_code, prompt_tokens=count, fits_context=fits,
                      response_path=saved['path'], response_sha256=saved['sha256'])
    except Exception as exc:
        record.update(error=repr(exc), fits_context=False)
    record['elapsed_seconds'] = time.time()-started
    append(output/'capacity_checks.jsonl', record)
    require(record['fits_context'], f'Stage{stage} capacity validation failed; no generation for this stage')
    return record


def generate(client, payload, job, stage, output, artifact, plan_hash):
    body = encoded(payload)
    request_id = 't022-'+uuid.uuid4().hex
    saved = wire(artifact/'wire'/(request_id+'.request.json.gz'), body)
    started = time.time()
    start = {'event':'start','request_id':request_id,'job_id':job['job_id'],'sample_id':job['sample_id'],
             'split':job['split'],'arm':job['arm'],'stage':stage,'plan_sha256':plan_hash,
             'unix':started,'started_unix':started,'payload_sha256':sha(body),
             'request_sha256':saved['sha256'],'request_path':saved['path'],
             'url':'http://127.0.0.1:8047/v1/chat/completions','max_tokens':4096,'enable_thinking':False,
             'image_sha256':image_hashes(payload),'seed':job['seed']}
    append(output/'requests.jsonl', start)
    end = {**start,'event':'end'}
    raw, finish = '', None
    try:
        response = client.post(start['url'], content=body,
                     headers={'Content-Type':'application/json','Authorization':'Bearer EMPTY'})
        saved_response = wire(artifact/'wire'/(request_id+'.response.json.gz'), response.content)
        end.update(status_code=response.status_code, response_path=saved_response['path'], response_sha256=saved_response['sha256'])
        data = response.json()
        choices = data.get('choices', [])
        choice = choices[0] if choices else {}
        raw = choice.get('message', {}).get('content') or ''
        require(isinstance(raw, str), 'Response content is not a text string')
        finish = choice.get('finish_reason')
        end.update(usage=data.get('usage'), finish_reason=finish, raw_content_sha256=sha(raw.encode()),
                   choices_count=len(choices), server_error=data.get('error'))
        require(response.status_code==200 and bool(choices), f'Generation HTTP/choices failure: {response.status_code}')
    except Exception as exc:
        end['error'] = repr(exc)
    finally:
        end.update(ended_unix=time.time(),elapsed_seconds=time.time()-started)
        append(output/'requests.jsonl', end)
    return {'request_id':request_id,'raw_content':raw,'finish_reason':finish,
            'transport_success':end.get('status_code')==200 and not end.get('error'),
            'usage':end.get('usage'),'http_seconds':end['elapsed_seconds'],
            'request_path':start['request_path'],'request_sha256':start['request_sha256'],
            'response_path':end.get('response_path'),'response_sha256':end.get('response_sha256'),
            'payload_sha256':sha(body),'image_sha256':start['image_sha256'],'error':end.get('error')}


def execute(job, output, artifact, plan_hash):
    import httpx
    started = time.time()
    first, first_binding = load_payload(job['stage1_payload_path'],job['stage1_payload_sha256'])
    template, second_binding = load_payload(job['stage2_template_path'],job['stage2_template_sha256'])
    first, template = flatten(first), flatten(template)
    stages = {}
    failure = None
    with httpx.Client(trust_env=False, timeout=1800, follow_redirects=False) as client:
        try:
            check1 = capacity(client,first,job,1,output,artifact,plan_hash)
            stages['stage1'] = generate(client,first,job,1,output,artifact,plan_hash)
            stages['stage1']['capacity_check'] = check1
            require(stages['stage1']['transport_success'], 'Stage1 transport failed')
            second = substitute(template,stages['stage1']['raw_content'])
            validate_payload(second,job['seed'])
            check2 = capacity(client,second,job,2,output,artifact,plan_hash)
            stages['stage2'] = generate(client,second,job,2,output,artifact,plan_hash)
            stages['stage2']['capacity_check'] = check2
            require(stages['stage2']['transport_success'], 'Stage2 transport failed')
        except Exception as exc:
            failure = repr(exc)
    final = stages.get('stage2',{})
    parsed = extract_final(final.get('raw_content',''),finish_reason=final.get('finish_reason'))
    usage = {'prompt_tokens':0,'completion_tokens':0,'total_tokens':0,'unknown_usage_calls':0}
    for stage in stages.values():
        data = stage.get('usage')
        if not isinstance(data,dict) or data.get('prompt_tokens') is None or data.get('completion_tokens') is None:
            usage['unknown_usage_calls'] += 1
        else:
            usage['prompt_tokens'] += data['prompt_tokens']
            usage['completion_tokens'] += data['completion_tokens']
            usage['total_tokens'] += data.get('total_tokens',data['prompt_tokens']+data['completion_tokens'])
    result = {'job_id':job['job_id'],'sample_id':job['sample_id'],'split':job['split'],'arm':job['arm'],
      'plan_sha256':plan_hash,'predicted_answer':parsed['answer'] if not failure else '',
      'execution_status':'success' if not failure and parsed['status']=='success' else 'failed',
      'final_extraction':parsed,'error':failure,'stage1':stages.get('stage1'),'stage2':stages.get('stage2'),
      'stage1_payload_binding':first_binding,'stage2_template_binding':second_binding,
      'request_ids':[v['request_id'] for v in stages.values()],'calls':len(stages),'usage':usage,
      **{k:usage[k] for k in ('prompt_tokens','completion_tokens','unknown_usage_calls')},
      'pages':job['pages'],'pages_for_qa':job['pages'],'image_sha256':job['image_sha256'],
      'evidence_paths':job.get('evidence_paths',job.get('page_paths',[])),
      'page_images':job.get('page_images',[]),'pdf_path':job.get('pdf_path'),'pdf_sha256':job.get('pdf_sha256'),
      'reading_pages':len(job['pages']) if stages.get('stage1') else 0,
      'image_exposures':sum(len(v['image_sha256']) for v in stages.values()),
      'model_http_seconds':sum(v['http_seconds'] for v in stages.values()),
      'elapsed_seconds':time.time()-started,'seed':job['seed'],'native_thinking':False,
      'final_finish_reason':final.get('finish_reason')}
    append(output/'results.jsonl',result)
    print(json.dumps({k:result[k] for k in ('job_id','sample_id','arm','execution_status','calls')}) ,flush=True)
    return result


def run(split, limit_cases=None, workers=4, output=OUT):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    require(1<=workers<=6,'Use 1–6 generation workers')
    with (output/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan, plan_hash = verify(output)
        done = {v['job_id'] for v in rows(output/'results.jsonl')}
        selected = [j for j in plan['jobs'] if j['split']==split]
        ids = list(dict.fromkeys(j['sample_id'] for j in selected))
        if limit_cases is not None:
            require(limit_cases>0,'limit-cases must be positive')
            ids = ids[:limit_cases]
        selected = [j for j in selected if j['sample_id'] in set(ids) and j['job_id'] not in done]
        starts = sum(v['event']=='start' for v in rows(output/'requests.jsonl'))
        require(starts+2*len(selected)<=generation_limit(plan), 'Generation hard limit exceeded')
        case_by_id = {case['sample_id']:case for case in plan['cases']}
        selected = [{**job, 'page_images':case_by_id[job['sample_id']].get('page_images',[]),
                     'evidence_paths':[v['path'] for v in case_by_id[job['sample_id']].get('page_images',[])],
                     'pdf_path':case_by_id[job['sample_id']].get('pdf_path'),
                     'pdf_sha256':case_by_id[job['sample_id']].get('pdf_sha256')} for job in selected]
        artifact = Path(plan.get('artifact_dir',str(ART)))
        require(artifact.resolve().is_relative_to(ART.resolve()),'Unexpected wire artifact destination')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(execute,j,output,artifact,plan_hash) for j in selected]
            for future in as_completed(futures):
                future.result()
        verify(output)
        return {'split':split,'new_jobs':len(selected),'completed_jobs':len(rows(output/'results.jsonl')),
                'planned_jobs':len(plan['jobs']),'plan_sha256':plan_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('verify','run','status'))
    parser.add_argument('--split',choices=('dev','confirm'))
    parser.add_argument('--limit-cases',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    if args.action=='run':
        require(args.split is not None,'run requires --split')
        value = run(args.split,args.limit_cases,args.workers,args.output)
    else:
        plan, plan_hash = verify(args.output)
        value = {'status':'verified','plan_sha256':plan_hash,'planned_jobs':len(plan['jobs']),
                 'completed_jobs':len(rows(args.output/'results.jsonl')),
                 'physical_generation_calls':sum(v['event']=='start' for v in rows(args.output/'requests.jsonl'))}
    print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
