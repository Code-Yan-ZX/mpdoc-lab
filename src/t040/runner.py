"""T040 single-concurrency, source-identical three-arm execution.

Import/check performs no GPU, model or HTTP operations. Runtime owns the local
service; this module only consumes a separately frozen prepared manifest. Raw
received bytes are durable before parsing or deterministic program execution.
Unknown HTTP state blocks all re-entry, and dev/formal requests are never retried.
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
import os
from pathlib import Path
import re
import signal
import threading
import time
import uuid

from src.t040 import runtime

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path(runtime.MODEL)
SEED = 40001
EXPECTED = dict(interface=6, dev=12, formal=96)
CAPS = dict(interface=8, dev=12, formal=96)
EVALUATOR_SHA256 = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
RULES = dict(version='t040_runner_v1', seed=SEED, model='docmemo-model',
    temperature=.1,top_p=.001,output_token_ceiling=8192,enable_thinking=False,
    max_images=8,text_token_cap=49152,visual_token_cap=65536,context_tokens=131072,
    formal_questions=32,dev_questions=4,interface_questions=2,arms=['A','B','C'],
    physical_caps=CAPS,study_physical_hard_cap=116,concurrency=1,
    request_timeout_seconds=300,unknown_transport='block_resume_no_retry',
    dev_retry=False,formal_retry=False,interface_max_technical_retries=2,
    deduplication='only_native_numeric_inventory_empty_C_exact_B_payload_alias')


def encoded(value):
    return runtime.encoded(value)


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


RULES_SHA256=digest(RULES)


def sha(path):
    return runtime.sha(path)


def _need(ok,message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_bytes())


def _absolute(path):
    return runtime._absolute(path)


def _bound_file(path,expected):
    target=_absolute(path)
    _need(runtime._hash(expected) and target.is_file() and sha(target)==expected,'Frozen input SHA differs')
    return target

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



def _payload(job,manifest):
    path=_absolute(job['payload_path']);body=path.read_bytes()
    _need(runtime._hash(job['request_sha256']) and hashlib.sha256(body).hexdigest()==job['request_sha256'],
          'Prepared exact wire SHA differs')
    payload=json.loads(body)
    _need(encoded(payload)==body,'Payload must use canonical frozen wire bytes without newline')
    _need(set(payload)=={'model','messages','max_tokens','temperature','top_p','seed','chat_template_kwargs'} and
          payload.get('model')=='docmemo-model' and payload.get('seed')==SEED and
          payload.get('max_tokens')==8192 and payload.get('temperature')==.1 and payload.get('top_p')==.001 and
          payload.get('chat_template_kwargs')=={'enable_thinking':False},'Model/decode/seed changed')
    messages=payload['messages']
    _need(isinstance(messages,list) and len(messages)==1 and set(messages[0])=={'role','content'} and
          messages[0]['role']=='user','Require the fixed single user conversation')
    parts=messages[0]['content'];prefix=manifest['instructions'][job['prompt_arm']]+'\nINPUT:\n'
    _need(isinstance(parts,list) and len(parts)>=1 and isinstance(parts[0],dict) and
          set(parts[0])=={'type','text'} and parts[0].get('type')=='text' and
          isinstance(parts[0].get('text'),str) and parts[0]['text'].startswith(prefix),
          'Arm instruction or source delimiter differs')
    common=parts[0]['text'][len(prefix):]
    _need(hashlib.sha256(common.encode()).hexdigest()==job['common_source_text_sha256'] and
          digest(parts[1:])==job['common_rest_sha256'],'Common source text/image content changed')
    image_parts=[p for p in parts[1:] if p.get('type')=='image_url'];ims=job['image_measurements']
    _need(len(image_parts)==len(ims)==len(job['pages_for_qa']) and len(parts)==1+2*len(ims),
          'Require the same original page label/image pairs')
    for i,(page,im,part) in enumerate(zip(job['pages_for_qa'],ims,image_parts)):
        _need(parts[2*i+1]==dict(type='text',text=f"Physical PDF page {page}; image size ({im['width']}, {im['height']}).") and
              parts[2*i+2]==part and set(part)=={'type','image_url'} and
              set(part['image_url'])=={'url','detail'} and part['image_url']['detail']=='high',
              'Image order or physical page label differs')
        url=part['image_url']['url'];prefix_image='data:image/png;base64,'
        _need(isinstance(url,str) and url.startswith(prefix_image),'Whole PNG data URL required')
        png=base64.b64decode(url[len(prefix_image):],validate=True)
        _need(len(png)>=24 and png[:8]==b'\x89PNG\r\n\x1a\n' and png[12:16]==b'IHDR' and
              int.from_bytes(png[16:20],'big')==im['width'] and int.from_bytes(png[20:24],'big')==im['height'] and
              hashlib.sha256(png).hexdigest()==im['sha256'] and im['pdf_sha256']==job['pdf_sha256'] and
              im['page']==page and im['dpi']==150,'Original PNG dimensions/SHA/PDF/page binding differs')
    return body


def validate_manifest(manifest,*,verify_payloads=True):
    _need(manifest.get('schema_version')==1 and manifest.get('experiment')=='T040' and
          manifest.get('rules')==RULES and manifest.get('rules_sha256')==RULES_SHA256,
          'Foreign prepared manifest/rules')
    instructions=manifest.get('instructions')
    _need(isinstance(instructions,dict) and set(instructions)=={'A','B','C'} and
          all(isinstance(x,str) and x.strip() for x in instructions.values()) and len(set(instructions.values()))==3,
          'Three distinct fixed arm instructions required')
    jobs=manifest.get('jobs')
    _need(isinstance(jobs,list) and len(jobs)==114 and len({j['job_id'] for j in jobs})==114,'All114 logical jobs must be retained')
    counts=Counter((j['split'],j['arm']) for j in jobs)
    _need(counts==Counter({(s,a):n//3 for s,n in EXPECTED.items() for a in ('A','B','C')}),
          'Fixed32/4/2 three-arm denominator differs')
    samples={}
    for job in jobs:
        eligible=job.get('source_binding_eligible')
        _need(type(eligible) is bool and job.get('prompt_arm')==(job['arm'] if job['arm']!='C' or eligible else 'B') and
              job.get('execution_arm')==job['prompt_arm'],'Only native0 C can use the B prompt/executor')
        _need(eligible==bool(_tokens(job)),'Binding eligibility must equal the exposed native numeric inventory availability')
        _need(job['job_id']==job['sample_id']+':'+job['arm'] and job.get('seed')==SEED and
              job.get('physical_request_id')==job['request_sha256'] and runtime._hash(job['request_sha256']),
              'Prepared job identity/seed/physical mapping differs')
        _need(set(job['input'])=={'question','doc_id'} and isinstance(job['input']['question'],str) and
              digest(job['input']['question'])==job['question_sha256'] and runtime._hash(job['pdf_sha256']),
              'Public question/PDF input differs')
        _need(all(runtime._hash(job.get(k)) for k in ('common_source_text_sha256','common_rest_sha256','source_index_sha256')),
              'Missing common input/source index hash')
        pages=job['pages_for_qa'];ims=job['image_measurements'];b=job['budget']
        _need(isinstance(pages,list) and 1<=len(pages)<=8 and pages==sorted(set(pages)) and
              all(type(p) is int and p>0 for p in pages) and [im['page'] for im in ims]==pages,
              'Physical page order/count differs')
        _need(b.get('image_count')==len(pages) and type(b.get('source_text_tokens')) is int and
              0<=b['source_text_tokens']<=49152 and type(b.get('text_tokens')) is int and b['text_tokens']>=b['source_text_tokens'] and
              type(b.get('visual_tokens')) is int and 0<b['visual_tokens']<=65536 and
              b['visual_tokens']==sum(im['visual_tokens'] for im in ims) and
              type(b.get('input_tokens')) is int and b['input_tokens']>=max(b['text_tokens'],b['visual_tokens']) and
              b.get('output_token_ceiling')==8192 and b['input_tokens']+8192<=131072,
              'Prepared shared source/vision/total budget invalid')
        samples.setdefault(job['sample_id'],[]).append(job)
        if verify_payloads:
            _payload(job,manifest)
    _need(len(samples)==38 and len({js[0]['pdf_sha256'] for js in samples.values()})==38,
          'Require38 fixed distinct physical PDF cases')
    same=('split','pdf_sha256','question_sha256','input','pages_for_qa','source_index_path','source_index_sha256',
          'common_source_text_sha256','common_rest_sha256','image_measurements','source_binding_eligible')
    for js in samples.values():
        _need({j['arm'] for j in js}=={'A','B','C'} and all(all(j[k]==js[0][k] for k in same) for j in js),
              'Arms must have identical question, source IDs, pages and image bytes')
        arms={j['arm']:j for j in js}
        if not js[0]['source_binding_eligible']:
            _need(arms['B']['request_sha256']==arms['C']['request_sha256'] and
                  arms['B']['payload_path']==arms['C']['payload_path'], 'Native0 C must alias the complete B payload')
        else:
            _need(arms['B']['request_sha256']!=arms['C']['request_sha256'],'Eligible C cannot alias B')
    allowed_aliases=sum(not js[0]['source_binding_eligible'] for js in samples.values())
    _need(len({j['request_sha256'] for j in jobs})==114-allowed_aliases,
          'Only the frozen native0 B/C complete-payload aliases are allowed')
    return manifest


def load_plan(path,*,verify_payloads=True):
    """Verify small frozen inputs; runtime verifies full model weights once."""
    path=Path(path).resolve();plan,ph=runtime._basic_plan(path);frozen=_read(runtime.freeze_path(path))
    _need(frozen.get('schema_version')==1 and frozen.get('experiment')=='T040' and frozen.get('plan_sha256')==ph,
          'Runner plan/freeze differ')
    resources,sources=frozen.get('resources'),frozen.get('sources')
    _need(isinstance(resources,dict) and isinstance(sources,dict),'Missing frozen runner bindings')
    for name,expected in sources.items():
        _need(_absolute(name).stat().st_size<=4*1024*1024 and sha(name)==expected,'Frozen small source changed')
    from src.t040 import program
    for module in (__file__,runtime.__file__,program.__file__):
        name=str(Path(module).resolve())
        _need(sources.get(name)==sha(name),'Runner/runtime/program source is not frozen')
    for protocol in [plan.get('protocol'),*plan['amendments']]:
        _need(isinstance(protocol,dict) and sources.get(protocol.get('path'))==protocol.get('sha256') and
              sha(protocol['path'])==protocol['sha256'],'Protocol/amendment source is not frozen')
    reader=plan.get('reader');output=Path(plan['config']['artifact_dir']).resolve()/'reader'
    _need(isinstance(reader,dict) and _absolute(reader.get('output_dir'))==output,'Runner output cannot move/reset')
    mp=_absolute(reader.get('prepared_manifest_path'))
    _need(mp==output/'prepared_manifest.json' and resources.get(str(mp))==reader.get('prepared_manifest_sha256') and
          sha(mp)==reader['prepared_manifest_sha256'],'Prepared manifest is not bound by runtime freeze')
    manifest=_read(mp)
    _need(_manifest_hash(manifest)==reader['prepared_manifest_sha256'] and manifest.get('prepared_manifest_path')==str(mp),
          'Manifest canonical serialization/path differs')
    validate_manifest(manifest,verify_payloads=verify_payloads)
    bindings=manifest.get('input_sha256');source_bindings=manifest.get('source_sha256')
    _need(isinstance(bindings,dict) and bindings and isinstance(source_bindings,dict) and source_bindings,
          'Prepared source and input provenance required')
    for name,expected in source_bindings.items():
        _need(sources.get(name)==expected and sha(name)==expected,'Prepared source differs from freeze')
    for name,expected in bindings.items():
        _need(resources.get(name)==expected,'Prepared resource is absent from runtime freeze')
        _bound_file(name,expected)
    for job in manifest['jobs']:
        for name,expected in ((job['payload_path'],job['request_sha256']),
                              (job['source_index_path'],job['source_index_sha256'])):
            _need(bindings.get(name)==expected,'Every payload and exposed source index must be frozen')
    return plan,ph,manifest


_TOKEN_CACHE={}


def _tokens(job):
    """Only the frozen exposed-token projection may supply program operands."""
    path=_absolute(job['source_index_path']);stat=path.stat()
    key=(str(path),job['source_index_sha256'],stat.st_size,stat.st_mtime_ns)
    if key not in _TOKEN_CACHE:
        _bound_file(str(path),job['source_index_sha256']);index=_read(path)
        _need(index.get('sample_id')==job['sample_id'] and index.get('pdf_sha256')==job['pdf_sha256'] and
              isinstance(index.get('tokens'),dict),'Exposed numeric inventory provenance differs')
        _TOKEN_CACHE[key]=index['tokens']
    return _TOKEN_CACHE[key]


def normal_response(response_bytes,status_code,job=None):
    """Technical format and deterministic execution, never QA correctness."""
    result=dict(execution_status='failed',predicted_answer='',answer_type=None,
        final_finish_reason=None,reason=None,usage=None,technical_valid=False,technical_retryable=True,
        program_result=None)
    try:
        raw=json.loads(response_bytes)
    except (ValueError,UnicodeError,TypeError):
        result['reason']='invalid_response_json';return result
    if isinstance(raw,dict):
        usage=raw.get('usage')
        if isinstance(usage,dict) and all(type(usage.get(k)) is int and usage[k]>=0 for k in
              ('prompt_tokens','completion_tokens','total_tokens')) and usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens']:
            result['usage']=usage
    if type(status_code) is not int or status_code!=200:
        result['reason']='http_status_not_200';return result
    if not isinstance(raw,dict) or raw.get('model')!='docmemo-model':
        result['reason']='response_model_identity';return result
    choices=raw.get('choices')
    if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
        result['reason']='response_choice_count';return result
    choice=choices[0];result['final_finish_reason']=choice.get('finish_reason')
    if choice.get('finish_reason')!='stop':
        result['reason']='finish_reason_not_stop';return result
    message=choice.get('message');content=message.get('content') if isinstance(message,dict) else None
    if not isinstance(content,str):
        result['reason']='missing_text_content';return result
    arm=job['execution_arm'] if job else 'A'
    if arm=='A':
        if re.search(r'<\s*/?\s*query_update\b',content,flags=re.I):
            result['reason']='query_update_is_not_a_final_response';return result
        tags=re.findall(r'<\s*/?\s*(?:answer|not_answerable)\b[^>]*>',content,flags=re.I)
        matched=re.findall(r'<(answer|not_answerable)>(.*?)</\1>',content,flags=re.S)
        if len(tags)!=2 or len(matched)!=1 or not matched[0][1].strip():
            result['reason']='nonunique_or_empty_terminal_answer';return result
        answer_type,answer=matched[0]
        result.update(execution_status='success',predicted_answer=answer.strip(),answer_type=answer_type,
                      technical_valid=True,technical_retryable=False)
        return result
    from src.t040 import program
    # The same executor is used for ordinary literal programs and bound refs;
    # source failures remain visible and never trigger another generation.
    executed=program.execute_response(content,arm,_tokens(job))
    _need(isinstance(executed,dict) and type(executed.get('technical_valid')) is bool,
          'Program executor must distinguish technical syntax from execution failure')
    result.update(program_result=executed,technical_valid=executed['technical_valid'],
                  technical_retryable=not executed['technical_valid'],
                  reason=executed.get('error_code'))
    if executed.get('status') in ('normal','not_answerable'):
        _need(executed['technical_valid'] and isinstance(executed.get('predicted_answer'),str) and
              executed['predicted_answer'].strip() and executed.get('answer_type') in ('answer','not_answerable'),
              'Program returned an invalid successful outcome')
        result.update(execution_status='success',predicted_answer=executed['predicted_answer'],
                      answer_type=executed['answer_type'],reason=None)
    else:
        _need(executed.get('status')=='execution_failed','Unrecognized deterministic execution outcome')
    return result


def _physical_map(manifest):
    physical={}
    for job in manifest['jobs']:
        key=job['physical_request_id']
        row=physical.setdefault(key,dict(physical_request_id=key,split=job['split'],logical_job_ids=[],
             request_sha256=job['request_sha256'],payload_path=job['payload_path']))
        row['logical_job_ids'].append(job['job_id'])
    return physical


def checked_journal(output_dir, plan_sha256, manifest):
    """Validate all physical reservations, settlement, raw bytes and hard caps.

    Any unmatched start or unknown transport end raises, even when it belongs
    to another split. A known received failure is settled and remains visible.
    """
    output = Path(output_dir).resolve(); starts, ends, attempts = {}, {}, Counter()
    physical = _physical_map(manifest); counts = Counter(); last_unix = None; smoke_retries = 0
    jobs = {j['physical_request_id']:j for j in manifest['jobs']}
    mh = _manifest_hash(manifest); preconditions_hash = {}
    for event in _rows(output / 'requests.jsonl'):
        rid = event.get('request_id'); pid = event.get('physical_request_id'); split = event.get('split')
        _need(event.get('experiment') == 'T040' and event.get('reader_plan_sha256') == plan_sha256 and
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
                      normal_response(Path(ends[r]['response_path']).read_bytes(), ends[r]['status_code'], jobs[pid])['technical_retryable']
                      for r in prior), 'Only settled failed interface requests may be retried')
            attempts[pid] += 1; counts[split] += 1
            smoke_retries += int(split == 'interface' and attempts[pid] > 1)
            _need(event.get('attempt') == attempts[pid] and event.get('seed') == jobs[pid]['seed'] and
                  isinstance(event.get('service_session_id'), str) and bool(event['service_session_id']) and
                  runtime._finite(event.get('timeout_seconds')) and 0 < event['timeout_seconds'] <= 300 and
                  counts[split] <= CAPS[split] and smoke_retries <= 2 and (split == 'interface' or attempts[pid] == 1),
                  'Reader attempt/seed or global split cap differs')
            if split in ('dev','formal'):
                preconditions = output / (split+'_preconditions.json')
                if split not in preconditions_hash:
                    _need(preconditions.exists() and _read(preconditions) ==
                          _precondition_value(output, split, plan_sha256, manifest, manifest_sha256=mh),
                          'Formal reservation is missing its immutable reader/judge smoke preconditions')
                    preconditions_hash[split] = sha(preconditions)
                _need(event.get('formal_preconditions_sha256') == preconditions_hash[split],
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
            _need(event.get('response_path') == str(raw_path) and runtime._hash(event.get('response_sha256')) and
                  sha(raw_path) == event['response_sha256'] and type(event.get('status_code')) is int and
                  runtime._finite(event.get('elapsed_seconds')) and event['elapsed_seconds'] >= 0,
                  'Durable raw response/settlement differs')
            parsed = normal_response(raw_path.read_bytes(), event['status_code'], jobs[pid])
            _need(event.get('usage') == parsed['usage'] and event.get('final_finish_reason') == parsed['final_finish_reason'] and
                  event.get('technical_valid')==parsed['technical_valid'] and event.get('execution_status')==parsed['execution_status'],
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
    parsed = normal_response(Path(end['response_path']).read_bytes(), end['status_code'], job)
    owner = _physical_map(manifest)[job['physical_request_id']]['logical_job_ids'][0]
    return dict(**{k:deepcopy(job[k]) for k in ('job_id','sample_id','split','arm','input','pdf_sha256',
        'question_sha256','seed','pages_for_qa','request_sha256','physical_request_id',
        'prompt_arm','execution_arm','source_binding_eligible')},
        reader_plan_sha256=plan_sha256, prepared_manifest_sha256=manifest_sha256 or _manifest_hash(manifest),
        request_id=end['request_id'], response_path=end['response_path'], response_sha256=end['response_sha256'],
        source_job_id=owner, physical_request=job['job_id'] == owner,
        elapsed_seconds=end['elapsed_seconds'], **parsed)


def collect_results(output_dir, plan_sha256, manifest):
    """Return validated durable logical rows, without synthesizing missing rows."""
    starts, ends = checked_journal(output_dir, plan_sha256, manifest)
    latest = _latest_ends(starts, ends); jobs = {j['job_id']:j for j in manifest['jobs']}; result = {}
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
    expected = [j['job_id'] for j in manifest['jobs'] if j['split'] == split]
    actual = [jid for jid in expected if jid in result]
    _need(len(expected) == EXPECTED[split] and actual == expected, 'Stage is missing fixed logical outcomes')
    rows = [result[jid] for jid in sorted(expected)]
    events = [e for e in _rows(Path(output_dir) / 'requests.jsonl') if e['split'] == split]
    return dict(experiment='T040', split=split, reader_plan_sha256=plan_sha256,
        prepared_manifest_sha256=_manifest_hash(manifest), expected_logical_requests=EXPECTED[split],
        job_ids_sha256=digest(sorted(expected)), logical_results_path=str(Path(output_dir).resolve() / 'logical_results.jsonl'),
        journal_path=str(Path(output_dir).resolve() / 'requests.jsonl'),
        logical_results_projection_sha256=digest(rows), journal_projection_sha256=digest(events),
        normal_logical_completions=sum(r['execution_status']=='success' for r in rows),
        technical_valid_items=sum(r['technical_valid'] for r in rows),
        failed_logical_completions=sum(r['execution_status']!='success' for r in rows),
        physical_requests=sum(e['event']=='start' for e in events),
        physical_usage=[e['usage'] for e in events if e['event']=='end'],
        http_seconds=sum(e['elapsed_seconds'] for e in events if e['event']=='end'))


MARKERS=dict(interface='smoke_complete.json',dev='dev_complete.json',formal='formal_complete.json')


def verify_completion(output_dir,split,plan_sha256,manifest):
    _need(split in EXPECTED,'Unknown runner split')
    output=Path(output_dir);marker=_read(output/MARKERS[split])
    _need(marker==_stage_projection(output,split,plan_sha256,manifest),
          'Completion marker differs from durable fixed-denominator projection')
    if split=='interface':
        _need(marker['technical_valid_items']==6,'All6 smoke formats must be technically valid')
    else:
        verify_completion(output,'interface',plan_sha256,manifest)
        if split=='formal':
            verify_completion(output,'dev',plan_sha256,manifest)
        _need(_read(output/(split+'_preconditions.json'))==_precondition_value(output.resolve(),split,plan_sha256,manifest),
              'Stage lacks its immutable smoke/judge/dev prerequisite')
    return marker


def _precondition_value(output,split,plan_sha256,manifest,*,manifest_sha256=None):
    _need(split in ('dev','formal'),'No precondition receipt for interface')
    mh=manifest_sha256 or _manifest_hash(manifest)
    smoke=_read(output/'smoke_complete.json')
    receipt_path=output.parent/'grading'/'smoke_complete.json';receipt=_read(receipt_path)
    normal=smoke['normal_logical_completions'];overlays=6-normal
    expected=dict(passed=True,reader_plan_sha256=plan_sha256,prepared_manifest_sha256=mh,
        smoke_completion_sha256=sha(output/'smoke_complete.json'),logical_items=6,
        technical_valid_items=6,valid_judge_outputs=normal,execution_failure_zero_overlays=overlays,
        evaluator_sha256=EVALUATOR_SHA256,model='gpt-6-luna')
    _need(normal>=2 and all(type(receipt.get(k)) is type(v) and receipt[k]==v for k,v in expected.items()),
          'Require6 technical smoke rows and valid standing judgments for every normal execution (at least2)')
    result=dict(experiment='T040',split=split,reader_plan_sha256=plan_sha256,prepared_manifest_sha256=mh,
        smoke_completion_sha256=sha(output/'smoke_complete.json'),smoke_judge_receipt_path=str(receipt_path),
        smoke_judge_receipt_sha256=sha(receipt_path))
    if split=='formal':
        _need((output/'dev_complete.json').exists(),'Formal requires the complete12 dev receipt')
        result['dev_completion_sha256']=sha(output/'dev_complete.json')
    return result


def stage_preconditions(output_dir,split,plan_sha256,manifest):
    """Bind technical/judge smoke and complete dev, never accuracy or a winner."""
    output=Path(output_dir).resolve()
    verify_completion(output,'interface',plan_sha256,manifest)
    if split=='formal':
        verify_completion(output,'dev',plan_sha256,manifest)
    value=_precondition_value(output,split,plan_sha256,manifest)
    _save_once(output/(split+'_preconditions.json'),value)
    return value


def formal_preconditions(output_dir,plan_sha256,manifest):
    return stage_preconditions(output_dir,'formal',plan_sha256,manifest)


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
    now=time.time()
    _need(now>=active[0]['unix'],'Clock precedes the active owned session; occupancy is unknown')
    elapsed=now-active[0]['unix']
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
    for job in manifest['jobs']:
        pid=job['physical_request_id']
        if job['split']!=split or job['job_id'] in existing or pid not in latest:
            continue
        end=latest[pid]; row=_result(job,end,manifest,plan_sha256,manifest_sha256=mh)
        # Only technically invalid smoke attempts stay pending. Retry the exact
        # request only within the8-call interface cap and2 total retries.
        if split=='interface' and not row['technical_valid']:
            _need(row['technical_retryable'],'Only settled technical interface failures can remain pending')
            continue
        _append(output/'logical_results.jsonl',row)
    return collect_results(output,plan_sha256,manifest)


def _wire(output, job, split, attempt, plan_sha256, manifest, client, endpoint, timeout, session_id, *, abort=None):
    body=_payload(job,manifest); rid='reader-'+uuid.uuid4().hex
    if abort is not None and abort.is_set():
        raise RuntimeError('Reader stop requested before reservation')
    start=dict(event='start',experiment='T040',request_id=rid,
        physical_request_id=job['physical_request_id'], request_sha256=job['request_sha256'],
        reader_plan_sha256=plan_sha256,prepared_manifest_sha256=_manifest_hash(manifest),
        split=split,attempt=attempt,seed=job['seed'],service_session_id=session_id,
        timeout_seconds=timeout,unix=time.time())
    if split in ('dev','formal'):
        start['formal_preconditions_sha256'] = sha(output/(split+'_preconditions.json'))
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
    parsed=normal_response(raw,status,job)
    end=dict(start,event='end',outcome='response',unix=time.time(),elapsed_seconds=time.monotonic()-began,
        status_code=status,response_path=str(raw_path),response_sha256=hashlib.sha256(raw).hexdigest(),
        usage=parsed['usage'],final_finish_reason=parsed['final_finish_reason'],
        technical_valid=parsed['technical_valid'],execution_status=parsed['execution_status'])
    if end['elapsed_seconds']>timeout:
        end.update(outcome='unknown',error_type='LateResponse',error='Response arrived after frozen total HTTP deadline')
    _append(output/'requests.jsonl',end)
    _need(end['outcome']=='response','Late HTTP outcome recorded; no retry')
    return end


def _runtime_completion(plan, plan_sha256, formal_marker_path):
    _save_once(Path(plan['config']['runtime_dir'])/plan['config']['completion_marker'],
        dict(experiment='T040',plan_sha256=plan_sha256,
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
            marker_path=output/(MARKERS[split])
            if marker_path.exists():
                marker=verify_completion(output,split,ph,manifest)
                if split=='formal':
                    _runtime_completion(plan,ph,marker_path)
                return marker
            if split in ('dev','formal'):
                stage_preconditions(output,split,ph,manifest)
            _owned_service(plan_path,plan,ph,fh,abort=abort)
            import httpx
            with httpx.Client(trust_env=False,follow_redirects=False,transport=httpx.HTTPTransport(retries=0)) as client:
                while True:
                    rows=_settled_rows(output,split,ph,manifest)
                    pending=[j for j in manifest['jobs'] if j['split']==split and j['job_id'] not in rows]
                    if not pending:
                        break
                    starts,ends=checked_journal(output,ph,manifest)
                    split_count=sum(s['split']==split for s in starts.values())
                    _need(split_count < CAPS[split], 'Reader physical hard cap reached; retain incomplete interface/outcomes')
                    job=pending[0]; attempt=1+sum(s['physical_request_id']==job['physical_request_id'] for s in starts.values())
                    _need(split=='interface' or attempt==1,'Dev/formal physical payload may only be attempted once')
                    if split=='interface' and attempt>1:
                        _need(sum(s['split']=='interface' and s['attempt']>1 for s in starts.values()) < 2,
                              'The two total settled technical smoke retries are exhausted')
                    timeout,sid=_owned_service(plan_path,plan,ph,fh,abort=abort)
                    _wire(output,job,split,attempt,ph,manifest,client,plan['config']['endpoint'],timeout,sid,abort=abort)
                    if abort.is_set():
                        raise RuntimeError('Reader stopped after settling its reserved response')
            marker=_stage_projection(output,split,ph,manifest)
            if split=='interface':
                _need(marker['technical_valid_items']==6,'Smoke requires6 technically valid formats')
            _save_once(marker_path,marker)
            if split=='formal':
                _runtime_completion(plan,ph,marker_path)
            return marker
    finally:
        for sig,handler in previous.items():
            signal.signal(sig,handler)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','smoke','dev','formal'))
    parser.add_argument('--plan',required=True)
    args=parser.parse_args(argv)
    if args.action=='check':
        plan,ph,manifest=load_plan(args.plan)
        output=Path(plan['reader']['output_dir'])
        starts,ends=checked_journal(output,ph,manifest)
        value=dict(experiment='T040',reader_plan_sha256=ph,prepared_manifest_sha256=_manifest_hash(manifest),
                   logical_jobs=114,planned_physical_requests=len(_physical_map(manifest)),physical_requests=len(starts),completed_requests=len(ends),
                   api_calls=0,launch_performed=False)
    else:
        value=execute(args.plan,'interface' if args.action=='smoke' else args.action)
    print(encoded(value).decode())
    return 0


if __name__=='__main__':
    raise SystemExit(main())

