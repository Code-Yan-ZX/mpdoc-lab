"""Frozen standing-evaluator judgments for the fixed T041 executable-answer study.

prepare/check are CPU-only and never read credentials. Only explicit grade
opens the existing key file. Native labels, predictions, wire responses and
witnesses remain in artifacts; this module never judges answer correctness.
The unchanged evaluator supplies the prompt and interpretation, while this
wrapper rejects failed/truncated/malformed responses and its swallowed zeros.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace



ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T041')
OUT = ROOT / 'research/results/T041'
EVALUATOR = ROOT / 'evaluation/evaluate_responses.py'
EVALUATOR_SHA256 = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
JUDGE = dict(model='gpt-6-luna', max_tokens=512, temperature=0., add_notanswerable=True)
CAPS = dict(interface=6, dev=12, formal=96)
HARD_CAP = 114
DEFAULT_KEY = Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key')
DEFAULT_BASE_URL = 'https://llm-api.net/v1'
SOURCE_ART = Path('/home/yzx/doct/artifacts/T040')
ORIGINAL_GT_SHA256 = {'labels.jsonl':'a5925db8711012a7e7da6939064c057f4398beb64d38b9ad1fc090bed23f3627',
    'native_label_adapters.jsonl':'fe5ddc6a74fa29ff061144b5f5578d1d2aa8b270025a86506d51ffd42e55573f'}


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf8')


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def value_sha256(value):
    return digest(value)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    body = path.read_bytes()
    need(not body or body.endswith(b'\n'), 'Truncated durable JSONL; never discard or retry')
    return [json.loads(line) for line in body.splitlines()]


def save_once(path, value, *, raw=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    body = value if raw else encoded(value) + b'\n'
    if path.exists():
        need(path.read_bytes() == body, 'Immutable grading artifact differs')
        return
    with path.open('xb') as stream:
        stream.write(body); stream.flush(); os.fsync(stream.fileno())


def append(path, value):
    with Path(path).open('ab') as stream:
        stream.write(encoded(value) + b'\n'); stream.flush(); os.fsync(stream.fileno())


def objectify(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: objectify(v) for k, v in value.items()})
    if isinstance(value, list):
        return [objectify(v) for v in value]
    return value


def validate_settings(model, add_notanswerable, max_tokens=512, temperature=0.):
    need(model == 'gpt-6-luna' and add_notanswerable is True and
         type(max_tokens) is int and max_tokens == 512 and
         type(temperature) in (int, float) and temperature == 0,
         'Standing evaluator requires --model gpt-6-luna --add_notanswerable,512tokens,temp0')


def serialize_judge_answer(answer):
    """Match the frozen data adapter, preserving strings and native scalar0."""
    if isinstance(answer,str):return answer
    need(type(answer) in (int,float) or
         (isinstance(answer,list) and answer and all(type(v) in (str,int,float,bool) or v is None for v in answer)),
         'Unsupported native answer type cannot be silently simplified')
    return json.dumps(answer,ensure_ascii=False,sort_keys=True,allow_nan=False)


def validate_adapter(adapter, job, label):
    """Exact native identity/type/complete-answer transfer, including scalar0."""
    need(isinstance(adapter, dict), 'Missing native label adapter')
    need(isinstance(label,dict),'Missing complete native label')
    native = label.get('input', {})
    need(adapter.get('sample_id') == job['sample_id'] and adapter.get('split') == job['split'] and
         all(adapter.get(k)==label.get(k)==job[k] for k in ('sample_id','split','pdf_sha256','question_sha256')) and
         all(native.get(k)==job['input'][k] for k in ('doc_id','question')),
         'Native adapter sample/PDF/question/split identity differs')
    answer = native.get('answer')
    answer_hash = value_sha256(answer)
    text = serialize_judge_answer(answer)
    expected = dict(doc_id=job['input']['doc_id'], question=job['input']['question'],
                    answer=text, evidence_pages=deepcopy(native.get('evidence_pages')))
    need(adapter.get('native_answer_sha256') == answer_hash == label.get('answer_sha256') and
         value_sha256(adapter.get('native_answer')) == answer_hash and
         adapter.get('evaluator_answer') == text and
         adapter.get('serialization') == ('identity string' if isinstance(answer,str) else 'explicit JSON serialization') and
         value_sha256(expected['question']) == job['question_sha256'],
         'Complete native answer/serialization/official annotation differs')
    return expected


def evaluate(sample, prediction, wrapper):
    """Call the original function with explicit unchanged standing arguments."""
    from evaluation.evaluate_responses import normalize_pages, process_item
    exact = {(sample['doc_id'], sample['question'], normalize_pages(sample['evidence_pages'])): sample}
    fallback = {(sample['doc_id'], sample['question']): [sample]}
    with redirect_stdout(io.StringIO()):
        return process_item(dict(input=deepcopy(sample), final_answer=prediction,
                                 processed_response=prediction), wrapper,
                            'gpt-6-luna', exact, fallback, 512, 0., True)


class PayloadCapture:
    """CPU-only extraction of the evaluator's exact request, never a judgment."""
    def __init__(self):
        self.payloads = []

    def create(self, **payload):
        self.payloads.append(deepcopy(payload))
        return objectify(dict(choices=[dict(message=dict(content='{"binary_correctness":0}'),
                                           finish_reason='stop')]))


def standing_payload(sample, prediction):
    capture = PayloadCapture(); evaluate(sample, prediction, capture)
    need(len(capture.payloads) == 1, 'Unchanged evaluator did not produce exactly one request')
    payload = capture.payloads[0]
    validate_settings(payload.get('model'), True, payload.get('max_tokens'), payload.get('temperature'))
    return payload


def response_key(job, result, adapter):
    """Only an exact same physical response and complete target may share."""
    return digest(dict(pdf_sha256=job['pdf_sha256'], doc_id=job['input']['doc_id'],
        question_sha256=job['question_sha256'], physical_request_id=result['physical_request_id'],
        response_sha256=result['response_sha256'],
        native_answer_sha256=adapter['native_answer_sha256'],
        judge_answer_text_sha256=value_sha256(adapter['evaluator_answer'])))


def build_tasks(jobs, results, adapters, split, labels):
    expected = CAPS[split]
    need(split in CAPS and len(jobs) == expected and len({j['job_id'] for j in jobs}) == expected,
         'Require complete fixed6interface/12dev/96formal logical inputs')
    by_case = defaultdict(set)
    for job in jobs:
        need(job['split'] == split, 'Mixed grading splits')
        by_case[job['sample_id']].add(job['arm'])
    need(len(by_case) == expected//3 and all(arms == {'A','B','C'} for arms in by_case.values()),
         'Retain every fixed32 case and A/B/C logical denominator')
    need(set(results) == {j['job_id'] for j in jobs}, 'Missing/extra logical reader result')
    logical, groups = [], {}
    for job in jobs:
        result = results[job['job_id']]
        need(all(result.get(k) == job[k] for k in ('sample_id', 'split', 'arm', 'pdf_sha256',
             'question_sha256', 'physical_request_id', 'request_sha256')) and
             result.get('input') == job['input'], 'Exact reader logical identity differs')
        adapter = adapters.get(job['sample_id']); sample = validate_adapter(adapter, job,labels.get(job['sample_id']))
        normal = result.get('execution_status') == 'success'
        need(result.get('execution_status') in ('success', 'failed'), 'Unknown reader completion status')
        if normal:
            need(isinstance(result.get('predicted_answer'), str) and result['predicted_answer'].strip() and
                 result.get('final_finish_reason') == 'stop' and
                 result.get('answer_type') in ('answer', 'not_answerable'), 'Success lacks normal terminal completion')
        technical=result.get('technical_valid');wire_valid=result.get('wire_valid')
        need(type(technical)is bool and type(wire_valid)is bool,'Missing explicit reader wire/technical validity')
        need(not normal or (technical and wire_valid),'Normal execution requires valid wire and technically valid completion')
        need(wire_valid, 'Every reader HTTP envelope must finish normally before judging; infrastructure failures remain incomplete')
        key = response_key(job, result, adapter) if normal else None
        logical.append(dict(job_id=job['job_id'], sample_id=job['sample_id'], arm=job['arm'], split=split,
            pdf_sha256=job['pdf_sha256'], question_sha256=job['question_sha256'],
            reader_result_sha256=digest(result), normal_completion=normal,
            technical_valid=technical,
            wire_valid=wire_valid,
            execution_status=result['execution_status'], predicted_answer=result.get('predicted_answer', ''),
            response_sha256=result.get('response_sha256'), physical_request_id=job['physical_request_id'],
            native_answer_sha256=adapter['native_answer_sha256'], judge_key=key))
        if normal:
            payload = standing_payload(sample, result['predicted_answer'])
            item = dict(judge_key=key, sample_id=job['sample_id'], source_response_sha256=result['response_sha256'],
                        native_answer_sha256=adapter['native_answer_sha256'], sample=sample,
                        prediction=result['predicted_answer'], payload=payload, payload_sha256=digest(payload),
                        logical_job_ids=[])
            if key in groups:
                need({k: v for k, v in groups[key].items() if k != 'logical_job_ids'} ==
                     {k: v for k, v in item.items() if k != 'logical_job_ids'}, 'Physical alias target/payload differs')
            else:
                groups[key] = item
            groups[key]['logical_job_ids'].append(job['job_id'])
    need(split!='interface' or sum(row['normal_completion'] for row in logical)>=1,
         'Interface requires at least1 normal execution for standing judge validation')
    return logical, list(groups.values())


def _duplicates(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, 'Duplicate JSON field in judge response')
        result[key] = value
    return result


def inspect_wire(body, http_status):
    """Raw wire validity is separate from evaluator accuracy and failure zeros."""
    result = dict(valid=False, reason='invalid_http_or_json', score=None,
                  finish_reason=None, usage=None, response=None)
    try:
        need(type(http_status) is int and http_status == 200, 'Judge HTTP status is not200')
        response = json.loads(body, object_pairs_hook=_duplicates)
        need(isinstance(response, dict) and isinstance(response.get('choices'), list) and
             len(response['choices']) == 1, 'Expected one judge choice')
        choice = response['choices'][0]; result['response'] = response
        result['finish_reason'] = choice.get('finish_reason'); result['usage'] = response.get('usage')
        need(choice.get('finish_reason') == 'stop', 'Judge did not finish normally')
        content = choice.get('message', {}).get('content')
        need(isinstance(content, str) and content.strip(), 'Empty judge message')
        parsed = json.loads(content, object_pairs_hook=_duplicates)
        value = parsed.get('binary_correctness') if isinstance(parsed, dict) else None
        need(type(value) in (int, float) and value in (0, 1), 'Invalid binary_correctness JSON value')
        result.update(valid=True, reason='', score=value)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        result['reason'] = type(exc).__name__
    return result


def valid_evaluation(raw, task, wire):
    if not wire['valid'] or not isinstance(raw, dict) or raw.get('error'):
        return False
    sample = task['sample']
    from evaluation.evaluate_responses import normalize_pages
    return bool(raw.get('score') == wire['score'] and type(raw.get('score')) in (int, float) and
        raw.get('predicted_answer') == task['prediction'] and raw.get('doc_id') == sample['doc_id'] and
        raw.get('question') == sample['question'] and raw.get('ground_truth') == sample['answer'] and
        normalize_pages(raw.get('evidence_pages')) == normalize_pages(sample['evidence_pages']) and
        raw.get('explanation') == wire['response']['choices'][0]['message']['content'].strip())


def journal_entries(path, *, require_valid=True):
    starts, ends, labels, last_unix = {}, {}, set(), None
    content = rows(path)
    for row in content:
        rid = row.get('request_id'); event = row.get('event')
        need(type(rid) is int and rid > 0 and event in ('request_start', 'request_end') and
             _finite(row.get('unix')) and (last_unix is None or row['unix'] >= last_unix), 'Invalid judge journal event/time')
        last_unix=row['unix']
        if event == 'request_start':
            need(rid not in starts and rid == len(starts) + 1 and not set(starts) - set(ends),
                 'Duplicate/overlapping/gapped judge reservations')
            need(_hash(row.get('judge_key')) and row.get('judge_key') not in labels and row.get('split') in CAPS and
                 _hash(row.get('phase_plan_sha256')) and _finite(row.get('deadline_unix')) and
                 row.get('payload_sha256') == digest(row.get('payload')) and row.get('sdk_max_retries') == 0 and
                 row.get('evaluator_sha256') == EVALUATOR_SHA256, 'Judge payload/source reservation differs')
            payload = row['payload']; validate_settings(payload.get('model'), True, payload.get('max_tokens'), payload.get('temperature'))
            labels.add(row['judge_key']); starts[rid] = row
        else:
            need(rid in starts and rid not in ends and row.get('judge_key') == starts[rid]['judge_key'] and
                 row.get('split') == starts[rid]['split'] and _finite(row.get('seconds')) and row['seconds']>=0,
                 'Unpaired judge completion identity/time')
            ends[rid] = row
    need(len(starts) <= HARD_CAP and all(sum(r['split'] == s for r in starts.values()) <= cap
         for s, cap in CAPS.items()), 'Shared114/6/12/96 physical judge cap exceeded')
    if set(starts) != set(ends):
        raise RuntimeError('Unknown physical judge outcome; no automatic reissue')
    for rid, end in ends.items():
        if end.get('raw_path'):
            expected_raw=Path(path).resolve().parent/'raw'/f'judge-{rid:04d}.response.bin'
            need(Path(end['raw_path']).resolve()==expected_raw,'Judge raw path belongs to another request/study')
            need(sha(end['raw_path']) == end.get('raw_sha256'), 'Immutable raw judge wire differs')
            wire = inspect_wire(Path(end['raw_path']).read_bytes(), end.get('http_status'))
            need(end.get('wire_valid') == wire['valid'] and end.get('finish_reason') == wire['finish_reason'] and
                 end.get('usage') == wire['usage'], 'Judge wire metadata differs')
        else:
            wire = dict(valid=False)
        if require_valid and (end.get('transport_completed') is not True or not wire['valid'] or
                end['unix']>starts[rid]['deadline_unix']):
            raise RuntimeError('Prior failed/invalid/truncated judge request; no automatic retry')
    return starts, ends


@contextmanager
def total_wall_timeout(seconds):
    """SDK timeouts are per-operation; one owned main-thread alarm bounds all."""
    need(_finite(seconds) and seconds>0 and threading.current_thread() is threading.main_thread(),
         'Judge dispatch needs a positive main-thread total timeout')
    need(signal.getitimer(signal.ITIMER_REAL)==(0.,0.),'Another total-wall alarm is already active')
    previous=signal.getsignal(signal.SIGALRM)
    def expired(*_):
        raise TimeoutError('Frozen total judge HTTP deadline reached')
    signal.signal(signal.SIGALRM,expired)
    try:
        signal.setitimer(signal.ITIMER_REAL,seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


class BudgetJournal:
    def __init__(self, directory, deadline):
        self.directory = Path(directory); self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'judge_requests.jsonl'
        need(type(deadline) in (int, float) and math.isfinite(deadline), 'Missing absolute study deadline')
        self.deadline = deadline
        self.anchor = self.directory / 'journal_anchor.json'
        if self.anchor.exists():
            anchor = json.loads(self.anchor.read_text()); body = self.path.read_bytes()
            need(len(body) >= anchor['bytes'] and hashlib.sha256(body[:anchor['bytes']]).hexdigest() == anchor['sha256'],
                 'Shared judge journal was truncated/reset/changed')
        self.starts, self.ends = journal_entries(self.path)
        need(all(s['deadline_unix']==deadline for s in self.starts.values()),'Shared judge deadline cannot move/reset')

    def _record(self, value):
        append(self.path, value)
        data = self.path.read_bytes(); body = encoded(dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())) + b'\n'
        temporary = self.anchor.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            stream.write(body); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, self.anchor)

    def request(self, client, task, split, plan_hash):
        need(split in CAPS and _hash(task.get('judge_key')) and _hash(plan_hash) and
             task.get('payload_sha256')==digest(task.get('payload')), 'Physical judge task identity/payload differs')
        payload=task['payload']
        validate_settings(payload.get('model'),True,payload.get('max_tokens'),payload.get('temperature'))
        need(task['judge_key'] not in {r['judge_key'] for r in self.starts.values()}, 'Existing physical judge request must replay locally,never reissue')
        need(len(self.starts) < HARD_CAP and sum(r['split'] == split for r in self.starts.values()) < CAPS[split],
             'Shared physical judge budget exhausted')
        remaining = self.deadline - time.time()
        if remaining <= 0:
            raise RuntimeError('Absolute T041 deadline reached before judge dispatch')
        rid = len(self.starts) + 1; began = time.monotonic()
        start = dict(event='request_start', request_id=rid, judge_key=task['judge_key'], split=split,
            phase_plan_sha256=plan_hash, evaluator_sha256=EVALUATOR_SHA256, unix=time.time(),
            payload=task['payload'], payload_sha256=task['payload_sha256'], sdk_max_retries=0,
            deadline_unix=self.deadline, transport_timeout_seconds=min(600., remaining))
        self._record(start); self.starts[rid] = start
        raw_path = self.directory / 'raw' / f'judge-{rid:04d}.response.bin'
        response, status, transport = None, None, False
        try:
            remaining = self.deadline - time.time()
            if remaining <= 0:
                raise TimeoutError('Study deadline reached after reservation')
            with total_wall_timeout(min(600.,remaining)):
                received = client.with_options(max_retries=0, timeout=min(600., remaining)).chat.completions.with_raw_response.create(**task['payload'])
                status = received.status_code
                response = received.http_response.content
            save_once(raw_path, response, raw=True)  # BEFORE JSON/content/finish interpretation.
            transport = True
        except BaseException as exc:
            remote = getattr(exc, 'response', None)
            if remote is not None:
                status = remote.status_code; response = remote.content
                save_once(raw_path, response, raw=True)
            wire = inspect_wire(response, status) if response is not None else dict(valid=False, finish_reason=None, usage=None)
            end = dict(event='request_end', request_id=rid, judge_key=task['judge_key'], split=split,
                unix=time.time(), seconds=time.monotonic()-began, transport_completed=False,
                http_status=status, raw_path=str(raw_path) if response is not None else None,
                raw_sha256=sha(raw_path) if response is not None else None,
                wire_valid=wire['valid'], finish_reason=wire['finish_reason'], usage=wire['usage'], error_type=type(exc).__name__)
            self._record(end); self.ends[rid] = end
            raise RuntimeError('Judge transport failed/unknown; no automatic retry') from None
        wire = inspect_wire(response, status)
        end = dict(event='request_end', request_id=rid, judge_key=task['judge_key'], split=split,
            unix=time.time(), seconds=time.monotonic()-began, transport_completed=transport,
            http_status=status, raw_path=str(raw_path), raw_sha256=sha(raw_path),
            wire_valid=wire['valid'], finish_reason=wire['finish_reason'], usage=wire['usage'])
        self._record(end); self.ends[rid] = end
        if end['unix']>self.deadline:
            raise RuntimeError('Judge response completed after absolute deadline; no valid result')
        if wire['response'] is None:
            raise RuntimeError('Judge returned invalid wire JSON; no automatic retry')
        return objectify(wire['response']), rid


class StandingWrapper:
    def __init__(self, journal, task, split, plan_hash, client=None):
        self.journal, self.task, self.split, self.plan_hash, self.client = journal, task, split, plan_hash, client
        self.request_id = None

    def create(self, **payload):
        need(digest(payload) == self.task['payload_sha256'], 'Unchanged evaluator payload differs from frozen request')
        matches = [r for r in self.journal.starts.values() if r['judge_key'] == self.task['judge_key']]
        if matches:
            start = matches[0]; self.request_id = start['request_id']; end = self.journal.ends[self.request_id]
            need(start['payload_sha256'] == digest(payload), 'Durable replay payload differs')
            need(end['transport_completed'] and end['wire_valid'], 'Failed judge cannot be replayed as valid')
            return objectify(json.loads(Path(end['raw_path']).read_bytes()))
        need(self.client is not None, 'New physical judge requires explicitly constructed client')
        self.request_id = len(self.journal.starts) + 1
        response, returned_id = self.journal.request(self.client, self.task, self.split, self.plan_hash)
        need(returned_id == self.request_id, 'Physical judge reservation identity differs')
        return response


def source_paths():
    return [Path(__file__).resolve(), ROOT/'src/t041/runner.py',
            ROOT/'src/t041/runtime.py',ROOT/'src/t041/program.py',
            ROOT/'src/t041/prepare.py',ROOT/'src/t041/data.py',ROOT/'src/t040/data.py', EVALUATOR]


def completion_name(split):
    need(split in CAPS,'Unknown grader split')
    return 'smoke_complete.json' if split=='interface' else split+'_complete.json'


def valid_smoke_receipt(value, *, plan_sha, manifest_sha, completion_sha):
    normal=value.get('normal_execution_count')
    technical=value.get('technical_valid_items')
    return (value.get('passed')is True and value.get('logical_items')==6 and
            value.get('wire_valid_items')==6 and type(normal)is int and 1<=normal<=6 and
            type(technical)is int and normal<=technical<=6 and
            value.get('valid_judge_outputs')==normal and value.get('execution_failure_zero_overlays')==6-normal and
            value.get('reader_plan_sha256')==plan_sha and value.get('prepared_manifest_sha256')==manifest_sha and
            value.get('smoke_completion_sha256')==completion_sha and
            value.get('evaluator_sha256')==EVALUATOR_SHA256 and value.get('model')=='gpt-6-luna')


def grading_inputs(reader_plan_path, split):
    from src.t041 import runner as reader, runtime
    reader_plan_path = Path(reader_plan_path).resolve()
    plan, ph, manifest = reader.load_plan(reader_plan_path)
    output = Path(plan['reader']['output_dir']).resolve()
    need(output == (ART/'reader').resolve(), 'Reader outputs must use fixed shared T041 artifact directory')
    marker = reader.verify_completion(output, split, ph, manifest)
    all_results = reader.collect_results(output, ph, manifest)
    jobs = [j for j in manifest['jobs'] if j['split'] == split]
    results = {j['job_id']: all_results[j['job_id']] for j in jobs if j['job_id'] in all_results}
    adapters_path = ART/'native_label_adapters.jsonl'; adapters = rows(adapters_path)
    labels_path=ART/'labels.jsonl';labels=rows(labels_path)
    for name,expected in ORIGINAL_GT_SHA256.items():
        need(sha(SOURCE_ART/name)==expected and sha(ART/name)==expected,
             'T041 must preserve the exact immutable T040 native GT and adapters')
    need(len(adapters) == len({r['sample_id'] for r in adapters}) == 38 and
         len(labels)==len({r['sample_id'] for r in labels})==38,
         'Require complete fixed38 native adapters and labels')
    by_id = {r['sample_id']: r for r in adapters}
    label_by_id={r['sample_id']:r for r in labels}
    need(set(by_id)==set(label_by_id)=={j['sample_id']for j in manifest['jobs']},
         'Native adapter/label/fixed manifest identities differ')
    logical, tasks = build_tasks(jobs, results, by_id, split,label_by_id)
    manifest_path = output/'prepared_manifest.json'; marker_path = output/completion_name(split)
    reader_freeze_path=runtime.freeze_path(reader_plan_path)
    bindings = {str(p): sha(p) for p in [reader_plan_path, reader_freeze_path, manifest_path, marker_path, adapters_path,labels_path]}
    bindings.update({str((SOURCE_ART/name).resolve()):expected for name,expected in ORIGINAL_GT_SHA256.items()})
    for result in results.values():
        if result.get('response_path'):
            p=Path(result['response_path']); need(sha(p)==result['response_sha256'], 'Reader raw response binding differs');bindings[str(p.resolve())]=result['response_sha256']
    study_path = OUT/'study_start.json'; study = json.loads(study_path.read_text());bindings[str(study_path.resolve())]=sha(study_path)
    deadline = study['deadline_unix']; need(deadline-study['started_unix'] == 28800, 'Original eight-hour T041 interval differs')
    need(plan['config'].get('deadline_unix')==deadline and plan['config'].get('started_unix')==study['started_unix'],
         'Reader/grader original absolute study clock differs')
    if split in ('dev','formal'):
        smoke = ART/'grading/smoke_complete.json'; s=json.loads(smoke.read_text())
        need(valid_smoke_receipt(s,plan_sha=ph,manifest_sha=sha(manifest_path),
                                completion_sha=sha(output/'smoke_complete.json')),
             'Dev/formal grading requires6 valid HTTP envelopes and all normal>=1 valid smoke judgments')
        bindings[str(smoke.resolve())]=sha(smoke)
    need(sha(EVALUATOR)==EVALUATOR_SHA256, 'Standing evaluator changed')
    return dict(schema_version=1, experiment='T041', split=split,
        reader_plan_path=str(reader_plan_path), reader_plan_sha256=ph,
        prepared_manifest_sha256=sha(manifest_path), reader_completion_sha256=sha(marker_path),
        reader_completion_projection=marker, deadline_unix=deadline, started_unix=study['started_unix'],
        native_adapters_sha256=sha(adapters_path),native_labels_sha256=sha(labels_path), judge=JUDGE, judge_hard_cap=HARD_CAP,
        split_physical_cap=CAPS[split], logical_items=logical, physical_judgments=tasks, input_sha256=bindings)


def phase_paths(split):
    need(split in CAPS, 'Unknown grader split')
    base = ART/'grading'
    return base, base/(split+'_plan.json'), base/(split+'_freeze.json')


def prepare(reader_plan, split):
    plan = grading_inputs(reader_plan, split); base, pp, fp = phase_paths(split)
    save_once(pp, plan)
    frozen = dict(schema_version=1, experiment='T041', phase_plan_sha256=sha(pp),
        sources={str(p.resolve()):sha(p) for p in source_paths()}, resources=plan['input_sha256'],
        evaluator_sha256=EVALUATOR_SHA256, judge=JUDGE)
    save_once(fp, frozen)
    return dict(status='FROZEN_NO_API', split=split, phase_plan_path=str(pp),phase_plan_sha256=sha(pp),
                freeze_path=str(fp),freeze_sha256=sha(fp),logical_items=len(plan['logical_items']),
                distinct_physical_judgments=len(plan['physical_judgments']),api_calls=0)


def load_phase(reader_plan, split):
    base, pp, fp = phase_paths(split); plan=json.loads(pp.read_text()); frozen=json.loads(fp.read_text())
    need(frozen.get('phase_plan_sha256')==sha(pp) and frozen.get('judge')==JUDGE and
         frozen.get('evaluator_sha256')==EVALUATOR_SHA256, 'Grading plan/freeze/settings differ')
    need(set(str(p.resolve())for p in source_paths()) <= set(frozen.get('sources',{})), 'Required grading source is not frozen')
    for group in ('sources','resources'):
        need(isinstance(frozen.get(group),dict)and frozen[group], 'Missing grading freeze bindings')
        for name, expected in frozen[group].items():need(sha(name)==expected, 'Frozen grading source/input differs')
    need(sha(EVALUATOR)==EVALUATOR_SHA256 and plan==grading_inputs(reader_plan,split), 'Current reader/GT inputs differ from frozen grading phase')
    return plan,sha(pp),base


def validate_scores(path, plan, ph, journal):
    result={}; expected={r['job_id']:r for r in plan['logical_items']}; tasks={t['judge_key']:t for t in plan['physical_judgments']}
    for row in rows(path):
        job=expected.get(row.get('job_id'));need(job is not None and row['job_id'] not in result and
            row.get('phase_plan_sha256')==ph and row.get('logical_input_sha256')==digest(job), 'Judgment logical/phase binding differs')
        need(all(row.get(k)==job[k] for k in ('sample_id','arm','split','execution_status','predicted_answer','judge_key')) and
             row.get('source_response_sha256')==job['response_sha256'] and
             row.get('execution_failure') is (not job['normal_completion']) and
             row.get('normal_completion')==job['normal_completion'] and row.get('technical_valid')==job['technical_valid'] and
             row.get('wire_valid')==job['wire_valid'] and
             row.get('evaluator_sha256')==EVALUATOR_SHA256,
             'Normal completion/evaluator differs')
        if not job['normal_completion']:
            need(row.get('execution_failure') is True and type(row.get('score'))is int and row.get('score')==0 and row.get('raw_result') is None and
                 row.get('unresolved_judge') is False and row.get('judge_request_id') is None, 'Invalid execution-failure-zero overlay')
        else:
            task=tasks[job['judge_key']];rid=row.get('judge_request_id');need(rid in journal.ends and
                journal.starts[rid]['judge_key']==job['judge_key'] and
                journal.starts[rid]['payload_sha256']==task['payload_sha256'], 'Judgment has no matching durable request/target payload')
            end=journal.ends[rid]; wire=inspect_wire(Path(end['raw_path']).read_bytes(),end['http_status'])
            need(row.get('unresolved_judge') is False and row.get('score')==wire['score'] and
                 valid_evaluation(row.get('raw_result'),task,wire), 'Unresolved/invalid judge output cannot be a binary score')
        result[row['job_id']]=row
    return result


def new_client(deadline, *, api_key_file=DEFAULT_KEY, base_url=DEFAULT_BASE_URL):
    # The established T035/T037 credential path; never read during prepare/check.
    import httpx
    from openai import OpenAI
    remaining=deadline-time.time()
    if remaining<=0:raise RuntimeError('T041 deadline reached before credential/client creation')
    return OpenAI(api_key=Path(api_key_file).read_text().strip(),base_url=base_url,max_retries=0,
        timeout=min(600.,remaining),http_client=httpx.Client(trust_env=False,follow_redirects=False))


def execute(reader_plan, split, *, mode='check', api_key_file=DEFAULT_KEY, base_url=DEFAULT_BASE_URL):
    need(mode in ('check','grade'), 'Unknown grading mode')
    plan,ph,base=load_phase(reader_plan,split)
    journal=BudgetJournal(base,plan['deadline_unix'])
    initial_physical_count=len(journal.starts)
    scores_path=base/(split+'_judgments.jsonl'); scores=validate_scores(scores_path,plan,ph,journal)
    pending=[x for x in plan['logical_items'] if x['job_id'] not in scores]
    existing={r['judge_key']for r in journal.starts.values()}
    new=[t for t in plan['physical_judgments']if t['judge_key']not in existing]
    need(len(journal.starts)+len(new)<=HARD_CAP and
         sum(r['split']==split for r in journal.starts.values())+len(new)<=CAPS[split], 'Insufficient remaining cumulative judge cap')
    report=dict(status='READY_NO_API',split=split,logical_items=len(plan['logical_items']),
        complete_judgments=len(scores),pending_logical_items=len(pending),new_physical_requests=len(new),
        cumulative_physical_judge_requests=len(journal.starts),judge_hard_cap=HARD_CAP,api_calls=0)
    if mode=='check':return report
    if time.time()>=plan['deadline_unix']:raise RuntimeError('Absolute T041 deadline reached; no new judgments')
    binding=dict(experiment='T041',started_unix=plan['started_unix'],deadline_unix=plan['deadline_unix'],
        reader_plan_sha256=plan['reader_plan_sha256'],prepared_manifest_sha256=plan['prepared_manifest_sha256'],
        native_adapters_sha256=plan['native_adapters_sha256'],judge=JUDGE,judge_hard_cap=HARD_CAP)
    binding['native_labels_sha256']=plan['native_labels_sha256']
    save_once(base/'study_binding.json',binding)
    client=None
    try:
        tasks={t['judge_key']:t for t in plan['physical_judgments']}; cached={}
        for job in pending:
            raw,score,rid,unresolved=None,0,None,False
            if job['normal_completion']:
                key=job['judge_key'];task=tasks[key]
                if key not in cached:
                    if key not in existing and client is None:client=new_client(plan['deadline_unix'],api_key_file=api_key_file,base_url=base_url)
                    wrapper=StandingWrapper(journal,task,split,ph,client)
                    raw=evaluate(task['sample'],task['prediction'],wrapper);rid=wrapper.request_id
                    end=journal.ends.get(rid,{})
                    wire=inspect_wire(Path(end['raw_path']).read_bytes(),end.get('http_status')) if end.get('raw_path') else dict(valid=False)
                    valid=valid_evaluation(raw,task,wire)
                    cached[key]=(raw,wire.get('score') if valid else None,rid,not valid)
                raw,score,rid,unresolved=cached[key]
            row=dict(job_id=job['job_id'],sample_id=job['sample_id'],arm=job['arm'],split=split,
                phase_plan_sha256=ph,logical_input_sha256=digest(job),normal_completion=job['normal_completion'],
                execution_status=job['execution_status'],execution_failure=not job['normal_completion'],
                technical_valid=job['technical_valid'],
                wire_valid=job['wire_valid'],
                predicted_answer=job['predicted_answer'],source_response_sha256=job['response_sha256'],
                judge_key=job['judge_key'],judge_request_id=rid,score=score,raw_result=raw,
                unresolved_judge=unresolved,evaluator_sha256=EVALUATOR_SHA256,judge_model='gpt-6-luna',
                judge_max_tokens=512,judge_temperature=0.,add_notanswerable=True,automatic_retry=False)
            append(scores_path,row);scores[job['job_id']]=row
            if unresolved:raise RuntimeError('Standing evaluator output invalid/missing; stop incomplete, no retry or false0')
        starts,ends=journal_entries(journal.path)
        if time.time()>=plan['deadline_unix']:
            raise RuntimeError('Absolute T041 deadline reached; no complete efficacy receipt')
        report.update(status='COMPLETE',complete_judgments=len(scores),pending_logical_items=0,
            api_calls=len(starts)-initial_physical_count,
            cumulative_physical_judge_requests=len(starts),valid_judge_outputs=sum(not r['execution_failure']for r in scores.values()),
            normal_execution_count=sum(r['normal_completion']for r in scores.values()),
            technical_valid_items=sum(r['technical_valid']for r in scores.values()),
            wire_valid_items=sum(r['wire_valid']for r in scores.values()),
            execution_failure_zero_overlays=sum(r['execution_failure']for r in scores.values()),
            score_path=str(scores_path),score_sha256=sha(scores_path),journal_sha256=sha(journal.path)if journal.path.exists()else None,
            physical_judge_usage=[dict(request_id=i,usage=e.get('usage'),seconds=e['seconds'])for i,e in ends.items()])
        if split=='interface':
            need(report['wire_valid_items']==6 and report['valid_judge_outputs']==report['normal_execution_count']>=1,
                 'Smoke judge needs all6 valid HTTP envelopes and all normal>=1 valid judgments')
            save_once(base/'smoke_complete.json',dict(passed=True,reader_plan_sha256=plan['reader_plan_sha256'],
                prepared_manifest_sha256=plan['prepared_manifest_sha256'],smoke_completion_sha256=plan['reader_completion_sha256'],
                logical_items=6,technical_valid_items=report['technical_valid_items'],wire_valid_items=6,
                normal_execution_count=report['normal_execution_count'],
                valid_judge_outputs=report['valid_judge_outputs'],execution_failure_zero_overlays=report['execution_failure_zero_overlays'],
                evaluator_sha256=EVALUATOR_SHA256,model='gpt-6-luna',
                judgments_path=str(scores_path),judgments_sha256=sha(scores_path),phase_plan_sha256=ph))
        else:
            save_once(base/completion_name(split),dict(report,reader_plan_sha256=plan['reader_plan_sha256'],
                prepared_manifest_sha256=plan['prepared_manifest_sha256'],phase_plan_sha256=ph))
        return report
    finally:
        if client is not None:client.close()


@contextmanager
def grading_lock():
    directory=ART/'grading';directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.judge.lock').open('a')as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','check','grade'))
    parser.add_argument('--reader-plan',type=Path,required=True)
    parser.add_argument('--split',choices=('interface','dev','formal'),required=True)
    parser.add_argument('--model',default='gpt-6-luna')
    parser.add_argument('--add_notanswerable',action='store_true')
    parser.add_argument('--max-tokens',type=int,default=512)
    parser.add_argument('--temperature',type=float,default=0.)
    parser.add_argument('--base-url',default=DEFAULT_BASE_URL)
    parser.add_argument('--api-key-file',type=Path,default=DEFAULT_KEY)
    args=parser.parse_args(argv)
    validate_settings(args.model,args.add_notanswerable,args.max_tokens,args.temperature)
    with grading_lock():
        report=prepare(args.reader_plan,args.split)if args.mode=='prepare'else execute(args.reader_plan,args.split,
            mode=args.mode,api_key_file=args.api_key_file,base_url=args.base_url)
    print(json.dumps(report,ensure_ascii=False,indent=2));return 0


if __name__=='__main__':
    raise SystemExit(main())
