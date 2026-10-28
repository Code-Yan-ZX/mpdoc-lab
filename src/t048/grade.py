"""Independent T048 grading. Only this process opens private truth/cache inputs.

No evaluator prompt is changed. Unknown responses remain unresolved and stop this
client only. Importing the module neither opens a client nor reads any artifact.
"""
from __future__ import annotations
import argparse
import ast
from collections import defaultdict
import fcntl
import gzip
import json
import logging
import os
from pathlib import Path
import time
from types import SimpleNamespace
from src.t048.common import ART, OUT, ROOT, ARMS, append, digest, rows, save, sha, wire, usage_cost, COST_FIELDS, OUTCOME_FIELDS, FINAL_EXTRACTION_FIELDS

EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
MODEL = 'gpt-6-luna'
MAX_PHYSICAL_REQUESTS = 400
RETRY_ERRORS = frozenset(('APIConnectionError', 'APITimeoutError'))

def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Non-finite JSON number: ' + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def objectify(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: objectify(item) for key, item in value.items()})
    if isinstance(value, list):
        return [objectify(item) for item in value]
    return value


def binary(value):
    return type(value) in (int, float) and value in (0, 1)


def fingerprint(result, truth):
    return digest(dict(result=result, input=truth['input'], pdf_sha256=truth['pdf_sha256']))


def valid_raw_judgment(raw, truth, prediction):
    """A swallowed evaluator error, Boolean, or changed GT is never a label."""
    try:
        parsed = strict_json(raw['explanation'])
        value = parsed.get('binary_correctness') if isinstance(parsed, dict) else None
        source = truth['input']
        return (not raw.get('error') and binary(value) and binary(raw.get('score'))
                and raw['score'] == value
                and raw.get('doc_id') == source['doc_id']
                and raw.get('question') == source['question']
                and raw.get('predicted_answer') == prediction
                and digest(raw.get('ground_truth')) == digest(source['answer']))
    except (KeyError, TypeError, ValueError):
        return False


def inspect_response(data, status_code):
    """Inspect persisted HTTP bytes before the legacy evaluator parses them."""
    try:
        body = strict_json(data)
        choices = body['choices']
        if status_code != 200 or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError('Expected one successful judge choice')
        choice = choices[0]
        if choice.get('finish_reason') != 'stop':
            raise ValueError('Judge did not finish normally')
        text = choice['message']['content']
        if not isinstance(text, str):
            raise ValueError('Judge content is not text')
        parsed = strict_json(text)
        value = parsed.get('binary_correctness') if isinstance(parsed, dict) else None
        if not binary(value):
            raise ValueError('Judge label is not numeric binary')
        return dict(valid=True, score=int(value), body=body,
                    finish_reason='stop', usage=body.get('usage'))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return dict(valid=False, error=str(exc), score=None)


def evaluator_functions():
    path = ROOT / 'evaluation/evaluate_responses.py'
    if sha(path) != EVALUATOR_SHA:
        raise ValueError('Standing evaluator changed')
    names = {'normalize_pages', 'get_item_doc_question', 'get_item_evidence_pages',
             'resolve_ground_truth_row', 'evaluate_response', 'extract_answer_from_original', 'process_item'}
    selected = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in selected} != names:
        raise ValueError('Evaluator function set changed')
    ns = dict(ast=ast, json=json, logger=logging.getLogger('t048.grade'))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def evaluate(truth, prediction, wrapper):
    functions = evaluator_functions()
    normalize, process = functions['normalize_pages'], functions['process_item']
    source = truth['input']
    exact = {(source['doc_id'], source['question'], normalize(source.get('evidence_pages', []))): source}
    by_question = {(source['doc_id'], source['question']): [source]}
    return process(dict(input=source, final_answer=prediction, processed_response=prediction),
                   wrapper, MODEL, exact, by_question, 512, 0, True)


def validate_result(result, public, truth, ph):
    for key in ('sample_id','split','pdf_sha256'):
        if result.get(key)!=public.get(key) or truth.get(key)!=public.get(key):
            raise ValueError('Recovery generation identity differs: '+key)
    arm=result.get('arm');inp={k:truth['input'][k] for k in ('doc_id','question')}
    if (arm not in ARMS or result.get('plan_sha256')!=ph
            or any(public.get(k)!=v for k,v in inp.items())
            or public.get('input_sha256')!=digest(inp) or result.get('input_sha256')!=digest(inp)):
        raise ValueError('Recovery public input/plan binding differs')
    if result.get('generation_source') not in ('reference_reuse','technical_continuation','new_http'):
        raise ValueError('Unknown recovery generation source')
    expected=public.get('source_status',{}).get(arm)
    actual=result['generation_source']
    if expected is not None and actual != {'reference_reuse':'reference_reuse','replay_unknown':'technical_continuation','new_generation':'new_http'}.get(expected):
        raise ValueError('Frozen recovery/reuse routing differs')
    if result.get('outcome_known') is not True or result.get('execution_status') not in ('success','failed'):
        raise ValueError('Unknown recovery outcome cannot be graded')
    if not isinstance(result.get('predicted_answer'),str):
        raise ValueError('Recovery prediction is not the extracted string')
    final=result.get('final_extraction')
    if result['execution_status']=='success':
        if not isinstance(final,dict) or final.get('status')!='success' or final.get('answer')!=result['predicted_answer']:
            raise ValueError('Recovery final answer/extraction differs')
    elif isinstance(final,dict) and final.get('status')=='success':
        raise ValueError('Recovery failure contradicts successful final extraction')


def raw_reference(reference):
    raw = reference.get('raw_judgment')
    judgment = reference['judgment']
    if raw is not None:
        return raw
    if isinstance(judgment.get('raw_judgment'), dict):
        return judgment['raw_judgment']
    if isinstance(judgment.get('raw_result'), dict):
        return judgment['raw_result']
    path = judgment.get('raw_result_path')
    if not path or sha(path) != judgment.get('raw_result_sha256'):
        raise ValueError('Reference raw judgment absent or changed')
    with gzip.open(path, 'rb') as handle:
        return strict_json(handle.read())


def validate_reference(truth, reference, arm):
    """Validate every frozen candidate before answer matching, never by score."""
    generation, judgment = reference['generation'], reference['judgment']
    if digest(reference.get('input')) != digest(truth['input']):
        raise ValueError('Reference full input/GT differs')
    for key in ('sample_id', 'split', 'pdf_sha256'):
        if any(record.get(key) != truth.get(key) for record in (reference, generation, judgment)):
            raise ValueError('Reference identity differs: ' + key)
    expected = dict(arm=arm, predicted_answer=generation.get('predicted_answer'),
                    plan_sha256=generation.get('plan_sha256'), generation_fingerprint=fingerprint(generation, truth),
                    evaluator_sha256=EVALUATOR_SHA, judge_model=MODEL, judge_max_tokens=512,
                    judge_temperature=0, add_notanswerable=True, unresolved_judge=False)
    if (generation.get('arm') != arm or any(judgment.get(k) != v for k, v in expected.items())
            or not binary(judgment.get('score')) or judgment.get('add_notanswerable') is not True
            or type(judgment.get('judge_temperature')) not in (int, float)
            or generation.get('execution_status') not in ('success', 'failed')):
        raise ValueError('Reference generation/judge/configuration binding differs')
    failed = generation['execution_status'] == 'failed'
    if judgment.get('execution_failure') is not failed:
        raise ValueError('Reference failure overlay differs')
    if failed:
        if (judgment['score'] != 0 or judgment.get('judgment_source') not in ('execution_failure_zero', 'reference_judgment_reuse')
                or reference.get('raw_judgment') is not None):
            raise ValueError('Failed reference lacks a known zero overlay')
        raw = None
    else:
        raw = raw_reference(reference)
        final = generation.get('final_extraction')
        if (not isinstance(final, dict) or final.get('status') != 'success'
                or final.get('answer') != generation['predicted_answer']
                or judgment.get('judgment_source') not in ('standing_evaluator', 'reference_judgment_reuse', 'same_batch_judgment_reuse')
                or judgment.get('judge_truncated', False)
                or not valid_raw_judgment(raw, truth, generation['predicted_answer'])
                or raw['score'] != judgment['score']):
            raise ValueError('Reference raw judgment or final extraction differs')
    return raw


def reference_entry(truth, container, arm):
    if (any(container.get(k)!=truth.get(k) for k in ('sample_id','split','pdf_sha256'))
            or digest(container.get('input'))!=digest(truth['input'])):
        raise ValueError('Private recovery reference full input/cohort differs')
    original=container.get('references',{}).get(arm)
    if original is None:
        return None
    entry=dict(truth,**original)
    generation=entry.get('generation')
    if not isinstance(generation,dict):
        raise ValueError('Recovery reference lacks its complete original generation')
    for key in ('sample_id','split','pdf_sha256'):
        if generation.get(key)!=truth.get(key):
            raise ValueError('Recovery original generation identity differs')
    if generation.get('arm')!=arm or generation.get('execution_status') not in ('success','failed'):
        raise ValueError('Recovery original generation is unknown/foreign')
    if entry.get('judgment') is not None:
        validate_reference(truth,entry,arm)
    return entry


def reusable_reference(result, truth, reference):
    if reference is None:
        if result.get('generation_source')=='reference_reuse':
            raise ValueError('Completed reuse lacks its original full generation')
        return None
    generation=reference['generation']
    same=(generation['predicted_answer']==result['predicted_answer']
          and generation['execution_status']==result['execution_status'])
    if result.get('generation_source')=='reference_reuse':
        if not same:
            raise ValueError('Completed recovery result changed original answer/outcome')
        for key in (*OUTCOME_FIELDS,*COST_FIELDS):
            if key not in generation:
                continue
            expected=generation[key]
            if key=='final_extraction' and isinstance(expected,dict):
                expected={k:expected[k] for k in FINAL_EXTRACTION_FIELDS if k in expected}
                actual=result.get(key)
                if isinstance(actual,dict):actual={k:actual[k] for k in FINAL_EXTRACTION_FIELDS if k in actual}
            else:
                actual=result.get(key)
            if actual!=expected:
                raise ValueError('Completed recovery result changed original field: '+key)
    if reference.get('judgment') is None:
        return None
    raw=validate_reference(truth,reference,result['arm'])
    if not same:
        return None
    judgment=reference['judgment']
    return dict(score=int(judgment['score']),raw_judgment=raw,
        reference_arm=result['arm'],reference_sample_id=truth['sample_id'],
        reference_generation_sha256=digest(generation),reference_judgment_sha256=digest(judgment),
        reference_full_input_sha256=digest(truth['input']),reference_raw_judgment_sha256=digest(raw),
        reference_provenance=reference.get('reference_provenance'))


def _write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return dict(path=str(path), sha256=sha(path), bytes=len(data))


class Journal:
    """Own durable T048 ledger; all splits share the hard 400 physical cap.

    Callers hold the exclusive T048 process lock for the full grading run.
    An interrupted reservation or an invalid reply blocks resumption. A valid
    persisted response can be replayed without another HTTP request.
    """
    def __init__(self, plan, ph, *, art=None, out=None):
        self.plan, self.ph = plan, ph
        self.art, self.out = Path(art or ART), Path(out or OUT)
        self.path = self.out / 'judge_requests.jsonl'
        self.anchor = self.out / 'judge_budget.json'
        self.starts, self.ends = {}, {}
        self.labels = defaultdict(list)
        limit = plan.get('limits', {}).get('judge_http', MAX_PHYSICAL_REQUESTS)
        if type(limit) is not int or not 1 <= limit <= MAX_PHYSICAL_REQUESTS:
            raise ValueError('Judge physical cap must be at most 400')
        self.old_count = plan.get('original_judge_physical_calls')
        if type(self.old_count) is not int or not 0 <= self.old_count <= 2200:
            raise ValueError('Frozen original judge physical count is invalid')
        self.limit = min(limit, 2200 - self.old_count)
        events = rows(self.path)
        if events and not self.anchor.exists():
            raise ValueError('Judge budget anchor missing')
        if self.anchor.exists():
            anchor = strict_json(self.anchor.read_bytes())
            if (anchor.get('plan_sha256') != ph or not self.path.exists()
                    or anchor.get('journal_sha256') != sha(self.path)
                    or anchor.get('reserved') != sum(r.get('event') == 'start' for r in events)):
                raise ValueError('Judge journal truncated/reset or anchor differs')
        for event in events:
            rid = event.get('request_id')
            target = self.starts if event.get('event') == 'start' else self.ends if event.get('event') == 'end' else None
            if (target is None or type(rid) is not int or rid in target
                    or event.get('plan_sha256') != ph):
                raise ValueError('Duplicate or foreign judge journal event')
            target[rid] = event
            if event['event'] == 'start':
                self.labels[event['label']].append(event)
                if event.get('sdk_max_retries') != 0:
                    raise ValueError('SDK retry drift')
                payload = self._read_request(event)
                self._validate_payload(payload)
        if set(self.starts) != set(range(1, len(self.starts) + 1)) or len(self.starts) > self.limit:
            raise ValueError('Judge sequence or physical budget differs')
        if self.starts.keys() != self.ends.keys():
            raise RuntimeError('Unknown pending judge request; inspect before restart')
        for label, attempts in self.labels.items():
            if [r.get('attempt') for r in attempts] != list(range(1, len(attempts) + 1)) or len(attempts) > 2:
                raise ValueError('Judge explicit retry sequence differs')
            if len({r['payload_sha256'] for r in attempts}) != 1:
                raise ValueError('Judge retry payload changed')
            for index, start in enumerate(attempts):
                end = self.ends[start['request_id']]
                if end.get('label') != label or end.get('attempt') != start['attempt']:
                    raise ValueError('Judge end identity differs')
                if end.get('outcome') == 'received':
                    parsed = self._read_response(end)
                    if not parsed['valid']:
                        raise RuntimeError('Invalid prior judge response; inspect before restart')
                    if index != len(attempts) - 1:
                        raise ValueError('Judge retried a received response')
                elif (end.get('outcome') != 'transport_error' or index != 0
                      or end.get('error_type') not in RETRY_ERRORS or len(attempts) != 2):
                    raise RuntimeError('Failed/unknown prior judge request; inspect before restart')

    def _validate_payload(self, payload):
        if (set(payload) != {'model', 'messages', 'max_tokens', 'temperature'}
                or payload.get('model') != MODEL or type(payload.get('max_tokens')) is not int
                or payload['max_tokens'] != 512 or type(payload.get('temperature')) not in (int, float)
                or payload['temperature'] != 0):
            raise ValueError('Standing judge configuration drift')

    def _read_request(self, start):
        spec = start['request']
        if sha(spec['path']) != spec['sha256']:
            raise ValueError('Durable judge request changed')
        with gzip.open(spec['path'], 'rb') as handle:
            data = handle.read()
        payload = strict_json(data)
        if digest(payload) != start['payload_sha256']:
            raise ValueError('Judge payload differs')
        return payload

    def _read_response(self, end):
        spec = end['response']
        if sha(spec['path']) != spec['sha256']:
            raise ValueError('Durable judge response changed')
        return inspect_response(Path(spec['path']).read_bytes(), end['status_code'])

    def _event(self, value):
        append(self.path, value)
        save(self.anchor, dict(plan_sha256=self.ph, reserved=len(self.starts),
                               journal_sha256=sha(self.path)))

    def request(self, client, label, payload):
        self._validate_payload(payload)
        previous = self.labels.get(label, [])
        if previous:
            if any(r['payload_sha256'] != digest(payload) for r in previous):
                raise ValueError('Replayed judge payload changed')
            end = self.ends[previous[-1]['request_id']]
            if end.get('outcome') != 'received':
                raise RuntimeError('Prior failed judge request cannot be silently reissued')
            parsed = self._read_response(end)
            if not parsed['valid']:
                raise RuntimeError('Prior invalid judge response cannot be silently reissued')
            return objectify(parsed['body'])
        for attempt in (1, 2):
            from src.t048.common import require_deadline
            require_deadline(self.plan)
            remaining = self.plan['deadline_unix'] - time.time()
            if remaining <= 0 or len(self.starts) >= self.limit:
                raise RuntimeError('Judge deadline or physical request bound reached')
            rid = len(self.starts) + 1
            base = self.art / 'judge_wire' / f'{rid:04d}'
            start = dict(event='start', request_id=rid, label=label, attempt=attempt,
                         plan_sha256=self.ph, payload_sha256=digest(payload), unix=time.time(),
                         sdk_max_retries=0,
                         request=wire(base.with_suffix('.request.json.gz'), payload))
            self.starts[rid] = start
            self.labels[label].append(start)
            self._event(start)
            began = time.monotonic()
            try:
                response = client.with_options(max_retries=0, timeout=min(600., remaining)).chat.completions.with_raw_response.create(**payload)
                data, status = response.http_response.content, response.status_code
            except Exception as exc:
                error_response = getattr(exc, 'response', None)
                error_data = getattr(error_response, 'content', None)
                error_status = getattr(error_response, 'status_code', None)
                if isinstance(error_data, bytes) and type(error_status) is int:
                    spec = _write_bytes(base.with_suffix('.response.bin'), error_data)
                    end = dict(event='end', request_id=rid, label=label, attempt=attempt,
                               plan_sha256=self.ph, unix=time.time(), seconds=time.monotonic() - began,
                               outcome='received', error_type=type(exc).__name__, response=spec,
                               status_code=error_status, valid_response=False, usage=None, unknown_usage=True)
                    self.ends[rid] = end
                    self._event(end)
                    raise RuntimeError('Judge HTTP error; no retry or label produced') from exc
                end = dict(event='end', request_id=rid, label=label, attempt=attempt,
                           plan_sha256=self.ph, unix=time.time(), seconds=time.monotonic() - began,
                           outcome='transport_error', error_type=type(exc).__name__,
                           status_code=getattr(exc, 'status_code', None), usage=None, unknown_usage=True)
                self.ends[rid] = end
                self._event(end)
                if attempt == 1 and type(exc).__name__ in RETRY_ERRORS:
                    continue
                raise RuntimeError('Judge transport failed; no label produced') from exc
            spec = _write_bytes(base.with_suffix('.response.bin'), data)
            parsed = inspect_response(data, status)
            end = dict(event='end', request_id=rid, label=label, attempt=attempt,
                       plan_sha256=self.ph, unix=time.time(), seconds=time.monotonic() - began,
                       outcome='received', status_code=status, response=spec,
                       valid_response=parsed['valid'], usage=parsed.get('usage'),
                       unknown_usage=bool(usage_cost(parsed.get('usage'))['unknown_usage_calls']),
                       finish_reason=parsed.get('finish_reason'))
            self.ends[rid] = end
            self._event(end)
            if not parsed['valid']:
                raise RuntimeError('Invalid judge response; no label produced')
            return objectify(parsed['body'])


class Wrapper:
    def __init__(self, client, journal, label):
        self.client, self.journal, self.label = client, journal, label
        self.failed = False

    def create(self, **payload):
        try:
            return self.journal.request(self.client, self.label, payload)
        except Exception:
            self.failed = True
            raise


def index_cases(records, description):
    result = {}
    for record in records:
        key = record.get('sample_id')
        if not isinstance(key, str) or not key or key in result:
            raise ValueError('Duplicate/invalid ' + description)
        result[key] = record
    return result


def index_arms(records, description):
    result = {}
    for record in records:
        key = (record.get('arm'), record.get('sample_id'))
        if key[0] not in ARMS or not isinstance(key[1], str) or key in result:
            raise ValueError('Duplicate/invalid ' + description)
        result[key] = record
    return result


def base_record(result, truth, ph):
    return dict(sample_id=truth['sample_id'], arm=result['arm'], split=truth['split'],
                group=truth.get('group'), pdf_sha256=truth['pdf_sha256'],
                input_sha256=result['input_sha256'], full_input_sha256=digest(truth['input']),
                predicted_answer=result['predicted_answer'],
                execution_status=result['execution_status'], result_sha256=digest(result),
                generation_fingerprint=fingerprint(result, truth), plan_sha256=ph,
                evaluator_sha256=EVALUATOR_SHA, judge_model=MODEL, judge_max_tokens=512,
                judge_temperature=0, add_notanswerable=True,
                execution_failure=result['execution_status'] == 'failed', generation_source=result['generation_source'])


def grade_result(result, truth, reference, ph, journal, client_factory):
    if result.get('outcome_known') is not True or result.get('execution_status') not in ('success','failed'):
        raise ValueError('Unknown generation must not receive a judge call or zero overlay')
    record=base_record(result,truth,ph)
    reused=reusable_reference(result,truth,reference)
    if reused is not None:
        record.update(reused,unresolved_judge=False,judgment_source='reference_judgment_reuse',
                      new_judge_physical_requests=0,judge_request_ids=[])
    elif result['execution_status']=='failed':
        record.update(score=0,raw_judgment=None,unresolved_judge=False,judgment_source='execution_failure_zero',
                      new_judge_physical_requests=0,judge_request_ids=[])
    else:
        label=f'grade:{result["arm"]}:{truth["sample_id"]}:{record["generation_fingerprint"]}'
        wrapper=Wrapper(client_factory(),journal,label)
        raw=evaluate(truth,result['predicted_answer'],wrapper)
        valid=not wrapper.failed and valid_raw_judgment(raw,truth,result['predicted_answer'])
        ids=[r['request_id'] for r in journal.labels.get(label,[])]
        record.update(score=int(raw['score']) if valid else None,raw_judgment=raw,unresolved_judge=not valid,
                      judgment_source='standing_evaluator',new_judge_physical_requests=len(ids),judge_request_ids=ids)
    return record


def validate_prior(record, result, truth, ph, *, reference, journal=None):
    base = base_record(result, truth, ph)
    if any(record.get(k) != v for k, v in base.items()):
        raise ValueError('Prior label generation/configuration binding differs')
    if record.get('unresolved_judge') is not False or not binary(record.get('score')):
        raise RuntimeError('Prior invalid/unresolved judge; inspect before restart')
    source = record.get('judgment_source')
    if source == 'execution_failure_zero':
        if result['execution_status'] != 'failed' or record['score'] != 0 or record.get('raw_judgment') is not None:
            raise ValueError('Failure zero contradicts generation')
    elif source == 'reference_judgment_reuse':
        reused = reusable_reference(result, truth, reference)
        if reused is None or any(digest(record.get(k)) != digest(v) for k, v in reused.items()):
            raise ValueError('Cached label full raw identity differs')
        expected = 'reference_judgment_reuse'
        if source != expected:
            raise ValueError('Cache source differs')
    elif source == 'standing_evaluator':
        if (result['execution_status'] != 'success' or
                not valid_raw_judgment(record.get('raw_judgment'), truth, result['predicted_answer'])
                or record['raw_judgment']['score'] != record['score']):
            raise ValueError('Standing label raw binding differs')
        if journal is None:
            raise ValueError('Standing label requires durable journal replay')
        label = f'grade:{result["arm"]}:{truth["sample_id"]}:{record["generation_fingerprint"]}'
        attempts = journal.labels.get(label, [])
        if (not attempts or record.get('judge_request_ids') != [r['request_id'] for r in attempts]
                or type(record.get('new_judge_physical_requests')) is not int
                or record['new_judge_physical_requests'] != len(attempts)):
            raise ValueError('Standing label request attribution differs')
        parsed = journal._read_response(journal.ends[attempts[-1]['request_id']])
        class Replay:
            def create(self, **payload):
                if not parsed['valid'] or any(r['payload_sha256'] != digest(payload) for r in attempts):
                    raise ValueError('Stored judge payload differs from evaluator replay')
                return objectify(parsed['body'])
        if digest(evaluate(truth, result['predicted_answer'], Replay())) != digest(record['raw_judgment']):
            raise ValueError('Stored raw label differs from evaluator replay')
    else:
        raise ValueError('Unknown judgment source')
    if source != 'standing_evaluator' and (record.get('new_judge_physical_requests') != 0 or record.get('judge_request_ids') != []):
        raise ValueError('Cache/zero overlay claims physical judge requests')


def write_interface_gate(public_rows, result_rows, judgment_rows, truths, references, ph, *, journal=None, out=None):
    public = index_cases(public_rows, 'public case')
    results = index_arms(result_rows, 'generation')
    labels = index_arms(judgment_rows, 'judgment')
    ids = [sid for sid, case in public.items() if case['split'] == 'interface']
    if len(ids) != 6:
        raise ValueError('Interface gate requires the fixed six cases')
    path = Path(out or OUT) / 'interface_gate.json'
    expected = [(arm, sid) for sid in ids for arm in ARMS]
    if not set(expected) <= results.keys() or not set(expected) <= labels.keys():
        path.unlink(missing_ok=True)
        return None
    entries = []
    try:
        for sid in ids:
            cache = None
            for arm in ARMS:
                result, label = results[arm, sid], labels[arm, sid]
                validate_result(result, public[sid], truths[sid], ph)
                validate_prior(label, result, truths[sid], ph, reference=reference_entry(truths[sid],references[sid],arm), journal=journal)
                entries.append(dict(sample_id=sid, arm=arm, result_sha256=digest(result), settled=True))
    except (ValueError, RuntimeError, KeyError):
        path.unlink(missing_ok=True)
        raise
    receipt = dict(plan_sha256=ph, count=12, settled=True, entries=entries,
                   generation_results_sha256=digest(sorted((results[key] for key in expected), key=lambda r:(r['sample_id'], r['arm']))))
    save(path, receipt)
    return receipt


def grade_available(split, *, client_factory=None):
    from src.t048.common import load_frozen
    plan, ph, public_rows = load_frozen()
    if sha(ROOT / 'evaluation/evaluate_responses.py') != EVALUATOR_SHA:
        raise ValueError('Standing evaluator changed')
    public = index_cases(public_rows, 'public case')
    truths = index_cases(rows(plan['artifacts']['truth_cases']['path']), 'truth case')
    references = index_cases(rows(plan['artifacts']['reference_cases']['path']), 'reference case')
    if list(public) != list(truths) or list(public) != list(references):
        raise ValueError('Frozen public/private/reference cohort/order differs')
    old_events=rows(plan['artifacts']['original_judge_requests']['path'])
    original_starts=[row for row in old_events if row.get('event')=='start']
    if (len(original_starts)!=plan.get('original_judge_physical_calls')
            or len({row['request_id'] for row in original_starts})!=len(original_starts)):
        raise ValueError('Original judge ledger/count binding differs')
    clients = []
    def factory():
        if not clients:
            if client_factory is not None:
                clients.append(client_factory())
            else:
                import httpx
                from openai import OpenAI
                clients.append(OpenAI(api_key=Path('/home/yzx/doct/artifacts/secrets/gpt41_key').read_text().strip(),
                    base_url='https://llm-api.net/v1', max_retries=0, timeout=600,
                    http_client=httpx.Client(trust_env=False, timeout=600)))
        return clients[0]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.judge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(plan, ph)
        result_rows = [r for arm in ARMS for r in rows(OUT / 'arms' / arm / 'results.jsonl')]
        results = index_arms(result_rows, 'generation')
        prior = index_arms(rows(OUT / 'judgments.jsonl'), 'judgment')
        if not set(prior) <= set(results) or any(sid not in public for _, sid in results):
            raise ValueError('Foreign generation/judgment')
        # Validate the entire reference pool before spending anything. No score ordering.
        caches = {(arm,sid):reference_entry(truths[sid],references[sid],arm) for sid in public for arm in ARMS}
        for sid in public:
            for arm in ARMS:
                key = arm, sid
                if key not in results:
                    continue
                validate_result(results[key], public[sid], truths[sid], ph)
                reusable_reference(results[key],truths[sid],caches[key])
                if key in prior:
                    validate_prior(prior[key], results[key], truths[sid], ph, reference=caches[key], journal=journal)
        try:
            for sid in public:
                if public[sid]['split'] != split:
                    continue
                for arm in ARMS:
                    key = arm, sid
                    if key not in results or key in prior:
                        continue
                    record = grade_result(results[key], truths[sid], caches[key], ph, journal, factory)
                    append(OUT / 'judgments.jsonl', record)
                    prior[key] = record
                    if record['unresolved_judge']:
                        raise RuntimeError('Invalid/unknown judge; no partial effects or further requests')
                    print(json.dumps(dict(sample_id=sid, arm=arm, split=split, settled=True,
                                          source=record['judgment_source'])), flush=True)
            if split == 'interface':
                write_interface_gate(public_rows, result_rows, list(prior.values()), truths, references, ph, journal=journal)
        finally:
            for client in clients:
                client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('interface', 'formal'), required=True)
    args = parser.parse_args()
    grade_available(args.split)


if __name__ == '__main__':
    main()
