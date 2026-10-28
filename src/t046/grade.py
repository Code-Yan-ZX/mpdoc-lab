"""Independent T046 grading through the unchanged standing evaluator.

Only this module reads private GT. Frozen source selection and QA are never
changed by grading. Importing this module performs no IO or model requests.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import gzip
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from src.t046.common import ART, OUT, ROOT, append, digest, rows, save, sha, wire

ARM = 'C2_zero_bm25_fallback'
REFERENCE_ARM = 'C_hybrid'
EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
MODEL = 'gpt-6-luna'
MAX_PHYSICAL_REQUESTS = 220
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


def evaluate(truth, prediction, wrapper):
    """Singleton GT maps avoid ambiguous legacy question/evidence fallbacks."""
    # Compile the hash-verified original functions without importing unrelated
    # legacy model/client dependencies. No evaluator function is modified.
    from src.t046.prepare import evaluator_functions
    functions = evaluator_functions()
    normalize_pages, process_item = functions['normalize_pages'], functions['process_item']
    source = truth['input']
    exact = {(source['doc_id'], source['question'], normalize_pages(source.get('evidence_pages', []))): source}
    by_question = {(source['doc_id'], source['question']): [source]}
    return process_item(dict(input=source, final_answer=prediction, processed_response=prediction),
                        wrapper, MODEL, exact, by_question, 512, 0, True)


def validate_result(result, public, truth, ph):
    for key in ('sample_id', 'split', 'pdf_sha256'):
        if public.get(key) != truth.get(key) or result.get(key) != public.get(key):
            raise ValueError('Result identity differs: ' + key)
    source = truth['input']
    if (source.get('doc_id') != public.get('doc_id')
            or source.get('question') != public.get('question')
            or public.get('input_sha256') != digest(source)
            or result.get('input_sha256') != public.get('input_sha256')
            or result.get('plan_sha256') != ph or result.get('arm') != ARM
            or result.get('target_payload_sha256') != public.get('target_payload_sha256')
            or result.get('pages_for_qa') != public.get('selected_reader_pages')):
        raise ValueError('Result frozen input/payload/page binding differs')
    if result.get('generation_source') not in ('new_http', 'reference_reuse'):
        raise ValueError('Unknown generation source')
    if (type(public.get('reuse_generation')) is not bool
            or (result['generation_source'] == 'reference_reuse') != public['reuse_generation']):
        raise ValueError('Generation source differs from the frozen reuse decision')
    if result.get('outcome_known') is not True:
        raise ValueError('Unknown execution outcome cannot be graded')
    if not isinstance(result.get('predicted_answer'), str):
        raise ValueError('Prediction must be the extracted string')
    status = result.get('execution_status')
    if status not in ('success', 'failed'):
        raise ValueError('Unknown execution outcome cannot be graded')
    final = result.get('final_extraction')
    if status == 'success':
        if (not isinstance(final, dict) or final.get('status') != 'success'
                or final.get('answer') != result['predicted_answer']):
            raise ValueError('Extracted answer differs from graded answer')
    elif isinstance(final, dict) and final.get('status') == 'success':
        raise ValueError('Failure contradicts successful final extraction')


def _raw_reference(reference):
    raw = reference.get('raw_judgment')
    judgment = reference['judgment']
    if raw is not None:
        return raw
    if isinstance(judgment.get('raw_result'), dict):
        return judgment['raw_result']
    path = judgment.get('raw_result_path')
    if not path or sha(path) != judgment.get('raw_result_sha256'):
        raise ValueError('Reference raw judgment is absent or changed')
    with gzip.open(path, 'rb') as handle:
        return strict_json(handle.read())


def reusable_reference(result, truth, reference):
    """Per-sample reuse requires exact full native input, PDF, and prediction.

    Invalid frozen reference evidence stops the run. A different prediction
    simply needs a fresh judgment; question-only matches are insufficient.
    """
    if reference is None:
        if result.get('generation_source') == 'reference_reuse':
            raise ValueError('Reused generation lacks a frozen reference')
        return None
    generation, judgment = reference['generation'], reference['judgment']
    for key in ('sample_id', 'split', 'pdf_sha256'):
        if (reference.get(key) != truth.get(key) or generation.get(key) != truth.get(key)
                or judgment.get(key) != truth.get(key)):
            raise ValueError('Reference identity differs: ' + key)
    if digest(reference.get('input')) != digest(truth['input']):
        raise ValueError('Reference full input/GT differs')
    if (generation.get('arm') != REFERENCE_ARM or judgment.get('arm') != REFERENCE_ARM
            or generation.get('input_sha256') != digest(truth['input'])
            or judgment.get('plan_sha256') != generation.get('plan_sha256')
            or judgment.get('generation_fingerprint') != fingerprint(generation, reference)
            or judgment.get('predicted_answer') != generation.get('predicted_answer')
            or judgment.get('unresolved_judge') is not False
            or not binary(judgment.get('score'))):
        raise ValueError('Reference generation/judgment binding is invalid')
    expected = dict(evaluator_sha256=EVALUATOR_SHA, judge_model=MODEL,
                    judge_max_tokens=512, judge_temperature=0, add_notanswerable=True)
    if (any(judgment.get(key) != value for key, value in expected.items())
            or type(judgment.get('judge_temperature')) not in (int, float)
            or judgment.get('add_notanswerable') is not True):
        raise ValueError('Reference standing evaluator configuration differs')
    failed = generation.get('execution_status') == 'failed'
    if generation.get('execution_status') not in ('success', 'failed'):
        raise ValueError('Reference execution outcome is unknown')
    if judgment.get('execution_failure') is not failed:
        raise ValueError('Reference failure overlay differs')
    if failed:
        if (judgment['score'] != 0 or judgment.get('raw_result') is not None
                or judgment.get('judgment_source') != 'execution_failure_zero'):
            raise ValueError('Reference failed generation lacks a valid zero overlay')
        raw = None
    else:
        if judgment.get('judgment_source') != 'standing_evaluator':
            raise ValueError('Reference label did not use the standing evaluator')
        raw = _raw_reference(reference)
        final = generation.get('final_extraction')
        if (not isinstance(final, dict) or final.get('status') != 'success'
                or final.get('answer') != generation['predicted_answer']
                or judgment.get('judge_truncated', False)
                or not valid_raw_judgment(raw, truth, generation['predicted_answer'])
                or raw['score'] != judgment['score']):
            raise ValueError('Reference raw judge/final answer is invalid')
    matches = (result['predicted_answer'] == generation['predicted_answer']
               and result['execution_status'] == generation['execution_status'])
    if result.get('generation_source') == 'reference_reuse' and not matches:
        raise ValueError('Reused generation prediction or execution status changed')
    if (result.get('generation_source') == 'reference_reuse'
            and result.get('reference_generation_sha256') != digest(generation)):
        raise ValueError('Reused generation does not bind the complete original result SHA')
    if not matches:
        return None
    return dict(score=int(judgment['score']), raw_judgment=raw,
                reference_generation_sha256=digest(generation),
                reference_judgment_sha256=digest(judgment),
                reference_provenance=reference.get('reference_provenance'),
                reference_sample_id=reference['sample_id'], reference_arm=REFERENCE_ARM)


def _write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return dict(path=str(path), sha256=sha(path), bytes=len(data))


class Journal:
    """Own durable T046 ledger; all splits share the hard 220 physical cap.

    Callers hold the exclusive T046 process lock for the full grading run.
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
            raise ValueError('Judge physical cap must be at most 220')
        self.limit = limit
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
            from src.t046.common import require_deadline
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
                       unknown_usage=not isinstance(parsed.get('usage'), dict),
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


def _unique(items, description):
    result = {}
    for item in items:
        sid = item.get('sample_id')
        if not isinstance(sid, str) or not sid or sid in result:
            raise ValueError('Duplicate/invalid ' + description)
        result[sid] = item
    return result


def _base_record(result, truth, ph):
    return dict(sample_id=truth['sample_id'], arm=ARM, split=truth['split'],
                group=truth.get('group'), pdf_sha256=truth['pdf_sha256'],
                input_sha256=digest(truth['input']), target_payload_sha256=result['target_payload_sha256'],
                predicted_answer=result['predicted_answer'], execution_status=result['execution_status'],
                result_sha256=digest(result), generation_fingerprint=fingerprint(result, truth), plan_sha256=ph,
                evaluator_sha256=EVALUATOR_SHA, judge_model=MODEL, judge_max_tokens=512,
                judge_temperature=0, add_notanswerable=True,
                execution_failure=result['execution_status'] == 'failed',
                generation_source=result['generation_source'])


def grade_result(result, truth, reference, ph, journal, client_factory):
    record = _base_record(result, truth, ph)
    reused = reusable_reference(result, truth, reference)
    if result['execution_status'] == 'failed' and result.get('generation_source') == 'new_http':
        record.update(score=0, raw_judgment=None, unresolved_judge=False,
                      judgment_source='execution_failure_zero', new_judge_physical_requests=0, judge_request_ids=[])
    elif reused is not None:
        record.update(reused, unresolved_judge=False, judgment_source='reference_judgment_reuse',
                      new_judge_physical_requests=0, judge_request_ids=[])
    else:
        label = f'grade:{ARM}:{truth["sample_id"]}:{record["generation_fingerprint"]}'
        before = len(journal.starts)
        wrapper = Wrapper(client_factory(), journal, label)
        raw = evaluate(truth, result['predicted_answer'], wrapper)
        valid = not wrapper.failed and valid_raw_judgment(raw, truth, result['predicted_answer'])
        request_ids = [r['request_id'] for r in journal.labels.get(label, [])]
        record.update(score=int(raw['score']) if valid else None, raw_judgment=raw,
                      unresolved_judge=not valid, judgment_source='standing_evaluator',
                      new_judge_physical_requests=len(request_ids),
                      judge_requests_sent_this_invocation=len(journal.starts) - before,
                      judge_request_ids=request_ids)
    return record


def validate_prior(record, result, truth, ph, *, reference=None, journal=None):
    base = _base_record(result, truth, ph)
    if any(record.get(key) != value for key, value in base.items()):
        raise ValueError('Prior judgment generation/configuration binding differs')
    if record.get('unresolved_judge') is not False or not binary(record.get('score')):
        raise RuntimeError('Prior unresolved/invalid judge requires inspection')
    source = record.get('judgment_source')
    if source == 'execution_failure_zero':
        if (result['execution_status'] != 'failed' or record['score'] != 0
                or record.get('raw_judgment') is not None or result['generation_source'] != 'new_http'):
            raise ValueError('Prior execution failure overlay differs')
    elif source == 'reference_judgment_reuse':
        reused = reusable_reference(result, truth, reference)
        if reused is None or any(digest(record.get(key)) != digest(value) for key, value in reused.items()):
            raise ValueError('Prior reference reuse provenance differs')
    elif source == 'standing_evaluator':
        if (result['execution_status'] != 'success'
                or not valid_raw_judgment(record.get('raw_judgment'), truth, result['predicted_answer'])
                or record['raw_judgment']['score'] != record['score']):
            raise ValueError('Prior raw judge label differs')
        if journal is None:
            raise ValueError('Standing prior requires the independent judge journal')
        label = f'grade:{ARM}:{truth["sample_id"]}:{record["generation_fingerprint"]}'
        attempts = journal.labels.get(label, [])
        if not attempts or record.get('judge_request_ids') != [r['request_id'] for r in attempts]:
            raise ValueError('Prior judge request attribution differs')
        if (type(record.get('new_judge_physical_requests')) is not int
                or record['new_judge_physical_requests'] != len(attempts)):
            raise ValueError('Prior physical judge cost attribution differs')
        parsed = journal._read_response(journal.ends[attempts[-1]['request_id']])
        class Replay:
            def create(self, **payload):
                if not parsed['valid'] or any(r['payload_sha256'] != digest(payload) for r in attempts):
                    raise ValueError('Prior judge payload or wire differs')
                return objectify(parsed['body'])
        replay = evaluate(truth, result['predicted_answer'], Replay())
        if digest(replay) != digest(record['raw_judgment']):
            raise ValueError('Prior raw judge differs from durable evaluator replay')
    else:
        raise ValueError('Unknown prior judgment source')
    if source != 'standing_evaluator' and (record.get('new_judge_physical_requests') != 0
                                           or record.get('judge_request_ids') != []):
        raise ValueError('Non-HTTP label claims physical judge requests')


def write_interface_gate(public_rows, result_rows, judgment_rows, truths, references,
                         ph, *, journal=None, out=None):
    """Publish only public bindings after all six private labels validate.

    The generation process reads this receipt, never judgments.jsonl. No GT,
    raw judge response, or correctness score appears in the public receipt.
    """
    public = _unique(public_rows, 'public case')
    results = _unique(result_rows, 'generation result')
    judgments = _unique(judgment_rows, 'judgment')
    expected = [sid for sid, case in public.items() if case['split'] == 'interface']
    if len(expected) != 6:
        raise ValueError('Public interface gate requires the fixed six cases')
    path = Path(out or OUT) / 'interface_gate.json'
    if not set(expected) <= results.keys() or not set(expected) <= judgments.keys():
        # Never leave a stale passing receipt when the current evidence is partial.
        path.unlink(missing_ok=True)
        return None
    entries = []
    try:
        for sid in expected:
            result, judgment = results[sid], judgments[sid]
            validate_result(result, public[sid], truths[sid], ph)
            validate_prior(judgment, result, truths[sid], ph,
                           reference=references[sid], journal=journal)
            entries.append(dict(sample_id=sid, split='interface', arm=ARM,
                                result_sha256=digest(result), predicted_answer=result['predicted_answer'],
                                label_sha256=digest(judgment)))
    except (ValueError, RuntimeError, KeyError):
        path.unlink(missing_ok=True)
        raise
    selected = sorted((results[sid] for sid in expected), key=lambda row: row['sample_id'])
    receipt = dict(plan_sha256=ph, count=6, settled=True, entries=entries,
                   generation_results_sha256=digest(selected))
    save(path, receipt)
    return receipt


def grade_available(split, *, client_factory=None):
    from src.t046.common import load_frozen
    plan, ph, public_rows = load_frozen()
    if sha(ROOT / 'evaluation/evaluate_responses.py') != EVALUATOR_SHA:
        raise ValueError('Standing evaluator changed')
    public = _unique(public_rows, 'public case')
    truth = _unique(rows(plan['artifacts']['truth_cases']['path']), 'truth case')
    references = _unique(rows(plan['artifacts']['reference_cases']['path']), 'reference case')
    if public.keys() != truth.keys() or public.keys() != references.keys():
        raise ValueError('Frozen public/private/reference denominator differs')
    OUT.mkdir(parents=True, exist_ok=True)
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
    with (OUT / '.judge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(plan, ph)
        results = _unique(rows(OUT / 'results.jsonl'), 'generation result')
        prior = _unique(rows(OUT / 'judgments.jsonl'), 'prior judgment')
        if not results.keys() <= public.keys() or not prior.keys() <= results.keys():
            raise ValueError('Foreign generation/judgment')
        # Validate every available split before spending anything.
        for sid, result in results.items():
            validate_result(result, public[sid], truth[sid], ph)
            reusable_reference(result, truth[sid], references[sid])
            if sid in prior:
                validate_prior(prior[sid], result, truth[sid], ph, reference=references[sid], journal=journal)
        try:
            for sid in public:
                if public[sid]['split'] != split or sid not in results or sid in prior:
                    continue
                record = grade_result(results[sid], truth[sid], references[sid], ph, journal, factory)
                append(OUT / 'judgments.jsonl', record)
                prior[sid] = record
                print(json.dumps(dict(sample_id=sid, arm=ARM, split=split,
                                      settled=not record['unresolved_judge'], source=record['judgment_source'])), flush=True)
                if record['unresolved_judge']:
                    raise RuntimeError('Invalid/unknown judge; no further requests or partial effects')
            if split == 'interface':
                write_interface_gate(public_rows, list(results.values()), list(prior.values()),
                                     truth, references, ph, journal=journal)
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
