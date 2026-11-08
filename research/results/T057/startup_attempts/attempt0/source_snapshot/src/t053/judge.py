"""Durable T053 standing judge; private truth stays in this CPU-only process."""
from __future__ import annotations

import argparse
import ast
import fcntl
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import time
from types import SimpleNamespace

from src.t053.runtime import ROOT, ART, OUT, sha, save

EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
MODEL = 'gpt-6-luna'
CONTRACT = dict(model=MODEL, max_tokens=512, temperature=0, add_notanswerable=True,
                evaluator_sha256=EVALUATOR_SHA)
RETRY_ERRORS = {'APIConnectionError', 'APITimeoutError', 'ConnectError', 'ReadTimeout', 'ConnectTimeout'}


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def rows(path):
    path = Path(path)
    if not path.exists(): return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'): raise ValueError('Incomplete JSONL: ' + str(path))
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def append(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab') as handle:
        handle.write(encoded(value) + b'\n'); handle.flush(); os.fsync(handle.fileno())


def write_bytes(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(data); handle.flush(); os.fsync(handle.fileno())
    return dict(path=str(path), sha256=sha(path))


def read_bytes(spec):
    if sha(spec['path']) != spec['sha256']: raise ValueError('Saved wire bytes changed')
    return Path(spec['path']).read_bytes()


def objectify(value):
    if isinstance(value, dict): return SimpleNamespace(**{key: objectify(v) for key, v in value.items()})
    if isinstance(value, list): return [objectify(v) for v in value]
    return value


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def nonfinite(value): raise ValueError('Nonfinite JSON number')
    return json.loads(data, object_pairs_hook=pairs, parse_constant=nonfinite)


def inspect_response(data, status):
    try:
        body = strict_json(data)
        choices = body['choices']
        if status != 200 or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError('Expected HTTP200 with exactly one judge choice')
        choice = choices[0]
        if choice.get('finish_reason') != 'stop': raise ValueError('Judge did not finish normally')
        parsed = strict_json(choice['message']['content'])
        score = parsed.get('binary_correctness')
        if type(score) not in (int, float) or score not in (0, 1):
            raise ValueError('Judge response lacks numeric binary correctness')
        return dict(body=body, score=int(score), usage=body.get('usage'))
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise RuntimeError('Invalid judge response; preserve unknown label: ' + str(exc)) from exc


def evaluator_functions():
    path = ROOT / 'evaluation/evaluate_responses.py'
    if sha(path) != EVALUATOR_SHA: raise ValueError('Standing evaluator changed')
    names = {'normalize_pages', 'get_item_doc_question', 'get_item_evidence_pages',
             'resolve_ground_truth_row', 'evaluate_response', 'extract_answer_from_original', 'process_item'}
    selected = [node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in selected} != names: raise ValueError('Evaluator function set changed')
    namespace = dict(ast=ast, json=json, logger=logging.getLogger('t053.judge'))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def evaluate(truth, prediction, wrapper):
    functions = evaluator_functions()
    source = truth['input']
    exact = {(source['doc_id'], source['question'], functions['normalize_pages'](source.get('evidence_pages', []))): source}
    by_question = {(source['doc_id'], source['question']): [source]}
    return functions['process_item'](dict(input=source, final_answer=prediction, processed_response=prediction),
                                    wrapper, MODEL, exact, by_question, 512, 0, True)


def cache_identity(truth, prediction):
    return digest(dict(input=truth['input'], pdf_sha256=truth.get('pdf_sha256'),
                       prediction=prediction, contract=CONTRACT))


def verify_manifest(plan):
    manifest = plan.get('manifest')
    if not isinstance(manifest, dict) or not manifest: raise ValueError('Missing frozen T053 manifest')
    for mapping in (manifest, plan.get('private_manifest', {})):
        for path, expected in mapping.items():
            if not Path(path).is_absolute() or sha(path) != expected:
                raise ValueError('Frozen source/resource changed: ' + path)
    if sha(ROOT / 'evaluation/evaluate_responses.py') != EVALUATOR_SHA:
        raise ValueError('Standing evaluator changed')


class Journal:
    """Three total physical attempts, durable replay, and no unresolved-as-zero."""
    def __init__(self, plan, ph, *, art=ART, out=OUT, min_interval=2, sleep=time.sleep, clock=time.time):
        self.plan, self.ph, self.art, self.out = plan, ph, Path(art), Path(out)
        self.path, self.anchor = self.out / 'judge_requests.jsonl', self.out / 'judge_budget.json'
        self.min_interval, self.sleep, self.clock = min_interval, sleep, clock
        if min_interval < 0: raise ValueError('Negative judge interval')
        self.limit = int(plan.get('limits', {}).get('judge_http', plan.get('max_judge_requests', 3000)))
        if self.limit <= 0: raise ValueError('Invalid physical judge limit')
        self.events = rows(self.path); self.starts, self.ends, self.by_label = {}, {}, {}
        if self.events:
            if not self.anchor.exists(): raise RuntimeError('Judge budget anchor missing')
            anchor = json.loads(self.anchor.read_text())
            if anchor.get('plan_sha256') != ph or anchor.get('journal_sha256') != sha(self.path):
                raise RuntimeError('Judge journal/anchor changed or interrupted')
        for event in self.events:
            if event.get('plan_sha256') != ph: raise ValueError('Foreign judge event')
            target = self.starts if event['event'] == 'start' else self.ends if event['event'] == 'end' else None
            rid = event['request_id']
            if target is None or rid in target: raise ValueError('Invalid/duplicate judge event')
            target[rid] = event
            if event['event'] == 'start': self.by_label.setdefault(event['label'], []).append(event)
        if set(self.starts) != set(self.ends): raise RuntimeError('Unresolved pending judge request; inspect before restart')
        if set(self.starts) != set(range(1, len(self.starts)+1)) or len(self.starts) > self.limit:
            raise ValueError('Judge request count/sequence differs')
        if self.anchor.exists() and json.loads(self.anchor.read_text()).get('reserved') != len(self.starts):
            raise ValueError('Judge budget count differs')
        for label, attempts in self.by_label.items():
            if [e['attempt'] for e in attempts] != list(range(1, len(attempts)+1)) or len(attempts) > 3:
                raise ValueError('Judge retry count differs')
            if len({e['payload_sha256'] for e in attempts}) != 1: raise ValueError('Retry changed payload')
            for index, start in enumerate(attempts):
                end = self.ends[start['request_id']]
                if end.get('label') != label or end.get('attempt') != start['attempt']:
                    raise ValueError('Judge start/end identity differs')
                payload = strict_json(gzip.decompress(read_bytes(start['request'])))
                self._validate(payload)
                if digest(payload) != start['payload_sha256']: raise ValueError('Judge wire payload changed')
                if end.get('outcome') == 'received':
                    inspect_response(read_bytes(end['response']), end['status_code'])
                    if index + 1 != len(attempts): raise ValueError('Successful judge response was retried')
                elif not end.get('retryable', False) or end.get('outcome') not in ('http_error', 'transport_error'):
                    raise RuntimeError('Prior nonretryable/invalid judge reply requires review')
                else:
                    if end['outcome'] == 'http_error':
                        if end.get('status_code') != 429: raise ValueError('Only HTTP429 may be retried')
                        read_bytes(end['response'])
                    elif end.get('error_type') not in RETRY_ERRORS:
                        raise ValueError('Unknown transport error cannot be retried')
        self.last_request_unix = max((e['unix'] for e in self.starts.values()), default=0)

    def _validate(self, payload):
        if (set(payload) != {'model', 'messages', 'max_tokens', 'temperature'} or payload['model'] != MODEL
                or payload['max_tokens'] != 512 or payload['temperature'] != 0):
            raise ValueError('Standing judge payload configuration drift')

    def _event(self, event):
        append(self.path, event)
        target = self.starts if event['event'] == 'start' else self.ends
        target[event['request_id']] = event
        save(self.anchor, dict(plan_sha256=self.ph, reserved=len(self.starts), journal_sha256=sha(self.path)))

    def request(self, client, label, payload):
        self._validate(payload)
        previous = self.by_label.get(label, [])
        if previous:
            if any(e['payload_sha256'] != digest(payload) for e in previous): raise ValueError('Replayed payload changed')
            end = self.ends[previous[-1]['request_id']]
            if end['outcome'] == 'received':
                return objectify(inspect_response(read_bytes(end['response']), end['status_code'])['body'])
        first_attempt = len(previous) + 1
        if first_attempt > 3: raise RuntimeError('Judge retry limit exhausted; label remains unresolved')
        for attempt in range(first_attempt, 4):
            if attempt > 1:
                last_end = self.ends[self.by_label[label][-1]['request_id']]
                backoff = ((30, 60) if last_end.get('status_code') == 429 else (2, 10))[attempt-2]
                self.sleep(max(0, last_end['unix'] + backoff - self.clock()))
            self.sleep(max(0, self.last_request_unix + self.min_interval - self.clock()))
            deadline = self.plan.get('judge_deadline_unix', self.plan.get('deadline_unix', float('inf')))
            remaining = deadline - self.clock()
            if remaining <= 0 or len(self.starts) >= self.limit: raise RuntimeError('Judge deadline/request limit reached')
            rid = len(self.starts) + 1
            location = self.art / 'judge_wire' / f'{rid:05d}'
            request = write_bytes(location.with_suffix('.request.json.gz'), gzip.compress(encoded(payload), mtime=0))
            start = dict(event='start', request_id=rid, label=label, attempt=attempt, plan_sha256=self.ph,
                         payload_sha256=digest(payload), unix=self.clock(), sdk_max_retries=0, request=request)
            self.by_label.setdefault(label, []).append(start); self._event(start)
            self.last_request_unix = start['unix']; begun = time.monotonic()
            try:
                response = client.with_options(max_retries=0, timeout=min(600., remaining)).chat.completions.with_raw_response.create(**payload)
                data, status = response.http_response.content, response.status_code
            except Exception as exc:
                reply = getattr(exc, 'response', None)
                data, status = getattr(reply, 'content', None), getattr(reply, 'status_code', None)
                retryable = (status == 429 or (reply is None and type(exc).__name__ in RETRY_ERRORS))
                end = dict(event='end', request_id=rid, label=label, attempt=attempt, plan_sha256=self.ph,
                           unix=self.clock(), seconds=time.monotonic()-begun, error_type=type(exc).__name__,
                           outcome='http_error' if isinstance(data, bytes) else 'transport_error',
                           status_code=status, retryable=retryable, usage=None, unknown_usage=True)
                if isinstance(data, bytes): end['response'] = write_bytes(location.with_suffix('.response.bin'), data)
                self._event(end)
                if retryable and attempt < 3: continue
                raise RuntimeError('Judge request failed; label remains unresolved') from exc
            response_spec = write_bytes(location.with_suffix('.response.bin'), data)
            end = dict(event='end', request_id=rid, label=label, attempt=attempt, plan_sha256=self.ph,
                       unix=self.clock(), seconds=time.monotonic()-begun, outcome='received',
                       status_code=status, response=response_spec, retryable=False)
            try:
                parsed = inspect_response(data, status)
            except RuntimeError:
                end.update(outcome='invalid_response', usage=None, unknown_usage=True); self._event(end)
                raise
            end.update(usage=parsed['usage'], unknown_usage=not isinstance(parsed['usage'], dict))
            self._event(end)
            return objectify(parsed['body'])


class Wrapper:
    def __init__(self, client_factory, journal, label):
        self.client_factory, self.journal, self.label = client_factory, journal, label
        self.chat = SimpleNamespace(completions=self)
    def create(self, **payload):
        return self.journal.request(self.client_factory(), self.label, payload)


def load_inputs(out):
    out = Path(out)
    plan = json.loads((out / 'plan.json').read_text()); ph = sha(out / 'plan.json')
    verify_manifest(plan)
    cases = rows(plan.get('cases_path', out / 'cases.jsonl'))
    case_index = {c['sample_id']: c for c in cases}
    if len(case_index) != len(cases): raise ValueError('Duplicate private case identities')
    results = []
    arms = plan['arms']
    for arm in arms:
        for result in rows(out / 'arms' / arm / 'results.jsonl'):
            if result.get('arm') != arm or result.get('plan_sha256') != ph:
                raise ValueError('Foreign generation result')
            case = case_index.get(result.get('sample_id'))
            if case is None or result.get('split') != case.get('split', 'formal'):
                raise ValueError('Generation case/split differs')
            if (result.get('execution_status') not in ('success', 'failed') or result.get('outcome_known') is not True
                    or not isinstance(result.get('predicted_answer'), str)):
                raise ValueError('Unknown/invalid generation cannot be graded')
            if result.get('pdf_sha256') and result['pdf_sha256'] != case.get('pdf_sha256'):
                raise ValueError('Generation PDF identity differs')
            results.append(result)
    if len({(r['arm'], r['sample_id']) for r in results}) != len(results): raise ValueError('Duplicate generation result')
    return plan, ph, case_index, results


def validate_label(label, result, truth, ph, journal=None):
    expected = dict(sample_id=result['sample_id'], arm=result['arm'], split=result['split'], plan_sha256=ph,
                    generation_sha256=digest(result), cache_identity=cache_identity(truth, result['predicted_answer']),
                    predicted_answer=result['predicted_answer'], contract=CONTRACT, unresolved_judge=False)
    if any(label.get(key) != value for key, value in expected.items()): raise ValueError('Prior judge identity/configuration differs')
    if type(label.get('score')) is not int or label['score'] not in (0, 1): raise ValueError('Invalid prior score')
    if result['execution_status'] == 'failed':
        if label.get('judgment_source') != 'execution_failure_zero' or label['score'] != 0:
            raise ValueError('Known execution failure overlay differs')
    else:
        raw = label.get('raw_judgment', {})
        source = truth['input']
        parsed = strict_json(raw.get('explanation', '{}'))
        if (raw.get('error') or raw.get('predicted_answer') != result['predicted_answer']
                or raw.get('doc_id') != source['doc_id'] or raw.get('question') != source['question']
                or digest(raw.get('ground_truth')) != digest(source['answer'])
                or type(parsed.get('binary_correctness')) not in (int, float)
                or parsed.get('binary_correctness') != label['score'] or raw.get('score') != label['score']):
            raise ValueError('Prior raw standing judgment differs')
        if journal is not None:
            attempts = journal.by_label.get(label['cache_identity'], [])
            request_ids = [attempt['request_id'] for attempt in attempts]
            if not attempts or label.get('judge_request_ids') != request_ids:
                raise ValueError('Prior judge lacks original request provenance')
            start = attempts[-1]; end = journal.ends[start['request_id']]
            if end.get('outcome') != 'received': raise ValueError('Prior judge request unresolved')
            response = inspect_response(read_bytes(end['response']), end['status_code'])
            if response['score'] != label['score'] or response['body']['choices'][0]['message']['content'].strip() != raw['explanation']:
                raise ValueError('Prior judgment differs from actual HTTP response')
            request_payload = strict_json(gzip.decompress(read_bytes(start['request'])))
            class Replay:
                def create(self, **payload):
                    if encoded(payload) != encoded(request_payload): raise ValueError('Prior evaluator request differs')
                    return objectify(response['body'])
            replayed = evaluate(truth, result['predicted_answer'], Replay())
            if replayed != raw: raise ValueError('Prior raw evaluator replay differs')


def grade_available(split='formal', *, out=OUT, art=ART, min_interval=2, client_factory=None):
    out, art = Path(out), Path(art)
    plan, ph, cases, results = load_inputs(out)
    out.mkdir(parents=True, exist_ok=True)
    clients = []
    def factory():
        if not clients:
            if client_factory is not None: clients.append(client_factory())
            else:
                import httpx
                from openai import OpenAI
                clients.append(OpenAI(api_key=Path('/home/yzx/doct/artifacts/secrets/gpt41_key').read_text().strip(),
                                      base_url='https://llm-api.net/v1', max_retries=0, timeout=600,
                                      http_client=httpx.Client(trust_env=False, timeout=600)))
        return clients[0]
    with (out / '.judge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(plan, ph, art=art, out=out, min_interval=min_interval)
        prior_rows = rows(out / 'judgments.jsonl')
        prior = {(r['arm'], r['sample_id']): r for r in prior_rows}
        generated = {(r['arm'], r['sample_id']): r for r in results}
        if len(prior) != len(prior_rows) or not set(prior) <= set(generated): raise ValueError('Duplicate/foreign prior judgments')
        cache = {}
        for key, label in prior.items():
            result = generated[key]; validate_label(label, result, cases[result['sample_id']], ph, journal)
            if label['judgment_source'] != 'execution_failure_zero': cache.setdefault(label['cache_identity'], label)
        try:
            for result in results:
                key = result['arm'], result['sample_id']
                if key in prior or result['split'] != split: continue
                truth = cases[result['sample_id']]
                identity = cache_identity(truth, result['predicted_answer'])
                label = dict(sample_id=key[1], arm=key[0], split=result['split'], plan_sha256=ph,
                             generation_sha256=digest(result), cache_identity=identity,
                             predicted_answer=result['predicted_answer'], contract=CONTRACT, unresolved_judge=False,
                             unix=time.time())
                if result['execution_status'] == 'failed':
                    label.update(score=0, execution_failure=True, judgment_source='execution_failure_zero')
                elif identity in cache:
                    reference = cache[identity]
                    label.update(score=reference['score'], execution_failure=False, judgment_source='same_answer_cache',
                                 raw_judgment=reference['raw_judgment'], judge_request_ids=reference['judge_request_ids'],
                                 reference=dict(arm=reference['arm'], sample_id=reference['sample_id']))
                else:
                    raw = evaluate(truth, result['predicted_answer'], Wrapper(factory, journal, identity))
                    # The legacy evaluator swallows errors; inspect before writing any label.
                    label.update(score=raw.get('score'), execution_failure=False,
                                 judgment_source='standing_evaluator', raw_judgment=raw,
                                 judge_request_ids=[e['request_id'] for e in journal.by_label.get(identity, [])])
                    if type(label['score']) in (int, float) and label['score'] in (0, 1):
                        label['score'] = int(label['score'])
                validate_label(label, result, truth, ph, journal)
                append(out / 'judgments.jsonl', label); prior[key] = label
                if not label['execution_failure']: cache.setdefault(identity, label)
                print(json.dumps(dict(sample_id=key[1], arm=key[0], split=split,
                                      settled=True, source=label['judgment_source'])), flush=True)
        finally:
            for client in clients:
                client.close()
    return dict(plan_sha256=ph, generation_count=len(results), judgment_count=len(prior),
                physical_judge_requests=len(journal.starts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', default='formal')
    parser.add_argument('--min-interval', type=float, default=2)
    args = parser.parse_args()
    print(json.dumps(grade_available(args.split, min_interval=args.min_interval)), flush=True)


if __name__ == '__main__': main()
