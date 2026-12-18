"""T064 full-cohort standing evaluation with non-retrying physical requests.

All1091x2 identities remain expected, including interface cases. Unknown
executions and judge outcomes retain null scores. Only this module reads truth.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import json
import math
from pathlib import Path
import threading
import time

from src.t053 import judge as standing
from .common import ROOT, ART, OUT, PLAN, sha, load_plan as frozen_plan
from src.t059.judge import Wrapper, valid_label

ARMS = ('base', 'insight')
rows, append, digest = standing.rows, standing.append, standing.digest


def document_id(case):
    return case.get('doc_id', (case.get('input') or {}).get('doc_id'))


def unique(items, key):
    result = {}
    for item in items:
        identity = key(item)
        if identity in result:
            raise ValueError('Duplicate identity: ' + repr(identity))
        result[identity] = item
    return result


def load_plan(path=PLAN):
    plan, ph = frozen_plan(path, private=True)
    if plan.get('arms') != list(ARMS) or plan.get('questions') != 1091:
        raise ValueError('Expected frozen T064 complete1091 base/insight plan')
    for field, manifest in [('public_cases_path', 'manifest'), ('truth_path', 'private_manifest')]:
        name = str(Path(plan[field]).resolve(strict=True))
        if name not in plan[manifest]:
            raise ValueError(field + ' is not bound in ' + manifest)
    if plan.get('max_judge_requests') != 2182:
        raise ValueError('The full cohort has a2182 physical judge request cap')
    deadline = plan.get('judge_deadline_unix')
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError('Missing finite judge deadline')
    workers = plan.get('limits', {}).get('workers', 8)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError('Judge workers must be between 1 and 8')
    if plan.get('judge_contract') != standing.CONTRACT:
        raise ValueError('Standing evaluator configuration changed or is incomplete')
    standing.evaluator_functions()
    return plan, ph


def evaluation_group(case):
    value = case.get('group')
    if value not in ('single', 'multi', 'NA', 'unannotated'):
        raise ValueError('Private full-cohort stratification group missing')
    return value


def load_cases(plan):
    public = unique(rows(plan['public_cases_path']), lambda r: r['sample_id'])
    truth = unique(rows(plan['truth_path']), lambda r: r['sample_id'])
    if len(public) != 1091 or set(public) != set(truth):
        raise ValueError('Require exactly1091 public/private identities without deduplication')
    for sid, case in public.items():
        if case.get('split') != 'formal':
            raise ValueError('Interface identities remain in the formal denominator')
        private = truth.get(sid)
        if (private is None or private.get('split') != case['split']
                or private.get('pdf_sha256') != case.get('pdf_sha256')
                or document_id(private) != document_id(case)
                or (private.get('input') or {}).get('question') != case.get('question', (case.get('input') or {}).get('question'))):
            raise ValueError('Public/private case identity differs: ' + sid)
        if private.get('total_pages') != case.get('n_pages'):
            raise ValueError('Effective corrected source page count differs: ' + sid)
        evaluation_group(private)
    return public, truth


def validate_result(result, public, ph):
    sid = result.get('sample_id')
    case = public.get(sid)
    if (case is None or result.get('arm') not in ARMS or result.get('plan_sha256') != ph
            or result.get('split') != case['split'] or result.get('pdf_sha256') != case.get('pdf_sha256')
            or result.get('doc_id') != document_id(case) or result.get('case_sha256') != digest(case)
            or result.get('execution_status') not in ('success', 'failed')
            or type(result.get('outcome_known')) is not bool
            or not isinstance(result.get('predicted_answer'), str)):
        raise ValueError('Invalid natural generation identity/state: ' + repr(sid))
    if ('known_execution_failure' in result and result['outcome_known']
            and result['known_execution_failure'] is not (result['execution_status'] == 'failed')):
        raise ValueError('Contradictory execution failure state: ' + sid)


def cacheable(label):
    raw = label.get('raw_judgment')
    return (label.get('contract') == standing.CONTRACT and label.get('unresolved_judge') is False
            and label.get('execution_failure') is False and type(label.get('score')) is int
            and label['score'] in (0, 1) and valid_label(raw)
            and raw.get('score') == label['score']
            and raw.get('predicted_answer') == label.get('predicted_answer'))


def validate_judgment(label, result, case, ph):
    expected = dict(sample_id=result['sample_id'], arm=result['arm'], split=result['split'],
                    doc_id=result['doc_id'], pdf_sha256=result['pdf_sha256'], case_sha256=result['case_sha256'],
                    plan_sha256=ph, generation_sha256=digest(result), predicted_answer=result['predicted_answer'],
                    cache_identity=standing.cache_identity(case, result['predicted_answer']), contract=standing.CONTRACT,
                    evaluation_group=evaluation_group(case))
    if any(label.get(key) != value for key, value in expected.items()):
        raise ValueError('Standing judgment identity/configuration differs')
    if label.get('unresolved_judge') is True:
        if label.get('score') is not None:
            raise ValueError('Unknown standing judgment must retain a null score')
        return
    if label.get('unresolved_judge') is not False or result['outcome_known'] is not True:
        raise ValueError('Unsettled generation cannot have a settled judgment')
    if result['execution_status'] == 'failed':
        if (type(label.get('score')) is not int or label['score'] != 0
                or label.get('execution_failure') is not True
                or label.get('judgment_source') != 'known_execution_failure_zero'):
            raise ValueError('Known execution failure overlay differs')
    else:
        if not cacheable(label) or label.get('judgment_source') not in ('standing_evaluator', 'same_identity_answer_cache'):
            raise ValueError('Invalid settled standing judgment')
        standing.validate_label(label, result, case, ph)


def verify_provenance(label, journal):
    if label.get('unresolved_judge') or label.get('execution_failure'):
        return
    start = journal.by_label.get(label['cache_identity'])
    end = journal.ends.get(start['request_id']) if start else None
    if not end or end.get('outcome') != 'received':
        raise ValueError('Standing judgment lacks received physical request')
    parsed = standing.inspect_response(standing.read_bytes(end['response']), end['status_code'])
    expected_ids = [start['request_id']] if label['judgment_source'] == 'standing_evaluator' else []
    if (label.get('judge_request_ids') != expected_ids or parsed['score'] != label['score']
            or parsed['body']['choices'][0]['message']['content'].strip() != label['raw_judgment']['explanation']):
        raise ValueError('Standing label differs from original wire response')


class Journal:
    """Atomic budget allocation; the network call runs outside the state lock.

    A recorded start consumes budget forever, including after an interruption.
    Existing pending/failed requests are never resent. Per-identity locks also
    prevent duplicates if this class is used outside grade's grouped scheduler.
    """
    def __init__(self, ph, plan, *, out=OUT, art=ART):
        self.ph, self.plan, self.out, self.art = ph, plan, Path(out), Path(art)
        self.path = self.out / 'judge_requests.jsonl'
        self.lock = threading.Lock()
        self.identity_locks = {}
        self.starts, self.ends, self.by_label = {}, {}, {}
        for event in rows(self.path):
            if event.get('plan_sha256') != ph:
                raise ValueError('Foreign judge journal')
            target = self.starts if event.get('event') == 'start' else self.ends if event.get('event') == 'end' else None
            rid = event.get('request_id')
            if target is None or type(rid) is not int or rid <= 0 or rid in target:
                raise ValueError('Invalid/duplicate judge journal event')
            target[rid] = event
            if event['event'] == 'start':
                if event['label'] in self.by_label:
                    raise ValueError('Duplicate physical judge identity')
                self.by_label[event['label']] = event
                payload = standing.strict_json(gzip.decompress(standing.read_bytes(event['request'])))
                if digest(payload) != event['payload_sha256']:
                    raise ValueError('Judge request bytes changed')
        if set(self.starts) != set(range(1, len(self.starts) + 1)) or not set(self.ends) <= set(self.starts):
            raise ValueError('Invalid judge request sequence')
        for rid, end in self.ends.items():
            if end.get('label') != self.starts[rid]['label']:
                raise ValueError('Judge start/end identity differs')
            if 'response' in end:
                data = standing.read_bytes(end['response'])
                if end.get('outcome') == 'received':
                    standing.inspect_response(data, end['status_code'])
        if len(self.starts) > plan['max_judge_requests']:
            raise ValueError('Persisted requests exceed frozen budget')

    def request(self, client, label, payload):
        if (set(payload) != {'model', 'messages', 'max_tokens', 'temperature'}
                or payload['model'] != standing.MODEL or payload['max_tokens'] != 512 or payload['temperature'] != 0):
            raise ValueError('Standing evaluator configuration drift')
        with self.lock:
            identity_lock = self.identity_locks.setdefault(label, threading.Lock())
        with identity_lock:
            with self.lock:
                old = self.by_label.get(label)
                if old:
                    if old['payload_sha256'] != digest(payload):
                        raise ValueError('Judge replay payload changed')
                    end = self.ends.get(old['request_id'])
                    if end is None or end.get('outcome') != 'received':
                        raise RuntimeError('Prior judge request unresolved; no automatic resend')
                    body = standing.inspect_response(standing.read_bytes(end['response']), end['status_code'])['body']
                    return standing.objectify(body)
                remaining = self.plan['judge_deadline_unix'] - time.time()
                if remaining <= 0 or len(self.starts) >= self.plan['max_judge_requests']:
                    raise RuntimeError('Judge deadline or physical request cap reached; request not sent')
                rid = len(self.starts) + 1
                base = self.art / 'judge_wire' / f'{rid:05d}'
                spec = standing.write_bytes(base.with_suffix('.request.json.gz'), gzip.compress(standing.encoded(payload), mtime=0))
                start = dict(event='start', request_id=rid, label=label, plan_sha256=self.ph,
                             payload_sha256=digest(payload), request=spec, unix=time.time(), sdk_max_retries=0)
                append(self.path, start)
                self.starts[rid] = start
                self.by_label[label] = start
            begun = time.monotonic()
            end = dict(event='end', request_id=rid, label=label, plan_sha256=self.ph)
            try:
                response = client.with_options(max_retries=0, timeout=min(600., remaining)).chat.completions.with_raw_response.create(**payload)
                data, status = response.http_response.content, response.status_code
                end.update(response=standing.write_bytes(base.with_suffix('.response.bin'), data), status_code=status)
                parsed = standing.inspect_response(data, status)
                end.update(outcome='received', usage=parsed['usage'], unknown_usage=not isinstance(parsed['usage'], dict))
            except Exception as exc:
                # Raw HTTP exception bytes are preserved if the SDK provides them.
                if 'response' not in end:
                    reply = getattr(exc, 'response', None)
                    data = getattr(reply, 'content', None)
                    if isinstance(data, bytes):
                        end.update(response=standing.write_bytes(base.with_suffix('.response.bin'), data),
                                   status_code=getattr(reply, 'status_code', None))
                end.update(outcome='unknown_or_failed', error_type=type(exc).__name__, usage=None, unknown_usage=True)
                error = exc
            else:
                error = None
            end.update(unix=time.time(), seconds=time.monotonic() - begun)
            with self.lock:
                append(self.path, end)
                self.ends[rid] = end
            if error is not None:
                raise RuntimeError('Judge outcome unresolved; no automatic retry') from error
            return standing.objectify(parsed['body'])


def grade(plan_path=PLAN, *, out=OUT, art=ART, client_factory=None):
    plan, ph = load_plan(plan_path)
    public, truth = load_cases(plan)
    out, art = Path(out), Path(art)
    # Analysis never opens truth. Export only the fixed stratum assignment,
    # without answers or evidence pages, including unexecuted identities.
    from .journal import atomic_blob
    inventory = dict(experiment='T064', plan_sha256=ph,
                     public_cases_sha256=sha(plan['public_cases_path']),
                     private_truth_sha256=sha(plan['truth_path']),
                     groups={sid: evaluation_group(case) for sid, case in truth.items()})
    atomic_blob(out / 'evaluation_inventory.json', standing.encoded(inventory) + b'\n')
    generated = unique(rows(out / 'results.jsonl'), lambda r: (r['sample_id'], r['arm']))
    for result in generated.values():
        validate_result(result, public, ph)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.judge.lock').open('a') as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(ph, plan, out=out, art=art)
        prior = unique(rows(out / 'judgments.jsonl'), lambda r: (r['sample_id'], r['arm']))
        cache = {}
        for key, label in prior.items():
            result = generated.get(key)
            if result is None:
                raise ValueError('Existing judgment has no generation')
            validate_judgment(label, result, truth[key[0]], ph)
            verify_provenance(label, journal)
            if cacheable(label):
                identity = label['cache_identity']
                if identity in cache and cache[identity]['score'] != label['score']:
                    raise ValueError('Conflicting same-answer judgments')
                cache[identity] = label
        write_lock = threading.Lock()
        local = threading.local()
        clients = []

        def factory():
            if not hasattr(local, 'client'):
                if client_factory is not None:
                    local.client = client_factory()
                else:
                    import httpx
                    from openai import OpenAI
                    local.client = OpenAI(api_key=Path('/home/yzx/doct/artifacts/secrets/gpt41_key').read_text().strip(),
                                          base_url='https://llm-api.net/v1', max_retries=0, timeout=600,
                                          http_client=httpx.Client(trust_env=False, timeout=600))
                with write_lock:
                    clients.append(local.client)
            return local.client

        def persist(label):
            with write_lock:
                append(out / 'judgments.jsonl', label)
                prior[(label['sample_id'], label['arm'])] = label

        groups = defaultdict(list)
        for key, result in generated.items():
            if key in prior:
                continue  # Includes unknowns: an ordinary rerun never retries them.
            case = truth[key[0]]
            identity = standing.cache_identity(case, result['predicted_answer'])
            label = dict(sample_id=key[0], arm=key[1], split=result['split'], doc_id=result['doc_id'],
                         pdf_sha256=result['pdf_sha256'], case_sha256=result['case_sha256'],
                         plan_sha256=ph, generation_sha256=digest(result), cache_identity=identity,
                         predicted_answer=result['predicted_answer'], contract=standing.CONTRACT,
                         evaluation_group=evaluation_group(case),
                         judge_request_ids=[], unix=time.time())
            if not result['outcome_known']:
                label.update(score=None, unresolved_judge=True, execution_failure=True, judgment_source='generation_unknown')
                persist(label)
            elif result['execution_status'] == 'failed':
                label.update(score=0, unresolved_judge=False, execution_failure=True, judgment_source='known_execution_failure_zero')
                persist(label)
            else:
                groups[identity].append((case, result, label))

        def grade_group(items):
            case, result, first = items[0]
            identity = first['cache_identity']
            reference = cache.get(identity)
            error_type = None
            if reference:
                raw = reference['raw_judgment']
            else:
                try:
                    raw = standing.evaluate(case, result['predicted_answer'], Wrapper(factory, journal, identity))
                except Exception as exc:
                    raw, error_type = None, type(exc).__name__
            good = valid_label(raw) and raw.get('predicted_answer') == result['predicted_answer']
            request = journal.by_label.get(identity)
            ids = [request['request_id']] if request else []
            for index, (_, _, label) in enumerate(items):
                if not good:
                    label.update(score=None, unresolved_judge=True, execution_failure=False,
                                 judgment_source='standing_evaluator_unknown', judge_request_ids=ids,
                                 error_type=error_type or 'InvalidStandingLabel')
                    if raw is not None:
                        label['raw_judgment'] = raw
                else:
                    cached = reference is not None or index > 0
                    label.update(score=int(raw['score']), unresolved_judge=False, execution_failure=False,
                                 judgment_source='same_identity_answer_cache' if cached else 'standing_evaluator',
                                 raw_judgment=raw, judge_request_ids=[] if cached else ids)
                    if cached:
                        source = reference or first
                        label['reference'] = {'arm': source['arm'], 'sample_id': source['sample_id'],
                                              'cache_identity': identity}
                persist(label)

        try:
            with ThreadPoolExecutor(max_workers=plan.get('limits', {}).get('workers', 4)) as executor:
                # map consumes every future, surfacing disk/schema errors instead of dropping workers.
                list(executor.map(grade_group, groups.values()))
        finally:
            for client in clients:
                if hasattr(client, 'close'):
                    client.close()
        gate_path = out / 'interface_gate.json'
        gate = standing.strict_json(gate_path.read_bytes()) if gate_path.exists() else None
        if gate is not None and (gate.get('plan_sha256') != ph or type(gate.get('passed')) is not bool):
            raise ValueError('Interface gate identity/state differs')
        # Gate failure never turns an unexecuted1091x2 cohort into expected0.
        expected = {(sid, arm) for sid in public for arm in ARMS}
        unresolved = [{'sample_id': sid, 'arm': arm, 'reason': 'missing_generation' if (sid, arm) not in generated
                       else 'missing_judgment' if (sid, arm) not in prior else prior[(sid, arm)]['judgment_source']}
                      for sid, arm in sorted(expected)
                      if (sid, arm) not in prior or prior[(sid, arm)].get('unresolved_judge') is not False]
        pending = sorted(set(journal.starts) - set(journal.ends))
        return dict(experiment='T064', status='INCOMPLETE' if unresolved or pending else 'COMPLETE',
                    results=len(generated), expected_results=len(expected), judgments=len(prior),
                    physical_judge_requests=len(journal.starts), pending_request_ids=pending,
                    unknown_or_failed_request_ids=sorted(rid for rid, event in journal.ends.items()
                                                        if event.get('outcome') != 'received'),
                    unresolved=unresolved, interface_gate_passed=gate.get('passed') if gate else None,
                    interface_cases_in_full_denominator=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', default=str(PLAN))
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--art', default=str(ART))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit('Standing judge requires --execute')
    print(json.dumps(grade(args.plan, out=args.out, art=args.art), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
