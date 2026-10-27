"""Grade complete T043/T044 generations through the unchanged standing judge.

Only the extracted answer and original native GT enter process_item. SDK
retries are disabled. A frozen policy may permit one explicit new request for
APIConnectionError/APITimeoutError; orphan pending and invalid replies block.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import threading
import time

from src.t024.grade import EVALUATOR, EVALUATOR_SHA256, JUDGE, ReplayWrapper, valid_raw, verified_probe
from src.t043.runner import absolute, append, collect_results, digest, load_plan, rows, save, sha
from src.t043.runtime import released


def judge_sample(case):
    """Serialize the entire native answer only at the unchanged judge boundary."""
    from evaluation.evaluate_responses import normalize_pages
    from src.t039.headroom_prepare import serialize_judge_answer
    sample = dict(case['input'])
    sample['evidence_pages'] = list(normalize_pages(sample['evidence_pages']))
    sample['answer'] = serialize_judge_answer(sample['answer'])
    return sample


def fingerprint(result, case):
    return digest(dict(result=result, original_input=case['input'], pdf_sha256=case['pdf_sha256']))


def verify_generation_complete(plan, ph, cases):
    output = Path(plan['output_dir'])
    receipt = json.loads((output / 'generation_complete.json').read_bytes())
    journal = rows(output / 'generation_requests.jsonl')
    if (receipt.get('plan_sha256') != ph or receipt.get('results') != len(cases) * len(plan['arms'])
            or receipt.get('results_sha256') != sha(output / 'results.jsonl') or receipt.get('unresolved') != 0
            or receipt.get('physical_requests') != sum(row.get('event') == 'pending' for row in journal)):
        raise ValueError('Complete generation receipt differs')
    from src.t043.runner import Journal
    Journal(plan, ph)
    released(plan, ph)


def validate_scores(plan, ph, results, cases, require_complete=False):
    known = {case['sample_id']: case for case in cases}
    found = {}
    for row in rows(Path(plan['output_dir']) / 'judgments.jsonl'):
        key = row.get('sample_id'), row.get('arm')
        if key in found or key not in results or row.get('plan_sha256') != ph:
            raise ValueError('Duplicate or foreign judgment')
        case, result = known[key[0]], results[key]
        if (row.get('generation_fingerprint') != fingerprint(result, case)
                or row.get('predicted_answer') != result['predicted_answer']
                or row.get('execution_status') != result['execution_status'] or row.get('split') != case['split']
                or row.get('evaluator_sha256') != EVALUATOR_SHA256):
            raise ValueError('Judgment generation/evaluator binding differs')
        if row.get('execution_failure'):
            if result['execution_status'] != 'failed' or row.get('score') != 0 or row.get('raw_result') is not None or row.get('unresolved_judge'):
                raise ValueError('Invalid known generation-failure zero overlay')
        elif row.get('unresolved_judge'):
            if row.get('score') is not None:
                raise ValueError('Unresolved judge cannot have a binary score')
        elif not valid_raw(row, dict(sample_id=key[0], input=judge_sample(case)), result['predicted_answer']):
            raise ValueError('Standing judge evidence differs')
        found[key] = row
    expected = {(case['sample_id'], arm) for case in cases for arm in plan['arms']}
    if require_complete and (set(results) != expected or set(found) != expected or any(row['unresolved_judge'] for row in found.values())):
        raise RuntimeError('Complete valid judgments required; no partial effect estimate')
    return found


class BudgetJournal:
    def __init__(self, plan, ph):
        self.plan, self.ph = plan, ph
        self.path = Path(plan['output_dir']) / 'judge_requests.jsonl'
        self.lock = threading.RLock()
        self.starts, self.ends, self.labels = {}, {}, {}
        policy = plan.get('judge_retry_policy', {})
        self.retries = policy.get('max_explicit_retries', 0)
        self.eligible = set(policy.get('eligible_error_types', ['APIConnectionError', 'APITimeoutError']))
        if type(self.retries) is not int or self.retries not in (0, 1) or not self.eligible <= {'APIConnectionError', 'APITimeoutError'}:
            raise ValueError('Only preregistered one-time connection/timeout retries are supported')
        for row in rows(self.path):
            target = self.starts if row.get('event') == 'request_start' else self.ends if row.get('event') == 'request_end' else None
            rid = row.get('request_id')
            if target is None or type(rid) is not int or rid in target or row.get('plan_sha256') != ph:
                raise ValueError('Invalid or foreign judge journal event')
            target[rid] = row
            if row.get('event') == 'request_start':
                if row['label'] in self.labels or row.get('payload_sha256') != digest(row.get('payload')) or row.get('sdk_max_retries') != 0:
                    raise ValueError('Judge payload, label or retry binding differs')
                self.labels[row['label']] = row
                if (sha(row['request_path']) != row.get('request_file_sha256')
                        or digest(json.loads(Path(row['request_path']).read_bytes())) != row['payload_sha256']):
                    raise ValueError('Durable judge request changed')
        if self.starts.keys() != self.ends.keys():
            raise RuntimeError('Orphan pending judge request; no automatic retry')
        if set(self.starts) != set(range(1, len(self.starts) + 1)) or len(self.starts) > plan['max_judge_requests']:
            raise ValueError('Judge request sequence or hard cap differs')
        for rid, end in self.ends.items():
            if end.get('label') != self.starts[rid]['label']:
                raise ValueError('Judge end label differs')
            if end.get('success') and sha(end['response_path']) != end['response_sha256']:
                raise ValueError('Durable judge response changed')
        self.count = len(self.starts)

    def _request(self, client, label, kwargs, retry_of=None):
        with self.lock:
            if label in self.labels:
                start = self.labels[label]
                if start['payload_sha256'] != digest(kwargs):
                    raise ValueError('Reconstructed judge payload differs')
                return start, self.ends[start['request_id']]
            remaining = self.plan['deadline_unix'] - time.time()
            if remaining <= 0 or self.count >= self.plan['max_judge_requests']:
                raise RuntimeError('Judge deadline or physical request cap reached')
            self.count += 1
            rid = self.count
            wire = Path(self.plan['artifact_dir']) / 'judge_wire' / str(rid)
            request_path = wire / 'request.json'
            save(request_path, kwargs)
            start = dict(event='request_start', request_id=rid, label=label, unix=time.time(),
                         plan_sha256=self.ph, payload=kwargs, payload_sha256=digest(kwargs),
                         request_path=str(request_path), sdk_max_retries=0, retry_of_request_id=retry_of)
            # save() adds a newline; hash binds the exact wire JSON, not its container.
            start['request_file_sha256'] = sha(request_path)
            append(self.path, start)
            self.starts[rid], self.labels[label] = start, start
        began = time.monotonic()
        try:
            response = client.with_options(timeout=min(600., remaining), max_retries=0).chat.completions.create(**kwargs)
            body = response.model_dump(mode='json')
            response_path = wire / 'response.json'
            save(response_path, body)
            end = dict(event='request_end', request_id=rid, label=label, plan_sha256=self.ph,
                       unix=time.time(), seconds=time.monotonic() - began, success=True, response=body,
                       response_path=str(response_path), response_sha256=sha(response_path),
                       status_code=200, usage=body.get('usage') or {})
        except BaseException as exc:
            end = dict(event='request_end', request_id=rid, label=label, plan_sha256=self.ph,
                       unix=time.time(), seconds=time.monotonic() - began, success=False,
                       error_type=type(exc).__name__, status_code=getattr(exc, 'status_code', None),
                       unknown_usage=True, usage={})
            http_response = getattr(exc, 'response', None)
            if http_response is not None:
                raw = getattr(http_response, 'content', None)
                if isinstance(raw, bytes):
                    response_path = wire / 'error_response.bin'
                    save(response_path, raw)
                    end.update(response_path=str(response_path), response_sha256=sha(response_path))
            append(self.path, end)
            with self.lock:
                self.ends[rid] = end
            if not isinstance(exc, Exception):
                raise
            return start, end
        append(self.path, end)
        with self.lock:
            self.ends[rid] = end
        return start, end

    def create(self, client, label, kwargs):
        if any(kwargs.get(key) != JUDGE[key] for key in ('model', 'temperature', 'max_tokens')):
            raise ValueError('Standing judge settings differ')
        previous = None
        for attempt in range(self.retries + 1):
            if attempt:
                if previous[1].get('error_type') not in self.eligible:
                    break
                authorization = dict(logical_label=label, attempt=attempt,
                                     retry_of_request_id=previous[0]['request_id'],
                                     error_type=previous[1]['error_type'], plan_sha256=self.ph)
                save(Path(self.plan['artifact_dir']) / 'judge_retries' / f"{previous[0]['request_id']}.json", authorization)
            start, end = self._request(client, f'{label}:attempt{attempt}', kwargs,
                                       retry_of=previous[0]['request_id'] if previous else None)
            if end.get('success'):
                return ReplayWrapper(start, end).create(**kwargs)
            previous = start, end
        raise RuntimeError('Standing judge transport failed after frozen explicit retry policy') from None


class Wrapper:
    def __init__(self, client, journal, label):
        self.client, self.journal, self.label, self.truncated = client, journal, label, False

    def create(self, **kwargs):
        response = self.journal.create(self.client, self.label, kwargs)
        self.truncated = response.choices[0].finish_reason == 'length'
        return response


def execute(args):
    plan, ph, cases = load_plan(args.plan)
    if sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError('Standing evaluator changed')
    if plan.get('judge', JUDGE) != JUDGE:
        raise ValueError('Standing judge configuration changed')
    verified_probe()
    results = collect_results(plan, ph, cases)
    scores = validate_scores(plan, ph, results, cases)
    journal = BudgetJournal(plan, ph)
    expected = {(case['sample_id'], arm) for case in cases for arm in plan['arms']}
    if args.mode == 'check':
        return dict(expected=len(expected), generated=len(results), scored=len(scores), physical_judge_requests=journal.count)
    verify_generation_complete(plan, ph, cases)
    if set(results) != expected or any(row['unresolved_judge'] for row in scores.values()):
        raise RuntimeError('Incomplete generations or unresolved judgment; no automatic regrading')
    from evaluation.evaluate_responses import normalize_pages, process_item
    exact, by_question = {}, defaultdict(list)
    known = {case['sample_id']: case for case in cases}
    for case in cases:
        sample = judge_sample(case)
        key = sample['doc_id'], sample['question'], normalize_pages(sample['evidence_pages'])
        if key in exact and exact[key] != sample:
            raise ValueError('Ambiguous native ground truth')
        exact[key] = sample
        by_question[sample['doc_id'], sample['question']].append(sample)
    groups, reused = defaultdict(list), {}
    for key, result in results.items():
        if key not in scores:
            groups[key[0], result['predicted_answer'], result['execution_status']].append(key)
    for row in scores.values():
        if not row['execution_failure'] and not row['unresolved_judge']:
            reused[row['sample_id'], row['predicted_answer']] = row
    client = None
    need_api = any(status == 'success' and (sid, prediction) not in reused for sid, prediction, status in groups)
    if need_api:
        import httpx
        from openai import OpenAI
        client = OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url, max_retries=0,
                        timeout=600., http_client=httpx.Client(trust_env=False, follow_redirects=False))
    abort = threading.Event()

    def work(group):
        if abort.is_set():
            raise RuntimeError('Another judgment failed; no new logical dispatch')
        sid, prediction, status = group
        case = known[sid]
        failure, raw, truncated, valid = status == 'failed', None, False, True
        if failure:
            source = dict(kind='execution_failure_zero', physical_request=False)
        elif (sid, prediction) in reused:
            raw = reused[sid, prediction]['raw_result']
            source = dict(kind='same_plan_exact_case_answer', physical_request=False)
        else:
            wrapper = Wrapper(client, journal, f"{plan['experiment']}:{ph}:{sid}:{digest(prediction)}")
            sample = judge_sample(case)
            raw = process_item(dict(input=sample, final_answer=prediction, processed_response=prediction),
                               wrapper, JUDGE['model'], exact, by_question, 512, 0., True)
            truncated = wrapper.truncated
            source = dict(kind='standing_judge_durable_journal')
            candidate = dict(sample_id=sid, predicted_answer=prediction, execution_status='success',
                             raw_result=raw, score=raw.get('score'), raw_judge_score=raw.get('score'),
                             execution_failure=False, unresolved_judge=False, judge_truncated=truncated,
                             judge_model=JUDGE['model'], judge_max_tokens=512, judge_temperature=0,
                             add_notanswerable=True, evaluator_sha256=EVALUATOR_SHA256)
            valid = valid_raw(candidate, dict(sample_id=sid, input=sample), prediction)
            if not valid:
                abort.set()
        for key in groups[group]:
            row = dict(sample_id=sid, arm=key[1], split=case['split'], plan_sha256=ph,
                       generation_fingerprint=fingerprint(results[key], case), predicted_answer=prediction,
                       execution_status=status, score=0 if failure else raw['score'] if valid else None,
                       raw_judge_score=raw.get('score') if isinstance(raw, dict) else None,
                       raw_result=raw, execution_failure=failure, unresolved_judge=not valid,
                       judge_truncated=truncated, judge_model=JUDGE['model'], judge_max_tokens=512,
                       judge_temperature=0, add_notanswerable=True, evaluator_sha256=EVALUATOR_SHA256,
                       judgment_source=source, automatic_retry=False,
                       ground_truth_native=case['input']['answer'],
                       judge_target=judge_sample(case)['answer'])
            append(Path(plan['output_dir']) / 'judgments.jsonl', row)
        if not valid:
            raise RuntimeError('Invalid or unresolved standing judge output; no effect estimate')

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, group) for group in groups]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                abort.set()
                for future in futures:
                    future.cancel()
                raise
    finally:
        if client is not None:
            client.close()
    scores = validate_scores(plan, ph, results, cases, require_complete=True)
    receipt = dict(plan_sha256=ph, judgments=len(scores), physical_judge_requests=journal.count,
                   unresolved=0, judgments_sha256=sha(Path(plan['output_dir']) / 'judgments.jsonl'),
                   evaluator_sha256=EVALUATOR_SHA256)
    save(Path(plan['output_dir']) / 'grading_complete.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'), nargs='?', default='check')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--base-url', default='https://llm-api.net/v1')
    parser.add_argument('--api-key-file', type=Path, default=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key'))
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError('Judge workers must be between one and four')
    plan, _, _ = load_plan(args.plan)
    output = Path(plan['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.grading.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(execute(args)))


if __name__ == '__main__':
    main()
