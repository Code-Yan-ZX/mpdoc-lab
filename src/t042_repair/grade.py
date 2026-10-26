"""Score the complete T042_repair pilot with the unchanged standing evaluator.

Only fresh repair-run final answers are judged. Same-case identical answers
share a judgment; generation failures score zero. Unknown judge outcomes are
never reissued. No output or label from the interrupted T042 run is reused.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

from src.t021.judge import Wrapper
from src.t024.grade import EVALUATOR, EVALUATOR_SHA256, JUDGE, ReplayWrapper, valid_raw, verified_probe

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T042_repair'
ARMS = ('A', 'B', 'C')
JUDGE_HARD_CAP = 54
WRITE_LOCK = threading.RLock()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    body = path.read_bytes()
    if body and not body.endswith(b'\n'):
        raise ValueError(f'Truncated T042_repair JSONL: {path}')
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, path.open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _bound_rows(plan, field):
    value = plan[field]
    path = absolute(value['path'] if isinstance(value, dict) else value)
    expected = value.get('sha256') if isinstance(value, dict) else plan.get(field.removesuffix('_path') + '_sha256')
    if not expected or sha(path) != expected:
        raise ValueError(f'T042_repair frozen {field} differs')
    return rows(path)


def load_plan(path):
    path = Path(path)
    ph = sha(path)
    plan = json.loads(path.read_text())
    if plan.get('experiment') != 'T042_repair' or tuple(plan.get('arms', ())) != ARMS or plan.get('seed') != 42001:
        raise ValueError('T042_repair requires the frozen A/B/C arms')
    public = _bound_rows(plan, 'cases_path')
    cases = _bound_rows(plan, 'analysis_cases_path')
    original_path = absolute(plan['original_plan_path'])
    if sha(original_path) != plan.get('original_plan_sha256'):
        raise ValueError('T042_repair original frozen plan differs')
    original_plan = json.loads(original_path.read_text())
    if original_plan.get('experiment') != 'T042':
        raise ValueError('T042_repair source is not the interrupted T042 plan')
    if (public != _bound_rows(original_plan, 'cases_path')[:18]
            or cases != _bound_rows(original_plan, 'analysis_cases_path')[:18]):
        raise ValueError('T042_repair cases must be the exact unchanged first 18 original cases')
    if len(public) != 18 or len(cases) != 18:
        raise ValueError('T042_repair requires 16 formal and 2 interface cases')
    by_public = {case['sample_id']: case for case in public}
    by_case = {case['sample_id']: case for case in cases}
    if len(by_public) != 18 or len(by_case) != 18 or by_public.keys() != by_case.keys():
        raise ValueError('T042_repair public/analysis case identity differs')
    if Counter(case.get('split') for case in cases) != dict(formal=16, interface=2):
        raise ValueError('T042_repair frozen split count differs')
    for case in cases:
        original = by_public[case['sample_id']]
        sample = case['analysis_input']
        public_input = original.get('input', original)
        if (original.get('split') != case['split']
                or any(sample.get(k) != public_input.get(k) for k in ('doc_id', 'question'))
                or not all(k in sample for k in ('doc_id', 'question', 'answer', 'evidence_pages'))):
            raise ValueError('T042_repair public/GT identity differs')
        pdf = case.get('pdf_sha256')
        if not isinstance(pdf, str) or len(pdf) != 64 or any(c not in '0123456789abcdef' for c in pdf):
            raise ValueError('T042_repair analysis requires the physical PDF SHA256')
        if original.get('pdf_sha256') is not None and original['pdf_sha256'] != pdf:
            raise ValueError('T042_repair public/analysis physical PDF differs')
    deadline = plan.get('deadline_unix', plan.get('config', {}).get('deadline_unix'))
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError('T042_repair needs a frozen absolute deadline')
    if deadline != original_plan.get('deadline_unix'):
        raise ValueError('T042_repair cannot change the original absolute deadline')
    if plan.get('max_generation_requests') != 204 or plan.get('max_judge_requests') != JUDGE_HARD_CAP:
        raise ValueError('T042_repair generation/judge request caps differ')
    if sha(EVALUATOR) != EVALUATOR_SHA256 or JUDGE != dict(model='gpt-6-luna', max_tokens=512,
                                                        temperature=0, add_notanswerable=True):
        raise ValueError('Standing evaluator or judge configuration changed')
    for name, expected in plan.get('source_sha256', {}).items():
        if sha(absolute(name)) != (expected.get('sha256') if isinstance(expected, dict) else expected):
            raise ValueError(f'T042_repair source differs from frozen plan: {name}')
    freeze_path = path.with_name('freeze.json')
    if not freeze_path.is_file():
        raise ValueError('T042_repair requires a separate frozen plan receipt')
    freeze = json.loads(freeze_path.read_text())
    if freeze.get('plan_sha256') != ph:
        raise ValueError('T042_repair freeze/plan hash differs')
    for name, expected in freeze.get('sources', {}).items():
        if sha(absolute(name)) != (expected.get('sha256') if isinstance(expected, dict) else expected):
            raise ValueError(f'T042_repair frozen source differs: {name}')
    plan = dict(plan, cases=cases, deadline_unix=deadline)
    plan['output_dir'] = str(absolute(plan.get('output_dir', path.parent)))
    if Path(plan['output_dir']).resolve() == (ROOT / 'research/results/T042').resolve():
        raise ValueError('Repair output must be isolated from interrupted T042 artifacts')
    return plan, ph


def collect_results(plan, ph):
    cases = {case['sample_id']: case for case in plan['cases']}
    found = {}
    for row in rows(Path(plan['output_dir']) / 'results.jsonl'):
        key = row.get('sample_id'), row.get('arm')
        if key in found or key[0] not in cases or key[1] not in ARMS:
            raise ValueError('T042_repair duplicate or foreign generation')
        if row.get('plan_sha256') != ph or row.get('split') != cases[key[0]]['split']:
            raise ValueError('T042_repair generation plan/split differs')
        if row.get('execution_status') not in ('success', 'failed') or not isinstance(row.get('predicted_answer'), str):
            raise ValueError('T042_repair prediction/status is invalid')
        if row['execution_status'] == 'success' and not row['predicted_answer'].strip():
            raise ValueError('T042_repair successful generation has an empty answer')
        found[key] = row
    return found


def fingerprint(result, case):
    return digest(dict(result=result, analysis_input=case['analysis_input']))


def verify_generation_complete(plan, ph):
    output = Path(plan['output_dir'])
    path = output / 'generation_complete.json'
    if not path.exists():
        raise RuntimeError('T042_repair generation receipt is absent; no scoring before complete generation')
    receipt = json.loads(path.read_text())
    if (receipt.get('plan_sha256') != ph or receipt.get('results') != 54
            or receipt.get('unresolved') != 0 or receipt.get('results_sha256') != sha(output / 'results.jsonl')):
        raise ValueError('T042_repair complete generation receipt differs')
    if receipt.get('physical_requests') != plan.get('max_generation_requests'):
        raise ValueError('T042_repair physical generation count differs from frozen plan')


def judge_label(ph, sid, prediction):
    return f'T042_repair:{ph}:{sid}:{digest(dict(prediction=prediction))}'


def journal_entries(path):
    starts, ends, labels = {}, {}, set()
    for row in rows(path):
        kind, rid = row.get('event'), row.get('request_id')
        target = starts if kind == 'request_start' else ends if kind == 'request_end' else None
        if target is None or type(rid) is not int or rid < 1 or rid in target:
            raise ValueError('Invalid or duplicate T042_repair judge journal event')
        target[rid] = row
        if kind == 'request_start':
            label = row.get('label')
            if not isinstance(label, str) or not label.startswith('T042_repair:') or label in labels:
                raise ValueError('Invalid or duplicate T042_repair judge label')
            if row.get('payload_sha256') != digest(row.get('payload')) or row.get('sdk_max_retries') != 0:
                raise ValueError('T042_repair judge payload/retry binding differs')
            if any(row['payload'].get(k) != JUDGE[k] for k in ('model', 'temperature', 'max_tokens')):
                raise ValueError('T042_repair standing judge configuration differs')
            labels.add(label)
    if starts.keys() != ends.keys():
        raise RuntimeError('Unknown T042_repair physical judge outcome; no automatic retry')
    if set(starts) != set(range(1, len(starts) + 1)) or len(starts) > JUDGE_HARD_CAP:
        raise ValueError('T042_repair judge sequence or 54-request cap differs')
    for rid, end in ends.items():
        if end.get('label') != starts[rid]['label']:
            raise ValueError('T042_repair judge completion label differs')
        if end.get('success') is not True:
            raise RuntimeError('Prior T042_repair judge request failed; no automatic retry')
    return starts, ends


class BudgetJournal:
    def __init__(self, path, abort, deadline):
        self.path, self.abort, self.deadline = Path(path), abort, deadline
        self.starts, self.ends = journal_entries(path)
        self.lock = threading.RLock()
        self.labels = {r['label'] for r in self.starts.values()}
        self.count = len(self.starts)

    def request(self, client, label, kwargs):
        with self.lock:
            remaining = self.deadline - time.time()
            if self.abort.is_set() or remaining <= 0:
                raise RuntimeError('T042_repair judge aborted or deadline reached; no new request')
            if label in self.labels or self.count >= JUDGE_HARD_CAP:
                raise RuntimeError('T042_repair judge duplicate dispatch or 54-request cap')
            if any(kwargs.get(k) != JUDGE[k] for k in ('model', 'temperature', 'max_tokens')):
                raise ValueError('T042_repair standing judge configuration differs')
            self.count += 1
            rid = self.count
            start = dict(event='request_start', request_id=rid, label=label, unix=time.time(),
                         payload=kwargs, payload_sha256=digest(kwargs), sdk_max_retries=0,
                         deadline_unix=self.deadline, transport_timeout_seconds=min(600., remaining))
            append(self.path, start)
            self.starts[rid] = start
            self.labels.add(label)
        began = time.monotonic()
        try:
            remaining = self.deadline - time.time()
            if remaining <= 0:
                raise TimeoutError('T042_repair deadline reached before judge dispatch')
            response = client.with_options(timeout=min(600., remaining), max_retries=0).chat.completions.create(**kwargs)
            body = dict(success=True, response=response.model_dump(mode='json'))
        except BaseException as exc:
            self.abort.set()
            end = dict(event='request_end', request_id=rid, label=label, unix=time.time(),
                       seconds=time.monotonic() - began, success=False, error_type=type(exc).__name__,
                       status_code=getattr(exc, 'status_code', None))
            append(self.path, end)
            with self.lock:
                self.ends[rid] = end
            raise RuntimeError('T042_repair judge request failed or unknown; no automatic retry') from exc
        end = dict(event='request_end', request_id=rid, label=label, unix=time.time(),
                   seconds=time.monotonic() - began, **body)
        append(self.path, end)
        with self.lock:
            self.ends[rid] = end
        return response


def validate_scores(plan, ph, results, require_complete=False):
    cases = {case['sample_id']: case for case in plan['cases']}
    scores = {}
    for row in rows(Path(plan['output_dir']) / 'judgments.jsonl'):
        key = row.get('sample_id'), row.get('arm')
        if key in scores or key not in results or row.get('plan_sha256') != ph:
            raise ValueError('T042_repair judgment identity differs')
        result, case = results[key], cases[key[0]]
        if (row.get('generation_fingerprint') != fingerprint(result, case)
                or row.get('predicted_answer') != result['predicted_answer']
                or row.get('split') != case['split'] or row.get('execution_status') != result['execution_status']
                or row.get('evaluator_sha256') != EVALUATOR_SHA256):
            raise ValueError('T042_repair judgment generation/evaluator binding differs')
        if row.get('execution_failure'):
            if (result['execution_status'] != 'failed' or row.get('score') != 0
                    or row.get('raw_result') is not None or row.get('unresolved_judge') is not False):
                raise ValueError('Invalid T042_repair execution failure zero overlay')
        elif row.get('unresolved_judge'):
            if row.get('score') is not None:
                raise ValueError('Unknown T042_repair judgment has a binary score')
        elif not valid_raw(row, dict(sample_id=key[0], input=case['analysis_input']), result['predicted_answer']):
            raise ValueError('T042_repair raw standing judge evidence differs')
        scores[key] = row
    if require_complete:
        expected = {(case['sample_id'], arm) for case in plan['cases'] for arm in ARMS}
        if set(results) != expected or set(scores) != expected or any(r['unresolved_judge'] for r in scores.values()):
            raise RuntimeError('T042_repair analysis requires all 54 settled, valid scores; no interim accuracy')
    return scores


def execute(args):
    plan, ph = load_plan(args.plan)
    output = Path(plan['output_dir'])
    cases = {case['sample_id']: case for case in plan['cases']}
    selected = {(sid, arm) for sid in cases for arm in ARMS}
    results = collect_results(plan, ph)
    scores = validate_scores(plan, ph, results)
    abort = threading.Event()
    journal = BudgetJournal(output / 'judge_requests.jsonl', abort, plan['deadline_unix'])
    ready = sorted((selected & results.keys()) - scores.keys())
    groups, reused = defaultdict(list), {}
    for key in ready:
        result = results[key]
        groups[key[0], result['predicted_answer'], result['execution_status']].append(key)
    for row in scores.values():
        if not row['execution_failure'] and not row['unresolved_judge']:
            reused[row['sample_id'], row['predicted_answer']] = row
    labels = {row['label']: row for row in journal.starts.values()}
    eligible_labels = {judge_label(ph, sid, result['predicted_answer'])
                       for (sid, _), result in results.items() if result['execution_status'] == 'success'}
    if set(labels) - eligible_labels:
        raise ValueError('T042_repair judge journal contains a foreign plan/case/prediction')
    new_groups = [group for group in groups if group[2] != 'failed' and group[:2] not in reused
                  and judge_label(ph, group[0], group[1]) not in labels]
    if len(selected) > JUDGE_HARD_CAP or journal.count + len(new_groups) > JUDGE_HARD_CAP:
        raise ValueError('T042_repair logical/physical judgment cap exceeded')
    report = dict(expected=len(selected), available=len(results), scored=len(scores), ready=len(ready),
                  distinct_ready_groups=len(groups), new_physical_requests=len(new_groups),
                  physical_judge_requests=journal.count, judge_hard_cap=JUDGE_HARD_CAP,
                  probe=verified_probe(), api_allowed=args.mode == 'run')
    if args.mode == 'check':
        return report
    if set(results) != selected:
        raise RuntimeError('All 54 T042_repair logical generations must finish before grading')
    verify_generation_complete(plan, ph)
    if any(row['unresolved_judge'] for row in scores.values()):
        raise RuntimeError('Unresolved T042_repair judgment exists; no automatic retry')
    if new_groups and time.time() >= plan['deadline_unix']:
        raise RuntimeError('T042_repair absolute deadline reached before grading')
    from evaluation.evaluate_responses import normalize_pages, process_item
    exact, by_question = {}, defaultdict(list)
    for case in cases.values():
        sample = case['analysis_input']
        key = sample['doc_id'], sample['question'], normalize_pages(sample['evidence_pages'])
        if key in exact and exact[key] != sample:
            raise ValueError('Ambiguous T042_repair exact ground truth')
        exact[key] = sample
        by_question[sample['doc_id'], sample['question']].append(sample)
    client = None
    if new_groups:
        import httpx
        from openai import OpenAI
        client = OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url,
                        max_retries=0, timeout=min(600., plan['deadline_unix'] - time.time()),
                        http_client=httpx.Client(trust_env=False, follow_redirects=False))

    def work(group):
        if abort.is_set():
            raise RuntimeError('Another T042_repair judgment failed; stop new requests')
        sid, prediction, status = group
        failure, valid, raw, truncated = status == 'failed', True, None, False
        if failure:
            source = dict(kind='execution_failure_zero', physical_request=False)
        elif (sid, prediction) in reused:
            raw = reused[sid, prediction]['raw_result']
            source = dict(kind='same_plan_exact_case_answer', physical_request=False)
        else:
            label = judge_label(ph, sid, prediction)
            if label in labels:
                start = labels[label]
                wrapper = ReplayWrapper(start, journal.ends[start['request_id']])
                source = dict(kind='durable_journal_replay', request_id=start['request_id'], physical_request=False)
            else:
                wrapper = Wrapper(client, journal, label)
                source = dict(kind='new_standing_judge', label=label, physical_request=True)
            sample = cases[sid]['analysis_input']
            try:
                raw = process_item(dict(input=sample, final_answer=prediction, processed_response=prediction),
                                   wrapper, JUDGE['model'], exact, by_question, 512, 0., True)
                truncated = wrapper.truncated
                candidate = dict(raw_result=raw, execution_status='success', execution_failure=False,
                                 unresolved_judge=False, judge_truncated=truncated, judge_model=JUDGE['model'],
                                 judge_max_tokens=512, judge_temperature=0, add_notanswerable=True,
                                 evaluator_sha256=EVALUATOR_SHA256, sample_id=sid, predicted_answer=prediction,
                                 score=raw.get('score') if isinstance(raw, dict) else None,
                                 raw_judge_score=raw.get('score') if isinstance(raw, dict) else None)
                valid = valid_raw(candidate, dict(sample_id=sid, input=sample), prediction)
                if not valid:
                    abort.set()
            except BaseException:
                abort.set()
                raise
        for key in groups[group]:
            score = dict(sample_id=sid, arm=key[1], split=cases[sid]['split'], predicted_answer=prediction,
                         execution_status=status, plan_sha256=ph,
                         generation_fingerprint=fingerprint(results[key], cases[sid]),
                         score=0 if failure else raw['score'] if valid else None,
                         raw_judge_score=raw.get('score') if isinstance(raw, dict) else None,
                         raw_result=raw, execution_failure=failure, unresolved_judge=not valid,
                         judge_truncated=truncated, judge_model=JUDGE['model'], judge_max_tokens=512,
                         judge_temperature=0, add_notanswerable=True, evaluator_sha256=EVALUATOR_SHA256,
                         judgment_source=source, automatic_retry=False)
            append(output / 'judgments.jsonl', score)
        return dict(sample_id=sid, arms=[key[1] for key in groups[group]], source=source['kind'], unresolved=not valid)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, group) for group in groups]
            try:
                for future in as_completed(futures):
                    row = future.result()
                    print(json.dumps(row), flush=True)
                    if row['unresolved']:
                        raise RuntimeError('Unresolved T042_repair judgment; inspect, no automatic retry')
            except BaseException:
                abort.set()
                for future in futures:
                    future.cancel()
                raise
    finally:
        if client is not None:
            client.close()
    validate_scores(plan, ph, results, require_complete=True)
    return dict(judgments=len(rows(output / 'judgments.jsonl')), physical_judge_requests=journal.count,
                logical_limit=JUDGE_HARD_CAP, physical_limit=JUDGE_HARD_CAP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'), nargs='?', default='check')
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--base-url', default='https://llm-api.net/v1')
    parser.add_argument('--api-key-file', type=Path, default=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key'))
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError('T042_repair judge workers must be between one and four')
    plan, _ = load_plan(args.plan)
    output = Path(plan['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.grading.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(execute(args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
