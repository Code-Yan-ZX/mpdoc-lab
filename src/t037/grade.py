"""Unchanged standing evaluator with independent, capped T037 judgment journals.

``check`` sends no requests and reads no secret. A durable response can be
replayed locally; an unknown or failed request can never be automatically sent
again. Exact same-case, same-prediction judgments are shared across arms.
All 192 logical confirmation generations must finish before grading starts. No partial
accuracy calculation or selective case grading is supported.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import math
from pathlib import Path
import threading
import time

from src.t037.runner import OUT, ROOT, ART, digest, sha, rows, append, load_plan, collect_results
from src.t021.judge import Wrapper
from src.t024.grade import EVALUATOR, EVALUATOR_SHA256, JUDGE, ReplayWrapper, valid_raw, verified_probe

JUDGE_HARD_CAP = 200
DEFAULT_PLAN = ART / 'confirm' / 'plan.json'
DEFAULT_LABELS = ART / 'labels.jsonl'


def load_evaluation_cases(plan, labels_path):
    """Join isolated labels by exact public/physical identity, never by position.

    Official evidence pages are already one-based. Do not apply the legacy
    benchmark's zero-to-one conversion to this external release.
    """
    labels = {}
    for row in rows(labels_path):
        sid = row.get('sample_id')
        if not isinstance(sid, str) or sid in labels:
            raise ValueError('Duplicate or invalid T037 evaluation sample identity')
        labels[sid] = row
    result = {}
    for case in plan['cases']:
        sid = case['sample_id']
        label = labels.get(sid)
        sample = label.get('input') if isinstance(label, dict) else None
        if (not isinstance(sample, dict) or any(sample.get(k) != case['input'][k]
                for k in ('doc_id', 'question')) or label.get('pdf_sha256') != case['pdf_sha256']
                or label.get('split') != case.get('split')):
            raise ValueError(f'T037 exact public/GT/physical identity differs: {sid}')
        answer = sample.get('answer')
        if (type(answer) not in (str, int, float, list) or not answer
                or isinstance(answer, str) and not answer.strip()):
            raise ValueError('T037 evaluation requires an official answer compatible with the unchanged evaluator')
        try:
            json.dumps(answer, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError('T037 official answer must preserve finite JSON data') from exc
        pages = sample.get('evidence_pages')
        if (not isinstance(pages, list) or any(type(p) is not int or p < 1 for p in pages)
                or len(set(pages)) != len(pages)):
            raise ValueError('T037 evidence identity requires explicit one-based integer pages')
        if label.get('evidence_pages_1based') != pages or label.get('answer') != sample['answer']:
            raise ValueError('T037 official answer/evidence aliases differ')
        result[sid] = dict(case, analysis_input=sample)
    return result


def require_complete_generation(plan, results):
    expected = {(case['sample_id'], arm) for case in plan['cases'] for arm in ('A', 'B', 'C', 'D')}
    if (len(plan.get('cases', ())) != 48 or tuple(plan.get('arms', ())) != ('A', 'B', 'C', 'D')
            or any(c.get('split') != 'confirm' for c in plan['cases']) or set(results) != expected):
        raise RuntimeError('All 192 T037 logical generations for formal48 must finish before any grading')
    return expected


def verify_grading_freeze(plan_path, plan_hash, labels_path):
    frozen = json.loads(Path(plan_path).with_name('grading_freeze.json').read_text())
    if frozen.get('plan_sha256') != plan_hash or frozen.get('labels_sha256') != sha(labels_path):
        raise ValueError('T037 grading plan/label freeze differs')
    if not isinstance(frozen.get('sources'), dict) or not frozen['sources']:
        raise ValueError('Missing T037 grading source freeze')
    required = {Path(__file__).resolve(), ROOT / 'src/t037/analysis.py', EVALUATOR,
                ROOT / 'src/t024/grade.py', ROOT / 'src/t021/judge.py'}
    bound = set()
    for name, expected in frozen['sources'].items():
        path = Path(name)
        path = path if path.is_absolute() else ROOT / path
        bound.add(path.resolve())
        if sha(path) != (expected.get('sha256') if isinstance(expected, dict) else expected):
            raise ValueError(f'Frozen T037 grading source changed: {path}')
    if not required <= bound:
        raise ValueError('T037 grading freeze must bind grader, analysis, standing wrappers and unchanged evaluator')
    return frozen


def fingerprint(result, case):
    return digest(dict(result=result, analysis_input=case['analysis_input']))


def journal_entries(path):
    starts, ends, labels = {}, {}, set()
    for row in rows(path):
        event, rid = row.get('event'), row.get('request_id')
        target = starts if event == 'request_start' else ends if event == 'request_end' else None
        if target is None or type(rid) is not int or rid < 1 or rid in target:
            raise ValueError('Invalid or duplicate T037 judge journal event')
        target[rid] = row
        if event == 'request_start':
            if not isinstance(row.get('label'), str) or row['label'] in labels:
                raise ValueError('Duplicate or invalid T037 physical judge label')
            if row.get('payload_sha256') != digest(row.get('payload')) or row.get('sdk_max_retries') != 0:
                raise ValueError('T037 standing judge payload/retry binding differs')
            payload = row['payload']
            if any(payload.get(key) != JUDGE[key] for key in ('model', 'temperature', 'max_tokens')):
                raise ValueError('T037 standing judge request configuration differs')
            labels.add(row['label'])
    if starts.keys() != ends.keys():
        raise RuntimeError('Unknown T037 physical judge request; inspect before resumption, no retry')
    if set(starts) != set(range(1, len(starts) + 1)):
        raise ValueError('T037 judge request sequence has a gap')
    for rid, end in ends.items():
        if end.get('label') != starts[rid]['label']:
            raise ValueError('T037 judge completion identity differs')
        if end.get('success') is not True:
            raise RuntimeError('Prior T037 standing judge transport failed; no automatic retry')
    return starts, ends


class BudgetJournal:
    """One fsynced physical request reservation, zero SDK or application retries."""

    def __init__(self, path, limit, abort, deadline):
        self.path, self.limit, self.abort = Path(path), limit, abort
        if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
            raise ValueError('T037 standing judge needs the frozen absolute study deadline')
        self.deadline = deadline
        self.lock = threading.RLock()
        self.starts, self.ends = journal_entries(path)
        self.count = len(self.starts)
        self.labels = {row['label'] for row in self.starts.values()}
        if self.count > limit:
            raise ValueError('T037 judge authorization already exceeded')

    def request(self, client, label, kwargs):
        with self.lock:
            if self.abort.is_set():
                raise RuntimeError('Another T037 judgment failed; no new physical request')
            remaining = self.deadline - time.time()
            if remaining <= 0:
                self.abort.set()
                raise RuntimeError('Absolute 48-hour T037 deadline reached; no new judge request')
            if label in self.labels:
                raise RuntimeError('Existing T037 judge request must be replayed, never reissued')
            if self.count >= self.limit:
                raise RuntimeError('T037 physical judge authorization exhausted')
            if any(kwargs.get(key) != JUDGE[key] for key in ('model', 'temperature', 'max_tokens')):
                raise ValueError('Standing T037 judge configuration differs')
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
            # Transport options never enter or modify the standing evaluator's
            # request payload. Each dispatch gets the remaining absolute study
            # time and zero SDK retries, including when other worker requests
            # have consumed time since the client was constructed.
            remaining = self.deadline - time.time()
            if remaining <= 0:
                raise TimeoutError('Absolute T037 deadline reached before judge dispatch')
            response = client.with_options(timeout=min(600., remaining), max_retries=0).chat.completions.create(**kwargs)
            body = dict(success=True, response=response.model_dump(mode='json'))
        except BaseException as exc:
            self.abort.set()
            end = dict(event='request_end', request_id=rid, label=label, unix=time.time(),
                       seconds=time.monotonic() - began, success=False,
                       error_type=type(exc).__name__, status_code=getattr(exc, 'status_code', None))
            append(self.path, end)
            with self.lock:
                self.ends[rid] = end
            raise RuntimeError('T037 judge request failed or has unknown outcome; no automatic retry') from exc
        end = dict(event='request_end', request_id=rid, label=label, unix=time.time(),
                   seconds=time.monotonic() - began, **body)
        append(self.path, end)
        with self.lock:
            self.ends[rid] = end
        return response


def study_judge_count(output, extra_roots=()):
    labels = set()
    count = 0
    paths = {p.resolve() for root in (output, *extra_roots)
             for p in Path(root).rglob('judge_requests.jsonl')}
    for path in sorted(paths):
        starts, _ = journal_entries(path)
        for row in starts.values():
            if row['label'] in labels:
                raise ValueError('Duplicate physical judge label across T037 study journals')
            labels.add(row['label'])
        count += len(starts)
    return count


def judge_label(plan_hash, sid, prediction):
    return f'T037:{plan_hash}:{sid}:{digest(dict(prediction=prediction))}'


def execute(args):
    plan, ph = load_plan(args.plan, verify_images=False)
    if tuple(plan.get('arms', ())) != ('A', 'B', 'C', 'D') or len(plan.get('cases', ())) != 48:
        raise ValueError('T037 grading requires the frozen 48-case, four-arm complete confirmation plan')
    if sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError('Standing evaluator changed')
    if JUDGE != dict(model='gpt-6-luna', max_tokens=512, temperature=0, add_notanswerable=True):
        raise ValueError('Standing judge contract changed')
    cases = load_evaluation_cases(plan, args.labels)
    results = collect_results(args.plan.parent, plan, ph)
    selected = require_complete_generation(plan, results)
    scores_path = args.plan.parent / 'judgments.jsonl'
    config = plan['config']
    deadline = config.get('deadline_unix')
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError('Frozen T037 judge deadline is missing or invalid')
    study_path = args.study_root / 'study_start.json'
    if not study_path.exists():
        study_path = OUT / 'study_start.json'
    study = json.loads(study_path.read_text())
    if (study.get('deadline_unix') != deadline or study.get('total_wall_limit_seconds') != 172800
            or type(study.get('start_unix')) not in (int, float)
            or abs(deadline-study['start_unix']-172800) > .01):
        raise ValueError('T037 requires the original absolute48-hour study deadline')
    if args.mode == 'grade' and time.time() >= deadline:
        raise RuntimeError('Absolute 48-hour T037 deadline reached before grading; preserve pending labels')
    authorized, hard_cap = config.get('authorized_judge_limit', 192), config.get('judge_hard_cap', JUDGE_HARD_CAP)
    if type(authorized) is not int or type(hard_cap) is not int or authorized != 192 or hard_cap != JUDGE_HARD_CAP:
        raise ValueError('Invalid T037 judge authorization/cap')
    if len(cases) * len(plan['arms']) > authorized:
        raise ValueError('Frozen T037 logical judgments exceed current authorization')
    if config.get('judge', JUDGE) != JUDGE or config.get('evaluator_sha256', EVALUATOR_SHA256) != EVALUATOR_SHA256:
        raise ValueError('Frozen T037 standing judge configuration differs')
    abort = threading.Event()
    journal = BudgetJournal(args.plan.parent / 'judge_requests.jsonl', authorized, abort, deadline)
    study_starts = study_judge_count(args.study_root, (args.plan.parent, args.output))
    if study_starts > hard_cap:
        raise ValueError('T037 cumulative physical judge cap already exceeded')
    scores = {}
    for row in rows(scores_path):
        key = row['sample_id'], row['arm']
        if (key in scores or key not in results or row['plan_sha256'] != ph
                or row['generation_fingerprint'] != fingerprint(results[key], cases[key[0]])):
            raise ValueError('T037 judgment binding differs')
        if row['evaluator_sha256'] != EVALUATOR_SHA256 or row['predicted_answer'] != results[key]['predicted_answer']:
            raise ValueError('T037 evaluator/prediction identity differs')
        if row['execution_failure']:
            if (results[key]['execution_status'] != 'failed' or row['score'] != 0
                    or row['raw_result'] is not None or row['unresolved_judge'] is not False):
                raise ValueError('Invalid T037 failure-zero overlay')
        elif row['unresolved_judge']:
            if row['score'] is not None:
                raise ValueError('Unknown T037 judgment was assigned a binary score')
        elif not valid_raw(row, dict(sample_id=key[0], input=cases[key[0]]['analysis_input']), row['predicted_answer']):
            raise ValueError('Invalid T037 raw judge evidence')
        scores[key] = row
    ready = sorted((selected & results.keys()) - scores.keys())
    groups, reused = defaultdict(list), {}
    for key in ready:
        result = results[key]
        groups[key[0], result['predicted_answer'], result['execution_status']].append(key)
    for row in scores.values():
        if not row['execution_failure'] and not row['unresolved_judge']:
            reused[row['sample_id'], row['predicted_answer']] = row
    labels = {row['label']: row for row in journal.starts.values()}
    new_groups = [group for group in groups if group[2] != 'failed' and group[:2] not in reused
                  and judge_label(ph, group[0], group[1]) not in labels]
    if journal.count + len(new_groups) > authorized or study_starts + len(new_groups) > hard_cap:
        raise ValueError('Remaining T037 physical judge budget cannot cover selected distinct predictions')
    report = dict(expected=len(selected), available=len(selected & results.keys()), scored=len(selected & scores.keys()),
                  ready=len(ready), distinct_ready_groups=len(groups), new_physical_requests=len(new_groups),
                  physical_judge_requests=journal.count, study_physical_judge_requests=study_starts,
                  authorized_judge_limit=authorized, judge_hard_cap=hard_cap,
                  probe=verified_probe(), api_allowed=args.mode == 'grade')
    if args.mode == 'check':
        return report
    if any(row['unresolved_judge'] for row in scores.values()):
        raise RuntimeError('Unresolved T037 judgment exists; no automatic retry')
    if set(results) != selected:
        raise RuntimeError('All 192 T037 logical generations must finish before any grading')
    verify_grading_freeze(args.plan, ph, args.labels)
    from evaluation.evaluate_responses import normalize_pages, process_item
    exact, by_question = {}, defaultdict(list)
    for case in cases.values():
        sample = case['analysis_input']
        if any(case['input'][key] != sample[key] for key in ('doc_id', 'question')):
            raise ValueError('T037 GT/public identity differs')
        key = sample['doc_id'], sample['question'], normalize_pages(sample['evidence_pages'])
        if key in exact and exact[key] != sample:
            raise ValueError('Ambiguous T037 exact GT')
        exact[key] = sample
        by_question[sample['doc_id'], sample['question']].append(sample)
    client = None
    if new_groups:
        import httpx
        from openai import OpenAI
        remaining = deadline - time.time()
        if remaining <= 0:
            raise RuntimeError('Absolute T037 deadline reached before constructing judge client')
        client = OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url,
                        max_retries=0, timeout=min(600., remaining),
                        http_client=httpx.Client(trust_env=False, follow_redirects=False))

    def work(group):
        if abort.is_set():
            raise RuntimeError('Another T037 standing judgment failed; stop issuing new requests')
        sid, prediction, status = group
        failure = status == 'failed'
        valid, raw, truncated = True, None, False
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
            score = dict(sample_id=sid, arm=key[1], split=cases[sid].get('split', 'confirm'), predicted_answer=prediction,
                         execution_status=status, plan_sha256=ph,
                         generation_fingerprint=fingerprint(results[key], cases[sid]),
                         score=0 if failure else raw['score'] if valid else None,
                         raw_judge_score=raw.get('score') if isinstance(raw, dict) else None,
                         raw_result=raw, execution_failure=failure, unresolved_judge=not valid,
                         judge_truncated=truncated, judge_model=JUDGE['model'], judge_max_tokens=512,
                         judge_temperature=0, add_notanswerable=True, evaluator_sha256=EVALUATOR_SHA256,
                         judgment_source=source, automatic_retry=False)
            append(scores_path, score)
        return dict(sample_id=sid, arms=[key[1] for key in groups[group]], source=source['kind'], unresolved=not valid)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, group) for group in groups]
            try:
                for future in as_completed(futures):
                    row = future.result()
                    print(json.dumps(row), flush=True)
                    if row['unresolved']:
                        raise RuntimeError('Unresolved T037 standing judgment; inspect, no automatic retry')
            except BaseException:
                abort.set()
                for future in futures:
                    future.cancel()
                raise
    finally:
        if client is not None:
            client.close()
    return dict(graded_now=len(ready), judgments=len(rows(scores_path)), physical_judge_requests=journal.count,
                study_physical_judge_requests=study_starts + journal.count - len(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'grade'), nargs='?', default='check')
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--labels', type=Path, default=DEFAULT_LABELS)
    parser.add_argument('--study-root', type=Path, default=ART)
    parser.add_argument('--output', type=Path, default=OUT,
                        help='Public receipts only; journals and predictions stay beside artifact plan')
    parser.add_argument('--split', choices=('all',), default='all')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--base-url', default='https://llm-api.net/v1')
    parser.add_argument('--api-key-file', type=Path, default=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key'))
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError('T037 judge workers must be between one and four')
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    args.study_root.mkdir(parents=True, exist_ok=True)
    with (args.study_root / '.judge_study.lock').open('a') as study_lock, (args.plan.parent / '.grading.lock').open('a') as lock:
        fcntl.flock(study_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = execute(args)
        from src.t037.common import save
        save(args.output / 'grading_status.json', report)
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
