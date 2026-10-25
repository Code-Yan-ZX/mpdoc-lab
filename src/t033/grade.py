"""Unchanged standing evaluator; locked resumable T033 judgment journal."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import threading

from src.t033.runner import OUT, ROOT, digest, sha, rows, save, append, load_plan, collect_results, study_root
from src.t021.judge import Wrapper
from src.t029.grade import BudgetJournal
from src.t024.grade import EVALUATOR, EVALUATOR_SHA256, JUDGE, ReplayWrapper, valid_raw, verified_probe


def fingerprint(result, case):
    return digest(dict(result=result, analysis_input=case['analysis_input']))


def study_judge_count(output):
    labels = {}
    for path in study_root(output).rglob('judge_requests.jsonl'):
        starts, ends = {}, {}
        for row in rows(path):
            target = starts if row['event'] == 'request_start' else ends if row['event'] == 'request_end' else None
            if target is None or row['request_id'] in target:
                raise ValueError('Invalid study judge journal')
            target[row['request_id']] = row
        if starts.keys() != ends.keys() or any(row.get('success') is not True for row in ends.values()):
            raise RuntimeError('Unsettled or failed prior judge request; no automatic restart')
        for row in starts.values():
            label = row['label']
            if label in labels and labels[label] != row:
                raise ValueError('Conflicting study judge identity')
            labels[label] = row
    return len(labels)


def execute(args):
    plan, ph = load_plan(args.plan, verify_images=False)
    if sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError('Standing evaluator changed')
    cases = {c['sample_id']: c for c in plan['cases']}
    results = collect_results(args.plan.parent, plan, ph)
    scores_path = args.plan.parent / 'judgments.jsonl'
    authorized = plan['config'].get('authorized_judge_limit', 32)
    hard_cap = plan['config'].get('judge_hard_cap', 200)
    if not isinstance(authorized, int) or not isinstance(hard_cap, int) or not 0 < authorized <= hard_cap <= 200:
        raise ValueError('Invalid judge authorization/cap')
    if len(cases) * len(plan['arms']) > authorized:
        raise ValueError('Frozen cases exceed current judge authorization')
    journal = BudgetJournal(args.plan.parent / 'judge_requests.jsonl', authorized)
    study_starts = study_judge_count(args.plan.parent)
    if study_starts - journal.count + len(cases) * len(plan['arms']) > hard_cap:
        raise ValueError('Cumulative study judge cap cannot cover this plan')
    scores = {}
    for r in rows(scores_path):
        key = r['sample_id'], r['arm']
        if key in scores or key not in results or r['plan_sha256'] != ph or r['generation_fingerprint'] != fingerprint(results[key], cases[key[0]]):
            raise ValueError('Judgment binding differs')
        if r['evaluator_sha256'] != EVALUATOR_SHA256:
            raise ValueError('Evaluator identity differs')
        if r['execution_failure']:
            if results[key]['execution_status'] != 'failed' or r['score'] != 0:
                raise ValueError('Invalid failure-zero overlay')
        elif not r['unresolved_judge'] and not valid_raw(r, dict(sample_id=key[0], input=cases[key[0]]['analysis_input']), r['predicted_answer']):
            raise ValueError('Invalid raw judge evidence')
        scores[key] = r
    selected = {(c['sample_id'], a) for c in plan['cases'] for a in plan['arms'] if args.split in ('all', c['split'])}
    ready = sorted((selected & results.keys()) - scores.keys())
    report = dict(expected=len(selected), available=len(selected & results.keys()), scored=len(selected & scores.keys()), ready=len(ready),
                  physical_judge_requests=journal.count, study_physical_judge_requests=study_starts,
                  authorized_judge_limit=authorized, judge_hard_cap=hard_cap,
                  probe=verified_probe(), api_allowed=args.mode == 'grade')
    if args.mode == 'check':
        return report
    if any(r['unresolved_judge'] for r in scores.values()):
        raise RuntimeError('Unresolved judgment exists; no automatic retry')
    if selected - results.keys():
        raise RuntimeError('Incomplete selected generations; wait before grading')
    freeze = args.plan.with_name('grading_freeze.json')
    gf = json.loads(freeze.read_text())
    if gf['plan_sha256'] != ph:
        raise ValueError('Grading source freeze differs')
    for path, expected in gf['sources'].items():
        if sha(path) != expected:
            raise ValueError(f'Grading source changed: {path}')
    from evaluation.evaluate_responses import normalize_pages, process_item
    exact, by_question = {}, defaultdict(list)
    for c in cases.values():
        s = c['analysis_input']
        if any(c['input'][k] != s[k] for k in ('doc_id', 'question')):
            raise ValueError('GT/public identity differs')
        key = s['doc_id'], s['question'], normalize_pages(s['evidence_pages'])
        if key in exact and exact[key] != s:
            raise ValueError('Ambiguous exact GT')
        exact[key] = s
        by_question[s['doc_id'], s['question']].append(s)
    groups = defaultdict(list)
    reused = {}
    for k in ready:
        r = results[k]
        groups[k[0], r['predicted_answer'], r['execution_status']].append(k)
    for r in scores.values():
        if not r['execution_failure'] and not r['unresolved_judge']:
            reused[r['sample_id'], r['predicted_answer']] = r
    labels = {r['label']: r for r in journal.starts.values()}
    abort = threading.Event()
    import httpx
    from openai import OpenAI
    client = OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url, max_retries=0, timeout=600,
                    http_client=httpx.Client(trust_env=False, follow_redirects=False))
    def work(group):
        if abort.is_set():
            raise RuntimeError('Another standing judgment failed; stop issuing new requests')
        sid, prediction, status = group
        failure = status == 'failed'
        valid, raw, truncated = True, None, False
        if failure:
            source = dict(kind='execution_failure_zero', physical_request=False)
        elif (sid, prediction) in reused:
            raw = reused[sid, prediction]['raw_result']
            source = dict(kind='same_plan_exact_case_answer', physical_request=False)
        else:
            label = f'T033:{ph}:{sid}:{digest(dict(prediction=prediction))}'
            if label in labels:
                start = labels[label]
                wrapper = ReplayWrapper(start, journal.ends[start['request_id']])
                source = dict(kind='durable_journal_replay', request_id=start['request_id'])
            else:
                wrapper = Wrapper(client, journal, label)
                source = dict(kind='new_standing_judge', label=label)
            sample = cases[sid]['analysis_input']
            try:
                raw = process_item(dict(input=sample, final_answer=prediction, processed_response=prediction), wrapper, JUDGE['model'], exact, by_question, 512, 0., True)
            except BaseException:
                abort.set()
                raise
            truncated = wrapper.truncated
            candidate = dict(raw_result=raw, execution_status='success', execution_failure=False, unresolved_judge=False,
                             judge_truncated=truncated, judge_model=JUDGE['model'], judge_max_tokens=512, judge_temperature=0,
                             add_notanswerable=True, evaluator_sha256=EVALUATOR_SHA256, sample_id=sid, predicted_answer=prediction,
                             score=raw.get('score'), raw_judge_score=raw.get('score'))
            valid = valid_raw(candidate, dict(sample_id=sid, input=sample), prediction)
            if not valid:
                abort.set()
        for key in groups[group]:
            result = results[key]
            score = dict(sample_id=sid, arm=key[1], split=cases[sid]['split'], predicted_answer=prediction,
                         execution_status=status, plan_sha256=ph, generation_fingerprint=fingerprint(result, cases[sid]),
                         score=0 if failure else raw['score'] if valid else None,
                         raw_judge_score=raw.get('score') if raw else None, raw_result=raw, execution_failure=failure,
                         unresolved_judge=not valid, judge_truncated=truncated, judge_model=JUDGE['model'], judge_max_tokens=512,
                         judge_temperature=0, add_notanswerable=True, evaluator_sha256=EVALUATOR_SHA256,
                         judgment_source=source, automatic_retry=False)
            append(scores_path, score)
        return dict(sample_id=sid, arms=[k[1] for k in groups[group]], source=source['kind'], unresolved=not valid)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(work, group) for group in groups]):
                row = future.result()
                print(json.dumps(row), flush=True)
                if row['unresolved']:
                    raise RuntimeError('Unresolved standing judgment; inspect, no automatic retry')
    finally:
        client.close()
    return dict(graded_now=len(ready), judgments=len(rows(scores_path)), physical_judge_requests=journal.count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('check', 'grade'), nargs='?', default='check')
    p.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    p.add_argument('--split', choices=('dev', 'confirm', 'all'), default='dev')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--base-url', default='https://llm-api.net/v1')
    p.add_argument('--api-key-file', type=Path, default=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key'))
    args = p.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError('Judge workers must be between one and four')
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    with (study_root(args.plan.parent) / '.grading.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(execute(args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
