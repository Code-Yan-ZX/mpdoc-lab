"""Run the frozen T024 candidate swap through original selection and QA.

Each arm/sample uses an isolated child process. The original legacy SDP source
is imported for both arms; only the frozen candidate list varies. Both lists
are injected through the same legacy cache interface: the cached arm retains
the historical cache ranking and the online arm retains a separately executed,
hash-bound official online ranking. The shared page summaries never vary. Its
two-message effective retrieval→QA prefix is retained, with original retries,
images, prompts, text inputs and sampling parameters. T021 results are not read
as generated answers, modified or rerun as a benchmark.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from src.t024.transport import append, encoded, sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T024'
ARMS = ('cached', 'online')


def rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def file_sha(path):
    return sha(resolve(path).read_bytes())


def _bindings(value):
    if isinstance(value, dict):
        for path, spec in value.items():
            expected = spec.get('sha256') if isinstance(spec, dict) else spec
            if isinstance(expected, str):
                yield path, expected
    elif isinstance(value, list):
        for spec in value:
            if isinstance(spec, dict) and spec.get('path') and spec.get('sha256'):
                yield spec['path'], spec['sha256']


def public_input(case):
    source = case.get('input', case)
    return {key: source[key] for key in ('doc_id', 'question')}


def verify(output=OUT, *, document=None, ledger=True):
    """Require the independently frozen plan, code, inputs and settled ledgers."""
    output = Path(output)
    plan_path, freeze_path = output / 'plan.json', output / 'freeze.json'
    plan, freeze = json.loads(plan_path.read_text()), json.loads(freeze_path.read_text())
    plan_hash = sha(plan_path.read_bytes())
    require(freeze.get('plan_sha256') == plan_hash, 'Plan does not match independent freeze')
    cohort_path = output / 'cohort.jsonl'
    require(freeze.get('cohort_sha256') == sha(cohort_path.read_bytes()), 'Frozen cohort changed')
    cases = rows(cohort_path)
    require(0 < len(cases) <= 80, 'The attribution pilot must retain at most 80 paired cases')
    require(len({case['sample_id'] for case in cases}) == len(cases), 'Duplicate case identity')
    if 'cases' in plan:
        require(plan['cases'] == cases, 'Plan case list differs from frozen cohort')
    sources = list(_bindings(freeze.get('sources'))) + list(_bindings(freeze.get('source_sha256')))
    require(bool(sources), 'No independently frozen executable sources')
    for required_source in ('src/t024/run.py', 'src/t024/transport.py',
                            'src/t021/baselines.py', 'src/t021_revision/response.py'):
        require(any(resolve(path) == ROOT / required_source for path, _ in sources),
                f'Executable source is not frozen: {required_source}')
    for path, expected in sources:
        require(file_sha(path) == expected, f'Frozen source changed: {path}')
    resources = list(_bindings(freeze.get('resources')))
    require(bool(resources), 'No independently frozen external resources')
    for path, expected in resources:
        if document is not None:
            name = Path(path).name
            if name not in (document, document + '.json', document.replace('.pdf', '.txt')):
                continue
        require(file_sha(path) == expected, f'Frozen external resource changed: {path}')
    config = plan['config']
    require(config['endpoint'].rstrip('/') == 'http://127.0.0.1:8049/v1', 'Only the owned frozen endpoint is allowed')
    for key, expected in [('seed_base', 20261022), ('max_iter', 2), ('max_rounds', 2),
                          ('max_tokens', 16384), ('max_call_retries', 3)]:
        require(config.get(key) == expected, f'Frozen common configuration must use {key}={expected}')
    require(config['summary_dir'] == '/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries',
            'Both arms must retain the same existing local page summaries')
    require(set(config['candidate_cache_paths_by_arm']) == set(ARMS), 'Both candidate arms must be frozen')
    caches = {}
    for arm in ARMS:
        cache_path = resolve(config['candidate_cache_paths_by_arm'][arm])
        require(any(resolve(path) == cache_path for path, _ in resources),
                f'Candidate list is not hash-bound: {arm}')
        if document is not None:
            expected = next(expected for path, expected in resources if resolve(path) == cache_path)
            require(file_sha(cache_path) == expected, f'Frozen candidate list changed: {arm}')
        payload = json.loads(cache_path.read_text())
        caches[arm] = payload.get('entries', payload)
    for case in cases:
        public = public_input(case)
        key = hashlib.sha1(f"{public['doc_id']}\n{public['question']}".encode()).hexdigest()
        require(set(case['candidate_pages_by_arm']) == set(ARMS), 'Case lacks both frozen candidate arms')
        for arm in ARMS:
            record = caches[arm][key]
            pages = record.get('top_pages', []) if isinstance(record, dict) else record
            expected = [int(page) for page in pages[:30]]
            require(case['candidate_pages_by_arm'][arm] == expected and expected,
                    f'Frozen candidate list does not match arm cache: {case["sample_id"]}/{arm}')
            require(all(page > 0 for page in expected) and len(expected) == len(set(expected)),
                    f'Candidate list has invalid/duplicate labels: {case["sample_id"]}/{arm}')
        summary_path = resolve(config['summary_dir']) / (public['doc_id'] + '.json')
        require(any(resolve(path) == summary_path for path, _ in resources),
                f'Shared summary resource not bound: {summary_path}')
        pdf_path = ROOT / 'data/MMLongBench/documents' / public['doc_id']
        require(any(resolve(path) == pdf_path for path, _ in resources),
                f'PDF resource not bound: {pdf_path}')
        text_path = ROOT / 'data/MMLongBench/text_doc' / public['doc_id'].replace('.pdf', '.txt')
        if text_path.exists():
            require(any(resolve(path) == text_path for path, _ in resources),
                    f'Extracted-text resource not bound: {text_path}')
    if ledger:
        allowed = {case['sample_id'] for case in cases}
        for arm in ARMS:
            arm_out = output / 'arms' / arm
            results = rows(arm_out / 'results.jsonl')
            require(len({result['sample_id'] for result in results}) == len(results), 'Duplicate terminal arm result')
            done = {result['sample_id'] for result in results}
            require(done <= allowed, 'Prior arm result is outside the frozen cohort')
            require(all(result.get('arm') == arm and result.get('plan_sha256') == plan_hash for result in results),
                    'Prior result arm/plan identity mismatch')
            sample_events = rows(arm_out / 'samples.jsonl')
            started = [event['sample_id'] for event in sample_events if event['event'] == 'start']
            ended = [event['sample_id'] for event in sample_events if event['event'] == 'end']
            require(len(started) == len(set(started)) and len(ended) == len(set(ended)), 'Duplicate sample journal event')
            require(set(started) == set(ended) == done, 'Unsettled sample: explicit inspection required before resume')
            events = rows(arm_out / 'requests.jsonl')
            starts = {event['request_id']: event for event in events if event['event'] == 'start'}
            ends = {event['request_id']: event for event in events if event['event'] == 'end'}
            require(len(starts) == sum(event['event'] == 'start' for event in events), 'Duplicate physical request start')
            require(len(ends) == sum(event['event'] == 'end' for event in events), 'Duplicate physical request end')
            require(starts.keys() == ends.keys(), 'Unsettled physical request: inspect before resume')
            require(all(event.get('outcome') != 'unknown' for event in ends.values()), 'Unknown request outcome: inspect before resume')
            require(all(event['sample_id'] in done for event in starts.values()), 'A physical request lacks a terminal sample')
            require(all(event.get('plan_sha256') == plan_hash and event.get('arm') == arm for event in events),
                    'Request ledger arm/plan mismatch')
            require(len(starts) <= 6 * len(cases), 'Frozen six-request per-job cap exceeded')
    return plan, plan_hash, cases


def stage_provider():
    from src.t021 import baselines
    for event in reversed(baselines._EVENTS or []):
        if event['event'] == 'qa_input':
            return 'qa'
        if event['event'] == 'candidates':
            return 'retrieval'
    return None


def worker(output, arm, sample_id, endpoint):
    initial = next(case for case in rows(output / 'cohort.jsonl') if case['sample_id'] == sample_id)
    public = public_input(initial)
    plan, plan_hash, cases = verify(output, document=public['doc_id'], ledger=False)
    require(endpoint.rstrip('/') == plan['config']['endpoint'].rstrip('/'), 'CLI endpoint differs from freeze')
    case = next(case for case in cases if case['sample_id'] == sample_id)
    arm_out = output / 'arms' / arm
    require(sample_id not in {row['sample_id'] for row in rows(arm_out / 'results.jsonl')}, 'Refusing a duplicate terminal job')
    require(sample_id not in {event['sample_id'] for event in rows(arm_out / 'samples.jsonl')},
            'This sample already has a journal event; inspect before any retry')
    # A parent orchestrator owns the global lock and checks every prior journal;
    # independent child processes share only append-only arm journals.
    from src.t024.transport import install, record_sample
    from src.t021 import baselines
    from src.t021_revision.response import extract_final
    install()
    original_args = baselines._args
    config = plan['config']

    def frozen_args(method, base_url, model, max_tokens, seed):
        args = original_args(method, base_url, model, max_tokens, seed)
        args.summaries_dir = str(resolve(config['summary_dir']))
        args.max_iter = args.max_rounds = 2
        args.query_top_pages_file = str(resolve(config['candidate_cache_paths_by_arm'][arm]))
        require(args.max_pages == 9 and args.max_page_retrieval == 30 and args.image_dpi == 150,
                'Original common page and rendering budgets changed')
        require(args.max_call_retries == 3 and args.cache_seed is None,
                'Original explicit retries or disabled model-response cache changed')
        require(args.use_embedding_based_retrieval and not any((args.use_maxsim_scores,
                args.force_top5_maxsim, args.maxsim_budget_replace)), 'Extra retrieval features enabled')
        return args

    baselines._args = frozen_args
    seed = config['seed_base'] + case['dataset_index']
    started = time.monotonic()
    append(arm_out / 'samples.jsonl', dict(event='start', sample_id=sample_id, arm=arm,
                                        job_id=f'{arm}:{sample_id}', plan_sha256=plan_hash, unix=time.time()))
    with record_sample(arm=arm, sample_id=sample_id, output_dir=arm_out, seed=seed,
                       plan_sha256=plan_hash, public=public,
                       candidate_pages=case['candidate_pages_by_arm'][arm],
                       summary_path=resolve(config['summary_dir']) / (public['doc_id'] + '.json'),
                       prompt_path=ROOT / 'prompts/page_retrieval_prompt.txt',
                       stage_provider=stage_provider) as recorder:
        try:
            trace = baselines.run_one(public, 'sdp', arm_out, base_url=endpoint,
                                     model='docmemo-model', max_tokens=16384,
                                     sample_id=sample_id, seed=seed)
            error = None
        except Exception as exc:
            traceback.print_exc()
            trace = {'input': public, 'error_type': type(exc).__name__, 'error': str(exc),
                     'traceback': traceback.format_exc(), 'trace': list(baselines._EVENTS or [])}
            error = str(exc)
    events = trace.get('trace', [])
    qa_raw = next((event.get('raw_content') for event in reversed(events)
                   if event['event'] == 'qa_raw' and isinstance(event.get('raw_content'), str)), None)
    qa_choices = [(record, choice) for record in recorder.records if record['stage'] == 'qa'
                  for choice in record.get('choices', [])
                  if qa_raw is not None and (choice.get('message', {}).get('content') or '') == qa_raw]
    finish = qa_choices[-1][1].get('finish_reason') if qa_choices else None
    final = (extract_final(qa_raw, finish_reason=finish) if qa_raw is not None else
             {'answer': '', 'status': 'no_qa_response', 'response_type': 'no_response',
              'repair': None, 'reason': 'no_bound_qa_response'})
    require(qa_raw is None or bool(qa_choices), 'QA raw response is not bound to a physical HTTP completion')
    trace.update(arm=arm, sample_id=sample_id, job_id=f'{arm}:{sample_id}',
                 plan_sha256=plan_hash, final_extraction=final,
                 final_answer=final['answer'], final_finish_reason=finish,
                 summary_resource_path=str(resolve(config['summary_dir']) / (public['doc_id'] + '.json')),
                 candidate_source_arm=arm,
                 candidate_injection_path=str(resolve(config['candidate_cache_paths_by_arm'][arm])))
    if trace.get('config'):
        trace['config']['agent_round_semantics'] = 'T024 max_iter=2: original retrieval then QA; inert third retrieval omitted'
        trace['config']['seed_transmitted_by_t024_transport'] = seed
        trace['config']['terminal_parser'] = 'src.t021_revision.response.extract_final'
    # The unchanged T021 tracer labels every legacy cache input as historical.
    # Record that original label and the actual intervened provenance explicitly.
    summary_pages = json.loads((resolve(config['summary_dir']) / (public['doc_id'] + '.json')).read_text())['pages']
    actual_candidates = [page for page in case['candidate_pages_by_arm'][arm] if str(page) in summary_pages]
    for event in events:
        if event['event'] == 'candidates':
            require(event['candidates'] == actual_candidates,
                    'Original selector received candidate pages different from frozen arm list')
            event['original_adapter_candidate_source'] = event.get('candidate_source')
            event['candidate_source'] = ('frozen_historical_cache_injected' if arm == 'cached'
                                         else 'frozen_official_online_ranking_injected')
    trace_path = arm_out / 'traces' / (sample_id + '.json')
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(trace, ensure_ascii=False, indent=1).encode()
    with trace_path.open('xb') as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    qa_inputs = [event for event in events if event['event'] == 'qa_input']
    candidates = [event for event in events if event['event'] == 'candidates']
    result = dict(sample_id=sample_id, arm=arm, method='legacy_sdp_candidate_swap',
                  job_id=f'{arm}:{sample_id}', dataset_index=case['dataset_index'],
                  group=case.get('group'), input=case.get('input', public),
                  plan_sha256=plan_hash, seed=seed, predicted_answer=final['answer'],
                  execution_status='success' if final['status'] == 'success' else 'failed',
                  final_extraction=final, final_finish_reason=finish, final_truncated=finish == 'length',
                  trace_path=str(trace_path), trace_sha256=sha(body),
                  pages_for_qa=qa_inputs[-1]['pages_for_qa'] if qa_inputs else [],
                  qa_inputs=qa_inputs, candidates=candidates, candidate_pages=case['candidate_pages_by_arm'][arm],
                  summary_resource_path=str(resolve(config['summary_dir']) / (public['doc_id'] + '.json')),
                  method_response_type=trace.get('response_type'),
                  prepared_qa_page_inputs=sum(len(event['pages_for_qa']) for event in qa_inputs),
                  elapsed_seconds=time.monotonic() - started, error=error,
                  **recorder.summary())
    require(result['calls'] > 0 or result['execution_status'] == 'failed', 'Success without a physical model call')
    result['qa_reading_pages'] = sum(record['image_count'] for record in recorder.records
                                    if record['stage'] == 'qa' and record.get('status_code') == 200)
    result['answer_page_exposures'] = result['qa_reading_pages']
    result['retrieval_common_sha256'] = sorted({record['common_payload_sha256']
                                               for record in recorder.records if record['stage'] == 'retrieval'})
    result['qa_sampling_sha256'] = sorted({record['common_payload_sha256']
                                          for record in recorder.records if record['stage'] == 'qa'})
    result['retrieval_prompt_sha256'] = sha(recorder.expected_prompt.encode())
    append(arm_out / 'results.jsonl', result)
    append(arm_out / 'samples.jsonl', dict(event='end', sample_id=sample_id, arm=arm,
                                        job_id=f'{arm}:{sample_id}', plan_sha256=plan_hash, unix=time.time()))
    print(json.dumps({key: result[key] for key in ('sample_id', 'arm', 'execution_status', 'calls', 'elapsed_seconds')}), flush=True)


def paired_wire_check(output, cases, *, require_complete=False):
    by_arm = {arm: {result['sample_id']: result for result in rows(output / 'arms' / arm / 'results.jsonl')}
              for arm in ARMS}
    paired = set(by_arm['cached']) & set(by_arm['online'])
    if require_complete:
        require(paired == {case['sample_id'] for case in cases}, 'Frozen paired cohort is incomplete')
    for sid in paired:
        cached, online = by_arm['cached'][sid], by_arm['online'][sid]
        for key in ('seed', 'summary_resource_path', 'retrieval_common_sha256', 'qa_sampling_sha256'):
            # A missing entire stage is retained as execution failure. When both
            # arms reach that stage their normalized sampling input must match.
            if cached.get(key) and online.get(key):
                require(cached[key] == online[key], f'Paired actual-wire common fields differ: {sid}/{key}')
        if set(cached['candidate_pages']) == set(online['candidate_pages']):
            require(cached['retrieval_prompt_sha256'] == online['retrieval_prompt_sha256'],
                    f'Equal candidate sets must yield identical selection prompts: {sid}')
    return dict(paired_cases=len(paired), actual_retrieval_only_candidate_summary_subset_diff=True,
                shared_page_summary_resource=True,
                same_qa_sampling_parameters=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--base-url', default='http://127.0.0.1:8049/v1')
    parser.add_argument('--workers', type=int, choices=(1, 2, 4), default=2)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--sample-ids', nargs='+', help='Run only these frozen identities as a resumable smoke subset')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--worker-arm', choices=ARMS)
    parser.add_argument('--worker-sample')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker_arm:
        require(args.worker_sample, 'An isolated worker requires a sample identity')
        worker(output, args.worker_arm, args.worker_sample, args.base_url)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, plan_hash, cases = verify(output)
        require(args.base_url.rstrip('/') == plan['config']['endpoint'].rstrip('/'), 'Endpoint does not match freeze')
        if args.verify_only:
            print(json.dumps(dict(verified=True, cases=len(cases), plan_sha256=plan_hash,
                                  **paired_wire_check(output, cases))))
            return
        require(not (args.limit is not None and args.sample_ids), '--limit and --sample-ids are mutually exclusive')
        if args.sample_ids:
            wanted = set(args.sample_ids)
            require(len(wanted) == len(args.sample_ids), 'Duplicate requested smoke identity')
            require(wanted <= {case['sample_id'] for case in cases}, 'Requested smoke identity is outside frozen cohort')
            # Selection preserves the original frozen order regardless of CLI order.
            selected = [case for case in cases if case['sample_id'] in wanted]
        elif args.limit is not None:
            require(0 < args.limit <= len(cases), 'Limit must select a nonempty frozen cohort prefix')
            selected = cases[:args.limit]
        else:
            selected = cases
        done = {arm: {row['sample_id'] for row in rows(output / 'arms' / arm / 'results.jsonl')} for arm in ARMS}
        jobs = []
        frozen_index = {case['sample_id']: index for index, case in enumerate(cases)}
        for case in selected:
            index = frozen_index[case['sample_id']]
            # Fixed counterbalancing avoids assigning the first request to the
            # same candidate source for every case; scores never affect order.
            order = ARMS if index % 2 == 0 else tuple(reversed(ARMS))
            for arm in order:
                if case['sample_id'] not in done[arm]:
                    jobs.append((arm, case['sample_id']))
        logs = output / 'logs'
        logs.mkdir(parents=True, exist_ok=True)

        def launch(job):
            arm, sid = job
            log_path = logs / f'{arm}_{sid}.log'
            env = dict(os.environ)
            env['CUDA_VISIBLE_DEVICES'] = ''  # Cached candidates: workers never load a GPU encoder.
            for key in ('ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy'):
                env.pop(key, None)
            command = [sys.executable, '-m', 'src.t024.run', '--output', str(output),
                       '--base-url', args.base_url, '--worker-arm', arm, '--worker-sample', sid]
            with log_path.open('ab') as handle:
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            require(completed.returncode == 0, f'Worker failed {arm}/{sid}; inspect {log_path} before resume')
            result = next(row for row in rows(output / 'arms' / arm / 'results.jsonl') if row['sample_id'] == sid)
            print(json.dumps({key: result[key] for key in ('sample_id', 'arm', 'execution_status', 'calls', 'elapsed_seconds')}), flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(launch, job): job for job in jobs}
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                # Other already-running workers may finish, but no pending
                # samples should start after a worker fails or becomes unknown.
                for future in futures:
                    future.cancel()
                raise
        verify(output)
        print(json.dumps(dict(plan_sha256=plan_hash,
                              **paired_wire_check(output, selected, require_complete=not (args.limit is not None or args.sample_ids)))), flush=True)


if __name__ == '__main__':
    main()
