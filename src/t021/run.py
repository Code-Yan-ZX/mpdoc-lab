"""Run fresh smoke checks, then independent baseline jobs with concurrent grading."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from src.t021.prepare import OUT, ROOT, digest, read_rows, sha, verify_freeze
from src.t021.transport import append

PY = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
METHODS = ('sd', 'sdp', 'docmemo', 'doclens')
ENVS = dict(sd='docmemo', sdp='mpdoc', docmemo='docmemo', doclens='doclens')
CHILDREN = []
STARTUP_SOURCES = {str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'src/t021').glob('*.py'))}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def launch(command, log_name):
    env = os.environ.copy()
    for key in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(key, None)
    env.update(PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               PYTHONUNBUFFERED='1')
    log_path = OUT / 'logs' / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    CHILDREN.append(child)
    append(OUT / 'executed_commands.jsonl', dict(pid=child.pid, command=command,
                                                unix=time.time(), log_path=str(log_path)))
    return child


def generate(method, samples, output_dir, phase):
    executable = f'/home/yzx/doct/artifacts/envs/{ENVS[method]}/bin/python'
    command = [executable, '-m', 'src.t021.doclens' if method == 'doclens' else 'src.t021.worker']
    if method != 'doclens':
        command += ['--method', method]
    command += ['--samples', str(samples), '--output-dir', str(output_dir)]
    return launch(command, f'{phase}_{method}.log')


def grade(method, results, output_dir, phase):
    return launch([PY, '-m', 'src.t021.judge', '--results-file', str(results),
                   '--output-file', str(output_dir/'scores.jsonl'), '--model', 'gpt-6-luna',
                   '--add_notanswerable', '--workers', '12'], f'{phase}_{method}_judge.log')


def ensure_service():
    import httpx
    from src.t018.runtime import owned
    record = read_rows(OUT/'server.json')
    if not record or not owned(record):
        wrapper = launch([PY, '-m', 'src.t021.runtime', 'serve', '--gpu', '1'], 'runtime.log')
        CHILDREN.remove(wrapper)  # runtime.stop owns the actual vLLM group.
    deadline = time.time()+360
    with httpx.Client(trust_env=False, timeout=2) as client:
        while True:
            try:
                response = client.get('http://127.0.0.1:8044/v1/models')
                if response.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() > deadline:
                raise RuntimeError('Owned model service did not become ready')
            time.sleep(2)
    preflight = launch([PY, '-m', 'src.t021.preflight'], 'preflight.log')
    if preflight.wait():
        raise RuntimeError('Native thinking/template preflight failed')
    probes = launch([PY, '-m', 'src.t021.judge', '--probes', '--model', 'gpt-6-luna',
                     '--add_notanswerable', '--output-file', str(OUT/'probe_scores.jsonl')], 'judge_probes.log')
    if probes.wait():
        raise RuntimeError('Judge probes failed')


def smoke():
    if (OUT/'run_freeze.json').exists():
        gate = read_rows(OUT/'smoke_gate.json')
        if not gate['passed']:
            raise RuntimeError('Frozen run has no passed smoke gate')
        for method in METHODS:
            if sha(OUT/'smoke'/method/'results.jsonl') != gate['methods'][method]['results_sha256']:
                raise RuntimeError('Frozen smoke results changed')
        return gate
    expected = {r['sample_id'] for r in read_rows(OUT/'smoke.jsonl')}
    jobs = {m: generate(m, OUT/'smoke.jsonl', OUT/'smoke'/m, 'smoke') for m in METHODS}
    while any(child.poll() is None for child in jobs.values()):
        status('smoke')
        time.sleep(5)
    audit = launch([PY, '-m', 'src.t021.audit', '--phase', 'smoke'], 'smoke_audit.log')
    if audit.wait():
        raise RuntimeError('Smoke wire/image audit failed; no formal requests launched')
    audit_result = read_rows(OUT/'smoke_audit.json')
    if not audit_result.get('passed') or not audit_result.get('complete'):
        raise RuntimeError('Smoke wire/image audit incomplete; no formal requests launched')
    checks = {}
    for method, child in jobs.items():
        directory = OUT/'smoke'/method
        rows = read_rows(directory/'results.jsonl')
        events = read_rows(directory/'requests.jsonl')
        ends = [r for r in events if r['event'] == 'end']
        errors = [r for r in ends if r.get('error') or r.get('status_code') != 200]
        correct_ids = len(rows) == len(expected) and {r['sample_id'] for r in rows} == expected
        # This gate assesses execution, not accuracy. A complete query_update
        # exhausted by an original method's round limit remains a failed final
        # answer in reported accuracy, without changing its stopping algorithm.
        exceptions = [r['sample_id'] for r in rows if r.get('final_extraction', {}).get('status') == 'exception'
                      or r.get('failure_kind') == 'missing_resource']
        extraction_failures = []
        final_truncated = []
        for r in rows:
            final_records = [e for e in ends if e['sample_id']==r['sample_id'] and
                             ((e.get('n', 1)==1 and not e['image_count']) if method=='doclens' else e['image_count']>0)]
            if r.get('final_truncated') or (final_records and any(c.get('finish_reason')=='length' for c in final_records[-1].get('choices', []))):
                final_truncated.append(r['sample_id'])
            if r['execution_status'] == 'success':
                continue
            response_type = r.get('method_response_type')
            if response_type is None and r.get('trace_path') and Path(r['trace_path']).suffix == '.json':
                response_type = read_rows(r['trace_path']).get('response_type')
            if method == 'doclens' or response_type != 'query_update':
                extraction_failures.append(r['sample_id'])
        checks[method] = dict(exit_code=child.returncode, count=len(rows),
                              correct_id_set=correct_ids, exceptions=exceptions,
                              physical_calls=len(ends), transport_errors=len(errors),
                              native_off=bool(ends) and all(r['enable_thinking'] is False and r['max_tokens']==16384 for r in ends),
                              truncated_choices=sum(r.get('length_choices', 0) for r in rows),
                              completed_final_answers=sum(r['execution_status']=='success' for r in rows))
        checks[method].update(extraction_failures=extraction_failures,
                              final_truncated_ids=final_truncated,
                              results_sha256=sha(directory/'results.jsonl') if correct_ids else None)
        c = checks[method]
        c['passed'] = (correct_ids and not exceptions and not extraction_failures and not errors and c['native_off']
                       and not final_truncated and c['completed_final_answers'] >= 1)
    gate = dict(passed=all(c['passed'] for c in checks.values()), methods=checks,
                preflight=read_rows(OUT/'preflight.json')['passed'],
                judge_probes=read_rows(OUT/'judge_probes.json')['passed'],
                checked_before_smoke_grades=True, unix=time.time())
    gate['smoke_audit_sha256'] = sha(OUT/'smoke_audit.json')
    gate['truncation_policy'] = ('Require complete, untruncated evaluated finals; preserve and separately report intermediate sampling truncations. '
                                 'DocLens retained eight candidates and its original adjudication; no answer-score gate.')
    gate['passed'] = gate['passed'] and gate['preflight'] and gate['judge_probes']==9
    write(OUT/'smoke_gate.json', gate)
    if not gate['passed']:
        raise RuntimeError('Smoke execution gate failed; see smoke_gate.json and logs. No formal requests launched.')
    # Grade all four methods only after the execution gate is frozen.
    graders = {m: grade(m, OUT/'smoke'/m/'results.jsonl', OUT/'smoke'/m, 'smoke') for m in METHODS}
    while any(child.poll() is None for child in graders.values()):
        time.sleep(2)
    if any(child.returncode for child in graders.values()):
        raise RuntimeError('Smoke grading failed; no formal requests launched')
    for method in METHODS:
        scores = {r['sample_id']:r for r in read_rows(OUT/'smoke'/method/'scores.jsonl')}
        if set(scores) != expected or any(r['unresolved_judge'] for r in scores.values()):
            raise RuntimeError('Smoke has unresolved judgments; no formal requests launched')
    return gate


def freeze_run():
    paths = sorted((ROOT/'src/t021').glob('*.py'))
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in paths}
    if hashes != STARTUP_SOURCES:
        raise RuntimeError('Driver or adapter source changed since startup; restart before formal generation')
    from src.t021.provenance import manifest
    config = dict(model='Qwen3.5-9B', served_model='docmemo-model', native_thinking=False,
                  max_tokens=16384, context=131072, judge='gpt-6-luna', judge_max_tokens=512,
                  add_notanswerable=True, parser='terminal_only_with_structured_prediction',
                  generated_response_cache=False, source_sha256=hashes,
                  cohort_freeze_sha256=sha(OUT/'freeze.json'),
                  smoke_gate_sha256=sha(OUT/'smoke_gate.json'),
                  normalization='method semantic prompts, sampling and control flow retained',
                  static_preprocessing='retained method-specific page summaries, embeddings, DocMemo memory, MinerU resources; online costs measured separately')
    config['dependencies'] = manifest()
    target = OUT/'run_freeze.json'
    if target.exists():
        old_config = read_rows(target)['config']
        # A result-only commit changes git HEAD without changing executed code.
        # Preserve its original provenance, compare actual executable assets.
        for candidate in (old_config, config):
            candidate['dependencies'].pop('git_state', None)
        if old_config != config:
            raise RuntimeError('Formal run source/configuration changed; do not mix runs')
    else:
        write(target, dict(config=config, unix=time.time(), before_formal_generation=True))
    common = read_rows(OUT/'common200.jsonl')
    selected = {r['sample_id'] for r in common}
    priority = common + [r for r in read_rows(OUT/'cohort.jsonl') if r['sample_id'] not in selected]
    path = OUT/'priority1091.jsonl'
    body = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in priority)
    if path.exists() and path.read_text() != body:
        raise RuntimeError('Changed priority ordering')
    path.write_text(body)


def formal():
    freeze_run()
    jobs = {m: generate(m, OUT/('common200.jsonl' if m=='doclens' else 'priority1091.jsonl'),
                        OUT/'formal'/m, 'formal') for m in METHODS}
    graders, last_count, last_grade_time = {}, {m:0 for m in METHODS}, {m:0 for m in METHODS}
    expected = {m:200 if m=='doclens' else 1091 for m in METHODS}
    final_scored = set()
    failures = {}
    last_diagnostic_check = 0
    last_report = 0
    while len(final_scored) + len(failures) < len(METHODS):
        for method, child in jobs.items():
            if method in failures or method in final_scored:
                continue
            directory = OUT/'formal'/method
            results = directory/'results.jsonl'
            try:
                rows = read_rows(results)
            except (ValueError, FileNotFoundError) as exc:
                if child.poll() is not None:
                    failures[method] = dict(invalid_result_file=type(exc).__name__, exit_code=child.returncode)
                continue  # A writer can be appending its next complete row.
            ended = child.poll() is not None
            expected_ids = {r['sample_id'] for r in read_rows(OUT/('common200.jsonl' if method=='doclens' else 'cohort.jsonl'))}
            if ended and (len(rows) != expected[method] or {r['sample_id'] for r in rows} != expected_ids):
                failures[method] = dict(exit_code=child.returncode, completed=len(rows), expected=expected[method])
                continue
            active = graders.get(method)
            if active and active.poll() is not None:
                if active.returncode:
                    failures[method] = dict(grading_exit_code=active.returncode)
                    continue
                graders.pop(method)
                if ended and last_count[method] == len(rows):
                    final_scored.add(method)
                    continue
            if method not in graders and rows and (ended or
                len(rows)-last_count[method] >= 32 or time.time()-last_grade_time[method] > 120):
                snapshot = OUT/'formal_snapshots'/f'{method}_{len(rows):04d}.jsonl'
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
                graders[method] = grade(method, snapshot, directory, 'formal')
                last_count[method], last_grade_time[method] = len(rows), time.time()
        status('formal')
        if time.time()-last_report >= 120:
            launch([PY, '-m', 'src.t021.report'], 'progress_report.log')
            last_report = time.time()
        if time.time()-last_diagnostic_check >= 30:
            try:
                from src.t021.diagnostic import maybe_prepare
                maybe_prepare()
            except ValueError:
                pass  # Concurrently appended score rows can be incomplete in a snapshot.
            except Exception as exc:
                write(OUT/'diagnostic_preparation_error.json', dict(error=repr(exc), unix=time.time()))
            last_diagnostic_check = time.time()
        time.sleep(5)
    for child in graders.values():
        child.wait()
    from src.t021.runtime import stop
    stop()  # All generation has ended; judging/reporting no longer needs a GPU.
    for method in METHODS:
        if method in failures:
            continue
        scores = read_rows(OUT/'formal'/method/'scores.jsonl')
        latest = {r['sample_id']:r for r in scores}
        wanted = {r['sample_id'] for r in read_rows(OUT/('common200.jsonl' if method=='doclens' else 'cohort.jsonl'))}
        unresolved = [sid for sid,r in latest.items() if r.get('unresolved_judge') or r.get('score') not in (0,1)]
        if set(latest) != wanted or unresolved:
            failures[method] = dict(missing_judgments=sorted(wanted-set(latest)), unresolved_judgments=unresolved)
    freeze_run()  # Refuse final attribution if executable/static inputs drifted.
    # Complete the same artifact schema even when one independent job failed.
    command = [PY, '-m', 'src.t021.analyze']
    for m in METHODS:
        command += ['--results', f'{m}={OUT}/formal/{m}/results.jsonl',
                    '--scores', f'{m}={OUT}/formal/{m}/scores.jsonl']
    analysis = launch(command, 'analyze.log')
    analysis.wait()
    write(OUT/'completion.json', dict(generation_and_grading_finished=not failures,
                                     independent_failures=failures, analyzer_exit_code=analysis.returncode,
                                     unix=time.time()))
    if failures or analysis.returncode:
        raise RuntimeError('One or more independent jobs need inspection; see completion.json')


def status(phase=None):
    result = dict(phase=phase, unix=time.time(), methods={})
    for m in METHODS:
        data = {}
        for stage in ('smoke','formal'):
            directory = OUT/stage/m
            try:
                rows = read_rows(directory/'results.jsonl')
                scores = read_rows(directory/'scores.jsonl')
            except ValueError:
                continue
            data[stage] = dict(generated=len(rows), final_answers=sum(r['execution_status']=='success' for r in rows),
                               scored=len({r['sample_id'] for r in scores}),
                               expected=6 if stage=='smoke' else 200 if m=='doclens' else 1091)
        result['methods'][m] = data
    write(OUT/'progress.json', result)
    return result


def cleanup():
    try:
        for child in CHILDREN:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
    finally:
        from src.t021.runtime import stop
        stop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['smoke','all','status'])
    a = p.parse_args()
    if a.action == 'status':
        print(json.dumps(status(), ensure_ascii=False, indent=2))
        return
    def terminate(_signum, _frame):
        raise SystemExit('T021 driver terminated')
    signal.signal(signal.SIGTERM, terminate)
    verify_freeze()
    write(OUT/'driver.json', dict(pid=os.getpid(), unix=time.time(), action=a.action))
    if a.action == 'smoke':
        ensure_service()
        smoke()
        return
    error = None
    try:
        ensure_service()
        smoke()
        formal()
    except BaseException as exc:
        error = repr(exc)
        write(OUT/'driver_error.json', dict(error=error, unix=time.time()))
        raise
    finally:
        cleanup()
        deadline = time.time()+30
        while not (OUT/'runtime_completion.json').exists() and time.time()<deadline:
            time.sleep(.25)
        command = [PY, '-m', 'src.t021.report']
        completion = read_rows(OUT/'completion.json')
        if not error and completion and completion.get('generation_and_grading_finished'):
            command += ['--final']
        subprocess.run(command, cwd=ROOT, check=False)


if __name__ == '__main__':
    main()
