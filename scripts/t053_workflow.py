"""Explicit finite supervisor for retrieval -> real smoke -> full QA and scoring."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t053.common import ART, OUT, save, sha

PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
DOC_PYTHON = '/home/yzx/doct/artifacts/T054/venv/bin/python'


class SupervisorInterrupted(BaseException):
    pass


def install_shutdown_handlers():
    interrupted = False
    def stop(signum, frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise SupervisorInterrupted('Supervisor received signal ' + str(signum))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)


def spawn(arguments, log_name):
    path = ART / 'logs' / log_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab', buffering=0) as stream:
        child = subprocess.Popen(arguments, cwd=ROOT, stdout=stream, stderr=stream, start_new_session=True)
    return child


def terminate_owned(child, *, grace_seconds=45, kill_seconds=20):
    if child is not None and child.poll() is None:
        try:
            if os.getpgid(child.pid) != child.pid:
                raise RuntimeError('Child process group changed')
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            child.wait(timeout=kill_seconds)
            return
        try:
            child.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            try:
                if os.getpgid(child.pid) != child.pid:
                    raise RuntimeError('Child process group changed')
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=kill_seconds)


def checked(arguments, log_name, *, deadline=None):
    process = spawn(arguments, log_name)
    try:
        result = process.wait(timeout=max(0, deadline-time.time()) if deadline is not None else None)
    finally:
        # Stage groups are independent sessions. A cancelled doc-only wrapper
        # must settle its own stage before its parent supervisor reaps it.
        terminate_owned(process, grace_seconds=15, kill_seconds=5)
    if result:
        raise RuntimeError(f'Owned stage failed with exit={result}: {log_name}')


def approved_docatlas_review():
    out = ROOT / 'research/results/T054'
    try:
        review = json.loads((out / 'independent_cpu_review.json').read_text())
        sources = review.get('source_sha256', {})
        return (review.get('passed') is True and review.get('actual_model_api_calls') == 0
                and review.get('actual_judge_api_calls') == 0
                and review.get('freeze_sha256') == sha(out / 'freeze.json')
                and review.get('plan_sha256') == sha(out / 'plan.json')
                and bool(sources) and all(sha(path) == expected for path, expected in sources.items()))
    except (OSError, ValueError, TypeError):
        return False


def docatlas():
    """Run the already frozen 2-interface/160-formal task, without GT access."""
    out = ROOT / 'research/results/T054'
    try:
        if not approved_docatlas_review():
            raise RuntimeError('Current T054 plan/freeze/source lack a matching independent zero-API CPU review')
        config = json.loads((out / 'plan.json').read_text())
        ready = json.loads((ART / 'server_ready.json').read_text())
        deadline = min(time.time()+config['wall_seconds'], ready['deadline_unix'])
        checked([DOC_PYTHON, '-m', 'src.t054.runner', 'run', '--endpoint', 'http://127.0.0.1:8053/v1',
                 '--split', 'interface', '--limit', '2'], 'docatlas_interface.log', deadline=deadline)
        gate = json.loads((out / 'interface_gate.json').read_text())
        if not gate['pass']:
            raise RuntimeError('DocAtlas real interface gate failed; no formal dispatch')
        checked([DOC_PYTHON, '-m', 'src.t054.runner', 'run', '--endpoint', 'http://127.0.0.1:8053/v1',
                 '--split', 'formal', '--limit', '8'], 'docatlas_first8.log', deadline=deadline)
        checked([DOC_PYTHON, '-m', 'src.t054.runner', 'run', '--endpoint', 'http://127.0.0.1:8053/v1',
                 '--split', 'formal'], 'docatlas_formal.log', deadline=deadline)
        save(out / 'generation_terminal.json', dict(status='complete', unix=time.time(),
             plan_sha256=sha(out / 'plan.json')))
        checked([PYTHON, 'scripts/t053_docatlas_grade.py'], 'docatlas_grading.log', deadline=deadline)
    except BaseException as exc:
        save(out / 'generation_terminal.json', dict(status='stopped', error_type=type(exc).__name__,
             error=str(exc), unix=time.time(), plan_sha256=sha(out / 'plan.json')))
        raise


def workflow():
    ART.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch_path = OUT / 'supervisor_launch.json'
        if launch_path.exists():
            raise RuntimeError('A supervisor already attempted this frozen study; inspect before restarting')
        save(launch_path, dict(pid=os.getpid(), unix=time.time(), phase='waiting_for_full_retrieval',
                              retrieval_wait_seconds=4*3600, new_model_requests=0))
        wait_deadline = time.monotonic() + 4*3600
        while True:
            path = OUT / 'retrieval_summary.json'
            if path.exists():
                summary = json.loads(path.read_text())
                if summary['cases'] == 1091 and summary['output_sha256'] == sha(OUT / 'retrieval.jsonl'):
                    # The selector writes its summary before interpreter/CUDA
                    # teardown. Require that recorded encoder sessions have
                    # actually exited before allocating the model service.
                    sessions = [json.loads(line) for line in (OUT / 'retrieval_sessions.jsonl').read_text().splitlines()]
                    starts = {event['session_id']: event for event in sessions if event['event'] == 'start'}
                    ends = {event['session_id']: event for event in sessions if event['event'] == 'end'}
                    if starts.keys() == ends.keys() and all(not Path(f'/proc/{event["pid"]}').exists()
                                                            for event in starts.values()):
                        break
            if time.monotonic() >= wait_deadline:
                raise RuntimeError('Full retrieval did not complete in the finite waiting window')
            time.sleep(5)
        deadline = time.time() + 48*3600 - 60
        service = generation = grading = doc = None
        try:
            selected_gpu = int(os.environ.get('T053_PHYSICAL_GPU', '2'))
            service = spawn([PYTHON, 'scripts/t053_serve.py', '--execute', '--gpu', str(selected_gpu), '--port', '8053',
                             '--memory', '.47', '--deadline-unix', str(deadline)], 'service_owner.log')
            ready = ART / 'server_ready.json'
            ready_deadline = time.monotonic()+1250
            while not ready.exists():
                if service.poll() is not None or time.monotonic() >= ready_deadline:
                    raise RuntimeError('Owned 9B service failed to become ready')
                time.sleep(2)
            owned_ready = json.loads(ready.read_text())
            if owned_ready.get('supervisor_pid') != service.pid or service.poll() is not None:
                raise RuntimeError('Ready receipt belongs to another or exited service owner')
            checked([PYTHON, 'scripts/t053_run.py', 'freeze', '--deadline-unix', str(deadline)], 'freeze.log', deadline=deadline)
            checked([PYTHON, 'scripts/t053_run.py', 'smoke'], 'smoke.log', deadline=deadline)
            gate = json.loads((OUT / 'smoke_gate.json').read_text())
            if not gate['passed']:
                raise RuntimeError('Reader technical smoke did not pass')
            generation = spawn([PYTHON, 'scripts/t053_run.py', 'run'], 'full_generation.log')
            grading = spawn([PYTHON, 'scripts/t053_finish.py', '--watch'], 'full_grading.log')
            if approved_docatlas_review():
                doc = spawn([PYTHON, 'scripts/t053_workflow.py', '--docatlas-only'], 'docatlas_workflow.log')
            else:
                save(ROOT / 'research/results/T054/generation_terminal.json', dict(
                     status='not_started', reason='independent_CPU_review_not_available_at_launch', unix=time.time()))
            ph = sha(OUT / 'plan.json')
            save(OUT / 'full_launch.json', dict(plan_sha256=ph, unix=time.time(), generation_pid=generation.pid,
                 grading_pid=grading.pid, docatlas_pid=doc.pid if doc else None, service_owner_pid=service.pid,
                 expected_logical_results=2182, deadline_unix=deadline))
            while generation.poll() is None or (doc is not None and doc.poll() is None):
                if service.poll() is not None:
                    raise RuntimeError('Owned service exited before generation tasks finished')
                if time.time() >= deadline:
                    raise RuntimeError('Finite study deadline reached')
                if generation.poll() is not None and generation.returncode:
                    raise RuntimeError('Full T053 generation stopped; preserve incomplete cohort')
                time.sleep(5)
            if generation.returncode:
                raise RuntimeError('Full generation exited with failure')
            save(OUT / 'generation_complete.json', dict(plan_sha256=ph, unix=time.time(),
                 shared_docatlas_exit=doc.returncode if doc else None))
            service.wait(timeout=75)
            if grading.wait(timeout=max(1, deadline-time.time())):
                raise RuntimeError('Standing scoring/report stage stopped; labels remain explicit')
            save(OUT / 'supervisor_complete.json', dict(plan_sha256=ph, unix=time.time(),
                 all_T053_generation_and_labels_complete=True,
                 shared_docatlas_exit=doc.returncode if doc else None))
        except BaseException as exc:
            save(OUT / 'supervisor_stopped.json', dict(unix=time.time(), error_type=type(exc).__name__, error=str(exc),
                 plan_sha256=sha(OUT / 'plan.json') if (OUT / 'plan.json').exists() else None))
            raise
        finally:
            cleanup_errors = []
            for child in (generation, doc):
                try:
                    terminate_owned(child)
                except Exception as exc:
                    cleanup_errors.append(dict(pid=child.pid if child else None, error=str(exc)))
            if service is not None and service.poll() is None:
                (ART / 'STOP_SERVER').write_text('T053 finite supervisor cleanup\n')
                try:
                    service.wait(timeout=85)
                except subprocess.TimeoutExpired:
                    terminate_owned(service)
            if cleanup_errors:
                save(OUT / 'supervisor_cleanup_errors.json', dict(unix=time.time(), errors=cleanup_errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--docatlas-only', action='store_true')
    args = parser.parse_args()
    if args.docatlas_only:
        install_shutdown_handlers()
        docatlas()
    elif args.execute:
        install_shutdown_handlers()
        workflow()
    else:
        parser.error('Requires --execute or --docatlas-only; importing and --help do not launch anything')


if __name__ == '__main__':
    main()
