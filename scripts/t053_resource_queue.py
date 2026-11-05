"""Finite queue for same-model service startup after a zero-request GPU race."""
import argparse
import csv
import fcntl
import io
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
from scripts.t053_workflow import install_shutdown_handlers, terminate_owned

PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
EXPECTED_GPU = 'NVIDIA GeForce RTX 4090 D'
MAX_ATTEMPTS = 3  # Includes the already recorded first failed startup.


def snapshot():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    result = []
    for fields in csv.reader(io.StringIO(raw)):
        index, name, total, used, util = [field.strip() for field in fields]
        total, used = int(total), int(used)
        result.append(dict(gpu=int(index), name=name, total_mib=total, used_mib=used,
                           utilization=int(util), free_mib=total-used,
                           feasible=name == EXPECTED_GPU and total-used >= total*.47+3072))
    return result


def process_group_alive(pgid):
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid and fields[0] != 'Z':
                return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def archive_failed_start(number):
    # Never auto-recover a frozen method, a received/unknown scientific call,
    # or a ready model. That requires explicit separate technical accounting.
    forbidden = [OUT/'plan.json', OUT/'generation_requests.jsonl', OUT/'judge_requests.jsonl', ART/'server_ready.json']
    if any(path.exists() for path in forbidden):
        raise RuntimeError('A frozen study, ready service, or scientific request exists; no automatic replacement')
    released_path = ART/'server_released.json'
    if not released_path.exists():
        raise RuntimeError('Failed startup has no completed owner release receipt')
    released = json.loads(released_path.read_text())
    prior_launch_path = OUT/'supervisor_launch.json'
    prior_launch = json.loads(prior_launch_path.read_text()) if prior_launch_path.exists() else {}
    own_pids = [released.get('pid'), released.get('supervisor_pid'), prior_launch.get('pid')]
    if (released.get('returncode') == 0 or process_group_alive(released['pgid']) or
            any(pid is not None and Path(f'/proc/{pid}').exists() for pid in own_pids)):
        raise RuntimeError('Old startup was not a fully released failed process group')
    log = ART/'logs/server.log'
    if not log.exists() or 'Free memory on device' not in log.read_text(errors='replace'):
        raise RuntimeError('Only the recorded startup-memory race is eligible for this bounded retry')
    archive = ART/'service_attempts'/f'attempt{number:02d}'
    if archive.exists():
        raise RuntimeError('Attempt archive already exists; inspect instead of overwriting')
    archive.mkdir(parents=True)
    paths = [ART/name for name in ('server_attempt.json','server_preflight.json','model_verification.json',
                                  'server.json','server_released.json','STOP_SERVER')]
    paths += [ART/'logs'/name for name in ('server.log','service_owner.log','supervisor.log')]
    paths += [OUT/name for name in ('supervisor_launch.json','supervisor_stopped.json','supervisor_cleanup_errors.json')]
    index = []
    for path in paths:
        if path.exists():
            before = sha(path)
            destination = archive/('out_' + path.name if path.parent == OUT else path.name)
            path.rename(destination)
            if sha(destination) != before:
                raise RuntimeError('Failed-start archive bytes changed')
            index.append(dict(original_path=str(path), archived_path=str(destination), sha256=before))
    save(OUT/'service_attempts'/f'attempt{number:02d}.json', dict(attempt=number, files=index, unix=time.time(),
         reason='Unrelated training allocated GPU memory between preflight and CUDA initialization',
         scientific_model_requests=0, judge_requests=0, weights_loaded=False,
         old_pid=released['pid'], old_process_group_confirmed_exited=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Requires --execute; no implicit queue or launch')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'.resource_queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = OUT/'resource_queue.json'
        if path.exists():
            raise RuntimeError('A queue already attempted this recovery; inspect its actual state')
        deadline = time.time()+24*3600
        monotonic_deadline = time.monotonic()+24*3600
        save(path, dict(pid=os.getpid(), started_unix=time.time(), wait_deadline_unix=deadline,
             max_service_attempts=MAX_ATTEMPTS, memory=.47, reserve_mib=3072, stable_seconds=60,
             expected_gpu=EXPECTED_GPU, scientific_method_unchanged=True,
             model_requests_at_queue_start=0, judge_requests_at_queue_start=0))
        attempts = 1
        archive_failed_start(attempts)
        stable = {}
        stable_wall = {}
        while time.monotonic() < monotonic_deadline and attempts < MAX_ATTEMPTS:
            devices = snapshot()
            now = time.time()
            monotonic_now = time.monotonic()
            eligible = []
            for item in devices:
                gpu = item['gpu']
                if item['feasible']:
                    stable.setdefault(gpu, monotonic_now)
                    stable_wall.setdefault(gpu, now)
                    if monotonic_now-stable[gpu] >= 60:
                        eligible.append(item)
                else:
                    stable.pop(gpu, None)
                    stable_wall.pop(gpu, None)
            save(OUT/'resource_queue_state.json', dict(status='waiting_for_safe_memory', unix=now,
                 attempts_so_far=attempts, devices=devices, stable_since=stable_wall,
                 wait_deadline_unix=deadline, minimum_unchanged_memory_fraction=.47))
            if not eligible:
                time.sleep(10)
                continue
            # Prefer the previously registered GPU when equally available,
            # otherwise use another identical GPU with exactly the same model.
            eligible.sort(key=lambda item: (item['gpu'] != 2, item['gpu']))
            gpu = eligible[0]['gpu']
            env = dict(os.environ, T053_PHYSICAL_GPU=str(gpu))
            log = ART/'logs/resource_relaunch.log'; log.parent.mkdir(parents=True, exist_ok=True)
            attempts += 1
            with log.open('ab', buffering=0) as stream:
                child = subprocess.Popen([PYTHON, 'scripts/t053_workflow.py', '--execute'], cwd=ROOT,
                     env=env, stdout=stream, stderr=stream, start_new_session=True)
            save(OUT/'resource_queue_state.json', dict(status='study_running', unix=time.time(),
                 attempts_so_far=attempts, selected_gpu=gpu, supervisor_pid=child.pid,
                 scientific_configuration_unchanged=True))
            try:
                result = child.wait()
            except BaseException as exc:
                save(OUT/'resource_queue_stopped.json', dict(unix=time.time(), attempts=attempts,
                     error_type=type(exc).__name__, error=str(exc), supervisor_pid=child.pid))
                raise
            finally:
                # The workflow settles its owned requests and service in its
                # own handler; allow that bounded cleanup to finish first.
                terminate_owned(child, grace_seconds=240, kill_seconds=20)
            if result == 0:
                save(OUT/'resource_queue_complete.json', dict(unix=time.time(), attempts=attempts, selected_gpu=gpu))
                return
            # archive_failed_start rejects any frozen/started study; scientific
            # failures never silently become fresh seed/model attempts.
            archive_failed_start(attempts)
            stable.clear()
            stable_wall.clear()
        save(OUT/'resource_queue_exhausted.json', dict(unix=time.time(), attempts=attempts,
             reason='finite_wait_or_startup_attempt_limit', model_requests=0))
        raise RuntimeError('Finite resource queue ended without an eligible successful launch')


if __name__ == '__main__':
    install_shutdown_handlers()
    try:
        main()
    except BaseException as exc:
        if isinstance(exc, SystemExit) and exc.code in (None, 0):
            raise
        if not (OUT/'resource_queue_stopped.json').exists():
            save(OUT/'resource_queue_stopped.json', dict(unix=time.time(), error_type=type(exc).__name__, error=str(exc)))
        raise
