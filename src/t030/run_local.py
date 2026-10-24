"""Run the frozen local plan sequentially and monitor only our child process."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .core import ART, OUT, ROOT, append, save, sha
from .runtime import verify_freeze


def gpu_status():
    line = subprocess.check_output(['nvidia-smi', '--id=0',
        '--query-gpu=memory.free,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).strip()
    free, used, util = [int(v.strip()) for v in line.split(',')]
    return dict(free_mib=free, used_mib=used, utilization=util)


def main():
    frozen = verify_freeze()
    if json.loads((OUT/'preflight_audit.json').read_text())['status'] != 'PASS':
        raise RuntimeError('Independent preflight must pass')
    if not json.loads((OUT/'smoke.json').read_text())['passed']:
        raise RuntimeError('Base-model smoke must pass')
    plan_path = OUT/'execution_plan.json'
    plan = json.loads(plan_path.read_text())
    names = plan['stage_names']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    logs = OUT/'logs'; logs.mkdir(exist_ok=True)
    state = dict(status='running', plan_sha256=sha(plan_path),
                 launcher_sha256=sha(__file__), pid=os.getpid(), stages=[])
    previous = OUT/'execution_state.json'
    if previous.exists():
        save(OUT/f'execution_state_before_{os.getpid()}.json', json.loads(previous.read_text()))
    save(previous, state)
    for name, arguments in zip(names, plan['commands']):
        verify_freeze()
        # Completed training stages are reusable only under the exact config.
        if name.startswith('train'):
            output = Path(arguments[arguments.index('--output')+1])
            manifest_path = output/'run_manifest.json'
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                cfg = manifest['config']
                expected_steps = int(arguments[arguments.index('--max-steps')+1])
                if (manifest['status'] != 'complete' or manifest['completed_steps'] != expected_steps or
                    cfg['seed'] != 2026102403 or cfg['grad_accum'] != 4 or
                    cfg['rank'] != 8 or cfg['last_n_layers'] != 8 or cfg['lr'] != 1e-4 or
                    manifest['data_sha256'] != sha(cfg['data']) or
                    any(not (sha(r['path']) == r['sha256'] or
                        (Path(r['path']) == OUT/'freeze.json' and
                         frozen.get('training_freeze_archive', {}).get('sha256') == r['sha256'] and
                         sha(ROOT/frozen['training_freeze_archive']['path']) == r['sha256']))
                        for r in manifest['frozen_manifests'])):
                    raise RuntimeError('Existing training artifact failed resume validation: '+name)
                state['stages'].append(dict(name=name, status='reused_complete',
                    manifest_sha256=sha(manifest_path), command=arguments))
                save(previous, state)
                continue
        if gpu_status()['free_mib'] < 30*1024:
            raise RuntimeError('Insufficient GPU0 headroom before loading 9B model')
        command = [plan['python'], '-u', '-B', *arguments]
        stage_env = dict(env)
        if name in ('kernel_smoke', 'extract', 'evaluate', 'synthetic_eval'):
            stage_env['PYTHONPATH'] = str(ART/'fla_overlay')
        with (logs/f'{name}.log').open('a') as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=stage_env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            stage = dict(name=name, command=command, pid=process.pid,
                         started=time.time(), status='running',
                         pythonpath=stage_env.get('PYTHONPATH'))
            state['stages'].append(stage)
            save(OUT/'execution_state.json', state)
            last_log = 0
            try:
                while process.poll() is None:
                    metrics = gpu_status()
                    if time.monotonic()-last_log > 15:
                        append(OUT/'gpu_monitor.jsonl', dict(stage=name, pid=process.pid,
                                                           unix=time.time(), **metrics))
                        last_log = time.monotonic()
                    if metrics['free_mib'] < plan['minimum_free_gib']*1024:
                        raise RuntimeError('Preserve 6 GiB GPU headroom')
                    time.sleep(2)
            except BaseException as exc:
                stage['error'] = str(exc)
                stage['status'] = 'failed'
                state['status'] = 'failed'
                save(previous, state)
                raise
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            stage.update(returncode=process.wait(), finished=time.time())
            stage['status'] = 'complete' if stage['returncode'] == 0 else 'failed'
            save(OUT/'execution_state.json', state)
            if stage['status'] != 'complete':
                state['status'] = 'failed'
                save(OUT/'execution_state.json', state)
                raise RuntimeError(f'{name} failed; inspect {logs/name}')
    state['status'] = 'complete'
    save(OUT/'execution_state.json', state)


if __name__ == '__main__':
    main()
