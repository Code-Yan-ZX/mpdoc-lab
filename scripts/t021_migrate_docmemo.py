"""Move remaining DocMemo samples to GPU2 at a durable sample boundary.

An atomic FIFO barrier parks the original worker at its next sample-journal
append. Its Popen stays alive for the frozen driver; one replacement worker
then owns the restored regular journal. No in-flight generation is canceled.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.t018.runtime import proc, owned
from src.t021.prepare import read_rows
from src.t021.transport import append, install, record_sample
import t021_replica_runtime as replica

OUT = ROOT/'research/results/T021'
SCALE = OUT/'scaling'
DIRECTORY = OUT/'formal/docmemo'
PY = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
WORKER_PY = '/home/yzx/doct/artifacts/envs/docmemo/bin/python'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(value, name='migration.json'):
    SCALE.mkdir(parents=True, exist_ok=True)
    path = SCALE/name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def frozen_drift():
    frozen = json.loads((OUT/'run_freeze.json').read_text())
    return [p for p,h in frozen['config']['source_sha256'].items()
            if digest((ROOT/p).read_bytes()) != h]


def same_process(pid, identity):
    current = proc(pid)
    return bool(current and all(current.get(k)==identity.get(k) for k in ('start_ticks','pgid','command')))


def original_worker(driver_pid):
    for item in read_rows(OUT/'executed_commands.jsonl'):
        command = item.get('command', [])
        if 'src.t021.worker' in command and '--method' in command:
            if command[command.index('--method')+1] != 'docmemo':
                continue
            if command[command.index('--output-dir')+1] != str(DIRECTORY):
                continue
            identity = proc(item['pid'])
            if identity and int(Path(f'/proc/{item["pid"]}/stat').read_text().rsplit(')',1)[1].split()[1])==driver_pid:
                return dict(pid=item['pid'], identity=identity)
    raise RuntimeError('No original live DocMemo worker owned by current driver')


def preflight():
    import httpx
    deadline = time.time()+480
    with httpx.Client(trust_env=False, timeout=3) as client:
        while True:
            try:
                response = client.get('http://127.0.0.1:8045/v1/models')
                if response.status_code==200:
                    break
            except httpx.HTTPError:
                pass
            if time.time()>deadline:
                raise RuntimeError('Replica did not become ready')
            time.sleep(2)
        payload = dict(model='docmemo-model', messages=[dict(role='user', content='Reply with exactly READY and nothing else.')],
                       chat_template_kwargs=dict(enable_thinking=False), max_tokens=16384)
        tokenizations = []
        for port in (8044,8045):
            response = client.post(f'http://127.0.0.1:{port}/tokenize', json=payload)
            response.raise_for_status()
            tokenizations.append(response.json())
        if tokenizations[0]['tokens'] != tokenizations[1]['tokens']:
            raise RuntimeError('Replica tokenization differs from frozen original')
    install()
    with record_sample('replica_probe','gpu2-ready',SCALE/'preflight_requests') as recorder:
        with httpx.Client(trust_env=False, timeout=120) as client:
            response = client.post('http://127.0.0.1:8045/v1/chat/completions', json=dict(payload, temperature=0))
            response.raise_for_status()
    raw = response.json()['choices'][0]
    if raw['finish_reason']!='stop' or not raw['message'].get('content'):
        raise RuntimeError('Replica response probe failed')
    save(dict(passed=True, identical_tokenization=True, model='docmemo-model', native_thinking=False,
              max_tokens=16384, context=131072, response=raw, **recorder.summary()), 'gpu2_preflight.json')


def baseline_rates(cutoff):
    rates = {}
    for method in ('sd','sdp','docmemo','doclens'):
        ends = [r for r in read_rows(OUT/'formal'/method/'samples.jsonl')
                if r['event']=='end' and cutoff-1800<=r['unix']<=cutoff]
        rates[method] = dict(window_seconds=1800, completed=len(ends), questions_per_hour=2*len(ends))
    return rates


def park(original, state, resume_boundary=False):
    samples = DIRECTORY/'samples.jsonl'
    backup = SCALE/'docmemo_samples_inode_backup'
    temporary_fifo = SCALE/'docmemo_new_fifo'
    parked_fifo = SCALE/'docmemo_parked_fifo'
    if resume_boundary:
        if state['state']!='waiting_for_sample_boundary' or not stat.S_ISFIFO(samples.stat().st_mode) or not backup.is_file() or parked_fifo.exists():
            raise RuntimeError('Existing boundary does not match supervised handoff')
    else:
        if any(p.exists() for p in (backup,temporary_fifo,parked_fifo)) or not stat.S_ISREG(samples.stat().st_mode):
            raise RuntimeError('Unexpected prior migration barrier state')
        os.link(samples, backup)
        os.mkfifo(temporary_fifo, 0o600)
        os.replace(temporary_fifo, samples)
        state.update(state='waiting_for_sample_boundary', barrier_installed_unix=time.time())
        save(state)
    while True:
        if not same_process(original['pid'], original['identity']):
            raise RuntimeError('Original worker exited before reaching its sample boundary')
        wchan = Path(f'/proc/{original["pid"]}/wchan').read_text().strip()
        if wchan=='wait_for_partner':
            break
        time.sleep(.1)
    results = read_rows(DIRECTORY/'results.jsonl')
    requests = read_rows(DIRECTORY/'requests.jsonl')
    events = read_rows(backup) if backup.suffix=='.jsonl' else [json.loads(l) for l in backup.read_text().splitlines()]
    done = {r['sample_id'] for r in results}
    starts = {r['request_id'] for r in requests if r['event']=='start'}
    ends = {r['request_id'] for r in requests if r['event']=='end'}
    begun = {r['sample_id'] for r in events if r['event']=='start'}
    if starts!=ends or begun-done or len(done)!=len(results):
        raise RuntimeError('Parked worker has unresolved requests, unfinished samples or duplicate results')
    body = backup.read_bytes()
    (SCALE/'docmemo_boundary_samples.jsonl').write_bytes(body)
    state['end_marker_not_emitted_for'] = sorted(begun-{r['sample_id'] for r in events if r['event']=='end'})
    state['initial_result_count'] = len(results)
    state['remaining_at_cutover'] = 1091-len(results)
    for name in ('results.jsonl','requests.jsonl'):
        data = (DIRECTORY/name).read_bytes()
        state[name+'_prefix'] = dict(bytes=len(data), sha256=digest(data))
    state['boundary_samples_sha256'] = digest(body)
    # The old open remains blocked on this FIFO inode after rename. Never open
    # its read end: append() would fsync a pipe and fail, rather than resume.
    os.rename(samples, parked_fifo)
    os.replace(backup, samples)
    state.update(state='parked_at_safe_boundary', cutover_unix=time.time(), fifo_path=str(parked_fifo),
                 requests_settled=True, sample_results_durable=True)
    save(state)


def refresh_report():
    helper = ROOT/'scripts/t021_scaling_report.py'
    if helper.exists():
        subprocess.run([PY,str(helper)],cwd=ROOT,stdout=subprocess.DEVNULL,check=False)


def main(resume_boundary=False):
    SCALE.mkdir(parents=True, exist_ok=True)
    if (SCALE/'migration.json').exists() and not resume_boundary:
        raise RuntimeError('Migration already has a state file; inspect before any retry')
    if frozen_drift():
        raise RuntimeError('Frozen source differs')
    driver = json.loads((OUT/'driver.json').read_text())
    driver_identity = proc(driver['pid'])
    original = original_worker(driver['pid'])
    if resume_boundary:
        state=json.loads((SCALE/'migration.json').read_text())
        if state['original_worker']!=original or state['state']!='waiting_for_sample_boundary':
            raise RuntimeError('Supervised boundary handoff identity differs')
        state['supervisor_handoff_unix']=time.time()
        state['supervisor_script_sha256']=digest(Path(__file__).read_bytes())
    else:
        state = dict(state='waiting_for_replica', method='docmemo', original_worker=original,
                 driver_pid=driver['pid'], frozen_run_sha256=digest((OUT/'run_freeze.json').read_bytes()),
                 source_drift=[], gpu1_methods=['sd','sdp','doclens'],gpu2_methods=['docmemo'],
                 before_counts={m:len(read_rows(OUT/'formal'/m/'results.jsonl')) for m in ('sd','sdp','docmemo','doclens')},
                 baseline_throughput=baseline_rates(time.time()), script_sha256=digest(Path(__file__).read_bytes()))
    save(state)
    replacement = None
    parked = False
    try:
        if resume_boundary:
            if not json.loads((SCALE/'gpu2_preflight.json').read_text()).get('passed'):
                raise RuntimeError('Original replica preflight not complete')
        else:
            preflight()
        park(original,state,resume_boundary=resume_boundary)
        parked = True
        command = [WORKER_PY,'-m','src.t021.worker','--method','docmemo',
                   '--samples',str(OUT/'priority1091.jsonl'),'--output-dir',str(DIRECTORY),
                   '--endpoint','http://127.0.0.1:8045/v1']
        env = os.environ.copy()
        for k in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):
            env.pop(k,None)
        env.update(PYTHONPATH=str(ROOT),CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
        with (SCALE/'docmemo_gpu2_worker.log').open('a') as log:
            replacement = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,
                                           stderr=subprocess.STDOUT,start_new_session=True)
        state.update(state='migrated_running',activated_unix=time.time(),
                     replacement_worker=dict(pid=replacement.pid, identity=proc(replacement.pid)),command=command)
        save(state)
        append(OUT/'executed_commands.jsonl',dict(pid=replacement.pid,command=command,unix=time.time(),
                                                log_path=str(SCALE/'docmemo_gpu2_worker.log'),operational_migration=True))
        while replacement.poll() is None:
            if not same_process(driver['pid'],driver_identity) or not same_process(original['pid'],original['identity']):
                raise RuntimeError('Original driver or parked worker exited during migration')
            elapsed = time.time()-state['activated_unix']
            # Progress can race a single append. Count complete newlines here;
            # parse/validate the entire file only after its writer has exited.
            completed = (DIRECTORY/'results.jsonl').read_bytes().count(b'\n')-state['initial_result_count']
            save(dict(elapsed_seconds=elapsed, completed_since_cutover=completed,
                      questions_per_hour=completed*3600/elapsed if elapsed>=300 else None,
                      methods={'docmemo':dict(window_seconds=elapsed,completed=completed,
                          questions_per_hour=completed*3600/elapsed if elapsed>=300 else None)},
                      observed_unix=time.time(),baseline=state['baseline_throughput']['docmemo'], warmup_included=True), 'throughput.json')
            refresh_report()
            time.sleep(20)
        results = read_rows(DIRECTORY/'results.jsonl')
        wanted = {r['sample_id'] for r in read_rows(OUT/'cohort.jsonl')}
        if len(results)!=1091 or {r['sample_id'] for r in results}!=wanted:
            raise RuntimeError('Replacement exited before completing exact1091 identities')
        for name in ('results.jsonl','requests.jsonl'):
            prefix = state[name+'_prefix']
            with (DIRECTORY/name).open('rb') as f:
                if digest(f.read(prefix['bytes']))!=prefix['sha256']:
                    raise RuntimeError('Pre-migration journal prefix changed')
        if frozen_drift():
            raise RuntimeError('Frozen method source drifted during continued run')
        replica.stop()
        deadline=time.time()+30
        while time.time()<deadline:
            completion=read_rows(SCALE/'gpu2_runtime_completion.json')
            if completion and completion.get('live') is False:
                break
            time.sleep(.25)
        if not completion or completion.get('live') is not False:
            raise RuntimeError('GPU2 release accounting did not settle')
        state.update(state='complete', completed_unix=time.time(), gpu2_released=True,
                     replacement_exit_code=replacement.returncode, final_result_count=len(results))
        save(state)
        if same_process(original['pid'],original['identity']):
            os.killpg(original['identity']['pgid'],signal.SIGTERM)
        deadline=time.time()+30
        while same_process(original['pid'],original['identity']) and time.time()<deadline:
            time.sleep(.25)
        if same_process(original['pid'],original['identity']):
            os.killpg(original['identity']['pgid'],signal.SIGKILL)
        Path(state['fifo_path']).unlink(missing_ok=True)
        refresh_report()
    except BaseException as exc:
        state.update(state='needs_attention',error=repr(exc),unix=time.time(),parked=parked)
        save(state)
        if replacement is not None and replacement.poll() is None:
            os.killpg(replacement.pid,signal.SIGTERM)
        replica.stop()
        # No interrupted request is replayed automatically. A parked original
        # must not keep the driver waiting after a failed replacement.
        if parked and same_process(original['pid'],original['identity']):
            os.killpg(original['identity']['pgid'],signal.SIGTERM)
        refresh_report()
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-boundary',action='store_true')
    main(parser.parse_args().resume_boundary)
