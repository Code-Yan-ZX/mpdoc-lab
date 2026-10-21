"""Adopt the disjoint GPU2 shard and join its durable records to T021.

The original worker finishes its active question, then remains parked until all
807 new questions finish. Only this coordinator appends to its restored journal.
"""
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t021_migrate_docmemo as ops
from t021_merge_fresh_shard import merge, read_regular

OUT, SCALE, DEST = ops.OUT, ops.SCALE, ops.DIRECTORY
SOURCE = SCALE / 'fresh_docmemo_shard'


def rows(path):
    raw = read_regular(path)
    complete = raw.rfind(b'\n') + 1
    return [json.loads(line) for line in raw[:complete].splitlines()]


def adopt_worker():
    matches = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        identity = ops.proc(int(entry.name))
        if not identity:
            continue
        command = identity['command']
        if 'src.t021.worker' not in command or '--output-dir' not in command:
            continue
        directory = Path(command[command.index('--output-dir') + 1])
        if not directory.is_absolute():
            directory = Path(f'/proc/{entry.name}/cwd').resolve() / directory
        if directory.resolve() != SOURCE:
            continue
        if command[command.index('--method') + 1] != 'docmemo' or command[command.index('--endpoint') + 1] != 'http://127.0.0.1:8045/v1':
            raise RuntimeError('Unexpected shard command')
        matches.append(dict(pid=int(entry.name), identity=identity))
    if len(matches) != 1:
        raise RuntimeError(f'Expected one live fresh shard, found {len(matches)}')
    return matches[0]


def terminate(worker, group=False):
    if not ops.same_process(worker['pid'], worker['identity']):
        return
    if group:
        if worker['identity']['pgid'] != worker['pid']:
            raise RuntimeError('Refuse to signal an unowned process group')
        send = lambda sig: os.killpg(worker['pid'], sig)
    else:
        send = lambda sig: os.kill(worker['pid'], sig)
    send(signal.SIGTERM)
    deadline = time.monotonic() + 25
    while ops.same_process(worker['pid'], worker['identity']) and time.monotonic() < deadline:
        time.sleep(.25)
    if ops.same_process(worker['pid'], worker['identity']):
        send(signal.SIGKILL)
    deadline = time.monotonic() + 5
    while ops.same_process(worker['pid'], worker['identity']) and time.monotonic() < deadline:
        time.sleep(.1)
    if ops.same_process(worker['pid'], worker['identity']):
        raise RuntimeError('Owned worker failed to stop')


def heartbeat(state):
    elapsed = time.time() - state['activated_unix']
    completed = read_regular(SOURCE / 'results.jsonl').count(b'\n')
    speed = completed * 3600 / elapsed if elapsed >= 300 else None
    ops.save(dict(elapsed_seconds=elapsed, completed_since_cutover=completed,
                  questions_per_hour=speed, observed_unix=time.time(), warmup_included=True,
                  baseline=state['baseline_throughput']['docmemo'],
                  methods={'docmemo': dict(window_seconds=elapsed, completed=completed,
                                          questions_per_hour=speed)}), 'throughput.json')
    ops.refresh_report()


def validate(state, partition):
    expected = {r['sample_id'] for r in rows(OUT / 'cohort.jsonl')}
    future = set(partition['future_ids'])
    for directory, wanted in ((SOURCE, future), (DEST, expected)):
        for name in ('results.jsonl', 'requests.jsonl', 'samples.jsonl'):
            raw = read_regular(directory / name)
            if raw and not raw.endswith(b'\n'):
                raise RuntimeError(f'Incomplete final journal row: {directory / name}')
        results = rows(directory / 'results.jsonl')
        ids = [r['sample_id'] for r in results]
        if len(ids) != len(wanted) or set(ids) != wanted:
            raise RuntimeError(f'Incomplete or duplicate final sample IDs in {directory}')
        requests = rows(directory / 'requests.jsonl')
        starts = [r['request_id'] for r in requests if r['event'] == 'start']
        ends = [r['request_id'] for r in requests if r['event'] == 'end']
        if len(starts) != len(set(starts)) or len(ends) != len(set(ends)) or set(starts) != set(ends):
            raise RuntimeError(f'Unsettled or duplicate final request IDs in {directory}')
        events = rows(directory / 'samples.jsonl')
        begun = {r['sample_id'] for r in events if r['event'] == 'start'}
        ended = {r['sample_id'] for r in events if r['event'] == 'end'}
        if begun != wanted:
            raise RuntimeError(f'Unexpected final sample starts in {directory}')
        allowed_missing = set(state['end_marker_not_emitted_for']) if directory == DEST else set()
        if begun - ended != allowed_missing or ended - begun:
            raise RuntimeError(f'Unexpected unfinished sample markers in {directory}')
    offsets = json.loads((SCALE / 'merge_offsets.json').read_text())
    if offsets['pending']:
        raise RuntimeError('Final merge transaction still pending')
    for name, metadata in offsets['files'].items():
        if metadata['source_offset'] != len(read_regular(SOURCE / name)):
            raise RuntimeError(f'Final merge omitted source bytes: {name}')
    for name in ('results.jsonl', 'requests.jsonl'):
        prefix = state[name + '_prefix']
        if ops.digest(read_regular(DEST / name)[:prefix['bytes']]) != prefix['sha256']:
            raise RuntimeError('Pre-migration journal prefix changed')
    if ops.frozen_drift():
        raise RuntimeError('Frozen method source changed')


def main():
    state = json.loads((SCALE / 'migration.json').read_text())
    partition = json.loads((SCALE / 'remainder_partition.json').read_text())
    if state['state'] != 'waiting_for_sample_boundary' or ops.frozen_drift():
        raise RuntimeError('Unexpected migration or frozen source state')
    if not json.loads((SCALE / 'gpu2_preflight.json').read_text())['passed']:
        raise RuntimeError('GPU2 preflight did not pass')
    original = state['original_worker']
    driver = dict(pid=state['driver_pid'], identity=ops.proc(state['driver_pid']))
    worker = adopt_worker()
    if not driver['identity'] or not ops.same_process(original['pid'], original['identity']):
        raise RuntimeError('Original driver or worker exited before adoption')
    planned = [r['sample_id'] for r in rows(SCALE / 'docmemo_remaining_shard.jsonl')]
    if planned != partition['future_ids'] or len(set(planned)) != partition['future_count']:
        raise RuntimeError('Fresh shard partition differs')
    state.update(replacement_worker=worker, activated_unix=partition['unix'],
                 partition_file=str(SCALE / 'remainder_partition.json'),
                 fresh_shard_dir=str(SOURCE), replacement_started_before_cutover=True,
                 supervisor_pid=os.getpid(), supervisor_identity=ops.proc(os.getpid()),
                 supervisor_script_sha256=ops.digest(Path(__file__).read_bytes()),
                 merge_script_sha256=ops.digest((Path(__file__).parent / 't021_merge_fresh_shard.py').read_bytes()))
    # The prior coordinator is stopped before its cutover and owns no child.
    previous_pid = partition['supervisor_pid']
    previous = ops.proc(previous_pid)
    if previous:
        if 'scripts/t021_migrate_docmemo.py' not in previous['command']:
            raise RuntimeError('Previous supervisor identity changed')
        process_state = Path(f'/proc/{previous_pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        if process_state != 'T':
            raise RuntimeError('Previous supervisor is not safely paused')
        os.kill(previous_pid, signal.SIGKILL)
    ops.save(state)
    ops.append(OUT / 'executed_commands.jsonl', dict(pid=worker['pid'], command=worker['identity']['command'],
               unix=partition['unix'], log_path=str(SCALE / 'fresh_docmemo_shard.log'), operational_migration=True,
               partition=str(SCALE / 'remainder_partition.json')))
    ops.append(OUT / 'executed_commands.jsonl', dict(pid=os.getpid(), command=ops.proc(os.getpid())['command'],
               unix=time.time(), operational_migration=True))
    try:
        while Path(f'/proc/{original["pid"]}/wchan').read_text().strip() != 'wait_for_partner':
            if not ops.same_process(original['pid'], original['identity']) or not ops.same_process(driver['pid'], driver['identity']):
                raise RuntimeError('Original worker or driver exited while draining')
            if not ops.same_process(worker['pid'], worker['identity']):
                if len(rows(SOURCE / 'results.jsonl')) != partition['future_count']:
                    raise RuntimeError('Fresh shard exited before completing its partition')
            heartbeat(state)
            time.sleep(10)
        ops.park(original, state, resume_boundary=True)
        if state['initial_result_count'] + partition['future_count'] != 1091:
            raise RuntimeError('Cutover prefix and fresh shard do not cover exactly1091')
        if {r['sample_id'] for r in rows(DEST / 'results.jsonl')} & set(partition['future_ids']):
            raise RuntimeError('Old and fresh sample partitions overlap')
        state.update(state='migrated_running', merged_original_directory=True)
        ops.save(state)
        while True:
            if not ops.same_process(driver['pid'], driver['identity']) or not ops.same_process(original['pid'], original['identity']):
                raise RuntimeError('Original driver or parked worker exited during merge')
            merge(SOURCE, DEST, SCALE / 'merge_offsets.json')
            heartbeat(state)
            if not ops.same_process(worker['pid'], worker['identity']):
                break
            time.sleep(10)
        merge(SOURCE, DEST, SCALE / 'merge_offsets.json')
        validate(state, partition)
        ops.replica.stop()
        deadline = time.monotonic() + 30
        completion = None
        while time.monotonic() < deadline:
            path = SCALE / 'gpu2_runtime_completion.json'
            completion = json.loads(path.read_text()) if path.exists() else None
            if completion and completion.get('live') is False:
                break
            time.sleep(.25)
        if not completion or completion.get('live') is not False:
            raise RuntimeError('GPU2 release accounting did not settle')
        state.update(state='complete', completed_unix=time.time(), gpu2_released=True,
                     replacement_exit_code=None, replacement_exit_code_reason='adopted process; exact rows and settled requests verified',
                     final_result_count=1091, completion_by_exact_ids_and_settled_requests=True)
        ops.save(state)
        terminate(original, group=True)
        Path(state['fifo_path']).unlink(missing_ok=True)
        ops.refresh_report()
    except BaseException as exc:
        state.update(state='needs_attention', error=repr(exc), error_unix=time.time())
        ops.save(state)
        terminate(worker)
        ops.replica.stop()
        # Preserve all journals and barrier paths for inspection. Replaying an
        # interrupted question or resuming a FIFO writer is never automatic.
        terminate(original, group=True)
        ops.refresh_report()
        raise


if __name__ == '__main__':
    main()
