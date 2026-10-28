"""Optional, finite T045 server insurance; preview is read-only.

This is infrastructure, outside the frozen generation implementation. It does
not restart the server or change any scientific budget. Activation explicitly
deviates from the original server owner's 12-hour release limit, preserving its
normal cleanup by resuming that same owner. Never activate without a deliberate
operator decision. Tests use a fake host and send no signals/install no units.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
ART = Path('/home/yzx/doct/artifacts/T045')
OUT = ROOT / 'research/results/T045'
OWNER_PID, SERVER_PID = 595219, 595227
OWNER_START, SERVER_START = 320516748, 320516759
BOOT_ID = 'c5004ef7-6159-4045-a8ed-0fd646de8fb0'
IMMUTABLE_IDENTITY = ('pid', 'boot_id', 'starttime_ticks', 'euid', 'cmdline', 'exe')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def process_identity(pid):
    base = Path('/proc') / str(pid)
    # comm can contain spaces and ')'; the final ')' ends this field.
    tail = base.joinpath('stat').read_text().rsplit(')', 1)[1].split()
    uid_line = next(x for x in base.joinpath('status').read_text().splitlines()
                    if x.startswith('Uid:'))
    return dict(pid=pid, ppid=int(tail[1]), pgid=int(tail[2]), sid=int(tail[3]),
                state=tail[0], starttime_ticks=int(tail[19]),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                euid=int(uid_line.split()[2]),
                cmdline=[x.decode() for x in base.joinpath('cmdline').read_bytes().split(b'\0') if x],
                exe=str(base.joinpath('exe').resolve()), cwd=str(base.joinpath('cwd').resolve()),
                cgroup=base.joinpath('cgroup').read_text().strip())


def same_process(actual, expected, *, strict_parent=False):
    fields = IMMUTABLE_IDENTITY + (('ppid', 'pgid', 'sid', 'cwd', 'cgroup') if strict_parent else ())
    return all(actual.get(k) == expected.get(k) for k in fields)


class Host:
    now = staticmethod(time.time)
    monotonic = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)
    identity = staticmethod(process_identity)

    def command(self, args, *, timeout=20):
        completed = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
        if completed.returncode:
            raise RuntimeError(f'{args[0]} failed ({completed.returncode}): {completed.stderr[-2000:]}')
        return completed.stdout

    def signal_exact(self, identity, signum, *, strict_parent=False):
        """pidfd prevents PID reuse between validation and signal delivery."""
        if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
            raise RuntimeError('Linux pidfd signaling is required; no PID-only fallback')
        fd = os.pidfd_open(identity['pid'])
        try:
            actual = self.identity(identity['pid'])
            if not same_process(actual, identity, strict_parent=strict_parent):
                raise RuntimeError('Process identity changed; refusing signal')
            signal.pidfd_send_signal(fd, signum)
            if signum == signal.SIGKILL:
                # Do not equate a queued signal with exit: wait until even an
                # already-entered syscall can no longer perform a late STOP.
                poller = select.poll()
                poller.register(fd, select.POLLIN)
                if not poller.poll(3000):
                    raise RuntimeError('Activation helper has not exited after SIGKILL; recovery must retry')
            return actual
        finally:
            os.close(fd)

    def unit(self, name):
        text = self.command(['systemctl', '--user', 'show', name,
                             '--property=ActiveState,SubState,LoadState,Result'], timeout=3)
        return dict(line.split('=', 1) for line in text.splitlines() if '=' in line)

    def spawn_watch(self, command, log_path):
        # A detached session in the SAME cgroup as the original owner/server,
        # independent of the user systemd manager that owns the rescue timer.
        with Path(log_path).open('ab', buffering=0) as log:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True)
        return process.pid

    def user_manager(self):
        manager = self.command(['systemctl', '--user', 'show', '--property=ControlGroup'])
        user = self.command(['loginctl', 'show-user', str(os.geteuid()), '--property=Linger'])
        return dict(line.split('=', 1) for line in (manager+'\n'+user).splitlines() if '=' in line)


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temp.unlink(missing_ok=True)


class LockTimeout(RuntimeError):
    pass


@contextmanager
def lock(path, *, host=None, timeout=None):
    with Path(path).open('a') as stream:
        if timeout is None:
            fcntl.flock(stream, fcntl.LOCK_EX)
        else:
            deadline = host.monotonic()+timeout
            while True:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if host.monotonic() >= deadline:
                        raise LockTimeout('Timed out acquiring lease state lock')
                    host.sleep(.05)
        yield


def event(receipt_path, host, action, **detail):
    row = dict(unix=host.now(), utc=utc(host.now()), actor_pid=os.getpid(), action=action, **detail)
    line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n').encode()
    fd = os.open(Path(receipt_path).with_name('events.jsonl'), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def recovery_event(receipt, host, action, **detail):
    try:
        event(receipt, host, action, **detail)
    except OSError as exc:
        print(f'Recovery journal unavailable ({action}): {exc}', file=sys.stderr, flush=True)


def is_activate_helper(identity, state):
    command = identity['cmdline']
    return (identity['pid'] not in {state['owner']['pid'], state['server']['pid']}
        and len(command) >= 4 and command[2] == 'activate' and '--execute' in command[3:]
        and str((Path(identity['cwd']) / command[1]).resolve()) == state['source_path']
        and identity['cgroup'] == state['required_shared_cgroup'])


@contextmanager
def recovery_lock(receipt, host):
    """Bounded recovery, including a stopped/hung activation helper.

After the timeout, permanently revoke only our verified activation helper via
    pidfd SIGKILL and confirm its exit before bypassing its lock. A helper
already gone/replaced cannot perform a late SIGSTOP either. Other recovery
callbacks may still race, but their only process action is idempotent SIGCONT.
"""
    acquired = lock(receipt.with_name('state.lock'), host=host, timeout=3)
    try:
        acquired.__enter__()
    except LockTimeout:
        state = json.loads(receipt.read_text())
        expected = state['activator']
        if not is_activate_helper(expected, state) or expected['pid'] == os.getpid():
            raise RuntimeError('Cannot revoke an unverified or current activation process')
        try:
            current = host.identity(expected['pid'])
        except (FileNotFoundError, ProcessLookupError):
            current = None
        if current is not None and same_process(current, expected):
            if not is_activate_helper(current, state):
                raise RuntimeError('Activation helper no longer has its verified command/scope')
            recovery_event(receipt, host, 'SIGKILL_stalled_lease_activator_intent', identity=current)
            host.signal_exact(expected, signal.SIGKILL)
            recovery_event(receipt, host, 'SIGKILL_stalled_lease_activator_sent', pid=expected['pid'])
        else:
            recovery_event(receipt, host, 'original_activator_already_gone_no_signal', observed=current)
        recovery_event(receipt, host, 'bounded_recovery_bypassing_lock_after_activator_revocation')
        yield
    else:
        try:
            yield
        finally:
            acquired.__exit__(None, None, None)


def marker_reason(state):
    for label, path in state['terminal_markers'].items():
        if Path(path).exists():
            return label
    return None


def build_preview(deadline, host, *, art=ART, out=OUT, root=ROOT):
    plan_path, freeze_path = out / 'plan.json', out / 'freeze.json'
    plan = json.loads(plan_path.read_text())
    frozen = json.loads(freeze_path.read_text())
    plan_hash = digest(plan_path)
    if plan_hash != frozen['plan_sha256']:
        raise RuntimeError('Plan is not the pre-frozen plan')
    server = json.loads((art / 'server.json').read_text())
    if server['pid'] != SERVER_PID or server['pgid'] != SERVER_PID:
        raise RuntimeError('Unexpected server PID; this lease is only for the original current server')
    owner_id, server_id = host.identity(OWNER_PID), host.identity(SERVER_PID)
    activator_id = host.identity(os.getpid())
    if (owner_id['starttime_ticks'] != OWNER_START or server_id['starttime_ticks'] != SERVER_START
            or owner_id['boot_id'] != BOOT_ID or server_id['boot_id'] != BOOT_ID):
        raise RuntimeError('Boot/process generation differs from the reviewed server')
    if owner_id['euid'] != os.geteuid() or server_id['euid'] != os.geteuid():
        raise RuntimeError('Both processes must belong to the current effective user')
    if owner_id['cmdline'] != ['python3', '-u', 'scripts/t045_serve.py'] or owner_id['cwd'] != str(root):
        raise RuntimeError('Unexpected owner command or working directory')
    if (server_id['ppid'] != OWNER_PID or server_id['cmdline'] != server['command']
            or server_id['pgid'] != SERVER_PID or server_id['sid'] != SERVER_PID):
        raise RuntimeError('Server is not the recorded child with the recorded exact command')
    if not owner_id['cgroup'] == server_id['cgroup'] == activator_id['cgroup']:
        raise RuntimeError('Activator, original owner and server must share the same cgroup lifecycle')
    if not owner_id['cgroup'].startswith('0::/user.slice/') or not owner_id['cgroup'].endswith('.scope'):
        raise RuntimeError('Expected the reviewed common login-session scope')
    if owner_id['state'] in {'T', 't', 'Z', 'X'} or server_id['state'] in {'T', 't', 'Z', 'X'}:
        raise RuntimeError('Owner and server must both be live and running before initial activation')
    original_expiry = server['started_unix'] + 12 * 3600
    if not math.isfinite(deadline) or not original_expiry < deadline <= plan['deadline_unix']:
        raise RuntimeError('Lease deadline must extend 12h and must not exceed the frozen scientific deadline')
    # Safety callback fires a minute before the declared maximum, with a second
    # monotonic trigger to handle backward wall-clock adjustments.
    if host.now() >= original_expiry - 30 or deadline - host.now() < 180:
        raise RuntimeError('Too late to safely arm this lease before the original release deadline')
    for key, expected in [('max_generation_requests', 9000), ('max_calls_per_sample', 64),
                          ('max_llm_calls', 64), ('enable_thinking', False),
                          ('endpoint', 'http://127.0.0.1:8045/v1'), ('model', 'Qwen3.5-9B')]:
        if plan.get(key) != expected:
            raise RuntimeError(f'Unexpected frozen scientific constraint: {key}')
    lease_id = f't045-lease-{BOOT_ID[:8]}-{OWNER_START}'
    state = dict(version=1, phase='preview', lease_id=lease_id, owner=owner_id, server=server_id,
        reviewed_owner_pid=OWNER_PID, reviewed_server_pid=SERVER_PID, plan_path=str(plan_path),
        plan_sha256=plan_hash, freeze_path=str(freeze_path), freeze_sha256=digest(freeze_path),
        source_path=str(Path(__file__).resolve()), source_sha256=digest(__file__),
        server_record_path=str(art/'server.json'), server_record_sha256=digest(art/'server.json'),
        original_server_started_unix=server['started_unix'], original_12h_expiry_unix=original_expiry,
        requested_lease_deadline_unix=deadline, requested_lease_deadline_utc=utc(deadline),
        rescue_deadline_unix=deadline-60, frozen_scientific_deadline_unix=plan['deadline_unix'],
        scientific_constraints={k: plan[k] for k in ('max_generation_requests', 'max_calls_per_sample',
            'max_llm_calls', 'max_steps', 'max_output_tokens', 'enable_thinking', 'endpoint', 'model_path')},
        terminal_markers=dict(STOP_SERVER=str(art/'STOP_SERVER'),
            workflow_complete=str(out/'workflow_complete.json'), workflow_abort=str(out/'workflow_abort.json')),
        timer_unit=lease_id+'-rescue.timer', watcher_mode='detached_session_in_original_server_cgroup',
        required_shared_cgroup=owner_id['cgroup'],
        receipt_path=str(art/'server_lease'/lease_id/'receipt.json'),
        created_unix=host.now(), created_utc=utc(host.now()),
        deviation=('Infrastructure-only finite extension of the originally implemented 12-hour server lifetime. '
            'Suspend only the verified original supervisor after a user timer and a detached same-scope watcher are armed. '
            'Keep the existing server PID, endpoint, weights, samples, generation code, prompts and scientific '
            '36-hour/9000-global/64-per-sample request limits unchanged. Resume that same supervisor on '
            'STOP_SERVER, workflow completion/abort, recovery failure, or the finite lease deadline; it retains '
            'its original SIGTERM then 40-second SIGKILL cleanup. This does not silently replace the 12-hour limit.'),
        fault_boundary=('The watcher runs outside the user-manager cgroup and immediately restores the owner if '
            'the user timer/manager stops working. Linger need not be enabled and is never changed. '
            'The detached watcher, owner and server must share the original session scope: termination of the '
            'entire common scope also terminates the server. This does not guarantee uninterrupted generation '
            'after host failure, an unkillable kernel-stuck activation process, common-scope termination, '
            'or simultaneous loss of both recovery mechanisms.'))
    if marker_reason(state):
        raise RuntimeError('A terminal marker already exists; no lease should be activated')
    return state


def run_recorded(receipt, host, command):
    event(receipt, host, 'systemd_command_intent', command=command)
    result = host.command(command)
    event(receipt, host, 'systemd_command_ok', command=command, stdout=result[-4000:])
    return result


def active_timer(state, host):
    info = host.unit(state['timer_unit'])
    return info.get('ActiveState') == 'active' and info.get('SubState') == 'waiting'


def resume(receipt, host, reason):
    """Always prefer undoing our pause; never signal the server or a PID group."""
    receipt = Path(receipt)
    with recovery_lock(receipt, host):
        state = json.loads(receipt.read_text())
        deadline_recovery = reason in {'finite_lease_deadline','independent_safety_timer'}
        if state['phase'] in {'owner_missing', 'identity_mismatch'}:
            return state
        try:
            current = host.identity(state['owner']['pid'])
        except (FileNotFoundError, ProcessLookupError):
            state.update(phase='owner_missing', release_reason=reason, finished_unix=host.now())
            atomic_json(receipt, state)
            event(receipt, host, 'owner_missing_no_signal', reason=reason)
            return state
        if not same_process(current, state['owner']):
            state.update(phase='identity_mismatch', release_reason=reason, finished_unix=host.now())
            atomic_json(receipt, state)
            event(receipt, host, 'identity_mismatch_no_signal', reason=reason, observed=current)
            return state
        # A crash can occur after the STOP syscall but before its receipt.
        # Observing our stopped original owner in that transition recovers the
        # fact. Cancellation while still arming never grants a future cleanup.
        if state['phase']=='stopping' and current['state'] in {'T','t'}:
            state['ever_paused'] = True
        ever_paused = bool(state.get('ever_paused'))
        finish_service = ((deadline_recovery and ever_paused)
                          or reason in {'STOP_SERVER','workflow_complete','workflow_abort'})
        finite_cleanup_due = deadline_recovery and ever_paused and not state.get('cleanup_requested')
        if state['phase']=='resumed' and not (finite_cleanup_due or finish_service):
            return state
        if state['phase']=='resumed' and state.get('cleanup_requested'):
            return state
        marker_error = None
        if finish_service:
            # The original owner uses wall time. The existing stop marker also
            # forces its normal cleanup after a backward wall-clock jump.
            marker = Path(state['terminal_markers']['STOP_SERVER'])
            try:
                marker.touch(exist_ok=True)
                state['deadline_stop_marker_created_unix'] = host.now()
                recovery_event(receipt, host, 'cleanup_STOP_SERVER_created', path=str(marker), reason=reason)
            except OSError as exc:
                marker_error = str(exc)
                state['stop_marker_error'] = marker_error
                recovery_event(receipt, host, 'cleanup_STOP_SERVER_failed', path=str(marker), error=marker_error)
        recovery_event(receipt, host, 'SIGCONT_intent', reason=reason, observed=current,
                       parent_changed=current['ppid'] != state['owner']['ppid'])
        # PPID can legitimately change if the launching shell exits. Immutable
        # identity plus pidfd still identifies precisely our original owner.
        observed = host.signal_exact(state['owner'], signal.SIGCONT)
        if marker_error is not None:
            # Explicitly authorized only when this path must finish service:
            # trigger the ORIGINAL supervisor's existing stop() handler. Never
            # signal the model process/group directly from this helper.
            recovery_event(receipt, host, 'SIGTERM_original_owner_cleanup_fallback_intent', reason=reason)
            host.signal_exact(state['owner'], signal.SIGTERM)
            recovery_event(receipt, host, 'SIGTERM_original_owner_cleanup_fallback_sent', reason=reason)
        state.update(phase='resumed', release_reason=reason, resumed_unix=host.now(),
                     resumed_utc=utc(host.now()), resume_observed_identity=observed,
                     cleanup_requested=finish_service,
                     cleanup_request_method=('owner_sigterm_fallback' if marker_error else 'stop_marker') if finish_service else None,
                     server_release_confirmed=False)
        atomic_json(receipt, state)
        event(receipt, host, 'SIGCONT_sent_original_owner_cleanup_retained', reason=reason,
              owner_pid=state['owner']['pid'])
        return state


def activate(preview, host):
    receipt = Path(preview['receipt_path'])
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with lock(receipt.with_name('activation.lock')):
        if receipt.exists():
            # One finite lease only. Reruns never change its deadline or re-STOP.
            return json.loads(receipt.read_text())
        state = dict(preview, phase='arming', activator=host.identity(os.getpid()),
                     activation_started_unix=host.now(), ever_paused=False)
        if not is_activate_helper(state['activator'], state):
            raise RuntimeError('Activation must run in its own explicitly invoked lease helper process')
        state['rescue_monotonic_deadline'] = host.monotonic() + state['rescue_deadline_unix'] - host.now()
        atomic_json(receipt, state)
        event(receipt, host, 'DEVIATION_activation_started', deviation=state['deviation'],
              original_12h_expiry_unix=state['original_12h_expiry_unix'],
              lease_deadline_unix=state['requested_lease_deadline_unix'], identities={k:state[k] for k in ('owner','server')})
        try:
            manager = host.user_manager()
            manager_cgroup = manager.get('ControlGroup', '')
            if (not manager_cgroup or manager.get('Linger') not in {'yes','no'}
                    or state['required_shared_cgroup'].removeprefix('0::') == manager_cgroup):
                raise RuntimeError('Cannot verify independent user-manager and server cgroups')
            with lock(receipt.with_name('state.lock'), host=host, timeout=3):
                state = json.loads(receipt.read_text())
                if state['phase'] != 'arming':
                    return state
                state['user_manager_at_activation'] = manager
                atomic_json(receipt, state)
            event(receipt, host, 'recovery_cgroup_conditions_verified',
                  shared_scope=state['required_shared_cgroup'], user_manager=manager)
            callback = [sys.executable, state['source_path'], 'resume', '--execute',
                        '--receipt', str(receipt), '--reason', 'independent_safety_timer']
            calendar = datetime.fromtimestamp(state['rescue_deadline_unix'], timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
            delay = max(1, math.floor(state['rescue_deadline_unix']-host.now()))
            run_recorded(receipt, host, ['systemd-run', '--user', '--unit='+state['timer_unit'].removesuffix('.timer'),
                '--on-calendar='+calendar, '--on-active='+str(delay)+'s',
                '--timer-property=AccuracySec=1s', '--timer-property=RandomizedDelaySec=0',
                '--property=Type=oneshot', '--property=TimeoutStartSec=120s',
                '--property=Restart=on-failure', '--property=RestartSec=2s', *callback])
            if not active_timer(state, host):
                raise RuntimeError('Independent safety timer is not armed; owner must not be stopped')
            event(receipt, host, 'independent_safety_timer_verified_armed', unit=state['timer_unit'])
            watcher_command = [sys.executable, state['source_path'], 'watch', '--execute', '--receipt', str(receipt)]
            event(receipt, host, 'independent_watcher_spawn_intent', command=watcher_command,
                  same_scope=state['required_shared_cgroup'], start_new_session=True)
            watcher_pid = host.spawn_watch(watcher_command, receipt.with_name('watcher.log'))
            wait_until = host.monotonic()+15
            ready = receipt.with_name('watcher_ready.json')
            while not ready.exists() and host.monotonic()<wait_until:
                host.sleep(.1)
            if not ready.exists():
                raise RuntimeError('Independent watcher did not become ready; owner must not be stopped')
            watcher = host.identity(watcher_pid)
            ready_identity = json.loads(ready.read_text())['identity']
            if (not same_process(watcher, ready_identity, strict_parent=True)
                    or watcher['cgroup'] != state['required_shared_cgroup']
                    or watcher['sid'] != watcher_pid or watcher['pgid'] != watcher_pid
                    or watcher['ppid'] != os.getpid() or watcher['cmdline'] != watcher_command
                    or watcher['euid'] != state['owner']['euid'] or watcher['state'] in {'Z','X','T','t'}):
                raise RuntimeError('Detached watcher identity, session or common scope was not verified')
            event(receipt, host, 'independent_watcher_verified_ready', identity=watcher)
            if not active_timer(state, host):
                raise RuntimeError('Safety timer ceased waiting before suspension')
            if digest(state['plan_path']) != state['plan_sha256']:
                raise RuntimeError('Frozen plan changed; refusing suspension')
            for key in ('owner','server'):
                if not same_process(host.identity(state[key]['pid']), state[key], strict_parent=True):
                    raise RuntimeError(key+' identity changed before suspension')
            if not same_process(host.identity(watcher_pid), watcher, strict_parent=True):
                raise RuntimeError('Watcher identity changed before suspension')
            # Only this short transition shares the recovery lock: a recovery
            # which wins the race marks resumed, preventing any later SIGSTOP.
            with lock(receipt.with_name('state.lock'), host=host, timeout=3):
                state = json.loads(receipt.read_text())
                if state['phase'] != 'arming':
                    return state
                if marker_reason(state) or host.now() >= state['original_12h_expiry_unix']-10:
                    raise RuntimeError('Terminal marker or original deadline reached before suspension')
                if host.now() >= state['rescue_deadline_unix']-30:
                    raise RuntimeError('Insufficient safety interval remains')
                state['watcher_identity'] = watcher
                state.update(phase='stopping', stop_intent_unix=host.now())
                atomic_json(receipt, state)
                event(receipt, host, 'SIGSTOP_intent', owner=state['owner'], timer=state['timer_unit'], watcher=watcher)
                observed = host.signal_exact(state['owner'], signal.SIGSTOP, strict_parent=True)
                check_until = host.monotonic()+2
                while host.identity(state['owner']['pid'])['state'] not in {'T','t'} and host.monotonic()<check_until:
                    host.sleep(.02)
                paused_identity = host.identity(state['owner']['pid'])
                if paused_identity['state'] not in {'T','t'}:
                    raise RuntimeError('Owner did not enter stopped state; recovering')
                state.update(phase='paused', ever_paused=True, paused_unix=host.now(), stop_observed_identity=observed,
                             confirmed_paused_identity=paused_identity)
                atomic_json(receipt, state)
                event(receipt, host, 'SIGSTOP_sent_only_original_owner', owner_pid=state['owner']['pid'])
            return state
        except BaseException as exc:
            # Even if activation dies after STOP but before its final record,
            # the already independent watcher and timer can recover it.
            try:
                event(receipt, host, 'activation_failed', error_type=type(exc).__name__, error=str(exc))
            finally:
                resume(receipt, host, 'activation_failed')
            raise


def watch(receipt, host):
    receipt = Path(receipt)
    state = json.loads(receipt.read_text())
    atomic_json(receipt.with_name('watcher_ready.json'), dict(unix=host.now(), identity=host.identity(os.getpid())))
    event(receipt, host, 'independent_watcher_ready')
    while True:
        state = json.loads(receipt.read_text())
        if state['phase'] in {'owner_missing','identity_mismatch'} or state.get('cleanup_requested'):
            return state
        try:
            current_server = host.identity(state['server']['pid'])
        except (FileNotFoundError, ProcessLookupError):
            current_server = None
        if (current_server is None or not same_process(current_server,state['server'])
                or current_server['state'] in {'Z','X'}):
            recovery_event(receipt,host,'original_server_exit_observed',observed=current_server)
            return resume(receipt,host,'original_server_exited')
        if state['phase']=='resumed':
            if not state.get('ever_paused'):
                return state
            # A lost user manager cannot be the reason to also lose this
            # independent monotonic deadline. Early undo retains this watcher
            # until original-owner exit, a terminal marker or finite cleanup.
            state = resume(receipt, host, 'monitoring_original_owner_after_early_undo')
            if state['phase'] in {'owner_missing','identity_mismatch'}:
                return state
        reason = marker_reason(state)
        if host.now() >= state['rescue_deadline_unix'] or host.monotonic() >= state['rescue_monotonic_deadline']:
            reason = reason or 'finite_lease_deadline'
        if state['phase'] in {'arming','stopping'}:
            try:
                alive = same_process(host.identity(state['activator']['pid']), state['activator'])
            except (FileNotFoundError, ProcessLookupError):
                alive = False
            if not alive:
                reason = reason or 'activator_disappeared'
        if state['phase'] != 'resumed':
            try:
                # Failure to talk to the manager is also failure of this check.
                # One-second polling with a three-second command timeout.
                if not active_timer(state, host):
                    reason = reason or 'safety_timer_no_longer_armed'
            except Exception:
                reason = reason or 'safety_timer_or_manager_check_failed'
        if reason:
            result = resume(receipt, host, reason)
            if result.get('cleanup_requested') or result['phase'] in {'owner_missing','identity_mismatch'}:
                return result
        host.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preview','activate','resume','watch'])
    parser.add_argument('--lease-deadline-unix', type=float)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--reason', default='operator_requested_recovery')
    parser.add_argument('--execute', action='store_true', help='Required for any mutation, signal or systemd unit creation')
    args = parser.parse_args()
    host = Host()
    if args.action in {'preview','activate'}:
        if args.lease_deadline_unix is None:
            parser.error('--lease-deadline-unix is required; no implicit extension')
        if args.action == 'activate' and not args.execute:
            parser.error('activate requires explicit --execute')
        existing = ART/'server_lease'/f't045-lease-{BOOT_ID[:8]}-{OWNER_START}'/'receipt.json'
        if args.action == 'activate' and existing.exists():
            result = json.loads(existing.read_text())
            if result['requested_lease_deadline_unix'] != args.lease_deadline_unix:
                parser.error('Existing lease deadline is immutable; refusing a second or longer lease')
        else:
            result = build_preview(args.lease_deadline_unix, host)
            if args.action == 'activate':
                result = activate(result, host)
    else:
        if not args.execute or args.receipt is None:
            parser.error('resume/watch require --execute and --receipt')
        if args.action == 'resume':
            result = resume(args.receipt, host, args.reason)
        else:
            def watcher_signal(signum, frame):
                raise RuntimeError(f'watcher received signal {signum}')
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(signum, watcher_signal)
            try:
                result = watch(args.receipt, host)
            except BaseException:
                resume(args.receipt, host, 'watcher_exit_or_exception')
                raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
