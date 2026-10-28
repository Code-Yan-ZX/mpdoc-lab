"""Offline-only tests: FakeHost cannot send signals or create systemd units."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location('t045_lease', Path(__file__).with_name('t045_server_lease.py'))
lease = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lease)


class FakeHost:
    def __init__(self, identities):
        self.identities = copy.deepcopy(identities)
        self.clock = 1000.0
        self.mono = 500.0
        self.actions = []
        self.fail_timer = False
        self.timer_active = True
        self.watcher_ready = True
        self.fail_after_stop = False
        self.early_resume = None

    def now(self): return self.clock
    def monotonic(self): return self.mono
    def sleep(self, seconds):
        self.clock += seconds
        self.mono += seconds
    def identity(self, pid):
        if pid not in self.identities:
            raise ProcessLookupError(pid)
        return copy.deepcopy(self.identities[pid])
    def command(self, command, **kwargs):
        self.actions.append(('command', command))
        if any(x.endswith('-rescue') for x in command) and self.fail_timer:
            raise RuntimeError('simulated timer arming failure')
        return 'simulated systemd success'
    def user_manager(self):
        return {'Linger':'no','ControlGroup':'/user.slice/user-1017.slice/user@1017.service'}
    def spawn_watch(self, command, log_path):
        self.actions.append(('spawn_watch',command))
        receipt = Path(command[command.index('--receipt')+1])
        watcher=dict(self.identities[os.getpid()],pid=987654321,ppid=os.getpid(),pgid=987654321,
                     sid=987654321,starttime_ticks=987654321,cmdline=command)
        self.identities[watcher['pid']]=watcher
        if self.watcher_ready:
            lease.atomic_json(receipt.with_name('watcher_ready.json'), {'identity':watcher})
        if self.early_resume:
            lease.resume(receipt,self,self.early_resume)
        return watcher['pid']
    def unit(self, name):
        self.actions.append(('unit', name))
        return {'ActiveState':'active' if self.timer_active else 'inactive',
                'SubState':'waiting' if name.endswith('.timer') else 'running'}
    def signal_exact(self, expected, signum, *, strict_parent=False):
        actual = self.identity(expected['pid'])
        if not lease.same_process(actual, expected, strict_parent=strict_parent):
            raise RuntimeError('simulated identity rejection')
        self.actions.append(('signal', expected['pid'], int(signum)))
        if signum == signal.SIGKILL:
            del self.identities[expected['pid']]
        else:
            self.identities[expected['pid']]['state'] = 'T' if signum == signal.SIGSTOP else 'S'
        if signum == signal.SIGSTOP and self.fail_after_stop:
            raise RuntimeError('simulated crash after successful STOP')
        return actual


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.art = self.root/'art'
        self.out = self.root/'out'
        self.art.mkdir(); self.out.mkdir()
        self.plan = dict(deadline_unix=5000, max_generation_requests=9000,
            max_calls_per_sample=64,max_llm_calls=64,enable_thinking=False,
            endpoint='http://127.0.0.1:8045/v1',model='Qwen3.5-9B',
            model_path='/fixed/model',max_steps=16,max_output_tokens=16384)
        (self.out/'plan.json').write_text(json.dumps(self.plan))
        (self.out/'freeze.json').write_text(json.dumps({'plan_sha256':lease.digest(self.out/'plan.json')}))
        server_command = ['fixed-python','-m','vllm','--model','/fixed/model']
        (self.art/'server.json').write_text(json.dumps(dict(pid=lease.SERVER_PID,
            pgid=lease.SERVER_PID,command=server_command,started_unix=2000-12*3600)))
        base = dict(boot_id=lease.BOOT_ID,euid=os.geteuid(),state='S',exe='/usr/bin/python3.10',cwd=str(self.root),
                    ppid=123,pgid=456,sid=456,cgroup='0::/user.slice/user-1017.slice/session-719.scope')
        owner = dict(base,pid=lease.OWNER_PID,starttime_ticks=lease.OWNER_START,
                     cmdline=['python3','-u','scripts/t045_serve.py'])
        server = dict(base,pid=lease.SERVER_PID,starttime_ticks=lease.SERVER_START,
                      ppid=lease.OWNER_PID,pgid=lease.SERVER_PID,sid=lease.SERVER_PID,cmdline=server_command)
        actor = dict(base,pid=os.getpid(),starttime_ticks=999,
                     cmdline=['python3',str(Path(lease.__file__).resolve()),'activate','--execute',
                              '--lease-deadline-unix','3000'])
        self.host = FakeHost({lease.OWNER_PID:owner,lease.SERVER_PID:server,os.getpid():actor})

    def tearDown(self): self.temp.cleanup()
    def preview(self, deadline=3000):
        return lease.build_preview(deadline,self.host,art=self.art,out=self.out,root=self.root)
    def signals(self): return [x for x in self.host.actions if x[0]=='signal']
    def activate(self):
        state=lease.activate(self.preview(),self.host)
        return state,Path(state['receipt_path'])
    def fast_watch(self,receipt):
        original_sleep=self.host.sleep
        with mock.patch.object(self.host,'sleep',side_effect=lambda _:original_sleep(1940)):
            return lease.watch(receipt,self.host)
    def reasons(self,receipt):
        return [json.loads(line).get('reason') for line in receipt.with_name('events.jsonl').read_text().splitlines()]

    def test_preview_is_read_only(self):
        before = sorted(str(x) for x in self.root.rglob('*'))
        state = self.preview()
        self.assertEqual(state['phase'],'preview')
        self.assertEqual(before,sorted(str(x) for x in self.root.rglob('*')))
        self.assertEqual(self.host.actions,[])

    def test_frozen_deadline_and_original_deadline_bounds(self):
        for invalid in (1999,5001,float('inf'),float('nan')):
            with self.assertRaises(RuntimeError): self.preview(invalid)
        self.host.clock=1971
        with self.assertRaises(RuntimeError): self.preview()

    def test_prior_plan_hash_is_enforced(self):
        self.plan['max_generation_requests']=9001
        (self.out/'plan.json').write_text(json.dumps(self.plan))
        with self.assertRaises(RuntimeError): self.preview()

    def test_wrong_boot_start_ppid_or_command_refused_before_any_action(self):
        for key,value in [('boot_id','other-boot'),('starttime_ticks',0),('ppid',0),('cmdline',['different'])]:
            with self.subTest(key=key):
                original=copy.deepcopy(self.host.identities[lease.SERVER_PID])
                self.host.identities[lease.SERVER_PID][key]=value
                with self.assertRaises(RuntimeError): self.preview()
                self.host.identities[lease.SERVER_PID]=original
        self.assertEqual(self.host.actions,[])

    def test_timer_arm_failure_cannot_stop(self):
        self.host.fail_timer=True
        with self.assertRaises(RuntimeError): self.activate()
        self.assertNotIn(signal.SIGSTOP,[x[2] for x in self.signals()])

    def test_unconfirmed_timer_cannot_stop(self):
        self.host.timer_active=False
        with self.assertRaises(RuntimeError): self.activate()
        self.assertNotIn(signal.SIGSTOP,[x[2] for x in self.signals()])

    def test_unready_watcher_cannot_stop(self):
        self.host.watcher_ready=False
        with self.assertRaises(RuntimeError): self.activate()
        self.assertNotIn(signal.SIGSTOP,[x[2] for x in self.signals()])

    def test_arm_timer_then_watch_then_only_stop_original_owner(self):
        state,receipt=self.activate()
        self.assertEqual(state['phase'],'paused')
        self.assertEqual(self.signals(),[('signal',lease.OWNER_PID,int(signal.SIGSTOP))])
        commands=[x[1] for x in self.host.actions if x[0]=='command']
        self.assertTrue(any(x.endswith('-rescue') for x in commands[0]))
        sequence=[x[0] for x in self.host.actions]
        self.assertLess(sequence.index('command'),sequence.index('spawn_watch'))
        self.assertLess(sequence.index('spawn_watch'),sequence.index('signal'))
        self.assertEqual(state['confirmed_paused_identity']['state'],'T')
        self.assertLessEqual(state['requested_lease_deadline_unix'],self.plan['deadline_unix'])
        self.assertEqual(state['scientific_constraints']['max_generation_requests'],9000)

    def test_resume_and_activate_are_idempotent(self):
        preview=self.preview()
        state=lease.activate(preview,self.host)
        receipt=Path(state['receipt_path'])
        self.assertEqual(lease.activate(preview,self.host)['phase'],'paused')
        lease.resume(receipt,self.host,'test-finish')
        lease.resume(receipt,self.host,'timer-later')
        self.assertEqual(self.signals(),[('signal',lease.OWNER_PID,int(signal.SIGSTOP)),
                                         ('signal',lease.OWNER_PID,int(signal.SIGCONT))])

    def test_recovery_winning_race_prevents_any_later_stop(self):
        self.host.early_resume='simulated-deadline-race'
        state,_=self.activate()
        self.assertEqual(state['phase'],'resumed')
        self.assertNotIn(signal.SIGSTOP,[x[2] for x in self.signals()])

    def test_crash_after_signal_recovers_original_owner(self):
        self.host.fail_after_stop=True
        with self.assertRaises(RuntimeError): self.activate()
        self.assertEqual([x[2] for x in self.signals()],[signal.SIGSTOP,signal.SIGCONT])

    def test_pid_reuse_never_resumes_replacement(self):
        _,receipt=self.activate()
        self.host.identities[lease.OWNER_PID]['starttime_ticks']+=1
        state=lease.resume(receipt,self.host,'test-reuse')
        self.assertEqual(state['phase'],'identity_mismatch')
        self.assertNotIn(signal.SIGCONT,[x[2] for x in self.signals()])

    def test_reparented_same_process_can_be_resumed(self):
        _,receipt=self.activate()
        self.host.identities[lease.OWNER_PID]['ppid']=1
        state=lease.resume(receipt,self.host,'parent-shell-ended')
        self.assertEqual(state['phase'],'resumed')
        self.assertEqual(self.signals()[-1][2],signal.SIGCONT)

    def test_missing_owner_is_recorded_without_signal(self):
        _,receipt=self.activate()
        del self.host.identities[lease.OWNER_PID]
        state=lease.resume(receipt,self.host,'owner-ended')
        self.assertEqual(state['phase'],'owner_missing')
        self.assertNotIn(signal.SIGCONT,[x[2] for x in self.signals()])

    def test_stop_marker_watcher_recovers(self):
        _,receipt=self.activate()
        (self.art/'STOP_SERVER').touch()
        state=lease.watch(receipt,self.host)
        self.assertEqual(state['release_reason'],'STOP_SERVER')
        self.assertEqual(self.signals()[-1][2],signal.SIGCONT)

    def test_finite_deadline_and_backward_clock_recovery(self):
        state,receipt=self.activate()
        self.host.clock=900  # wall time jumped backward
        self.host.mono=state['rescue_monotonic_deadline']+1
        result=lease.watch(receipt,self.host)
        self.assertEqual(result['release_reason'],'finite_lease_deadline')
        original_owner_wall_timeout = self.host.now()-state['original_server_started_unix'] > 12*3600
        self.assertFalse(original_owner_wall_timeout)
        # Mirror the original supervisor's actual release predicate, rather
        # than treating SIGCONT alone as a successful finite release.
        self.assertTrue(original_owner_wall_timeout or (self.art/'STOP_SERVER').exists())

    def test_lost_timer_watcher_recovers(self):
        _,receipt=self.activate()
        self.host.timer_active=False
        self.assertEqual(self.fast_watch(receipt)['release_reason'],'finite_lease_deadline')
        self.assertIn('safety_timer_no_longer_armed',self.reasons(receipt))

    def test_crashed_activator_recovered_without_waiting_deadline(self):
        state,receipt=self.activate()
        state['phase']='stopping'
        lease.atomic_json(receipt,state)
        self.host.identities[os.getpid()]['starttime_ticks']+=1
        self.assertEqual(self.fast_watch(receipt)['release_reason'],'finite_lease_deadline')
        self.assertIn('activator_disappeared',self.reasons(receipt))

    def test_recovery_signal_survives_journal_write_failure(self):
        _,receipt=self.activate()
        with mock.patch.object(lease,'event',side_effect=OSError('simulated full disk')):
            with self.assertRaises(OSError): lease.resume(receipt,self.host,'disk-full')
        self.assertEqual(self.signals()[-1][2],signal.SIGCONT)

    def test_real_host_wrapper_uses_pidfd_only_and_closes_it(self):
        expected=self.host.identity(lease.OWNER_PID)
        host=lease.Host()
        with mock.patch.object(lease.os,'pidfd_open',return_value=42) as opened, \
             mock.patch.object(lease.os,'close') as closed, \
             mock.patch.object(lease.signal,'pidfd_send_signal') as sent, \
             mock.patch.object(host,'identity',return_value=expected):
            host.signal_exact(expected,signal.SIGSTOP,strict_parent=True)
        opened.assert_called_once_with(lease.OWNER_PID)
        sent.assert_called_once_with(42,signal.SIGSTOP)
        closed.assert_called_once_with(42)

    def test_real_host_wrapper_rejects_reused_pid_after_open(self):
        expected=self.host.identity(lease.OWNER_PID)
        replacement=dict(expected,starttime_ticks=0)
        host=lease.Host()
        with mock.patch.object(lease.os,'pidfd_open',return_value=42), \
             mock.patch.object(lease.os,'close') as closed, \
             mock.patch.object(lease.signal,'pidfd_send_signal') as sent, \
             mock.patch.object(host,'identity',return_value=replacement):
            with self.assertRaises(RuntimeError): host.signal_exact(expected,signal.SIGCONT)
        sent.assert_not_called()
        closed.assert_called_once_with(42)

    def test_different_common_scope_refused_before_any_action(self):
        self.host.identities[os.getpid()]['cgroup']='0::/other.scope'
        with self.assertRaises(RuntimeError): self.preview()
        self.assertEqual(self.host.actions,[])

    def test_manager_unknown_precondition_cannot_stop(self):
        with mock.patch.object(self.host,'user_manager',return_value={'Linger':'unknown'}):
            with self.assertRaises(RuntimeError): self.activate()
        self.assertNotIn(signal.SIGSTOP,[x[2] for x in self.signals()])

    def test_watcher_in_other_scope_cannot_stop(self):
        original=self.host.spawn_watch
        def wrong_scope(command,path):
            pid=original(command,path)
            self.host.identities[pid]['cgroup']='0::/other.scope'
            return pid
        with mock.patch.object(self.host,'spawn_watch',side_effect=wrong_scope):
            with self.assertRaises(RuntimeError): self.activate()
        self.assertNotIn(signal.SIGSTOP,[x[2] for x in self.signals()])

    def test_lost_user_manager_watcher_immediately_recovers(self):
        _,receipt=self.activate()
        self.host.clock=900
        with mock.patch.object(self.host,'unit',side_effect=RuntimeError('manager unavailable')):
            result=self.fast_watch(receipt)
        self.assertEqual(result['release_reason'],'finite_lease_deadline')
        self.assertIn('safety_timer_or_manager_check_failed',self.reasons(receipt))
        self.assertTrue((self.art/'STOP_SERVER').exists())
        self.assertEqual([x[2] for x in self.signals()].count(signal.SIGCONT),2)

    def test_resume_during_manager_read_cannot_be_overwritten(self):
        preview=self.preview()
        def manager_read():
            lease.resume(Path(preview['receipt_path']),self.host,'early-explicit-recovery')
            return {'Linger':'no','ControlGroup':'/user.slice/user-1017.slice/user@1017.service'}
        with mock.patch.object(self.host,'user_manager',side_effect=manager_read):
            state=lease.activate(preview,self.host)
        self.assertEqual(state['phase'],'resumed')
        self.assertNotIn(signal.SIGSTOP,[x[2] for x in self.signals()])

    def test_stalled_activation_lock_is_bounded_and_only_helper_revoked(self):
        state,receipt=self.activate()
        fake_helper_pid=987654322
        helper=dict(state['activator'],pid=fake_helper_pid)
        self.host.identities[fake_helper_pid]=helper
        state['activator']=helper
        lease.atomic_json(receipt,state)
        started=self.host.monotonic()
        with lease.lock(receipt.with_name('state.lock')):
            result=lease.resume(receipt,self.host,'independent_safety_timer')
        self.assertLess(self.host.monotonic()-started,3.2)
        self.assertEqual(result['phase'],'resumed')
        self.assertEqual(self.signals()[-2:],[('signal',fake_helper_pid,int(signal.SIGKILL)),
                                            ('signal',lease.OWNER_PID,int(signal.SIGCONT))])
        self.assertTrue((self.art/'STOP_SERVER').exists())

    def test_stalled_lock_cannot_kill_owner_or_server_as_helper(self):
        original,receipt=self.activate()
        for pid in (lease.OWNER_PID,lease.SERVER_PID):
            with self.subTest(pid=pid):
                state=copy.deepcopy(original)
                state['activator']=dict(state['activator'],pid=pid)
                lease.atomic_json(receipt,state)
                with lease.lock(receipt.with_name('state.lock')):
                    with self.assertRaises(RuntimeError): lease.resume(receipt,self.host,'finite_lease_deadline')
                self.assertNotIn(signal.SIGKILL,[x[2] for x in self.signals()])

    def test_timer_after_early_undo_still_enforces_finite_cleanup(self):
        state,receipt=self.activate()
        lease.resume(receipt,self.host,'operator_requested_recovery')
        self.assertFalse((self.art/'STOP_SERVER').exists())
        self.host.clock=900
        lease.resume(receipt,self.host,'independent_safety_timer')
        self.assertTrue((self.art/'STOP_SERVER').exists())

    def test_actual_server_session_group_required_for_original_cleanup(self):
        for key in ('pgid','sid'):
            self.host.identities[lease.SERVER_PID][key]=456
            with self.assertRaises(RuntimeError): self.preview()
            self.host.identities[lease.SERVER_PID][key]=lease.SERVER_PID

    def test_real_host_waits_for_killed_helper_exit(self):
        expected=self.host.identity(os.getpid())
        host=lease.Host()
        poller=mock.Mock()
        poller.poll.return_value=[(42,lease.select.POLLIN)]
        with mock.patch.object(lease.os,'pidfd_open',return_value=42), \
             mock.patch.object(lease.os,'close') as closed, \
             mock.patch.object(lease.signal,'pidfd_send_signal') as sent, \
             mock.patch.object(lease.select,'poll',return_value=poller), \
             mock.patch.object(host,'identity',return_value=expected):
            host.signal_exact(expected,signal.SIGKILL)
        sent.assert_called_once_with(42,signal.SIGKILL)
        poller.poll.assert_called_once_with(3000)
        closed.assert_called_once_with(42)

    def test_real_host_rejects_kill_without_confirmed_exit(self):
        expected=self.host.identity(os.getpid())
        host=lease.Host()
        poller=mock.Mock()
        poller.poll.return_value=[]
        with mock.patch.object(lease.os,'pidfd_open',return_value=42), \
             mock.patch.object(lease.os,'close'), \
             mock.patch.object(lease.signal,'pidfd_send_signal'), \
             mock.patch.object(lease.select,'poll',return_value=poller), \
             mock.patch.object(host,'identity',return_value=expected):
            with self.assertRaises(RuntimeError): host.signal_exact(expected,signal.SIGKILL)

    def test_unconfirmed_activator_exit_never_allows_late_stop_race(self):
        state,receipt=self.activate()
        helper=dict(state['activator'],pid=987654322)
        self.host.identities[helper['pid']]=helper
        state['activator']=helper
        lease.atomic_json(receipt,state)
        original=self.host.signal_exact
        def stuck(identity,signum,**kwargs):
            if signum==signal.SIGKILL:
                raise RuntimeError('simulated kernel-stuck helper; no confirmed exit')
            return original(identity,signum,**kwargs)
        with mock.patch.object(self.host,'signal_exact',side_effect=stuck):
            with lease.lock(receipt.with_name('state.lock')):
                with self.assertRaises(RuntimeError): lease.resume(receipt,self.host,'finite_lease_deadline')
        self.assertNotIn(signal.SIGCONT,[x[2] for x in self.signals()])

    def test_canceled_before_pause_never_forces_later_deadline_cleanup(self):
        self.host.early_resume='operator_requested_recovery'
        state,receipt=self.activate()
        self.assertFalse(state['ever_paused'])
        result=lease.resume(receipt,self.host,'independent_safety_timer')
        self.assertFalse(result.get('cleanup_requested'))
        self.assertFalse((self.art/'STOP_SERVER').exists())
        self.assertNotIn(signal.SIGTERM,[x[2] for x in self.signals()])

    def test_marker_write_failure_still_continues_then_uses_original_handler(self):
        _,receipt=self.activate()
        with mock.patch.object(Path,'touch',side_effect=OSError('simulated read-only filesystem')):
            state=lease.resume(receipt,self.host,'independent_safety_timer')
        self.assertEqual(self.signals()[-2:],[('signal',lease.OWNER_PID,int(signal.SIGCONT)),
                                            ('signal',lease.OWNER_PID,int(signal.SIGTERM))])
        self.assertEqual(state['cleanup_request_method'],'owner_sigterm_fallback')
        self.assertTrue(state['cleanup_requested'])
        self.assertFalse(state['server_release_confirmed'])
        self.assertIn('read-only',state['stop_marker_error'])

    def test_early_undo_never_uses_cleanup_fallback(self):
        _,receipt=self.activate()
        with mock.patch.object(Path,'touch',side_effect=OSError('simulated full disk')) as touched:
            state=lease.resume(receipt,self.host,'safety_timer_or_manager_check_failed')
        touched.assert_not_called()
        self.assertFalse(state['cleanup_requested'])
        self.assertNotIn(signal.SIGTERM,[x[2] for x in self.signals()])

    def test_study_abort_or_complete_requests_original_cleanup(self):
        state,receipt=self.activate()
        for reason in ('workflow_abort','workflow_complete'):
            lease.atomic_json(receipt,state)
            result=lease.resume(receipt,self.host,reason)
            self.assertTrue(result['cleanup_requested'])
            self.assertEqual(result['cleanup_request_method'],'stop_marker')

    def test_original_server_exit_ends_watcher_and_unpauses_owner(self):
        _,receipt=self.activate()
        del self.host.identities[lease.SERVER_PID]
        result=lease.watch(receipt,self.host)
        self.assertEqual(result['release_reason'],'original_server_exited')
        self.assertEqual(self.signals()[-1],('signal',lease.OWNER_PID,int(signal.SIGCONT)))
        self.assertFalse(result['cleanup_requested'])


if __name__=='__main__':
    unittest.main()
