"""CPU-only ownership/cleanup checks; never starts vLLM or queries a GPU."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from src.t042_repair import runtime


class RuntimeCleanup(unittest.TestCase):
    def test_orphan_worker_group_is_released_after_leader_exits(self):
        with tempfile.TemporaryDirectory() as folder:
            ready = Path(folder) / 'ready'
            script = ('import subprocess,sys,time,pathlib; '
                      'subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]); '
                      'pathlib.Path(sys.argv[1]).write_text("ready"); time.sleep(30)')
            leader = subprocess.Popen([sys.executable, '-c', script, str(ready)], start_new_session=True)
            identity = runtime.process_identity(leader.pid)
            try:
                until = time.monotonic() + 3
                while not ready.exists() and time.monotonic() < until:
                    time.sleep(.02)
                self.assertTrue(ready.exists())
                self.assertGreaterEqual(len(runtime.group_members(leader.pid)), 2)
                os.kill(leader.pid, signal.SIGTERM)
                leader.wait(timeout=2)
                self.assertTrue(runtime.group_members(leader.pid))
                result = runtime.stop_owned_group(leader, identity, term_seconds=2, kill_seconds=2)
                self.assertEqual(result['remaining_group_members'], [])
                self.assertEqual(runtime.group_members(leader.pid), [])
            finally:
                if runtime.group_members(leader.pid):
                    os.killpg(leader.pid, signal.SIGKILL)
                leader.wait(timeout=2)

    def test_reused_leader_pid_is_never_signalled(self):
        process = MagicMock(pid=987654)
        identity = dict(pid=987654, pgid=987654, session_id=987654, start_ticks='100', state='S')
        with patch.object(runtime, 'process_identity', return_value=dict(identity, start_ticks='200')):
            with patch.object(runtime.os, 'killpg') as kill:
                with self.assertRaisesRegex(RuntimeError, 'PID was reused'):
                    runtime.stop_owned_group(process, identity)
                kill.assert_not_called()

    def test_post_popen_journal_failure_cleans_and_restores_sigterm(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = dict(output_dir=folder, gpu_limit_seconds=3600,
                        deadline_unix=time.time()+3600, gpu_id=0, port=0)
            identity = dict(pid=987654, pgid=987654, session_id=987654, start_ticks='100', state='S')
            process = MagicMock(pid=987654, returncode=-15)
            old = signal.getsignal(signal.SIGTERM)
            original_append = runtime.append
            count = 0

            def first_append_fails(path, row):
                nonlocal count
                count += 1
                if count == 1:
                    raise OSError('synthetic startup journal failure')
                original_append(path, row)

            with patch.object(runtime, 'load_plan', return_value=(plan, 'plan', [{'images': [1]}])), \
                 patch.object(runtime, 'snapshot', return_value=[dict(index=0, total=100, free=10000)]), \
                 patch.object(runtime.subprocess, 'Popen', return_value=process) as launch, \
                 patch.object(runtime, 'process_identity', return_value=identity), \
                 patch.object(runtime, 'append', side_effect=first_append_fails), \
                 patch.object(runtime, 'stop_owned_group', return_value=dict(returncode=-15, remaining_group_members=[])) as stop:
                with self.assertRaisesRegex(OSError, 'startup journal failure'):
                    runtime.serve(Path(folder)/'plan.json')
                stop.assert_called_once_with(process, identity)
                command = launch.call_args.args[0]
                self.assertEqual(command[command.index('--mm-processor-cache-gb') + 1], '0')
                self.assertEqual(command[command.index('--limit-mm-per-prompt') + 1], '{"image": 30}')
            self.assertEqual(signal.getsignal(signal.SIGTERM), old)
            records = runtime.rows(Path(folder)/'gpu_sessions.jsonl')
            self.assertEqual([row['event'] for row in records], ['start', 'end'])
            self.assertTrue(records[-1]['process_released'])

    def test_sigterm_handler_enters_exception_cleanup_path(self):
        with self.assertRaises(SystemExit) as caught:
            runtime.terminate_into_cleanup(signal.SIGTERM, None)
        self.assertEqual(caught.exception.code, 143)


if __name__ == '__main__':
    unittest.main()
