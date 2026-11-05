"""CPU-only failure-injection checks for the new continuation control path."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock,patch

from scripts import t053_continue_full as control
from src.t053_continue import finish
from src.t053 import runtime


class ControllerChecks(unittest.TestCase):
    def test_gpu_wait_reserves_twelve_hours_and_is_bounded(self):
        self.assertEqual(control.gpu_wait_bounds(200000,wall=1000,mono=20),(44200,43220))
        self.assertEqual(control.gpu_wait_bounds(50000,wall=1000,mono=20),(6800,5820))
        self.assertEqual(control.gpu_wait_bounds(2000,wall=1000,mono=20),(-41200,20))

    def test_expired_stage_does_not_spawn(self):
        with patch.object(control.time,'time',return_value=20),patch.object(control,'spawn') as spawn:
            with self.assertRaises(RuntimeError):control.checked(['bad'],'stage.log',10)
            spawn.assert_not_called()

    def test_stage_cleanup_finishes_within_outer_wrapper_grace(self):
        child=Mock();child.wait.return_value=0
        with patch.object(control.time,'time',return_value=20),\
                patch.object(control,'spawn',return_value=child),\
                patch.object(control,'terminate_owned') as terminate:
            control.checked(['mock'],'stage.log',100)
        terminate.assert_called_once_with(child,grace_seconds=15,kill_seconds=5)

    def test_prelaunch_hash_mismatch_refuses_without_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'out';cout=root/'continuation'
            out.mkdir();cout.mkdir()
            (out/'smoke_gate.json').write_text('{}')
            (cout/'smoke_review.json').write_text('{}')
            source=root/'source.py';source.write_text('old')
            manifest={str(source):control.sha(source)}
            review=dict(passed=True,parent_plan_sha256='parent',
                parent_smoke_gate_sha256=control.sha(out/'smoke_gate.json'),
                smoke_review_sha256=control.sha(cout/'smoke_review.json'),source_sha256=manifest,
                approved_dynamic_service_binding=True)
            control.save(cout/'prelaunch_cpu_review.json',review)
            with patch.object(control,'OUT',out),patch.object(control,'COUT',cout):
                self.assertEqual(control.check_prelaunch_review(manifest,'parent')[0],cout/'prelaunch_cpu_review.json')
                source.write_text('changed')
                with self.assertRaises(RuntimeError):control.check_prelaunch_review(manifest,'parent')

    def test_prefix_records_old_bytes_and_append_does_not_rewrite_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'results.jsonl';path.write_bytes(b'{"old":1}\n')
            before=control.protected_prefixes([path])[str(path.resolve())]
            with path.open('ab') as handle:handle.write(b'{"new":2}\n')
            self.assertEqual(path.read_bytes()[:before['bytes']],b'{"old":1}\n')
            self.assertNotEqual(control.sha(path),before['sha256'])

    def test_dead_service_blocks_dispatch_even_with_time_left(self):
        with patch.object(control.time,'time',return_value=10):
            child=Mock();child.poll.return_value=1
            with self.assertRaises(RuntimeError):control.ensure_service_window(child,100)

    def test_new_binding_plan_and_start_release_only_same_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);ready=out/'ready.json';ready.write_text('{}')
            identity=dict(pid=123,proc_start_ticks=55,service_ready_sha256=control.sha(ready))
            control.save(out/'plan.json',dict(parent_plan_sha256='parent',deadline_unix=100,service_identity=identity))
            ph=control.sha(out/'plan.json')
            control.save(out/'workflow_started.json',dict(plan_sha256=ph,unix=20,service_identity=identity))
            self.assertEqual(runtime.workflow_state(out,ready,123,10),'running')
            control.save(out/'generation_complete.json',dict(plan_sha256=ph,unix=21))
            self.assertEqual(runtime.workflow_state(out,ready,123,10),'generation_complete')
            self.assertEqual(runtime.workflow_state(out,ready,124,10),'unstarted')


class FinishChecks(unittest.TestCase):
    def test_old_stop_marker_is_ignored_and_current_stop_is_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'old';cout=root/'new';out.mkdir();cout.mkdir()
            control.save(out/'supervisor_stopped.json',dict(parent_plan_sha256='p',unix=100))
            with patch.object(finish,'COUT',cout):
                self.assertFalse(finish.stopped_for_current_continuation('p',50))
                control.save(cout/'stopped.json',dict(parent_plan_sha256='foreign',unix=100))
                self.assertFalse(finish.stopped_for_current_continuation('p',50))
                control.save(cout/'stopped.json',dict(parent_plan_sha256='p',unix=20))
                self.assertFalse(finish.stopped_for_current_continuation('p',50))
                control.save(cout/'stopped.json',dict(parent_plan_sha256='p',unix=100))
                self.assertTrue(finish.stopped_for_current_continuation('p',50))

    def test_note_is_appended_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'research/reports/T053_report.md'
            path.parent.mkdir(parents=True);path.write_text('original report\n')
            with patch.object(finish,'ROOT',root):
                finish.append_protocol_note('parent',{'continuation_sha256':'continued'})
                first=path.read_text()
                finish.append_protocol_note('parent',{'continuation_sha256':'continued'})
            self.assertEqual(path.read_text(),first)
            self.assertEqual(first.count(finish.REPORT_MARKER),1)
            self.assertIn('false',first)


if __name__=='__main__':unittest.main()
