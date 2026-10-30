"""CPU-only T050 workflow safety checks. No client, service or frozen IO."""
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

MODULE_PATH=Path(__file__).with_name('t050_study.py')
spec=importlib.util.spec_from_file_location('t047_workflow_under_test',MODULE_PATH)
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


class WorkflowSafetyTests(unittest.TestCase):
    def scope(self,directory):
        out=Path(directory)/'out';out.mkdir();art=Path(directory)/'art';art.mkdir()
        return out,art,dict(deadline_unix=time.time()+300),'synthetic-plan-hash'

    def mock_steps(self,out,ph,*,failure=None,gate=None,interface=None,final=None):
        calls=[]
        def run(plan,module,split):
            calls.append((module,split))
            if failure==(module,split):raise subprocess.CalledProcessError(1,[module,split])
            if (module,split)==('src.t050.grade','interface'):
                w.save(out/'interface_gate.json',gate if gate is not None else dict(count=12,settled=True,plan_sha256=ph))
            if (module,split)==('src.t050.analysis','interface'):
                w.save(out/'summary_interface.json',interface if interface is not None else dict(status='interface_complete_no_effects',validation_errors=[],plan_sha256=ph,new_request_accounting=dict(complete=True)))
            if (module,split)==('src.t050.analysis','all'):
                w.save(out/'summary.json',final if final is not None else dict(status='complete',validation_errors=[],plan_sha256=ph))
        return calls,run

    def test_help_and_missing_execute_never_enter_workflow(self):
        for args,code in ((['--help'],0),([],2)):
            with self.subTest(args=args),patch.object(w,'execute') as execute,redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:w.main(args)
                self.assertEqual(raised.exception.code,code);execute.assert_not_called()

    def test_explicit_execute_dispatches_once(self):
        with patch.object(w,'execute') as execute:w.main(['--execute'])
        execute.assert_called_once_with()

    def test_duplicate_never_loads_plan_writes_abort_or_changes_status(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph=self.scope(directory)
            originals={'workflow_started.json':b'{"preserve":"started"}\n','workflow_abort.json':b'{"preserve":"old-abort"}\n','workflow_complete.json':b'{"preserve":"complete"}\n'}
            for name,data in originals.items():(out/name).write_bytes(data)
            with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',side_effect=AssertionError('Duplicate must not load')),patch.object(w,'run_step',side_effect=AssertionError('Duplicate must not launch')):
                with self.assertRaisesRegex(RuntimeError,'already started'):w.execute()
            self.assertEqual({name:(out/name).read_bytes() for name in originals},originals)

    def test_concurrent_lock_refusal_does_not_create_status(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph=self.scope(directory)
            with (out/'.workflow.lock').open('a') as held:
                fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'run_step') as run,patch.object(w,'load_frozen') as load:
                    with self.assertRaises(BlockingIOError):w.execute()
                    run.assert_not_called();load.assert_not_called()
            self.assertFalse(list(out.glob('workflow_*.json')))

    def test_grade_failure_never_launches_formal(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph=self.scope(directory);calls,run=self.mock_steps(out,ph,failure=('src.t050.grade','interface'))
            with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',return_value=(plan,ph,[])),patch.object(w,'run_step',side_effect=run):
                with self.assertRaises(subprocess.CalledProcessError):w.execute()
            self.assertNotIn(('src.t050.runner','formal'),calls)
            abort=json.loads((out/'workflow_abort.json').read_text());self.assertFalse(abort['zero_fill']);self.assertFalse(abort['automatic_retry']);self.assertIsNone(abort['model_service_action'])

    def test_invalid_gate_never_launches_formal(self):
        for gate in (dict(count=11,settled=True,plan_sha256='synthetic-plan-hash'),dict(count=12,settled=False,plan_sha256='synthetic-plan-hash'),dict(count=12,settled=True,plan_sha256='different')):
            with self.subTest(gate=gate),tempfile.TemporaryDirectory() as directory:
                out,art,plan,ph=self.scope(directory);calls,run=self.mock_steps(out,ph,gate=gate)
                with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',return_value=(plan,ph,[])),patch.object(w,'run_step',side_effect=run):
                    with self.assertRaises(RuntimeError):w.execute()
                self.assertNotIn(('src.t050.runner','formal'),calls)

    def test_failed_interface_audit_or_incomplete_ledger_never_launches_formal(self):
        audits=[dict(status='invalid_progress_only',validation_errors=['raw mismatch'],new_request_accounting=dict(complete=False)),
                dict(status='interface_complete_no_effects',validation_errors=['raw mismatch'],new_request_accounting=dict(complete=True)),
                dict(status='interface_complete_no_effects',validation_errors=[],new_request_accounting=dict(complete=False))]
        for interface in audits:
            with self.subTest(interface=interface),tempfile.TemporaryDirectory() as directory:
                out,art,plan,ph=self.scope(directory);interface=dict(interface,plan_sha256=ph);calls,run=self.mock_steps(out,ph,interface=interface)
                with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',return_value=(plan,ph,[])),patch.object(w,'run_step',side_effect=run):
                    with self.assertRaises(RuntimeError):w.execute()
                self.assertNotIn(('src.t050.runner','formal'),calls)

    def test_success_sequence_checks_interface_before_formal_and_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph=self.scope(directory);calls,run=self.mock_steps(out,ph)
            with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',return_value=(plan,ph,[])),patch.object(w,'run_step',side_effect=run):w.execute()
            self.assertEqual(calls,[('src.t050.runner','interface'),('src.t050.grade','interface'),('src.t050.analysis','interface'),('src.t050.runner','formal'),('src.t050.grade','formal'),('src.t050.analysis','all')])
            complete=json.loads((out/'workflow_complete.json').read_text());self.assertEqual(complete['logical_results'],332);self.assertFalse(complete['service_owner']);self.assertFalse((out/'workflow_abort.json').exists())

    def test_subprocess_timeout_is_bounded_and_expiry_sends_no_process(self):
        with tempfile.TemporaryDirectory() as directory:
            art=Path(directory);deadline=time.time()+30
            with patch.object(w,'ART',art),patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as run:
                w.run_step(dict(deadline_unix=deadline),'src.t050.runner','interface')
                self.assertEqual(run.call_args.args[0],[w.PYTHON,'-u','-m','src.t050.runner','--split','interface'])
                self.assertGreater(run.call_args.kwargs['timeout'],0);self.assertLessEqual(run.call_args.kwargs['timeout'],30)
                run.reset_mock()
                with self.assertRaises(RuntimeError):w.run_step(dict(deadline_unix=time.time()-1),'src.t050.runner','formal')
                run.assert_not_called()


if __name__=='__main__':unittest.main()
