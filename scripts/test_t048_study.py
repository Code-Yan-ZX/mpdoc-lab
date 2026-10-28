"""CPU-only recovery workflow guards; no model, namespace or real signals."""
from contextlib import redirect_stdout,redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock,patch,call

spec=importlib.util.spec_from_file_location('t048_workflow_under_test',Path(__file__).with_name('t048_study.py'))
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


class Child:
    def __init__(self,pid,values):self.pid=pid;self.values=list(values);self.returncode=None
    def poll(self):
        value=self.values.pop(0) if len(self.values)>1 else self.values[0]
        if value is not None:self.returncode=value
        return value
    def wait(self,timeout):self.returncode=0 if self.returncode is None else self.returncode;return self.returncode


class RecoveryWorkflowTests(unittest.TestCase):
    def fixture(self,directory,*,bad_gate=False,bad_interface=False,bad_final=False):
        root=Path(directory);out=root/'out';out.mkdir();art=root/'art';art.mkdir();(art/'logs').mkdir();ph='synthetic-plan'
        namespace=root/'namespace.json';namespace.write_text('{}')
        plan=dict(deadline_unix=time.time()+300,original_generation_physical_calls=2950,namespace_spec=dict(path=str(namespace)))
        calls=[]
        def workers(plan,split):calls.append(('workers',split))
        def step(plan,args,label):
            calls.append(('step',label))
            if label=='grade_interface':w.save(out/'interface_gate.json',dict(count=11 if bad_gate else 12,settled=True,plan_sha256=ph))
            if label=='audit_interface':w.save(out/'generation_audit_interface.json',dict(passed=not bad_interface,errors=['synthetic raw mismatch'] if bad_interface else [],plan_sha256=ph))
            if label=='audit_final':w.save(out/'generation_audit.json',dict(passed=not bad_final,errors=['synthetic raw mismatch'] if bad_final else [],plan_sha256=ph))
            if label=='analysis_final':w.save(out/'summary.json',dict(status='complete',validation_errors=[]))
        return out,art,plan,ph,calls,workers,step

    def test_cli_help_or_missing_execute_never_enters_workflow(self):
        for args,code in ((['--help'],0),([],2)):
            with self.subTest(args=args),patch.object(w,'execute') as execute,redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:w.main(args)
                self.assertEqual(raised.exception.code,code);execute.assert_not_called()
        with patch.object(w,'execute') as execute:w.main(['--execute'])
        execute.assert_called_once_with()

    def test_duplicate_refuses_before_loading_or_overwriting_existing_abort(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph,*_=self.fixture(directory);old=b'{"preserve":"old abort"}\n';(out/'workflow_abort.json').write_bytes(old);(out/'workflow_started.json').write_text('{}')
            with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',side_effect=AssertionError('No second load')),patch.object(w,'run_workers',side_effect=AssertionError('No second worker')):
                with self.assertRaisesRegex(RuntimeError,'already started'):w.execute()
            self.assertEqual((out/'workflow_abort.json').read_bytes(),old)

    def test_invalid_interface_gate_or_raw_audit_prevents_formal(self):
        for bad_gate,bad_interface in ((True,False),(False,True)):
            with self.subTest(bad_gate=bad_gate,bad_interface=bad_interface),tempfile.TemporaryDirectory() as directory:
                out,art,plan,ph,calls,workers,step=self.fixture(directory,bad_gate=bad_gate,bad_interface=bad_interface)
                with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',return_value=(plan,ph,[])),patch.object(w,'run_workers',side_effect=workers),patch.object(w,'run_step',side_effect=step):
                    with self.assertRaises(RuntimeError):w.execute()
                self.assertNotIn(('workers','formal'),calls)
                abort=json.loads((out/'workflow_abort.json').read_text());self.assertFalse(abort['zero_fill']);self.assertFalse(abort['automatic_retry']);self.assertIsNone(abort['model_service_action'])

    def test_final_raw_audit_failure_prevents_grading_or_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph,calls,workers,step=self.fixture(directory,bad_final=True)
            with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',return_value=(plan,ph,[])),patch.object(w,'run_workers',side_effect=workers),patch.object(w,'run_step',side_effect=step):
                with self.assertRaises(RuntimeError):w.execute()
            self.assertNotIn(('step','grade_formal'),calls);self.assertNotIn(('step','analysis_final'),calls);self.assertFalse((out/'workflow_complete.json').exists())

    def test_success_sequence_audits_before_formal_and_before_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph,calls,workers,step=self.fixture(directory)
            with patch.object(w,'OUT',out),patch.object(w,'ART',art),patch.object(w,'load_frozen',return_value=(plan,ph,[])),patch.object(w,'run_workers',side_effect=workers),patch.object(w,'run_step',side_effect=step):w.execute()
            self.assertEqual(calls,[('workers','interface'),('step','grade_interface'),('step','audit_interface'),('workers','formal'),('step','audit_final'),('step','grade_formal'),('step','analysis_final')])
            complete=json.loads((out/'workflow_complete.json').read_text());self.assertFalse(complete['service_owner']);self.assertFalse(complete['original_run_continuous']);self.assertEqual(complete['logical_results'],332)

    def test_deadline_cleanup_signals_only_newly_owned_client_process_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph,*_=self.fixture(directory);children=[Child(101001,[None]),Child(101002,[None])]
            with patch.object(w,'ART',art),patch.object(w,'verify_host_unchanged') as unchanged,patch.object(w,'build_command',return_value=['synthetic-bwrap']),patch.object(w.subprocess,'Popen',side_effect=children) as start,patch.object(w.os,'killpg') as signal_group,patch.object(w,'require_deadline',side_effect=[None,RuntimeError('deadline')]):
                with self.assertRaisesRegex(RuntimeError,'deadline'):w.run_workers(plan,'formal')
                self.assertEqual(signal_group.call_args_list,[call(101001,w.signal.SIGTERM),call(101002,w.signal.SIGTERM)])
                self.assertEqual(start.call_count,2);self.assertTrue(all(c.kwargs['start_new_session'] is True for c in start.call_args_list));self.assertEqual(unchanged.call_count,2)

    def test_one_failed_client_allows_other_inflight_client_to_settle(self):
        with tempfile.TemporaryDirectory() as directory:
            out,art,plan,ph,*_=self.fixture(directory);children=[Child(101001,[1]),Child(101002,[None,0])]
            with patch.object(w,'ART',art),patch.object(w,'verify_host_unchanged'),patch.object(w,'build_command',return_value=['synthetic-bwrap']),patch.object(w.subprocess,'Popen',side_effect=children) as start,patch.object(w.os,'killpg') as signal_group,patch.object(w.time,'sleep') as sleep:
                with self.assertRaisesRegex(RuntimeError,'worker failed'):w.run_workers(plan,'formal')
                self.assertEqual(start.call_count,2);sleep.assert_called_once_with(1);signal_group.assert_not_called()


if __name__=='__main__':unittest.main()
