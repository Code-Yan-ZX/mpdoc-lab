"""Offline checks: this test never starts a service or contacts a network."""
import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import t051_serve as s
from src.t051.prepare import frozen_plan


class SafetyTests(unittest.TestCase):
    def test_help_and_no_execute_do_not_start(self):
        for args, expected in [(['--help'],0), ([],2), (['--deadline-unix','123'],2)]:
            with patch.object(s,'serve') as serve, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc: s.main(args)
                self.assertEqual(exc.exception.code,expected); serve.assert_not_called()

    def test_invalid_deadline_rejected_before_any_gpu_action(self):
        for deadline in [time.time()-1,time.time()+100,time.time()+13*3600]:
            with patch.object(s,'verify_weights',side_effect=AssertionError('must not verify')),patch.object(s,'snapshot',side_effect=AssertionError('must not probe')):
                with self.assertRaises(ValueError): s.serve(deadline)

    def test_gpu_margin_and_configuration_difference(self):
        self.assertTrue(s.available('0, 49140, 100, 0\n1, 49140, 100, 0\n2, 49140, 18000, 95\n'))
        self.assertFalse(s.available('0, 49140, 100, 0\n1, 49140, 100, 0\n2, 49140, 19000, 95\n'))
        cmd=s.command()
        self.assertEqual(cmd[cmd.index('--gpu-memory-utilization')+1], '0.54')
        self.assertEqual(cmd[-2:], ['--dtype','bfloat16'])

    def test_memory_threshold_does_not_round_down(self):
        self.assertFalse(s.available('2, 10001, 505, 0\n'))
        self.assertTrue(s.available('2, 10001, 504, 0\n'))

    def test_prior_failed_start_evidence_is_pinned(self):
        self.assertEqual(s.verify_prior_failure(),s.PRIOR_FAILURE_FILES)
        with patch.object(s,'sha',return_value='different'):
            with self.assertRaisesRegex(RuntimeError,'failure evidence changed'):s.verify_prior_failure()

    def test_new_plan_retains_design_and_private_separation(self):
        original={'artifacts':{'public_cases':{'sha256':'A'},'truth_cases':{'sha256':'secret'}},
                  'seed_base':123,'limits':{'generation_http':332,'judge_http':400},'arms':['B','C'],
                  'decoding':{'temperature':.1},'deadline_unix':1}
        plan=frozen_plan(original,{'deadline_unix':10500},1000)
        self.assertEqual(plan['deadline_unix'],10500)
        self.assertEqual(plan['limits'],original['limits']);self.assertEqual(plan['seed_base'],123)
        self.assertEqual(plan['artifacts'],{'public_cases':{'sha256':'A'}})
        self.assertIn('truth_cases',original['artifacts'])
        self.assertEqual(frozen_plan(original,{'deadline_unix':999999},1000)['deadline_unix'],22600)

    def test_workflow_cleanup_requires_current_owner_plan_and_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); ready=root/'ready.json';ready.write_text('{"server":"ours"}')
            out=root/'out';out.mkdir(); plan=out/'plan.json'
            plan.write_text(json.dumps({'shared_server_identity':{'service_ready_sha256':s.sha(ready),'processes':[{'pid':99}]}}))
            plan_sha=s.sha(plan)
            (out/'public_freeze.json').write_text(json.dumps({'plan_sha256':plan_sha}))
            (out/'workflow_started.json').write_text(json.dumps({'plan_sha256':plan_sha,'unix':101}))
            self.assertEqual(s.workflow_state(out,ready,99,100),'running')
            (out/'workflow_complete.json').write_text(json.dumps({'plan_sha256':'foreign','unix':102}))
            self.assertEqual(s.workflow_state(out,ready,99,100),'running')
            self.assertEqual(s.workflow_state(out,ready,98,100),'unstarted')
            (out/'workflow_complete.json').write_text(json.dumps({'plan_sha256':plan_sha,'unix':99}))
            self.assertEqual(s.workflow_state(out,ready,99,100),'running')
            (out/'workflow_abort.json').write_text(json.dumps({'plan_sha256':plan_sha,'unix':102}))
            self.assertEqual(s.workflow_state(out,ready,99,100),'abort')
            (out/'workflow_abort.json').unlink()
            (out/'workflow_complete.json').write_text(json.dumps({'plan_sha256':plan_sha,'unix':102}))
            self.assertEqual(s.workflow_state(out,ready,99,100),'complete')
            ready.write_text('{"server":"other"}')
            self.assertEqual(s.workflow_state(out,ready,99,100),'unstarted')

    def test_idle_and_terminal_cleanup_policy(self):
        self.assertIsNone(s.workflow_stop_reason('unstarted',2699))
        self.assertEqual(s.workflow_stop_reason('unstarted',2700),'workflow_start_idle_timeout')
        self.assertIsNone(s.workflow_stop_reason('running',10000))
        self.assertEqual(s.workflow_stop_reason('complete',1),'workflow_complete')
        self.assertEqual(s.workflow_stop_reason('abort',1),'workflow_abort')

    def test_no_freeze_without_explicit_switch(self):
        from src.t051 import prepare
        with patch.object(prepare,'prepare') as go, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):prepare.main([])
            go.assert_not_called()


if __name__ == '__main__': unittest.main()
