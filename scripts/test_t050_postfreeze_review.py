"""Offline pre-request reviewer safety checks, no service/network."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import t050_postfreeze_review as audit


class SafetyTests(unittest.TestCase):
    def test_help_never_runs_review(self):
        with patch.object(audit,'run_review') as review,contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as exc: audit.main(['--help'])
            self.assertEqual(exc.exception.code,0);review.assert_not_called()

    def test_no_actual_freeze_cannot_be_reported_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'out';out.mkdir()
            with patch.object(audit,'OUT',out),patch.object(audit,'check_original_no_requests'):
                with self.assertRaises(FileNotFoundError):audit.run_review()

    def test_failure_receipt_cannot_be_misreported_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            result=Path(directory)/'receipt.json'
            with patch.object(audit,'run_review',side_effect=ValueError('synthetic mismatch')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:audit.main(['--output',str(result)])
            self.assertEqual(exc.exception.code,1)
            self.assertIn('FAIL_IMPLEMENTER_REVIEW',result.read_text())
            self.assertNotIn('PASS_IMPLEMENTER_REVIEW',result.read_text())


if __name__=='__main__':unittest.main()
