"""Small end-to-end analysis fixtures: fixed denominator and unknown handling.

Everything, including generated reports, lives in a temporary root. No model,
judge, frozen plan or existing experiment result is read or changed.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import analyze as a
from .common import append, digest, rows


class AnalysisTests(unittest.TestCase):
    def fixture(self, treatment, control, *, unresolved=None, missing=None,
                generation_unknown=None, known_failures=None, extra_smoke=False,
                omit_unresolved=None, tamper=None):
        """Scores may deliberately be inconsistent to exercise exclusion guards."""
        unresolved = set(unresolved or [])
        missing = set(missing or [])
        generation_unknown = set(generation_unknown or [])
        known_failures = set(known_failures or [])
        omit_unresolved = set(omit_unresolved or [])
        self.assertEqual(len(treatment), len(control))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out = root/'research/results/test'
            out.mkdir(parents=True)
            (root/'research/reports').mkdir(parents=True)
            public = root/'public.jsonl'
            truth = root/'truth.jsonl'
            for index in range(len(treatment)):
                sample = 's'+str(index)
                public_case=dict(sample_id=sample, split='formal', question_group='numeric',
                                    pdf_sha256='unique-pdf-'+str(index))
                append(public,public_case)
                append(truth, dict(sample_id=sample, input=dict(answer='reference', evidence_pages=[1])))
                for arm, values in [('treatment',treatment),('control',control)]:
                    key = (index,arm)
                    known = key not in generation_unknown
                    failed = key in known_failures
                    result=dict(sample_id=sample, arm=arm, split='formal',
                        plan_sha256='fixture-plan',case_sha256=digest(public_case),pdf_sha256=public_case['pdf_sha256'],
                        known_execution_failure=failed, outcome_known=known,
                        execution_status='failed' if failed or not known else 'success',
                        mechanism={'activated':arm=='treatment'}, logical_calls=[])
                    append(out/'results.jsonl',result)
                    if key not in missing:
                        label=dict(sample_id=sample, arm=arm, split='formal',
                            plan_sha256='fixture-plan',generation_sha256=digest(result),pdf_sha256=public_case['pdf_sha256'],
                            score=values[index], unresolved_judge=key in unresolved)
                        if key in omit_unresolved:label.pop('unresolved_judge')
                        append(out/'judgments.jsonl',label)
            if extra_smoke:
                smoke_case=dict(sample_id='interface',split='smoke',question_group='general',pdf_sha256='smoke-pdf')
                append(public,smoke_case)
                for arm in ['treatment','control']:
                    smoke_result=dict(sample_id='interface',arm=arm,split='smoke',plan_sha256='fixture-plan',
                        case_sha256=digest(smoke_case),pdf_sha256='smoke-pdf',outcome_known=True)
                    append(out/'results.jsonl',smoke_result)
                    append(out/'judgments.jsonl',dict(sample_id='interface',arm=arm,split='smoke',
                        plan_sha256='fixture-plan',generation_sha256=digest(smoke_result),pdf_sha256='smoke-pdf',
                        score=1,unresolved_judge=False))
            # One explicit unknown and one unfinished physical request must both
            # remain visible, with neither interpreted as a failed answer.
            append(out/'generation_requests.jsonl', {'event':'start','request_id':1})
            append(out/'generation_requests.jsonl', {'event':'end','request_id':1,'outcome':'unknown'})
            append(out/'generation_requests.jsonl', {'event':'start','request_id':2})
            if tamper is not None:tamper(out)
            plan = dict(public_cases_path=str(public),truth_path=str(truth),
                arms=['treatment','control'],pairs=[('treatment','control')],seed=61061)
            with patch.object(a,'ROOT',root),patch.object(a,'OUT',out),\
                    patch.object(a,'load_plan',return_value=(plan,'fixture-plan')),\
                    contextlib.redirect_stdout(io.StringIO()):
                a.analyze()
            summary = json.loads((out/'summary.json').read_text())
            report = (root/'research/reports/T061_report.md').read_text()
            return summary,report

    def test_null_judge_score_keeps_fixed_denominator_and_blocks_pair_interval(self):
        summary,report = self.fixture([1,None],[0,1],unresolved={(1,'treatment')})
        self.assertEqual(summary['n'],2)
        self.assertEqual(summary['arms']['treatment']['settled'],1)
        self.assertEqual(summary['arms']['treatment']['correct'],1)
        self.assertIsNone(summary['arms']['treatment']['accuracy'])
        self.assertEqual(summary['arms']['control']['accuracy'],.5)
        self.assertFalse(summary['pairs'][0]['complete'])
        self.assertNotIn('pdf_paired_ci95',summary['pairs'][0])
        self.assertNotIn('delta_pp',summary['pairs'][0])
        self.assertFalse(summary['complete'])
        self.assertIn('未结算',report)
        self.assertEqual(summary['physical_generation']['unknown'],2)

    def test_missing_label_does_not_shrink_pair_or_arm_denominator(self):
        summary,_ = self.fixture([1,1],[0,1],missing={(1,'treatment')})
        self.assertEqual(summary['observed_results'],4)
        self.assertEqual(summary['observed_labels'],3)
        self.assertEqual(summary['arms']['treatment']['n'],2)
        self.assertEqual(summary['arms']['treatment']['settled'],1)
        self.assertIsNone(summary['arms']['treatment']['accuracy'])
        self.assertFalse(summary['pairs'][0]['complete'])
        self.assertNotIn('wins',summary['pairs'][0])

    def test_unresolved_flag_with_residual_score_is_still_unknown(self):
        # A stale numeric score must not override the explicit unresolved flag.
        summary,_ = self.fixture([1,0],[0,1],unresolved={(1,'treatment')})
        self.assertEqual(summary['arms']['treatment']['settled'],1)
        self.assertIsNone(summary['arms']['treatment']['accuracy'])
        self.assertFalse(summary['pairs'][0]['complete'])
        self.assertNotIn('pdf_paired_ci95',summary['pairs'][0])

    def test_unknown_generation_cannot_become_zero_even_if_label_is_present(self):
        summary,_ = self.fixture([1,0],[0,1],generation_unknown={(1,'treatment')})
        self.assertEqual(summary['arms']['treatment']['generation_unknown'],1)
        self.assertEqual(summary['arms']['treatment']['settled'],1)
        self.assertIsNone(summary['arms']['treatment']['accuracy'])
        self.assertFalse(summary['pairs'][0]['complete'])

    def test_complete_pair_counts_rescues_losses_and_excludes_smoke(self):
        summary,_ = self.fixture([1,0,1],[0,1,1],extra_smoke=True)
        pair = summary['pairs'][0]
        self.assertEqual(summary['n'],3)
        self.assertEqual(summary['observed_results'],6)
        self.assertEqual(summary['observed_labels'],6)
        self.assertEqual(summary['arms']['treatment']['accuracy'],2/3)
        self.assertEqual(summary['arms']['control']['accuracy'],2/3)
        self.assertEqual((pair['wins'],pair['losses'],pair['net']), (1,1,0))
        self.assertEqual(pair['delta_pp'],0)
        self.assertTrue(pair['complete'])
        self.assertLessEqual(pair['pdf_paired_ci95'][0],0)
        self.assertGreaterEqual(pair['pdf_paired_ci95'][1],0)
        self.assertTrue(summary['complete'])

    def test_known_execution_failure_zero_remains_in_denominator(self):
        summary,_ = self.fixture([1,0],[0,0],known_failures={(1,'treatment'),(1,'control')})
        self.assertEqual(summary['arms']['treatment']['known_failure'],1)
        self.assertEqual(summary['arms']['treatment']['settled'],2)
        self.assertEqual(summary['arms']['treatment']['accuracy'],.5)
        self.assertEqual(summary['pairs'][0]['wins'],1)
        self.assertEqual(summary['pairs'][0]['losses'],0)
        self.assertTrue(summary['complete'])


    def test_missing_unresolved_flag_does_not_count_as_settled(self):
        summary,_ = self.fixture([1,0],[0,1],omit_unresolved={(1,'treatment')})
        self.assertEqual(summary['arms']['treatment']['settled'],1)
        self.assertIsNone(summary['arms']['treatment']['accuracy'])
        self.assertFalse(summary['pairs'][0]['complete'])

    def test_duplicate_generation_or_label_keys_are_rejected(self):
        for filename in ['results.jsonl','judgments.jsonl']:
            def duplicate(out):
                append(out/filename,rows(out/filename)[0])
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError,'Duplicate'):
                self.fixture([1,0],[0,1],tamper=duplicate)

    def test_source_binding_mismatch_is_rejected_before_any_metrics(self):
        for filename,field in [('results.jsonl','plan_sha256'),('results.jsonl','case_sha256'),
                               ('results.jsonl','pdf_sha256'),('results.jsonl','split'),
                               ('judgments.jsonl','plan_sha256'),('judgments.jsonl','generation_sha256'),
                               ('judgments.jsonl','pdf_sha256'),('judgments.jsonl','split')]:
            def corrupt(out):
                path=out/filename
                records=rows(path)
                records[0][field]='foreign'
                path.write_text(''.join(json.dumps(row)+'\n' for row in records))
            with self.subTest(filename=filename,field=field), self.assertRaisesRegex(ValueError,'binding mismatch'):
                self.fixture([1,0],[0,1],tamper=corrupt)

    def test_interval_is_seeded_reproducible_and_retains_negative_outcomes(self):
        first = a.interval([1,-1,-1,0],2026)
        self.assertEqual(first,a.interval([1,-1,-1,0],2026))
        self.assertLess(first[0],0)
        self.assertGreaterEqual(first[1],0)
        self.assertIsNone(a.interval([],2026))


if __name__=='__main__':
    unittest.main()
