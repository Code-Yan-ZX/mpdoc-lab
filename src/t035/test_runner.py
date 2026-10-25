"""CPU contracts for T035 fairness, private-data boundaries and recovery."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image

from . import runner
from .runner import ARMS, build_request, encoded, load_plan, save, sha, validate_case
from .runtime import session_totals


class FrozenInputsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='t035-input-test-')
        self.root = Path(self.temp.name)
        self.path = self.root / 'plan.json'
        image_path = self.root / 'page.png'
        Image.new('RGB', (56, 56), 'white').save(image_path)
        image = dict(path=str(image_path), sha256=sha(image_path), page=2, width=56, height=56,
                     visual_tokens=4)
        self.case = dict(sample_id='sample_00', seed=20261025, split='confirm', dataset_index=0,
                         input=dict(question='PUBLIC_QUESTION', doc_id='public_document'),
                         pages_for_qa=[2], document_summary='PUBLIC_NAVIGATION', pdf_sha256='pdf_00',
                         budget_tokens=4, arm_inputs={a: dict(images=[copy.deepcopy(image)], text='') for a in ARMS},
                         analysis_input=dict(answer='PRIVATE_GT_SENTINEL', evidence_pages=[99]),
                         historical_score='PRIVATE_SCORE_SENTINEL',
                         evaluation_only=dict(annotation='PRIVATE_ANNOTATION_SENTINEL'),
                         group='PRIVATE_GROUP_SENTINEL')
        self.config = dict(final_max_tokens=8192, generation_hard_cap=128,
                           study_generation_hard_cap=144, max_visual_tokens=8,
                           max_aux_text_chars=12000, deadline_unix=time.time() + 86400,
                           endpoint='http://127.0.0.1:8035/v1')
        self.plan = dict(experiment='T035', version=1, arms=list(ARMS), config=self.config,
                         cases=[dict(copy.deepcopy(self.case), sample_id=f'sample_{i:02d}',
                                     dataset_index=i, pdf_sha256=f'pdf_{i:02d}') for i in range(32)])

    def tearDown(self):
        self.temp.cleanup()

    def freeze(self, sources=None):
        save(self.path, self.plan)
        save(self.path.with_name('freeze.json'), dict(plan_sha256=sha(self.path), sources=sources or {}))

    def test_identical_material_has_exactly_identical_payload(self):
        payloads = [encoded(build_request(self.case, arm, self.config)) for arm in ARMS]
        self.assertEqual(len(set(payloads)), 1)
        self.assertEqual(build_request(self.case, 'A', self.config)['chat_template_kwargs'], {'enable_thinking': False})

    def test_only_public_fields_enter_requests(self):
        for arm in ARMS:
            payload = encoded(build_request(self.case, arm, self.config))
            for private in ('PRIVATE_GT_SENTINEL', 'PRIVATE_SCORE_SENTINEL',
                            'PRIVATE_ANNOTATION_SENTINEL', 'PRIVATE_GROUP_SENTINEL'):
                self.assertNotIn(private.encode(), payload)
            for public in ('PUBLIC_QUESTION', 'PUBLIC_NAVIGATION', 'public_document'):
                self.assertIn(public.encode(), payload)

    def test_text_intervention_changes_no_other_payload_fields(self):
        original = build_request(self.case, 'A', self.config)
        self.case['arm_inputs']['C']['text'] = 'Table 4: column AP50; value 57.3.'
        intervention = build_request(self.case, 'C', self.config)
        changed = intervention['messages'][0]['content'][0]['text']
        unchanged = original['messages'][0]['content'][0]['text']
        self.assertEqual(changed.rsplit('\nLOCAL_DOCUMENT_TEXT:\n', 1)[0],
                         unchanged.rsplit('\nLOCAL_DOCUMENT_TEXT:\n', 1)[0])
        intervention['messages'][0]['content'][0]['text'] = unchanged
        self.assertEqual(encoded(original), encoded(intervention))

    def test_load_plan_verifies_exact_frozen_pixels(self):
        self.freeze()
        loaded, ph = load_plan(self.path)
        self.assertEqual(len(loaded['cases']), 32)
        self.assertEqual(ph, sha(self.path))
        Path(self.case['arm_inputs']['A']['images'][0]['path']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'image changed'):
            load_plan(self.path)

    def test_shared_visual_and_text_ceilings_are_enforced(self):
        for mutate in (lambda c: c['arm_inputs']['D']['images'][0].update(visual_tokens=9),
                       lambda c: c['arm_inputs']['C'].update(text='x' * 12001)):
            case = copy.deepcopy(self.case)
            mutate(case)
            with self.assertRaises(ValueError):
                validate_case(case, self.config)

    def test_original_pixels_mapping_and_dimensions_cannot_change(self):
        for field, value in (('sha256', 'wrong-sha'), ('page', 99), ('width', 57)):
            case = copy.deepcopy(self.case)
            case['arm_inputs']['C']['images'][0][field] = value
            with self.assertRaises(ValueError):
                validate_case(case, self.config, verify_images=False)
        case = copy.deepcopy(self.case)
        for arm in ARMS:
            case['arm_inputs'][arm]['images'][0]['width'] = 57
        with self.assertRaisesRegex(ValueError, 'dimensions changed'):
            validate_case(case, self.config)

    def test_changed_source_and_changed_output_cap_are_rejected(self):
        source = self.root / 'source.py'
        source.write_text('version = 1\n')
        self.freeze({str(source): sha(source)})
        source.write_text('version = 2\n')
        with self.assertRaisesRegex(ValueError, 'sources changed'):
            load_plan(self.path)
        self.plan['config']['final_max_tokens'] = 8193
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'budget changed'):
            load_plan(self.path)

    def test_prior_attempts_cannot_reset_study_generation_cap(self):
        self.freeze()
        save(self.root / 'prior_attempts.json', {'attempts': [{'physical_generation_requests': 17}]})
        with self.assertRaisesRegex(ValueError, 'cumulative study cap'):
            load_plan(self.path)

    def test_absolute_deadline_blocks_a_new_request_without_network(self):
        self.plan['config']['deadline_unix'] = time.time() - 1
        self.freeze()
        args = argparse.Namespace(plan=self.path, split='all', sample_ids=['sample_00'], mode='run',
                                  workers=1, timeout=1)
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError, 'deadline reached'):
                runner.execute(args)
            client.assert_not_called()

    def test_unknown_request_prevents_run_without_calling_api(self):
        self.freeze()
        runner.append(self.root / 'requests.jsonl', dict(event='start', job_id='A:sample_00',
                                                       plan_sha256=sha(self.path)))
        args = argparse.Namespace(plan=self.path, split='all', sample_ids=['sample_00'], mode='run',
                                  workers=1, timeout=1)
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError, 'Unsettled'):
                runner.execute(args)
            client.assert_not_called()

    def test_aliases_resume_and_payload_integrity_without_network(self):
        self.freeze()
        args = argparse.Namespace(plan=self.path, split='all', sample_ids=['sample_00'], mode='run',
                                  workers=1, timeout=1)
        response = type('Response', (), dict(status_code=200, content=encoded(dict(
            choices=[dict(message=dict(content='<answer>57.3</answer>'), finish_reason='stop')],
            usage=dict(prompt_tokens=42, completion_tokens=10, total_tokens=52)))))()
        with patch.object(runner, 'ART', self.root / 'artifact'), patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.return_value = response
            result = runner.execute(args)
            self.assertEqual(result['results'], 4)
            self.assertEqual(result['physical_requests'], 1)
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count, 1)
            self.assertEqual(len(runner.rows(self.root / 'logical_aliases.jsonl')), 3)
            rerun = runner.execute(args)
            self.assertEqual(rerun['results'], 4)
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count, 1)
            self.assertEqual(len(runner.rows(self.root / 'logical_aliases.jsonl')), 3)
        original = runner.rows(self.root / 'arms/A/results.jsonl')[0]
        original['seed'] += 1
        save(self.root / 'arms/A/results.jsonl', original)
        with self.assertRaisesRegex(ValueError, 'binding mismatch'):
            runner.collect_results(self.root, self.plan, sha(self.path))


class RuntimeLedgerTest(unittest.TestCase):
    def test_cumulative_cost_and_unsettled_sessions_are_preserved(self):
        with tempfile.TemporaryDirectory(prefix='t035-session-test-') as directory:
            path = Path(directory) / 'sessions.jsonl'
            for row in (dict(event='start', session_id='one', plan_sha256='frozen'),
                        dict(event='end', session_id='one', plan_sha256='frozen', occupied_seconds=100),
                        dict(event='start', session_id='two', plan_sha256='frozen')):
                runner.append(path, row)
            elapsed, unsettled = session_totals(path)
            self.assertEqual(elapsed, 100)
            self.assertEqual(set(unsettled), {'two'})


if __name__ == '__main__':
    unittest.main()
