"""CPU integration contracts for controlled T034 requests; no API/GPU calls."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from .binding import select_evidence
from .runner import ARMS, build_request, encoded, load_plan, sha
from .test_binding import fixture


class RequestFairnessTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='t034-request-test-')
        self.root = Path(self.temporary.name)
        self.image = self.root / 'original.png'
        # Opaque bytes suffice for byte-identity tests; no server sees this file.
        self.image.write_bytes(b'controlled-original-image-bytes')
        self.case = dict(input=dict(question='PUBLIC_QUESTION', doc_id='public_document'),
                         pages_for_qa=[2], document_summary='shared old navigation summary',
                         images=[dict(page=2, path=str(self.image))], seed=20261025,
                         analysis_input=dict(answer='PRIVATE_GT_SENTINEL', evidence_pages=[99]),
                         historical_score='PRIVATE_SCORE_SENTINEL',
                         evaluation_only=dict(annotation='PRIVATE_ANNOTATION_SENTINEL'),
                         group='PRIVATE_GROUP_SENTINEL')
        self.config = dict(reader_max_tokens=8192, final_max_tokens=8192)

    def tearDown(self):
        self.temporary.cleanup()

    def payload(self, arm, extraction=None):
        extraction = fixture() if extraction is None else extraction
        return build_request(self.case, 'final', self.config, extraction, select_evidence(extraction, arm))

    def test_same_selection_produces_exact_same_final_payload(self):
        payloads = [encoded(self.payload(arm)) for arm in ARMS]
        self.assertEqual(len(set(payloads)), 1)

    def test_private_annotations_and_arm_internals_never_enter_prompt(self):
        raw_payloads = [encoded(self.payload(arm)) for arm in ARMS]
        raw_payloads.append(encoded(build_request(self.case, 'reader', self.config)))
        for raw in raw_payloads:
            for sentinel in ('PRIVATE_GT_SENTINEL', 'PRIVATE_SCORE_SENTINEL',
                             'PRIVATE_ANNOTATION_SENTINEL', 'PRIVATE_GROUP_SENTINEL'):
                self.assertNotIn(sentinel.encode(), raw)
        final = raw_payloads[0]
        for name in ('hard_rejections', 'joint_state', 'independent_score', 'atomic_joint_constraints',
                     'independent_soft_score', 'trained_matcher', 'candidate_pool_sha256'):
            self.assertNotIn(name.encode(), final)

    def test_only_selection_varies_when_selectors_disagree(self):
        extraction = fixture()
        bad = copy.deepcopy(extraction['candidates'][0])
        bad.update(id='wrong_row', value='61.0')
        bad['source']['row_path'] = ['Mask R-CNN', 'ResNet-101']
        bad['field_sources'] = {'config': extraction['candidates'][0]['source']}
        extraction['candidates'].insert(0, bad)
        independent = self.payload('I', extraction)
        joint = self.payload('J', extraction)
        self.assertNotEqual(encoded(independent), encoded(joint))
        stripped, selections = [], []
        for payload in (independent, joint):
            payload = copy.deepcopy(payload)
            text = payload['messages'][0]['content'][0]['text']
            common, selected = text.rsplit('\nSELECTION:\n', 1)
            selections.append(json.loads(selected))
            payload['messages'][0]['content'][0]['text'] = common
            stripped.append(encoded(payload))
        self.assertEqual(stripped[0], stripped[1])
        self.assertEqual(selections[0]['selected_ids'], ['wrong_row'])
        self.assertEqual(selections[1]['selected_ids'], ['correct'])

    def test_invalid_reader_common_fallback_yields_one_shared_payload(self):
        fallback = dict(operands=[dict(id='uncertain', requirements=[dict(id='scope', type='scope',
                                  value=self.case['input']['question'])])], candidates=[])
        payloads = [encoded(self.payload(arm, fallback)) for arm in ARMS]
        self.assertEqual(len(set(payloads)), 1)
        self.assertTrue(all(select_evidence(fallback, arm)['answerability'] == 'not_determined'
                            for arm in ARMS))

    def test_original_pixels_order_and_model_budget_remain_identical(self):
        reader = build_request(self.case, 'reader', self.config)
        payloads = [self.payload(arm) for arm in ARMS]
        image_parts = reader['messages'][0]['content'][1:]
        for payload in payloads:
            self.assertEqual(payload['messages'][0]['content'][1:], image_parts)
            self.assertEqual({k: v for k, v in payload.items() if k != 'messages'},
                             {k: v for k, v in reader.items() if k != 'messages'})
        self.assertEqual(reader['max_tokens'] + payloads[0]['max_tokens'], 16384)
        self.assertEqual(reader['chat_template_kwargs'], dict(enable_thinking=False))


class PlanBudgetContractTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='t034-plan-test-')
        self.root = Path(self.temporary.name)
        self.path = self.root / 'plan.json'
        self.plan = dict(experiment='T034', arms=list(ARMS),
                         config=dict(reader_max_tokens=8192, final_max_tokens=8192,
                                     generation_hard_cap=160),
                         cases=[dict(sample_id=f'synthetic_{i}', split='dev' if i < 8 else 'confirm',
                                     pdf_sha256=f'pdf_{i}', pages_for_qa=[2], images=[dict(page=2)])
                                for i in range(40)])

    def tearDown(self):
        self.temporary.cleanup()

    def freeze(self):
        self.path.write_text(json.dumps(self.plan))
        self.path.with_name('freeze.json').write_text(json.dumps(dict(plan_sha256=sha(self.path))))

    def test_valid_cap_and_pdf_split_pass(self):
        self.freeze()
        loaded, _ = load_plan(self.path, verify_images=False)
        self.assertEqual(len(loaded['cases']), 40)

    def test_changed_total_output_or_generation_cap_is_rejected(self):
        for changes in (dict(final_max_tokens=8193), dict(generation_hard_cap=161)):
            before = copy.deepcopy(self.plan)
            self.plan['config'].update(changes)
            self.freeze()
            with self.assertRaises(ValueError):
                load_plan(self.path, verify_images=False)
            self.plan = before

    def test_physical_pdf_split_leakage_is_rejected(self):
        self.plan['cases'][8]['pdf_sha256'] = self.plan['cases'][0]['pdf_sha256']
        self.freeze()
        with self.assertRaises(ValueError):
            load_plan(self.path, verify_images=False)


if __name__ == '__main__':
    unittest.main()
