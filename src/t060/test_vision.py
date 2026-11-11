"""CPU tests of transformations, trained selectors, explicit pair gradients,
matched visual budgets, and refusal of label-bearing inference inputs.
Run with the mpdoc Python; tests never initialize CUDA or call a model/API.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from . import synth_t060 as synth
from . import vision
from .train_equivariance import aligned_pair_loss, render_case


class TransformTests(unittest.TestCase):
    def test_program_equivariance_is_nonconstant(self):
        answers = set()
        for split in ('train', 'test'):
            for i in range(20):
                source = synth.make_scene(split, i)
                target, mapping = synth.transform_scene(source, 'equivariance')
                before, after = synth.symbolic_answer(source), synth.symbolic_answer(target)
                self.assertNotEqual(before, after)
                self.assertEqual(after, ''.join(mapping[d] for d in before))
                answers.add(before)
        self.assertGreater(len(answers), 10)

    def test_invariance_changes_view_without_changing_answer(self):
        source = synth.make_scene('train', 3)
        target, mapping = synth.transform_scene(source, 'invariance')
        self.assertEqual(synth.symbolic_answer(source), synth.symbolic_answer(target))
        self.assertNotEqual(source['page_order'], target['page_order'])
        self.assertNotEqual(synth.render(source, 'table').tobytes(), synth.render(target, 'table').tobytes())
        self.assertEqual(set(mapping), set(mapping.values()))

    def test_intervention_labels_are_executable(self):
        rows = synth.selector_rows('train', count=5)
        for row in rows:
            witness = row['witness']
            before = synth.selector_answer(witness['source'])
            after = synth.selector_answer(synth.selector_intervention(witness['source'], witness['block_index']))
            self.assertEqual(row['relation_label'], int(before != after))
        self.assertTrue(any(r['bbox_label'] != r['relation_label'] for r in rows))

    def test_template_and_seed_isolation(self):
        train = [synth.make_scene('train', i) for i in range(20)]
        test = [synth.make_scene('test', i) for i in range(20)]
        self.assertFalse({s['template'] for s in train} & {s['template'] for s in test})
        self.assertFalse({s['seed'] for s in train} & {s['seed'] for s in test})
        self.assertFalse(set(synth.ENTITIES['train']) & set(synth.ENTITIES['test']))

    def test_fingerprint_detects_changed_supervision(self):
        with tempfile.TemporaryDirectory() as directory:
            synth.prepare(directory, train_count=8, test_count=8)
            self.assertTrue(synth.check_data(directory)['passed'])
            path = Path(directory)/'train_pairs.jsonl'
            with path.open('a') as stream:
                stream.write('{}\n')
            with self.assertRaisesRegex(ValueError, 'Prepared data changed'):
                synth.check_data(directory)


class LearningTests(unittest.TestCase):
    def test_real_selector_update_and_heldout_rejection(self):
        rows = synth.selector_rows('train', 8)
        bbox = vision.fit_head(rows, 'bbox', steps=80)
        relation = vision.fit_head(rows, 'relation', steps=80)
        self.assertGreater(bbox['first_gradient_norm'], 0)
        self.assertGreater(relation['parameter_delta_l2'], 0)
        self.assertNotEqual(bbox['weights'], relation['weights'])
        self.assertEqual(bbox['features'], relation['features'])
        with self.assertRaisesRegex(ValueError, 'training split'):
            vision.fit_head(synth.selector_rows('test', 2), 'relation')
        candidates = [r['candidate'] for r in rows[:8]]
        a = vision.select_candidates(candidates, bbox)
        b = vision.select_candidates(candidates, relation)
        self.assertEqual(len(a), len(b))
        self.assertEqual(a[0]['id'], b[0]['id'])
        self.assertEqual(len(a), 4)
        self.assertNotEqual({c['id'] for c in a}, {c['id'] for c in b})

    def test_mapping_loss_checks_equivariance_not_plain_invariance(self):
        import torch
        mapping = dict(zip(synth.DIGITS, synth.DIGITS[1:]+synth.DIGITS[:1]))
        left = torch.tensor([[4., 1., 0., -1., -2., -3., -4., -5., -6.]])
        right = torch.empty_like(left)
        for i, digit in enumerate(synth.DIGITS):
            right[:, synth.DIGITS.index(mapping[digit])] = left[:, i]
        self.assertLess(float(aligned_pair_loss(left, right, mapping)), 1e-7)
        self.assertGreater(float(aligned_pair_loss(left, left, mapping)), .1)
        wrong = left.clone().requires_grad_(True)
        loss = aligned_pair_loss(left.detach(), wrong, mapping)
        loss.backward()
        self.assertGreater(float(wrong.grad.abs().sum()), 0)
        self.assertFalse(torch.cuda.is_initialized())
        with self.assertRaisesRegex(ValueError, 'bijection'):
            aligned_pair_loss(left, right, {d: '1' for d in synth.DIGITS})


class InterfaceTests(unittest.TestCase):
    def test_invalid_candidate_boxes_and_foreign_pages_are_dropped(self):
        candidates = {'candidates': [
            {'page': 1, 'bbox': [0, 0, 1, 1]},
            {'page': 2, 'bbox': [0, 0, 1, 1]},
            {'page': 1, 'bbox': [0, 0, 0, 1]},
            {'page': 1, 'bbox': [0, 0, float('nan'), 1]},
        ]}
        self.assertEqual(len(vision.clean_candidates(candidates, [1])), 1)

    def test_inference_rejects_ground_truth(self):
        with self.assertRaisesRegex(ValueError, 'reference labels'):
            vision.run({'answer': 'secret'}, object(), 'i3_relation', '/tmp')
        with self.assertRaisesRegex(ValueError, 'Reference-bearing'):
            render_case({'ground_truth': 'secret'}, '/tmp')

    def test_budget_and_public_api(self):
        import fitz
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            document = fitz.open()
            page = document.new_page(width=400, height=600)
            page.insert_text((40, 80), 'Record value 37. Unit counts.')
            pdf = root/'test.pdf'
            document.save(pdf)
            document.close()
            rows = synth.selector_rows('train', 4)
            head = vision.fit_head(rows, 'relation', steps=40)
            synth.write_json(root/'selectors/relation.json', head)
            candidates = []
            for i, row in enumerate(rows[:8]):
                candidates.append({**row['candidate'], 'page': 1,
                                   'bbox': [.05, .05+i*.08, .95, .12+i*.08]})
            class FakeAPI:
                def __init__(self):
                    self.calls = []
                def ask(self, case, stage, prompt, pages, images=None, max_tokens=2048, temperature=0):
                    self.calls.append((stage, pages, images))
                    if stage == 'i3-propose':
                        return {'parsed': {'candidates': candidates}, 'finish_reason': 'stop'}
                    with Image.open(images[0]) as image:
                        if image.size != (768, 512):
                            raise AssertionError('Visual budget changed')
                    return {'parsed': {'answer': '37'}, 'finish_reason': 'stop'}
            api = FakeAPI()
            case = {'sample_id': 'cpu-case', 'question': 'What is the recorded value?',
                    'pdf_path': str(pdf), 'n_pages': 1, 'candidate_pages': [1],
                    'vision_artifact_root': str(root)}
            result = vision.run(case, api, 'i3_relation', root)
            self.assertTrue(result['valid'])
            self.assertEqual(len(api.calls), 2)
            self.assertEqual(result['mechanism']['fixed_crop_slots'], 4)
            self.assertEqual(result['mechanism']['fixed_image_pixels'], 768*512)


if __name__ == '__main__':
    unittest.main()
