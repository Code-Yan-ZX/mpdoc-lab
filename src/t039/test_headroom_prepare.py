"""Synthetic-only invariants for inactive, pure reader preparation helpers."""
from copy import deepcopy
import hashlib
import json
import struct
import unittest
from unittest.mock import patch
import zlib

from src.t035 import runner as old_reader
from src.t035.runner import FINAL_INSTRUCTION
from src.t039 import headroom_prepare as prep


def digest(value):
    return prep.value_sha256(value)


def case(number=0, *, pdf_number=None, rank=None):
    question = f'What is the fictional archive count for subject {number}?'
    pdf_number = number if pdf_number is None else pdf_number
    return dict(sample_id=f'synthetic-{number}', question_id=f'official-{number}',
        doc_id=f'fictional-{pdf_number}.pdf', pdf_sha256=digest(['pdf', pdf_number]),
        question=question, question_sha256=digest(question), total_pages=12,
        selection_rank=f'{number if rank is None else rank:064x}')


def native_label(item, answer):
    return dict(sample_id=item['sample_id'], question_id=item['question_id'],
        pdf_sha256=item['pdf_sha256'], question_sha256=item['question_sha256'],
        answer=answer, answer_sha256=digest(answer), evidence_pages_1based=[10, 2],
        answer_format='official-native', detailed_evidences=[{'source': 'synthetic'}])


def png_bytes(width=4, height=3, value=0):
    def chunk(kind, body):
        return (struct.pack('>I', len(body)) + kind + body +
                struct.pack('>I', zlib.crc32(kind + body) & 0xffffffff))
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    pixels = b''.join(b'\0' + bytes([value, value, value]) * width for _ in range(height))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
            chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b''))


def material(item, *, ranked=None, support=None):
    binding = {k: item[k] for k in ('sample_id', 'pdf_sha256', 'question_sha256')}
    baseline = dict(binding, ranked_pages=[6, 2, 4] if ranked is None else ranked,
                    selection_receipt_sha256=digest('externally frozen baseline'))
    oracle = dict(binding, support_pages=[9] if support is None else support,
        certification_level='complete_support_set', reviewer_ids=['independent-1', 'independent-2'],
        certification_receipt_sha256=digest('externally certified support'))
    images = {}
    for page in range(1, item['total_pages'] + 1):
        png = png_bytes(value=page)
        images[page] = dict(page=page, pdf_sha256=item['pdf_sha256'], dpi=150,
            whole_page=True, width=4, height=3, visual_tokens=40,
            sha256=hashlib.sha256(png).hexdigest(), png_bytes=png)
    return baseline, oracle, images


def build(item=None, *, ranked=None, support=None, **kwargs):
    item = case() if item is None else item
    baseline, oracle, images = material(item, ranked=ranked, support=support)
    return prep.build_arm_requests(item, baseline, oracle, images,
        baseline_seed=100, paired_seed=101, token_counter=lambda payload: 200, **kwargs)


class SelectionTests(unittest.TestCase):
    def test_selects_first_ranked_case_per_physical_pdf_and_exactly48(self):
        cohort = [case(i) for i in range(51)] + [case(70, pdf_number=0, rank=1)]
        original = deepcopy(cohort)
        prepared = prep.select_cases(list(reversed(cohort)))
        chosen = prepared['cases']
        self.assertEqual([c['sample_id'] for c in chosen], [f'synthetic-{i}' for i in range(48)])
        self.assertEqual(len({c['pdf_sha256'] for c in chosen}), 48)
        self.assertEqual(prepared['audit']['duplicate_pdf_sample_ids_skipped'], ['synthetic-70'])
        self.assertEqual(cohort, original)
        chosen[0]['doc_id'] = 'mutable-output-copy'
        self.assertEqual(cohort, original)

    def test_never_replaces_or_selects_by_label_or_performance(self):
        cohort = [case(i) for i in range(47)]
        with self.assertRaisesRegex(ValueError, 'Fewer than48'):
            prep.select_cases(cohort)
        cohort.append(case(47))
        cohort[0]['answer'] = 'do not inspect to select'
        with self.assertRaisesRegex(ValueError, 'labels or predictions'):
            prep.select_cases(cohort)

    def test_rejects_foreign_cohort_contract_and_nonfrozen_rank(self):
        cohort = [case(i) for i in range(48)]
        for edit in ('rank', 'duplicate', 'limit', 'too_many_per_pdf'):
            changed = deepcopy(cohort)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                if edit == 'rank':
                    changed[0]['selection_rank'] = 'ranked-by-answer'
                elif edit == 'duplicate':
                    changed.append(deepcopy(changed[0]))
                elif edit == 'limit':
                    prep.select_cases(changed, limit=47)
                    continue
                else:
                    changed.extend([case(50, pdf_number=0), case(51, pdf_number=0)])
                prep.select_cases(changed)


class NativeLabelTests(unittest.TestCase):
    def test_native_zero_float_list_and_string_keep_full_label_and_identity(self):
        item = case()
        for answer, expected in [(0, '0'), (0.0, '0.0'), (-0.0, '-0.0'),
                (12.5, '12.5'), ('  natural answer  ', '  natural answer  '),
                ([0, 'zero', 2.5, 0], '[0,"zero",2.5,0]')]:
            with self.subTest(answer=answer):
                label = native_label(item, answer)
                original = deepcopy(label)
                adapted = prep.adapt_native_label(item, label)
                self.assertEqual(adapted['native_label'], original)
                self.assertEqual(adapted['native_label_sha256'], digest(original))
                self.assertEqual(adapted['native_answer_sha256'], digest(answer))
                self.assertEqual(adapted['judge_answer_text'], expected)
                self.assertTrue(adapted['judge_ground_truth_row']['answer'])
                self.assertEqual(adapted['judge_ground_truth_row']['evidence_pages'], [10, 2])
                self.assertEqual(label, original)
                self.assertEqual(type(adapted['native_answer']), type(answer))

    def test_hash_binds_native_types_including_bool_vs_int(self):
        hashes = {digest(value) for value in (False, 0, 0.0, '0', [0])}
        self.assertEqual(len(hashes), 5)
        for answer in (False, True):
            with self.assertRaisesRegex(ValueError, 'Native GT requires'):
                prep.adapt_native_label(case(), native_label(case(), answer))

    def test_empty_complex_unknown_nonfinite_gt_fail_without_a_replacement(self):
        for answer in (' ', [], {}, None, [[1]], [1, None], [False], [1, ' '],
                       float('nan'), float('inf')):
            with self.subTest(type=type(answer).__name__), self.assertRaises((ValueError, TypeError)):
                # No actual sample selection occurs on the error path.
                prep.serialize_judge_answer(answer)

    def test_foreign_or_mutated_native_label_fails(self):
        item = case()
        original = native_label(item, 0)
        for key, value in [('sample_id', 'foreign'), ('pdf_sha256', digest('other')),
                ('question_sha256', digest('other')), ('question_id', 'other'),
                ('answer_sha256', digest('0'))]:
            label = dict(original, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                prep.adapt_native_label(item, label)

    def test_native_invalid_annotation_is_preserved_not_repaired(self):
        item = case()
        label = native_label(item, 0)
        label['evidence_pages_1based'] = None
        adapted = prep.adapt_native_label(item, label)
        self.assertIsNone(adapted['native_label']['evidence_pages_1based'])
        self.assertIsNone(adapted['judge_ground_truth_row']['evidence_pages'])


class RequestTests(unittest.TestCase):
    def test_same_page_count_reread_control_and_common_ascending_reader_order(self):
        result = build(support=[9, 1])
        jobs = {j['arm']: j for j in result['logical_requests']}
        self.assertEqual(jobs['B']['pages'], [2, 4, 6])
        self.assertEqual(jobs['R']['pages'], jobs['B']['pages'])
        self.assertEqual(jobs['O']['pages'], [1, 6, 9])
        self.assertEqual(jobs['R']['seed'], jobs['O']['seed'])
        self.assertNotEqual(jobs['B']['seed'], jobs['R']['seed'])
        self.assertEqual({len(j['pages']) for j in jobs.values()}, {3})
        self.assertEqual(result['audit']['baseline_ranked_pages'], [6, 2, 4])

    def test_exact_t035_instruction_and_decode_no_label_or_arm_information(self):
        item = case()
        # Extra private fields must never appear in the explicit public whitelist.
        item.update(answer='UNIQUE_PRIVATE_ANSWER', evidence_pages_1based=[11],
                    document_summary='UNIQUE_PRIVATE_OVERVIEW')
        result = build(item)
        for job in result['logical_requests']:
            payload = job['payload']
            text = payload['messages'][0]['content'][0]['text']
            self.assertTrue(text.startswith(FINAL_INSTRUCTION + '\nINPUT:\n'))
            public, local = text.split('\nINPUT:\n', 1)[1].split('\nLOCAL_DOCUMENT_TEXT:\n')
            self.assertEqual(local, '')
            context = json.loads(public)
            self.assertEqual(set(context), {'question', 'doc_id', 'physical_pages', 'navigation_overview'})
            self.assertEqual(context['navigation_overview'], '')
            self.assertEqual(context['physical_pages'], job['pages'])
            encoded = prep.canonical_bytes(payload).decode()
            for forbidden in ('UNIQUE_PRIVATE_', 'official-0', 'complete_support_set', 'reviewer_ids',
                              'certification_receipt', 'selection_rank', 'sample_id'):
                self.assertNotIn(forbidden, encoded)
            self.assertEqual(payload['model'], 'docmemo-model')
            self.assertEqual(payload['max_tokens'], 8192)
            self.assertEqual(payload['temperature'], .1)
            self.assertEqual(payload['top_p'], .001)
            self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})
            self.assertNotIn('repetition_penalty', payload)

    def test_payload_matches_existing_t035_builder_on_identical_synthetic_inputs(self):
        item = case()
        _, _, images = material(item)
        prepared = build(item)['logical_requests'][0]
        pages = prepared['pages']
        old_case = dict(input=dict(question=item['question'], doc_id=item['doc_id']),
            pages_for_qa=pages, document_summary='', seed=prepared['seed'],
            arm_inputs=dict(B=dict(text='', images=[dict(images[p], path=str(p)) for p in pages])))
        with patch.object(old_reader.Path, 'read_bytes',
                lambda path: images[int(str(path))]['png_bytes']):
            expected = old_reader.build_request(old_case, 'B', {'final_max_tokens': 8192})
        self.assertEqual(prepared['payload'], expected)
        self.assertEqual(prep.canonical_bytes(prepared['payload']), prep.canonical_bytes(expected))

    def test_oracle_needs_external_complete_set_not_just_official_pages(self):
        item = case()
        baseline, oracle, images = material(item)
        original = deepcopy(oracle)
        for edit in ('annotation_only', 'local_relation', 'one_reviewer', 'no_receipt', 'foreign'):
            oracle = deepcopy(original)
            if edit == 'annotation_only':
                oracle.pop('support_pages')
                oracle['evidence_pages_1based'] = [9]
            elif edit == 'local_relation':
                oracle['certification_level'] = 'source_relation_only'
            elif edit == 'one_reviewer':
                oracle['reviewer_ids'] = ['same', 'same']
            elif edit == 'no_receipt':
                oracle.pop('certification_receipt_sha256')
            else:
                oracle['pdf_sha256'] = digest('other-pdf')
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                prep.build_arm_requests(item, baseline, oracle, images,
                    baseline_seed=1, paired_seed=2, token_counter=lambda payload: 200)

    def test_large_oracle_never_truncated_and_bad_page_mapping_fails(self):
        for ranked, support in [([2, 6], [1, 3, 5]), ([2, 6], [13]),
                                ([2, 2], [9]), ([2, True], [9]),
                                (list(range(1, 10)), [9]), ([2, 6], [])]:
            with self.subTest(ranked=ranked, support=support), self.assertRaises(ValueError):
                build(ranked=ranked, support=support)

    def test_missing_wrong_crop_or_mutated_image_fails(self):
        item = case()
        for edit in ('missing', 'bytes', 'dimensions', 'crop', 'whole', 'dpi', 'source', 'tokens'):
            baseline, oracle, images = material(item)
            if edit == 'missing':
                images.pop(9)
            elif edit == 'bytes':
                images[9]['png_bytes'] += b'changed'
            elif edit == 'dimensions':
                images[9]['height'] = 999
            elif edit == 'crop':
                images[9]['bbox_normalized'] = [0, 0, 1, .5]
            elif edit == 'whole':
                images[9]['whole_page'] = False
            elif edit == 'dpi':
                images[9]['dpi'] = 300
            elif edit == 'source':
                images[9]['pdf_sha256'] = digest('foreign-pdf')
            else:
                images[9].pop('visual_tokens')
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                prep.build_arm_requests(item, baseline, oracle, images,
                    baseline_seed=1, paired_seed=2, token_counter=lambda payload: 200)

    def test_same_seed_baseline_cannot_fake_a_reread(self):
        item = case()
        baseline, oracle, images = material(item)
        for baseline_seed, paired_seed in [(1, 1), (False, 2), (1, None), (1, 2**32)]:
            with self.subTest(seeds=(baseline_seed, paired_seed)), self.assertRaises(ValueError):
                prep.build_arm_requests(item, baseline, oracle, images,
                    baseline_seed=baseline_seed, paired_seed=paired_seed,
                    token_counter=lambda payload: 200)


class NeutralControlTests(unittest.TestCase):
    def test_unresolved_oracle_reuses_r_exactly_without_claiming_support(self):
        item = case()
        baseline, _, images = material(item)
        unresolved = {k: item[k] for k in ('sample_id', 'pdf_sha256', 'question_sha256')}
        unresolved.update(status='UNRESOLVED_NEUTRAL_CONTROL', reason='source scope unresolved',
                          source_review_receipt_sha256='a' * 64)
        result = prep.build_neutral_requests(item, baseline, unresolved, images,
            baseline_seed=1, paired_seed=2, token_counter=lambda payload: 200)
        jobs = result['logical_requests']
        self.assertEqual(jobs[1]['payload'], jobs[2]['payload'])
        self.assertNotEqual(jobs[0]['request_sha256'], jobs[1]['request_sha256'])
        self.assertIsNone(result['audit']['certified_support_pages'])
        self.assertEqual(prep.deduplicate_requests(jobs)['physical_request_count'], 2)
        self.assertNotIn('unresolved', str(jobs[2]['payload']))

    def test_missing_or_foreign_unresolved_receipt_cannot_create_neutral_control(self):
        item = case()
        baseline, _, images = material(item)
        unresolved = {k: item[k] for k in ('sample_id', 'pdf_sha256', 'question_sha256')}
        unresolved.update(status='UNRESOLVED_NEUTRAL_CONTROL', reason='scope unresolved',
                          source_review_receipt_sha256='a' * 64)
        for key, value in [('status', 'certified'), ('reason', ''),
                           ('source_review_receipt_sha256', None), ('sample_id', 'foreign')]:
            bad = deepcopy(unresolved)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                prep.build_neutral_requests(item, baseline, bad, images,
                    baseline_seed=1, paired_seed=2, token_counter=lambda payload: 200)


class BudgetAndDedupTests(unittest.TestCase):
    def test_visual_placeholders_replaced_once_and_all_caps_are_enforced(self):
        result = build()
        budget = result['logical_requests'][0]['budget']
        self.assertEqual(budget, dict(text_tokens=200, image_count=3,
            visual_tokens=120, input_tokens=317, output_token_ceiling=8192))
        for config in (prep.ReaderBudget(max_visual_tokens=119),
                       prep.ReaderBudget(final_text_token_cap=199),
                       prep.ReaderBudget(context_tokens=8508),
                       prep.ReaderBudget(page_budget=2)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                build(config=config)

    def test_unknown_token_count_does_not_become_zero(self):
        item = case()
        baseline, oracle, images = material(item)
        for counter in (None, lambda p: None, lambda p: True, lambda p: 2):
            with self.subTest(counter=counter), self.assertRaises(ValueError):
                prep.build_arm_requests(item, baseline, oracle, images,
                    baseline_seed=1, paired_seed=2, token_counter=counter)

    def test_exact_payloads_share_r_o_but_different_seed_never_shares_b(self):
        result = build(support=[2])  # O fills in baseline ranking to the same set.
        jobs = result['logical_requests']
        original = deepcopy(jobs)
        merged = prep.deduplicate_requests(jobs)
        self.assertEqual(merged['logical_request_count'], 3)
        self.assertEqual(merged['physical_request_count'], 2)
        physical = {m['arm']: m['physical_request_id'] for m in merged['logical_to_physical']}
        self.assertEqual(physical['R'], physical['O'])
        self.assertNotEqual(physical['B'], physical['R'])
        self.assertEqual(jobs, original)
        for record in merged['physical_requests']:
            self.assertEqual(record['request_sha256'], digest(record['payload']))

    def test_different_pages_images_prompt_or_decode_do_not_alias(self):
        jobs = build(support=[9])['logical_requests']
        self.assertEqual(prep.deduplicate_requests(jobs)['physical_request_count'], 3)
        same = build(support=[2])['logical_requests']
        for change in ('prompt', 'image', 'model', 'temperature'):
            changed = deepcopy(same)
            payload = changed[2]['payload']
            if change == 'prompt':
                payload['messages'][0]['content'][0]['text'] += 'x'
            elif change == 'image':
                payload['messages'][0]['content'][2]['image_url']['url'] += 'x'
            elif change == 'model':
                payload['model'] += 'x'
            else:
                payload['temperature'] = .2
            changed[2]['request_sha256'] = digest(payload)
            with self.subTest(change=change):
                self.assertEqual(prep.deduplicate_requests(changed)['physical_request_count'], 3)

    def test_duplicate_identity_or_stale_payload_hash_rejected(self):
        jobs = build()['logical_requests']
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            prep.deduplicate_requests(jobs + [deepcopy(jobs[0])])
        jobs[0]['payload']['seed'] += 1
        with self.assertRaisesRegex(ValueError, 'payload SHA256/seed'):
            prep.deduplicate_requests(jobs)


if __name__ == '__main__':
    unittest.main()
