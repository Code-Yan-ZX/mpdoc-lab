"""Synthetic CPU checks for proposal integrity, lexical controls and provenance."""
import argparse
import json
import math
from pathlib import Path
import tempfile
import unittest

import pymupdf

from src.t039 import mine


def synthetic_page(number, text):
    key = f'p{number}:b0:l0:s0'
    return dict(page_1based=number, text=text,
                spans=[dict(span_id=key, page_1based=number, text=text,
                            bbox=[10, 10, 500, 30], source_valid=True)],
                lines=[[key]], native_text_status='available')


def case_and_label():
    question = 'What was Acme revenue in 2024?'
    case = dict(sample_id='synthetic-case', question=question,
                question_sha256=mine.digest(question),
                pdf_sha256='synthetic-pdf', total_pages=6,
                eligibility=dict(explicit_conditions=[dict(type='entity', text='Acme'),
                    dict(type='year', text='2024'), dict(type='metric', text='revenue')]))
    label = {key: case[key] for key in ('sample_id', 'question_sha256', 'pdf_sha256')}
    label.update(answer='100', evidence_pages_1based=[1])
    return case, label


class MiningTests(unittest.TestCase):
    def test_fixed_four_slots_preserve_unknown_relation(self):
        case, label = case_and_label()
        source = dict(pdf_path='/synthetic.pdf', pdf_sha256=case['pdf_sha256'], pages=[
            synthetic_page(1, 'Acme revenue in 2024 was 100.'),
            synthetic_page(2, 'Acme revenue in 2023 was 100. Beta revenue in 2024 was 200.'),
            synthetic_page(3, 'Acme revenue in 2023 was 100.'),
            synthetic_page(4, 'Acme revenue in 2024 was 200.'),
            synthetic_page(5, 'Unrelated discussion.'),
            synthetic_page(6, 'Revenue in 2024 is discussed here.')])
        result = mine.mine_case(case, label, source)
        candidates = result['candidates']
        self.assertEqual([c['candidate_page_id'] for c in candidates], [2, 3, 4, 6])
        self.assertEqual([c['selection_slot'] for c in candidates], mine.RULES['slots'])
        self.assertTrue(candidates[0]['lexical']['all_conditions_present'])
        self.assertIn('natural_equivalent_support_candidate', candidates[0]['proposal_tags'])
        self.assertIn('same_answer_different_applicability_candidate', candidates[0]['proposal_tags'])
        for candidate in candidates:
            self.assertEqual(candidate['certification_status'], 'unknown')
            self.assertIsNone(candidate['candidate_is_negative'])
            unsigned = {k: v for k, v in candidate.items() if k != 'candidate_sha256'}
            self.assertEqual(candidate['candidate_sha256'], mine.digest(unsigned))

    def test_ties_use_physical_page_and_fallback_does_not_pick_more(self):
        case, label = case_and_label()
        source = dict(pdf_path='/synthetic.pdf', pdf_sha256=case['pdf_sha256'],
                      pages=[synthetic_page(i, 'identical unrelated text') for i in range(1, 7)])
        result = mine.mine_case(case, label, source)
        self.assertEqual([c['candidate_page_id'] for c in result['candidates']], [2, 3, 4, 5])
        self.assertTrue(all(c['selection_slot'] == mine.RULES['slots'][3] for c in result['candidates']))

    def test_reference_support_set_is_never_collapsed_to_one_positive_page(self):
        case, label = case_and_label()
        label['evidence_pages_1based'] = [1, 4]
        source = dict(pdf_path='/synthetic.pdf', pdf_sha256=case['pdf_sha256'],
                      pages=[synthetic_page(i, 'Acme revenue 2024 100') for i in range(1, 7)])
        result = mine.mine_case(case, label, source)
        self.assertEqual(result['reference_page_ids'], [1, 4])
        self.assertNotIn(4, [c['candidate_page_id'] for c in result['candidates']])
        self.assertTrue(all(c['reference_page_ids'] == [1, 4] for c in result['candidates']))
        self.assertEqual(result['reference_certification_status'], 'unknown_until_full_source_review')
        features = {page['page_1based']: page for page in result['lexical_page_ranking']}
        self.assertEqual(len(features), 6)
        self.assertTrue(features[1]['annotated_evidence_page'])
        self.assertTrue(features[1]['all_subject_year_present'])
        self.assertEqual(len(features[1]['condition_presence']), 3)

    def test_invalid_reference_annotations_keep_full_diagnostics_and_zero_candidates(self):
        invalid = [[], None, [0], [7], [1, 2.0], [True], [1, '2'], [1, 1], [1, 99]]
        for annotation in invalid:
            with self.subTest(annotation=annotation):
                case, label = case_and_label()
                label['evidence_pages_1based'] = annotation
                before = mine.encoded(label)
                source = dict(pdf_path='/synthetic.pdf', pdf_sha256=case['pdf_sha256'],
                    pages=[synthetic_page(i, 'Acme revenue 2024 100') for i in range(1, 7)])
                result = mine.mine_case(case, label, source)
                self.assertEqual(result['mining_status'], 'unknown_invalid_or_missing_reference')
                self.assertEqual(result['reference_annotation_native'], annotation)
                self.assertEqual(result['reference_page_ids'], [])
                self.assertEqual(result['candidates'], [])
                self.assertEqual(len(result['lexical_page_ranking']), 6)
                self.assertIsNone(result['nonannotated_pages'])
                self.assertEqual(mine.encoded(label), before)
                self.assertTrue(all(1 <= p <= 6 for p in result['reference_render_page_ids']))
                self.assertFalse(result['reference_validation']['valid'])

    def test_numeric_literal_boundaries_sign_and_decimal(self):
        page = synthetic_page(1, '110 -10 10.5 1,010 10.0 +10 and finally 10.')
        hits = mine.literal_hits(page, '10')
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]['span_ids'], ['p1:b0:l0:s0'])
        self.assertTrue(hits[0]['source_valid'])

    def test_unicode_whitespace_and_multiple_span_provenance(self):
        page = synthetic_page(2, '')
        page['spans'] = [dict(span_id='one', text='Ａｃｍｅ ', bbox=[10, 10, 60, 20], source_valid=True),
                         dict(span_id='two', text=' ２０２４', bbox=[60, 10, 110, 20], source_valid=True)]
        page['lines'] = [['one', 'two']]
        hits = mine.literal_hits(page, 'Acme 2024')
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]['span_ids'], ['one', 'two'])
        self.assertEqual(len(hits[0]['spans']), 2)
        self.assertEqual(hits[0]['page_1based'], 2)

    def test_answer_components_are_explicit_and_structures_not_stringified(self):
        full = mine.answer_literals('10 million')
        self.assertEqual(full[0]['text'], '10 million')
        self.assertFalse(full[0]['component_only'])
        self.assertEqual(full[1]['text'], '10')
        self.assertTrue(full[1]['component_only'])
        self.assertEqual(mine.answer_literals({'answer': '10'}), [])
        self.assertEqual(mine.answer_literals(True), [])
        self.assertEqual(mine.answer_literals(float('nan')), [])
        self.assertEqual(mine.answer_literals('A very long explanation ' * 12 + 'with 10 incidents'), [])
        literals = mine.answer_literals(['ten', 20, {'value': '30'}])
        self.assertEqual(len(literals), 1)
        self.assertEqual(literals[0]['answer_path'], '/0')
        self.assertTrue(literals[0]['component_only'])
        self.assertEqual(mine.answer_literals(10)[0]['kind'], 'native_numeric_surface')
        percent = mine.answer_literals('−10%')
        self.assertEqual([item['text'] for item in percent], ['−10%', '−10'])
        self.assertTrue(percent[1]['component_only'])
        self.assertEqual(len(mine.literal_hits(synthetic_page(1, 'The rate was −10 %.'), percent[1]['text'])), 1)

    def test_different_units_are_not_canonicalized_to_full_same_answer(self):
        literals = mine.answer_literals('10 million')
        page = synthetic_page(1, 'The amount is 10 billion.')
        hits = [(item, mine.literal_hits(page, item['text'])) for item in literals]
        self.assertFalse(hits[0][1])
        self.assertTrue(hits[1][1])
        self.assertTrue(hits[1][0]['component_only'])

    def test_entity_words_can_be_distributed_or_reordered_but_none_may_be_missing(self):
        condition = dict(condition_id='c0', type='entity', text='Acme Research Department')
        page = synthetic_page(1, 'Department revenue in 2024. Research conducted by Acme.')
        profile = mine.condition_profile(page, condition)
        self.assertTrue(profile['present'])
        self.assertTrue(profile['rule_evaluable'])
        self.assertFalse(profile['exact_phrase_present'])
        self.assertTrue(profile['all_content_tokens_present'])
        self.assertFalse(mine.condition_profile(synthetic_page(1, 'Acme Department 2024'), condition)['present'])
        year = dict(condition_id='c1', type='year', text='2024')
        self.assertFalse(mine.condition_profile(synthetic_page(1, 'Acme 2023'), year)['present'])
        self.assertFalse(mine.condition_profile(synthetic_page(1, 'Acme 12024'), year)['present'])
        empty = mine.condition_profile(page, dict(condition_id='c2', type='entity', text='the'))
        self.assertFalse(empty['rule_evaluable'])
        self.assertFalse(empty['present'])
        page['native_text_status'] = 'unknown_no_valid_native_text'
        self.assertFalse(mine.condition_profile(page, condition)['rule_evaluable'])

    def test_bm25_is_full_page_and_has_registered_numeric_formula(self):
        pages = [synthetic_page(1, 'alpha alpha beta'), synthetic_page(2, 'beta')]
        scores = mine.bm25_scores(pages, 'alpha')
        expected = math.log(1 + 1.5 / 1.5) * 2 * 2.5 / (2 + 1.5 * (.25 + .75 * 3 / 2))
        self.assertAlmostEqual(scores[1], expected)
        self.assertEqual(scores[2], 0)
        self.assertEqual(mine.RULES['bm25']['k1'], 1.5)
        self.assertEqual(mine.RULES['stopwords'], sorted(mine.STOPWORDS))

    def test_wrong_question_identity_and_nonliteral_conditions_fail(self):
        case, label = case_and_label()
        source = dict(pdf_path='/synthetic.pdf', pdf_sha256=case['pdf_sha256'],
                      pages=[synthetic_page(i, 'Acme 2024 100') for i in range(1, 7)])
        label['question_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'identity'):
            mine.mine_case(case, label, source)
        case['eligibility']['explicit_conditions'][0]['text'] = 'Fabricated entity'
        with self.assertRaisesRegex(ValueError, 'substring'):
            mine.conditions(case)

    def test_question_offsets_and_native_answer_hash_are_bound(self):
        case, label = case_and_label()
        subject = case['eligibility']['explicit_conditions'][0]
        subject.update(start=case['question'].index('Acme'), end=case['question'].index('Acme') + 4)
        self.assertEqual(mine.conditions(case)[0]['text'], 'Acme')
        subject['end'] += 1
        with self.assertRaisesRegex(ValueError, 'offset'):
            mine.conditions(case)
        subject['end'] -= 1
        label['answer_sha256'] = mine.digest(100)  # Native type differs from the official string.
        source = dict(pdf_path='/synthetic.pdf', pdf_sha256=case['pdf_sha256'],
                      pages=[synthetic_page(i, 'Acme 2024 100') for i in range(1, 7)])
        with self.assertRaisesRegex(ValueError, 'answer hash'):
            mine.mine_case(case, label, source)

    def test_real_synthetic_pdf_preserves_one_based_spans_and_blank_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.pdf'
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((30, 40), 'Acme revenue in 2024 was 100.')
                pdf.new_page()
                pdf.save(path)
            source = mine.extract_pdf(path, mine.sha(path))
            self.assertEqual(source['pages'][0]['page_1based'], 1)
            self.assertTrue(source['pages'][0]['spans'][0]['source_valid'])
            self.assertTrue(mine.literal_hits(source['pages'][0], '100'))
            self.assertEqual(source['pages'][1]['page_1based'], 2)
            self.assertEqual(source['pages'][1]['native_text_status'], 'unknown_no_valid_native_text')
            with self.assertRaisesRegex(ValueError, 'frozen cohort'):
                mine.extract_pdf(path, 'wrong')

    def test_cohort_below80_is_valid_and_labels_cannot_join_by_id_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cohort, labels = [], []
            for i in range(40):
                case, label = case_and_label()
                case.update(sample_id=f'case-{i}', pdf_sha256=f'pdf-{i}')
                label.update(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'])
                cohort.append(case); labels.append(label)
            def write_inputs():
                (path/'cohort.jsonl').write_bytes(b''.join(mine.encoded(c)+b'\n' for c in cohort))
                (path/'labels.jsonl').write_bytes(b''.join(mine.encoded(c)+b'\n' for c in labels))
            write_inputs()
            actual, _ = mine.load_inputs(path/'cohort.jsonl', path/'labels.jsonl')
            self.assertEqual(len(actual), 40)
            labels[0]['pdf_sha256'] = 'foreign-pdf'
            write_inputs()
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                mine.load_inputs(path/'cohort.jsonl', path/'labels.jsonl')

    def test_mining_outputs_are_write_once_and_different_outputs_block_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'result.json'
            mine.save(path, {'a': 1})
            mine.save(path, {'a': 1})
            with self.assertRaisesRegex(ValueError, 'never overwrite'):
                mine.save(path, {'a': 2})
            self.assertEqual(json.loads(path.read_text()), {'a': 1})

    def test_synthetic_end_to_end_freeze_flat_candidates_and_exact_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, labels = [], []
            for i in range(40):
                pdf_path = root/f'{i}.pdf'
                with pymupdf.open() as pdf:
                    for year in (2024, 2023):
                        page = pdf.new_page()
                        page.insert_text((30, 40), f'Document {i}. Acme revenue in {year} was 100.')
                    pdf.save(pdf_path)
                case, label = case_and_label()
                case.update(sample_id=f'case-{i}', total_pages=2, pdf_path=str(pdf_path),
                            pdf_sha256=mine.sha(pdf_path))
                label.update(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'],
                             answer_sha256=mine.digest(label['answer']))
                if i == 0:
                    label['evidence_pages_1based'] = []
                cohort.append(case); labels.append(label)
            cohort_path, label_path = root/'cohort.jsonl', root/'labels.jsonl'
            cohort_path.write_bytes(b''.join(mine.encoded(c)+b'\n' for c in cohort))
            label_path.write_bytes(b''.join(mine.encoded(c)+b'\n' for c in labels))
            freeze_path = root/'mining_freeze.json'
            mine.save(freeze_path, dict(cohort_sha256=mine.sha(cohort_path), labels_sha256=mine.sha(label_path),
                rules_sha256=mine.digest(mine.RULES), mine_source_sha256=mine.sha(mine.__file__)))
            args = argparse.Namespace(mode='check', cohort=cohort_path, labels=label_path,
                                      freeze=freeze_path, output=root/'output')
            self.assertEqual(mine.execute(args)['status'], 'READY')
            self.assertFalse(args.output.exists())
            args.mode = 'run'
            result = mine.execute(args)
            self.assertEqual(result['questions'], 40)
            self.assertEqual(result['pdfs'], 40)
            self.assertEqual(result['candidates'], 39)
            self.assertEqual(result['unknown_cases'], 1)
            unknown_case = mine.rows(cohort_path)[0]['sample_id']
            unknown_entry = next(c for c in result['cases'] if c['sample_id'] == unknown_case)
            unknown_record = json.loads(Path(unknown_entry['path']).read_text())
            self.assertEqual(unknown_record['mining_status'], 'unknown_invalid_or_missing_reference')
            self.assertTrue(Path(unknown_record['source_index_path']).exists())
            candidates = mine.rows(result['candidates_path'])
            for candidate in candidates:
                unsigned = {k: v for k, v in candidate.items() if k != 'candidate_sha256'}
                self.assertEqual(candidate['candidate_sha256'], mine.digest(unsigned))
                self.assertEqual(mine.sha(candidate['source_index_path']), candidate['source_index_sha256'])
                self.assertEqual(set(candidate['reference_lexical']), {'1'})
            first_hash = mine.sha(args.output/'mining_index.json')
            self.assertEqual(mine.execute(args), result)
            self.assertEqual(mine.sha(args.output/'mining_index.json'), first_hash)
            freeze = json.loads(freeze_path.read_text())
            freeze['mine_source_sha256'] = 'tampered'
            freeze_path.write_bytes(mine.encoded(freeze))
            with self.assertRaisesRegex(ValueError, 'external freeze'):
                mine.execute(args)


if __name__ == '__main__':
    unittest.main()
