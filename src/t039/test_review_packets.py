"""Mechanical source/render/hash/order checks on generated PDFs only."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pymupdf

from src.t039 import audit, mine, review_packets as packets


def fixture(root, invalid_first=False, annotation=None):
    cohort, labels, case_entries, flat = [], {}, [], []
    for i in range(2):
        pdf_path = root/f'original-{i}.pdf'
        with pymupdf.open() as pdf:
            for year, amount in [(2024, 100), (2023, 100), (2024, 200)]:
                page = pdf.new_page(width=300, height=180)
                page.insert_text((20, 30), f'Document {i}: Acme revenue in {year}: {amount}')
            pdf.save(pdf_path)
        question = 'What was Acme revenue in 2024?'
        case = dict(sample_id=f'case-{i}', doc_id=pdf_path.name, pdf_path=str(pdf_path),
            pdf_sha256=mine.sha(pdf_path), question=question, question_sha256=mine.digest(question),
            total_pages=3, eligibility=dict(explicit_conditions=[
                dict(type='entity', text='Acme', start=9, end=13),
                dict(type='year', text='2024', start=25, end=29),
                dict(type='metric', text='revenue', start=14, end=21)]))
        label = dict(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'],
            question_sha256=case['question_sha256'], answer='100', answer_sha256=mine.digest('100'),
            evidence_pages_1based=[1])
        if i == 0 and invalid_first:
            label['evidence_pages_1based'] = annotation
        cohort.append(case); labels[case['sample_id']] = label
        source = mine.extract_pdf(pdf_path, case['pdf_sha256'])
        source_path = root/f'source-{i}.json'
        mine.save(source_path, source)
        result = mine.mine_case(case, label, source)
        result.update(source_index_path=str(source_path), source_index_sha256=mine.sha(source_path))
        for candidate in result['candidates']:
            candidate.pop('candidate_sha256')
            candidate.update(source_index_path=str(source_path), source_index_sha256=mine.sha(source_path))
            candidate['candidate_sha256'] = audit.canonical_sha256(candidate)
        result_path = root/f'case-{i}.json'
        mine.save(result_path, result)
        case_entries.append(dict(sample_id=case['sample_id'], path=str(result_path), sha256=mine.sha(result_path)))
        flat.extend(result['candidates'])
    flat_path = root/'candidates.jsonl'
    packets.write_rows_once(flat_path, flat)
    index_path = root/'mining_index.json'
    mine.save(index_path, dict(rules_sha256=mine.digest(mine.RULES), questions=2, cases=case_entries,
        candidates=len(flat), candidates_path=str(flat_path), candidates_sha256=mine.sha(flat_path)))
    return cohort, labels, flat, index_path


class PacketTests(unittest.TestCase):
    def test_round_robin_spreads_pdfs_and_within_pdf_uses_slot_then_id(self):
        slots = packets.ORDER_RULES['slots']
        candidates = [dict(candidate_id=cid, pdf_sha256=pdf, selection_slot=slots[slot])
            for cid, pdf, slot in [('z', 'pdf-a', 3), ('a', 'pdf-a', 0), ('b', 'pdf-b', 1),
                                  ('c', 'pdf-a', 0), ('d', 'pdf-b', 2)]]
        ordered = packets.review_order(candidates)
        self.assertEqual(len({c['pdf_sha256'] for c in ordered[:2]}), 2)
        self.assertEqual([c['candidate_id'] for c in ordered if c['pdf_sha256'] == 'pdf-a'], ['a', 'c', 'z'])
        self.assertEqual(packets.review_order(list(reversed(candidates))), ordered)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            packets.review_order(candidates + [candidates[0]])

    def test_focus_joins_question_spans_and_does_not_infer_unit_or_source_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            cohort, labels, candidates, index_path = fixture(Path(directory))
            focus = packets.canonical_focus(cohort[0])
            self.assertEqual(focus, dict(subject='Acme', time='2024', metric='revenue',
                                         scope=None, unit=None, polarity=None))
            self.assertNotIn('100', focus.values())

    def test_full_packets_bind_exact_physical_render_and_leave_all_reviews_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, labels, candidates, index_path = fixture(root)
            output = root/'packets'
            result = packets.build_packets(cohort, labels, index_path, output, ['first', 'second'])
            self.assertEqual(result['candidate_count'], 4)
            self.assertEqual(result['rendered_pages'], 6)
            manifest = mine.rows(result['packet_manifest_path'])
            self.assertEqual(len({r['pdf_sha256'] for r in manifest[:2]}), 2)
            for row in manifest:
                self.assertEqual(mine.sha(row['review_input_path']), row['review_input_sha256'])
                packet = packets.read(row['review_input_path'])
                self.assertEqual(mine.sha(packet['case_packet_path']), packet['case_packet_sha256'])
                case_packet = packets.read(packet['case_packet_path'])
                self.assertEqual(len(case_packet['all_native_pages']), 3)
                self.assertEqual(case_packet['official_training_label']['answer'], '100')
                candidate = packet['candidate']
                self.assertEqual(candidate['candidate_sha256'], audit.canonical_sha256(candidate))
                with pymupdf.open(candidate['pdf_path']) as pdf:
                    for image in packet['available_original_pages']:
                        actual = pdf[image['page_id']-1].get_pixmap(dpi=150, colorspace=pymupdf.csRGB,
                                                                   alpha=False).tobytes('png')
                        self.assertEqual(hashlib.sha256(actual).hexdigest(), image['render_sha256'])
            for reviewer in ('first', 'second'):
                for review in mine.rows(output/'templates'/f'{reviewer}.jsonl'):
                    self.assertEqual(set(review['judgments'].values()), {'unknown'})
                    self.assertTrue(all(v is None for v in review['independence'].values()))
                    self.assertEqual(review['viewed_pages'], [])
                    self.assertIsNone(review['positive_anchor_page_id'])
                    self.assertIsNone(review['reviewed_at_utc'])
                    self.assertEqual(review['certification_level'], 'unknown')
            self.assertEqual(packets.build_packets(cohort, labels, index_path, output, ['first', 'second']), result)

    def test_changed_native_source_or_render_blocks_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, labels, candidates, index_path = fixture(root)
            output = root/'packets'
            result = packets.build_packets(cohort, labels, index_path, output, ['first', 'second'])
            pair = packets.read(mine.rows(result['packet_manifest_path'])[0]['review_input_path'])
            Path(pair['available_original_pages'][0]['render_path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'render differs'):
                packets.build_packets(cohort, labels, index_path, output, ['first', 'second'])
            source_path = Path(candidates[0]['source_index_path'])
            source_path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'source index changed'):
                packets.load_mining(cohort, labels, index_path)

    def test_unproductive_case_still_renders_reference_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, labels, candidates, index_path = fixture(root)
            catalog = packets.render_original_pages(cohort, [], root/'renders-only',
                {case['sample_id']: [1] for case in cohort})
            self.assertEqual(len(catalog), 2)

    def test_invalid_reference_packet_renders_only_valid_subset_without_positive_claim(self):
        for annotation, expected_reference_renders in [([], []), (None, []),
                ([1, 99, 1, '2'], [1]), ([0, 2.0, True], [])]:
            with self.subTest(annotation=annotation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cohort, labels, candidates, index_path = fixture(root, True, annotation)
                result = packets.build_packets(cohort, labels, index_path, root/'packets', ['first', 'second'])
                self.assertEqual(result['case_count'], 2)
                self.assertEqual(result['unknown_cases'], 1)
                self.assertEqual(result['candidate_count'], 2)
                first = packets.read(root/'packets/cases'/f"{mine.digest(cohort[0]['sample_id'])}.json")
                self.assertEqual(first['reference_annotation_native'], annotation)
                self.assertEqual(first['reference_page_ids'], [])
                self.assertEqual(first['unknown_candidates'], [])
                self.assertEqual(first['reference_render_page_ids'], expected_reference_renders)
                self.assertEqual([p['page_id'] for p in first['available_original_pages']], expected_reference_renders)
                self.assertEqual(len(first['all_native_pages']), 3)
                self.assertEqual(first['mining_status'], 'unknown_invalid_or_missing_reference')
                self.assertTrue(all(row['sample_id'] == cohort[1]['sample_id']
                                    for row in mine.rows(result['packet_manifest_path'])))


if __name__ == '__main__':
    unittest.main()
