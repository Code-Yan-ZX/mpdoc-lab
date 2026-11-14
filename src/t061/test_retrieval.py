"""CPU tests for actual allocation/crop interventions, never model accuracy."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import retrieval as r


class FakeAPI:
    def __init__(self, proposal=None):
        self.calls = []
        self.proposal = proposal or {'page': 1, 'bbox': [.4, .4, .7, .65]}

    def ask(self, case, stage, prompt, pages, images=None, max_tokens=2048, temperature=0):
        self.calls.append({'stage': stage, 'prompt': prompt, 'pages': pages[:],
                           'images': list(images or []), 'max_tokens': max_tokens, 'temperature': temperature})
        parsed = self.proposal if stage == 'r5_shared_proposal' else {'answer': 'test answer'}
        return {'parsed': parsed, 'finish_reason': 'stop', 'request_id': len(self.calls)}


def case(n=6):
    return {'sample_id': 'test-case', 'doc_id': 'doc', 'pdf_sha256': 'test-hash',
            'question': 'Compare revenue in 2021 and 2022.', 'n_pages': n,
            'candidate_pages': list(range(1, n+1)),
            'summaries': {str(p): '' for p in range(1, n+1)},
            'native_texts': {str(p): '' for p in range(1, n+1)},
            'native_blocks': {str(p): [] for p in range(1, n+1)}}


class RetrievalTests(unittest.TestCase):
    def test_slots_year_dependency_changes_pages_without_gt(self):
        c = case()
        c['summaries'].update({'1': 'compare revenue 2021', '2': 'compare revenue 2021',
                               '3': 'compare revenue 2021', '4': '2022'})
        ordinary, a = r.choose_slots(c, False)
        treated, b = r.choose_slots(c, True)
        self.assertEqual(ordinary, [1, 2, 3])
        self.assertIn(4, treated)
        self.assertEqual(len(treated), 3)
        self.assertEqual(a['same_candidate_pool'], b['same_candidate_pool'])
        self.assertEqual({x['text'] for x in b['slots'] if x['kind']=='year'}, {'2021', '2022'})

    def test_quoted_entity_facets_are_preserved(self):
        slots = r.question_slots('Compare "North America" with "South America" in 2022.')
        self.assertEqual([s['text'] for s in slots if s['kind']=='quoted_entity'],
                         ['North America', 'South America'])

    def test_channel_quota_allocates_actual_unique_sources(self):
        c = case()
        c['question'] = 'xylophone'
        c['native_texts']['6'] = 'xylophone'
        c['summaries']['5'] = 'xylophone'
        ordinary, a = r.choose_channels(c, False)
        treated, b = r.choose_channels(c, True)
        self.assertEqual(treated, [1, 6, 5])
        self.assertNotEqual(ordinary, treated)
        self.assertEqual(len(set(treated)), 3)
        self.assertEqual(a['same_candidate_pool'], b['same_candidate_pool'])

    def test_scope_appendix_changes_actual_page_allocation(self):
        c = case()
        c['question'] = 'How many figures are in the appendix?'
        c['native_texts'] = {'1': 'Figures main text figures', '2': 'Figures main text figures',
                             '3': 'Figures main text figures', '4': 'Appendix A\nfigures',
                             '5': 'Supplemental content', '6': 'Supplemental content'}
        ordinary, a = r.choose_scope(c, False)
        treated, b = r.choose_scope(c, True)
        self.assertNotEqual(ordinary, treated)
        self.assertEqual(set(treated), {4,5,6})
        self.assertEqual(b['scope']['type'], 'appendix')
        self.assertFalse(b['scope_is_certified'])
        self.assertEqual(a['same_candidate_pool'], b['same_candidate_pool'])

    def test_scope_unknown_noop_and_no_gold_inference(self):
        c = case()
        a, _ = r.choose_scope(c, False)
        b, d = r.choose_scope(c, True)
        self.assertEqual(a, b)
        self.assertEqual(d['scope']['type'], 'no_detectable_explicit_scope')

    def test_printed_pages_come_from_footer_mapping(self):
        c = case()
        c['question'] = 'What appears on printed pages 10 to 12?'
        for physical, printed in [(2, 10), (3, 11), (4, 12)]:
            c['native_blocks'][str(physical)] = [{'bbox': [.4,.94,.6,.99], 'text': str(printed)}]
        result = r.infer_scope(c)
        self.assertEqual(result['scope_pages'], [2,3,4])
        self.assertEqual(result['type'], 'printed_page_range')

    def test_specific_appendix_ends_at_next_appendix(self):
        c = case(7)
        c['question'] = 'What is listed in Appendix A?'
        c['native_texts'].update({'3': 'Appendix A\nMethods', '6': 'Appendix B\nResults'})
        scope = r.infer_scope(c)
        self.assertEqual(scope['scope_pages'], [3,4,5])

    def test_continuation_closure_changes_nonadjacent_page(self):
        c = case()
        c['question'] = 'What was the revenue in Table 7?'
        c['native_texts'].update({'1': 'Table 7\nRevenue revenue revenue',
                                 '2': 'Unrelated letter', '3': 'Table 7 (continued)\nRevenue',
                                 '4': 'Footnote: revenue units million', '5': 'Bibliography'})
        a, _ = r.choose_closure(c, False)
        b, d = r.choose_closure(c, True)
        self.assertEqual(a, [1,2,3])
        self.assertNotEqual(a, b)
        self.assertIn(3, b)
        self.assertTrue(d['edge_scores'][3]['same_table_id'])
        self.assertEqual(len(set(b)), 3)

    def test_pairs_share_reader_instruction_stage_and_cost(self):
        c = case()
        c['summaries'].update({'1': 'compare revenue 2021', '2': 'compare revenue 2021',
                               '3': 'compare revenue 2021', '4': '2022'})
        with tempfile.TemporaryDirectory() as td:
            for a, b in [('r1_sum','r1_minimax'), ('r2_rrf','r2_quota'),
                         ('r3_open','r3_scope'), ('r4_neighbor','r4_closure')]:
                apis = [FakeAPI(), FakeAPI()]
                results = [r.run(c, api, arm, td) for api, arm in zip(apis, [a,b])]
                self.assertTrue(all(x['valid'] for x in results))
                self.assertEqual(len(apis[0].calls), 1)
                self.assertEqual(len(apis[1].calls), 1)
                for field in ['stage', 'prompt', 'max_tokens', 'temperature']:
                    self.assertEqual(apis[0].calls[0][field], apis[1].calls[0][field])
                self.assertEqual(len(apis[0].calls[0]['pages']), 3)
                self.assertEqual(len(apis[1].calls[0]['pages']), 3)
                self.assertTrue((Path(td)/(a+'_mechanism.json')).exists())
                self.assertFalse(results[0]['mechanism']['private_label_access'])

    def test_input_unchanged_and_private_labels_rejected(self):
        c = case()
        before = copy.deepcopy(c)
        with tempfile.TemporaryDirectory() as td:
            r.run(c, FakeAPI(), 'r1_sum', td)
            self.assertEqual(c, before)
            for label in ('answer','evidence_pages','historical_scores'):
                bad = dict(c, **{label: 'DO_NOT_USE'})
                api = FakeAPI()
                with self.assertRaises(ValueError):
                    r.run(bad, api, 'r1_sum', td)
                self.assertEqual(api.calls, [])

    def test_crop_roles_select_real_context_outside_focal_region(self):
        c = case()
        c['native_blocks']['1'] = [
            {'bbox': [.4,.1,.7,.2], 'text': 'Revenue 2022 (million)'},
            {'bbox': [.1,.4,.3,.6], 'text': 'North America'},
            {'bbox': [.4,.4,.7,.6], 'text': '100'}]
        box = [.4,.4,.7,.65]
        a, da = r.choose_crop_boxes(c, 1, box, False)
        b, db = r.choose_crop_boxes(c, 1, box, True)
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a, b)
        self.assertEqual(len(b), 3)
        self.assertEqual({v['role'] for v in db['relation_blocks']}, {'row_label', 'column_header'})
        self.assertEqual(db['pixel_budget_per_arm'], da['pixel_budget_per_arm'])
        self.assertTrue(all(r.valid_box(v) for v in b))

    def test_invalid_proposal_is_known_failure_without_fake_crops(self):
        c = case()
        api = FakeAPI({'page': 20, 'bbox': [.1,.2,.3,.4]})
        with tempfile.TemporaryDirectory() as td:
            result = r.run(c, api, 'r5_context', td)
        self.assertFalse(result['valid'])
        self.assertEqual(len(api.calls), 1)
        self.assertEqual(result['mechanism']['failure'], 'invalid_shared_region_proposal')

    def test_box_rejects_boolean_nan_reversal_and_outside(self):
        for bbox in ([True,.2,.3,.4], [.1,float('nan'),.3,.4], [.8,.2,.3,.4], [-.1,.2,.3,.4]):
            self.assertFalse(r.valid_box(bbox))
        self.assertTrue(r.valid_box([.1,.2,.3,.4]))

    def test_short_documents_respect_physical_pages(self):
        for n in [1,2]:
            c = case(n)
            c['candidate_pages'] = [True, 0, 1, 1, 20, *range(1,n+1)]
            with tempfile.TemporaryDirectory() as td:
                for arm in r.ARMS[:8]:
                    api = FakeAPI()
                    result = r.run(c, api, arm, td)
                    self.assertEqual(len(api.calls[0]['pages']), n)
                    self.assertTrue(all(type(p) is int and 1 <= p <= n for p in api.calls[0]['pages']))
                    self.assertTrue(result['valid'])

    def test_real_pdf_crops_have_equal_pixels_and_preserve_source_mapping(self):
        import fitz
        from PIL import Image, ImageChops
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf_path = root/'source.pdf'
            pdf = fitz.open()
            page = pdf.new_page(width=400, height=400)
            page.draw_rect(fitz.Rect(0,0,400,130), color=(1,0,0), fill=(1,0,0))
            page.draw_rect(fitz.Rect(0,130,130,300), color=(0,1,0), fill=(0,1,0))
            page.draw_rect(fitz.Rect(160,160,280,260), color=(0,0,1), fill=(0,0,1))
            pdf.save(pdf_path)
            pdf.close()
            c = case(1)
            c['pdf_path'] = str(pdf_path)
            c['native_blocks']['1'] = [
                {'bbox': [.4,.1,.7,.2], 'text': 'Revenue 2022 (million)'},
                {'bbox': [.1,.4,.3,.6], 'text': 'North America'}]
            apis = [FakeAPI(), FakeAPI()]
            with patch.object(r, 'ART', root/'owned'):
                results = [r.run(c, api, arm, root/'work') for api, arm in zip(apis, ['r5_zoom','r5_context'])]
            self.assertEqual(apis[0].calls[0], apis[1].calls[0])
            self.assertEqual([len(x.calls) for x in apis], [2,2])
            self.assertTrue(all(x['valid'] for x in results))
            for result in results:
                mappings = result['mechanism']['image_mapping']
                self.assertEqual(len(mappings), 3)
                self.assertEqual(sum(m['width']*m['height'] for m in mappings), 3*768*768)
                for m in mappings:
                    self.assertEqual(m['source_page'], 1)
                    with Image.open(m['path']) as im:
                        self.assertEqual(im.size, (768,768))
                    self.assertEqual(r.sha(m['path']), m['sha256'])
            # Focal observations agree; subsequent actual wire images differ.
            a = results[0]['mechanism']['image_mapping']
            b = results[1]['mechanism']['image_mapping']
            self.assertEqual(a[0]['sha256'], b[0]['sha256'])
            self.assertNotEqual([v['sha256'] for v in a], [v['sha256'] for v in b])
            self.assertTrue(results[1]['mechanism']['intervention_active'])


if __name__ == '__main__':
    unittest.main()
