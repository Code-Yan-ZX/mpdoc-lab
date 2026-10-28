"""CPU checks of full-source scope, identity binding, and budget semantics."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from src.t045 import retrieval as r


def pool(count=12):
    return dict(doc_id='synthetic.pdf', pdf_sha256=r.previous.digest('pdf'),
        native_pages=[dict(page_1based=p, text='ordinary source', native_text_status='available')
                      for p in range(1, count + 1)], colqwen_scores=[0.] * count,
        visual_question_sha256=r.previous.digest('needle'), visual_pdf_sha256=r.previous.digest('pdf'),
        visual_source=dict(kind='synthetic', artifact_path='/synthetic/visual.json',
                           artifact_sha256=r.previous.digest('visual'), score_origin='synthetic_only'))


class RankingTests(unittest.TestCase):
    def test_all_pages_ranked_with_late_native_evidence_and_budget(self):
        data = pool()
        data['native_pages'][-1]['text'] = 'ordinary ' * 5000 + 'needle'
        data['colqwen_scores'][-1] = 9.
        result = r.rank('needle', 'synthetic.pdf', data, page_budget=3)
        self.assertEqual(result['selected_ranked_pages'][0], 12)
        self.assertEqual(len(result['pages']), 12)
        self.assertEqual(len(result['selected_reader_pages']), 3)
        self.assertEqual(result['selected_reader_pages'], sorted(result['selected_ranked_pages']))
        self.assertEqual(data['native_pages'][-1]['page_1based'], 12)

    def test_full_rank_ties_and_large_budget_are_deterministic(self):
        data = pool(3)
        result = r.rank('needle', 'synthetic.pdf', data, page_budget=8)
        self.assertEqual(result['rrf_ranked_pages'], [1, 2, 3])
        self.assertEqual(result['selected_reader_pages'], [1, 2, 3])
        self.assertEqual(result['rrf_ranked_pages'], r.previous.fuse_scores(
            {1: 0., 2: 0., 3: 0.}, {1: 0., 2: 0., 3: 0.}, 3)['rrf_ranked_pages'])

    def test_unknown_native_is_not_ocr_or_a_dropped_page(self):
        data = pool(3)
        data['native_pages'][2].update(text='needle', native_text_status='unknown_no_valid_native_text')
        data['colqwen_scores'][2] = 9.
        result = r.rank('needle', 'synthetic.pdf', data)
        self.assertEqual(result['pages'][2]['bm25_score'], 0)
        self.assertEqual(result['native_text_unknown_pages'], [3])
        self.assertEqual(result['colqwen_ranked_pages'][0], 3)

    def test_labels_partial_scores_and_wrong_identity_fail(self):
        base = pool(4)
        bad = []
        x = deepcopy(base); x['answer'] = 0; bad.append(x)
        x = deepcopy(base); x['native_pages'][0]['support_pages'] = [1]; bad.append(x)
        x = deepcopy(base); x['visual_source']['prediction'] = 'x'; bad.append(x)
        x = deepcopy(base); x['colqwen_scores'].pop(); bad.append(x)
        x = deepcopy(base); x['colqwen_scores'][0] = float('nan'); bad.append(x)
        x = deepcopy(base); x['colqwen_scores'][0] = True; bad.append(x)
        x = deepcopy(base); x['native_pages'][1]['page_1based'] = 1; bad.append(x)
        x = deepcopy(base); x['visual_pdf_sha256'] = r.previous.digest('other'); bad.append(x)
        x = deepcopy(base); x['visual_question_sha256'] = r.previous.digest('other'); bad.append(x)
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ValueError):
                r.rank('needle', 'synthetic.pdf', data)
        for budget in [0, -1, True, 1.5]:
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                r.rank('needle', 'synthetic.pdf', base, page_budget=budget)

    def test_legacy_projection_binds_source_and_query_without_QA_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / 'synthetic.pdf'; pdf.write_bytes(b'synthetic source identity')
            resources = root / 'docmemo_resources.json'
            resources.write_text(json.dumps(dict(cases={'q': dict(doc_id=pdf.name, question='needle',
                colqwen_scores=[1., 2.], score_source='synthetic', answer='MUST_NOT_BE_EXPOSED',
                old_final_status='MUST_NOT_BE_EXPOSED')})))
            manifest = root / 'resource_manifest.json'
            manifest.write_text(json.dumps({str(pdf): r.previous.sha(pdf), str(resources): r.previous.sha(resources)}))
            kwargs = dict(pdf_path=pdf, resource_manifest_path=manifest,
                          expected_manifest_sha256=r.previous.sha(manifest))
            result = r.load_t029_visual_scores('needle', pdf.name, 2, **kwargs)
            self.assertEqual(result['scores'], [1., 2.])
            self.assertNotIn('MUST_NOT_BE_EXPOSED', json.dumps(result))
            with self.assertRaisesRegex(ValueError, 'Exact query'):
                r.load_t029_visual_scores('new query', pdf.name, 2, **kwargs)
            pdf.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'PDF'):
                r.load_t029_visual_scores('needle', pdf.name, 2, **kwargs)


class SourceCardTests(unittest.TestCase):
    def test_equal_budget_with_context_anchors_and_source_offsets(self):
        text = ('Unit: USD millions, fiscal year 2024\n'
                'irrelevant introduction\n'
                'Revenue needle 150\n'
                'unrelated intervening line\n'
                'Note: excludes discontinued operations\n' + 'Revenue comparison\n' * 20)
        plain = r.source_card_details('Revenue needle', text, 100, False)
        context = r.source_card_details('Revenue needle', text, 100, True)
        self.assertEqual(len(plain['text']), 100)
        self.assertEqual(len(context['text']), 100)
        self.assertEqual(plain['seed_unit'], context['seed_unit'])
        self.assertIn('Unit: USD', context['text'])
        self.assertNotEqual(plain['text'], context['text'])
        for value in (plain, context):
            self.assertEqual(value['text'].rstrip('\n'),
                             '\n'.join(text[s['start']:s['end']] for s in value['spans']).rstrip('\n'))
            self.assertEqual(value['source_characters'], sum(s['end'] - s['start'] for s in value['spans']))

    def test_short_pages_no_overlap_and_boundary_budgets(self):
        for text in ['', 'short source', 'line\n' * 300, 'one long line ' * 500]:
            for budget in [1, 2, 239, 240, 1200]:
                a = r.source_card('UNSEENNEEDLE', text, budget, False)
                b = r.source_card('UNSEENNEEDLE', text, budget, True)
                self.assertEqual(len(a), min(budget, len(text)))
                self.assertEqual(a, b)
                if len(text) <= budget:
                    self.assertEqual(a, text)
        with self.assertRaises(ValueError):
            r.source_card('question', 'source', char_budget=True)


@unittest.skipUnless(importlib.util.find_spec('pymupdf'), 'Requires the existing mpdoc CPU environment')
class SourceTests(unittest.TestCase):
    def test_native_extraction_retains_last_page_and_unknown_scans(self):
        import pymupdf
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / 'native.pdf'
            with pymupdf.open() as document:
                document.new_page()
                document.new_page().insert_text((50, 50), 'FinalPageNeedle')
                document.save(pdf)
            native = r.load_native_index(pdf, r.previous.sha(pdf))
            self.assertEqual(len(native['pages']), 2)
            self.assertEqual(native['pages'][0]['native_text_status'], 'unknown_no_valid_native_text')
            self.assertIn('FinalPageNeedle', native['pages'][1]['text'])


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires the existing mpdoc CPU environment')
class CachedEmbeddingTests(unittest.TestCase):
    def test_cpu_maxsim_matches_hand_computation_and_rejects_partial_cache(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pages.pt'
            torch.save(torch.tensor([[[1., 0.], [0., 2.]], [[3., 0.], [0., 0.]]]), path)
            query = torch.tensor([[1., 0.], [0., 1.]])
            result = r.score_cached_embeddings(query, path, expected_sha256=r.previous.sha(path),
                                               total_pages=2, batch_size=1)
            self.assertEqual(result, [3., 3.])
            with self.assertRaisesRegex(ValueError, 'count'):
                r.score_cached_embeddings(query, path, expected_sha256=r.previous.sha(path), total_pages=1)


if __name__ == '__main__':
    unittest.main()
