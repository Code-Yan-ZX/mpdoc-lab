"""CPU checks for literal source prefixes, unknown pages and blind summaries."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from . import prepare
from .common import save, sha


class PreparationContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Tokenizer loading is CPU-only; no model weights, server or inference.
        cls.tok = prepare.tokenizer()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='t037-prepare-test-')
        self.root = Path(self.temp.name)
        self.art, self.out = self.root / 'artifacts', self.root / 'results'
        self.art.mkdir(); self.out.mkdir()
        self.patches = [patch.object(prepare, 'ART', self.art), patch.object(prepare, 'OUT', self.out),
                        patch.object(prepare, 'tokenizer', return_value=self.tok)]
        for item in self.patches:
            item.start()
        import fitz
        self.pdf = self.root / 'source.pdf'
        document = fitz.open()
        page = document.new_page()
        page.insert_text((30, 40), 'Literal document source on its own physical page.')
        document.new_page()  # An unreadable/blank native page is explicitly unknown.
        document.save(self.pdf)
        document.close()
        self.case = dict(sample_id='question_identifier_private', split='confirm', question='PRIVATE_QUESTION_SENTINEL',
                         doc_id='document_identity_private.pdf', pdf_path=str(self.pdf), pdf_sha256=sha(self.pdf))

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_unicode_source_prefix_is_literal_and_obeys_real_token_cap(self):
        cases = ['alpha beta gamma '*200, '🙂🚀漢字混合science '*100, 'e\u0301 中英🙂 '*100]
        for source in cases:
            for limit in (1, 2, 3, 4, 7, 96, 320):
                with self.subTest(source=source[:10], limit=limit):
                    result = prepare.prefix(source, limit, self.tok)
                    self.assertTrue(source.startswith(result))
                    self.assertLessEqual(len(self.tok.encode(result, add_special_tokens=False)), limit)
        self.assertEqual(prepare.prefix('short input', 320, self.tok), 'short input')

    def test_empty_native_page_is_unknown_and_valid_units_keep_real_page_anchor(self):
        receipt = prepare.extract_index([self.case])
        source = json.loads((self.art / 'source' / (self.case['sample_id'] + '.json')).read_text())
        self.assertEqual(receipt['cases'][0]['unknown_pages'], 1)
        self.assertTrue(source['pages'][0]['source_units'])
        for unit in source['pages'][0]['source_units']:
            self.assertEqual(unit['page_id'], 1)
            self.assertTrue(unit['source_valid'])
            self.assertIn(unit['text'], source['pages'][0]['native_text'])
        self.assertEqual(source['pages'][1]['source_units'], [])
        self.assertEqual(source['pages'][1]['extraction_status'], 'unknown_no_valid_native_text')
        self.assertNotIn('PRIVATE_QUESTION_SENTINEL', json.dumps(source))

    def test_punctuation_only_source_does_not_claim_valid_support(self):
        import fitz
        punctuation_pdf = self.root / 'punctuation.pdf'
        document = fitz.open()
        page = document.new_page()
        page.insert_text((30, 40), '----- ... !!!')
        document.save(punctuation_pdf)
        document.close()
        case = dict(self.case, sample_id='punctuation', split='interface', pdf_path=str(punctuation_pdf), pdf_sha256=sha(punctuation_pdf))
        prepare.extract_index([case])
        source = json.loads((self.art / 'source' / 'punctuation.json').read_text())
        self.assertEqual(source['pages'][0]['extraction_status'], 'unknown_no_valid_native_text')
        self.assertFalse(any(unit['source_valid'] is True for unit in source['pages'][0]['source_units']))
        self.assertTrue(all(unit['bbox'] is None for unit in source['pages'][0]['source_units']))

    def test_summary_jobs_contain_original_native_text_and_no_question_or_id(self):
        prepare.extract_index([self.case])
        save(self.art / 'candidates' / (self.case['sample_id'] + '.json'), dict(top_pages=[1]))
        (self.out / 'prep_gpu_sessions.jsonl').write_text('')
        prompt = self.root / 'summary_prompt.txt'
        prompt.write_text('Summarize the supplied page only.')
        processor = type('Processor', (), dict(merge_size=2,
                    get_number_of_image_patches=lambda self, height, width: 1024))()
        config = dict(endpoint='http://127.0.0.1:8037/v1', context_tokens=131072,
                      deadline_unix=time.time()+86400, gpu_limit_seconds=28800)
        with patch.object(prepare, 'SUMMARY_PROMPT', prompt), patch.object(prepare, 'config_defaults', return_value=config), \
                patch('transformers.AutoImageProcessor.from_pretrained', return_value=processor):
            prepare.summary_jobs([self.case])
        jobs = [json.loads(line) for line in (self.art / 'summary_jobs.jsonl').read_text().splitlines()]
        self.assertEqual(len(jobs), 1)
        self.assertIn('Literal document source', jobs[0]['text'])
        for private in ('PRIVATE_QUESTION_SENTINEL', self.case['sample_id'], self.case['doc_id']):
            self.assertNotIn(private, jobs[0]['text'])
        self.assertEqual(jobs[0]['page'], 1)
        self.assertEqual(jobs[0]['image']['page'], 1)
        self.assertEqual(jobs[0]['image']['dpi'], 150)
        self.assertEqual(sha(jobs[0]['image']['path']), jobs[0]['image']['sha256'])
        self.assertEqual(jobs[0]['image']['visual_tokens'], 256)

    def test_default_budget_covers_both_frozen_run_directories(self):
        with patch.object(prepare, 'study', return_value=dict(deadline_unix=time.time()+86400)):
            config = prepare.config_defaults()
        self.assertEqual(config['study_run_dirs'], [str(self.art/'interface'), str(self.art/'confirm')])
        self.assertEqual(config['study_output_dir'], str(self.out))
        self.assertEqual(config['study_generation_hard_cap'], 300)
        self.assertEqual(config['gpu_limit_seconds'], 28800)
        self.assertEqual(config['nav_max_tokens'] + config['final_max_tokens'], 16384)


if __name__ == '__main__':
    unittest.main()
