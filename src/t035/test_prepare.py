"""Source-only selector and measured rendering contracts; CPU and no API."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import fitz

from .prepare import automatic_regions, equal_crop_budgets, fit_to_budget, local_text


class SourceSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='t035-selector-test-')
        self.pdf = Path(self.temp.name) / 'source.pdf'
        document = fitz.open()
        page = document.new_page(width=600, height=800)
        page.insert_text((60, 120), 'Device Category Sessions Avg Duration desktop mobile tablet')
        page.insert_text((60, 420), 'Unrelated geology strata mineral observations')
        document.save(self.pdf)
        document.close()
        self.cache = dict(regions=[dict(id='one', page=1, bbox=[50, 90, 550, 160],
                                        text='Device Category Sessions Avg Duration desktop mobile tablet', role='table'),
                                   dict(id='two', page=1, bbox=[50, 390, 550, 450],
                                        text='Unrelated geology strata mineral observations', role='text')],
                          groups=[dict(id='table', page=1, bbox=[50, 90, 550, 160], members=['one'], relation='table_value_header_stub'),
                                  dict(id='duplicate', page=1, bbox=[50, 90, 550, 160], members=['one'], relation='table_value_header_stub'),
                                  dict(id='other', page=1, bbox=[50, 390, 550, 450], members=['two'], relation='single_region')])

    def tearDown(self):
        self.temp.cleanup()

    def test_selector_uses_question_source_groups_and_suppresses_overlap(self):
        result = automatic_regions('What is desktop Avg Duration?', [1], self.pdf, self.cache)
        self.assertEqual(result['regions'][0]['id'], 'duplicate')
        self.assertEqual(len(result['regions']), 2)
        self.assertIn('desktop', result['regions'][0]['native_text'])
        self.assertEqual(result['automatic_model_calls'], 0)

    def test_private_and_oracle_canaries_cannot_change_automatic_selection(self):
        before = automatic_regions('desktop duration', [1], self.pdf, self.cache)
        changed = copy.deepcopy(self.cache)
        changed['evaluation_only'] = dict(answer='PRIVATE_WRONG_ANSWER', historical_score=1)
        changed['oracle_annotations'] = [dict(page=1, bbox_normalized=[0, .9, 1, 1], transcription='PRIVATE_ORACLE')]
        after = automatic_regions('desktop duration', [1], self.pdf, changed)
        before.pop('preprocessing_seconds'); after.pop('preprocessing_seconds')
        self.assertEqual(before, after)
        self.assertNotIn('PRIVATE', str(after))

    def test_common_allocation_and_no_silent_text_truncation(self):
        self.assertEqual(equal_crop_budgets(1001, 4), [251, 250, 250, 250])
        self.assertEqual(sum(equal_crop_budgets(1001, 4)), 1001)
        region = dict(page=1, bbox_normalized=[0, 0, 1, 1], native_text='x' * 24000)
        with self.assertRaisesRegex(ValueError, 'no silent truncation'):
            local_text([region], 'native_text')

    def test_fitting_preserves_aspect_and_actual_budget(self):
        class Processor:
            merge_size = 2
            def get_number_of_image_patches(self, height, width):
                return max(256, 4 * (height // 32) * (width // 32))
        source = Image.new('RGB', (1600, 1200), 'white')
        result = fit_to_budget(source, 1000, Processor())
        self.assertLessEqual(Processor().get_number_of_image_patches(result.height, result.width) // 4, 1000)
        self.assertLess(abs(result.width / result.height - source.width / source.height), .003)
        self.assertLess(result.width, source.width)


if __name__ == '__main__':
    unittest.main()
