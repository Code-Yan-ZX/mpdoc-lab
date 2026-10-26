"""Independent CPU checks of common material; all inputs are synthetic."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.t040 import prepare as p, program


class CharacterMeasurement:
    def count(self, text):
        return len(text)


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.token = dict(token_id='p1:s1:n0', span_id='p1:s1', raw='10',
                          value='10', unit_sources=[])
        self.index = dict(tokens={self.token['token_id']: self.token}, pages=[dict(
            page_1based=1, spans=[dict(span_id='p1:s1', text='Synthetic quantity 10')],
            numeric_tokens=[self.token])])
        self.case = dict(sample_id='synthetic', pdf_sha256='a'*64,
            question_sha256='b'*64, pages_for_qa=[1],
            input=dict(doc_id='synthetic.pdf', question='What is the quantity?',
                       answer='PRIVATE_LABEL_SENTINEL'),
            native_index_path=str(self.root/'native.json'),
            native_prompt_path=str(self.root/'native.txt'))
        self.write('p1:s1 Synthetic quantity 10\np1:s1:n0 raw=10 value=10 unit=unknown')

    def write(self, text):
        Path(self.case['native_index_path']).write_text(json.dumps(self.index))
        Path(self.case['native_prompt_path']).write_text(text)
        self.case['native_index_sha256'] = p.sha(self.case['native_index_path'])
        self.case['native_prompt_sha256'] = p.sha(self.case['native_prompt_path'])

    def test_common_serialization_has_question_and_source_without_label(self):
        common, projection, eligible = p.material(self.case, CharacterMeasurement())
        self.assertEqual(set(json.loads(common)),
                         {'question', 'doc_id', 'physical_pages', 'source_inventory'})
        self.assertNotIn('PRIVATE_LABEL_SENTINEL', common)
        self.assertTrue(eligible)
        self.assertEqual(projection['exposed_token_ids'], list(projection['tokens']))
        self.assertEqual(projection['tokens'], self.index['tokens'])
        self.assertEqual(projection['common_source_text_sha256'],
                         hashlib.sha256(common.encode()).hexdigest())

    def test_truncation_never_exposes_reference_from_omitted_span(self):
        missing = dict(token_id='p1:s0:n0', span_id='p1:s0', raw='99',
                       value='99', unit_sources=[])
        self.index['tokens'][missing['token_id']] = missing
        page = self.index['pages'][0]
        page['numeric_tokens'].insert(0, missing)
        page['spans'].insert(0, dict(span_id='p1:s0', text='x'*49000))
        self.write('x'*50000)
        common, projection, eligible = p.material(self.case, CharacterMeasurement())
        self.assertTrue(eligible)
        self.assertTrue(projection['source_truncated'])
        self.assertEqual(set(projection['tokens']), {self.token['token_id']})
        self.assertIn(self.token['token_id'], common)
        self.assertNotIn(missing['token_id'], common)

    def test_empty_native_inventory_remains_empty(self):
        self.index['tokens'] = {}
        self.index['pages'][0]['numeric_tokens'] = []
        self.write('Synthetic prose without numerical tokens.')
        _, projection, eligible = p.material(self.case, CharacterMeasurement())
        self.assertFalse(eligible)
        self.assertEqual(projection['tokens'], {})

    def test_changed_original_source_is_rejected(self):
        for key in ('native_index_path', 'native_prompt_path'):
            with self.subTest(key=key):
                path = Path(self.case[key]); original = path.read_bytes()
                path.write_bytes(original+b' ')
                with self.assertRaisesRegex(ValueError, 'Original source'):
                    p.material(self.case, CharacterMeasurement())
                path.write_bytes(original)

    def test_public_serialization_limit_cannot_drop_or_replace_question(self):
        case = deepcopy(self.case)
        case['input']['question'] = 'x'*49153
        with self.assertRaisesRegex(ValueError, 'Common source serialization'):
            p.material(case, CharacterMeasurement())

    def test_prompt_percent_example_executes_with_declared_semantics(self):
        output = dict(program=dict(op='return', args=[dict(literal='10', unit='percent')]),
                      answer_format='percent', unit=None, reason='Synthetic percentage')
        result = program.execute_response(json.dumps(output), 'B', {})
        self.assertEqual(result['status'], 'normal')
        self.assertEqual(result['predicted_answer'], '10%')
        output.update(program=dict(op='return', args=[dict(literal='1500000000')]),
                      answer_format=dict(type='decimal', decimal_places=2,
                                         display_scale='1000000000'))
        result = program.execute_response(json.dumps(output), 'B', {})
        self.assertEqual(result['predicted_answer'], '1.5 billion')


if __name__ == '__main__':
    unittest.main()
