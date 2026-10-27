"""CPU checks for the source intervention and matched reader contract."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from .data import eligibility, source_index
from .method import build_initial, build_final, select_pages


def source(pages, edges=()):
    return dict(pages=[dict(page=i+1,text=text) for i,text in enumerate(pages)],
                structure_edges=list(edges))


class SelectorTests(unittest.TestCase):
    def test_question_rule_is_explicit_and_local_exclusion_predeclared(self):
        self.assertEqual(eligibility('How many more records are in the report?'), [])
        self.assertEqual(eligibility('How many records are in Figure 2 of the report?'), [])
        self.assertEqual(eligibility('How many records are in the report?'), ['count_global'])
        self.assertEqual(eligibility('List all institutions.'), ['enumeration'])

    def test_no_structure_is_exact_neutral_and_uses_full_document_bm25(self):
        index=source(['intro','unrelated','unrelated','unrelated','unrelated','unique university exchange'])
        result=select_pages('List all university exchange partners', [1], index, maximum=2)
        self.assertEqual(result['B'],result['C'])
        self.assertIn(6,result['B'])
        self.assertFalse(result['source_structure_available'])

    def test_source_edge_changes_selection_without_extra_pages_or_calls(self):
        edge=dict(from_page=1,to_page=7,kind='explicit_continuation_marker',strength=3.,
                  support=[dict(id='p7:l0',text='Table 1 (continued)')])
        result=select_pages('count records',[1],source(['']*7,[edge]),maximum=4)
        self.assertEqual(len(result['B']),len(result['C']))
        self.assertNotIn(7,result['B']);self.assertIn(7,result['C'])
        self.assertTrue(result['selections_differ'])
        self.assertEqual(result['selected_edges'],[edge])

    def test_foreign_structure_edge_rejected(self):
        with self.assertRaises(ValueError):
            select_pages('q',[1],source(['x'],[dict(from_page=1,to_page=4,strength=3)]))

    def test_continuation_signal_is_traceable_to_native_source(self):
        import pymupdf
        pdf=pymupdf.open()
        for text in ('Table 7 Data\nA B C\n1 10 20\n2 11 21\n3 12 22',
                     'Table 7 Data (continued)\nA B C\n4 13 23\n5 14 24\n6 15 25'):
            page=pdf.new_page();page.insert_text((40,40),text)
        index=source_index(pdf,'example-hash');pdf.close()
        edges=[e for e in index['structure_edges'] if e['kind']=='repeated_adjacent_caption_id']
        self.assertEqual(len(edges),2)
        self.assertTrue(all(e['support'][0]['text'].startswith('Table 7')for e in edges))
        self.assertEqual(index['pages'][1]['continuation_markers'][0]['text'],'Table 7 Data (continued)')


class MessageTests(unittest.TestCase):
    def make_case(self,directory,b=(2,),c=(3,)):
        payload=dict(messages=[dict(role='user',content=[dict(type='text',text=(
            '<question>List all records.</question>\n<document_summary>same original summary</document_summary>'
            '\n<retrieved_pages>1</retrieved_pages>\nKeep original answer schema.'
        )),dict(type='image_url',image_url=dict(url='data:image/png;base64,AA==',detail='high'))])])
        path=Path(directory)/'payload.json';body=json.dumps(payload).encode();path.write_bytes(body)
        return dict(input=dict(doc_id='source.pdf',question='List all records.',answer='SECRET LABEL'),
                    images=[dict(page=p)for p in (1,2,3)],source_qa_payload_path=str(path),
                    source_qa_payload_sha256=hashlib.sha256(body).hexdigest(),
                    method_context=dict(original_pages=[1],selected_pages=dict(B=list(b),C=list(c))))

    def test_reader_instruction_same_between_B_and_C_and_no_labels(self):
        with tempfile.TemporaryDirectory()as directory:
            case=self.make_case(directory)
            b=build_initial(case,'B');c=build_initial(case,'C')
            self.assertEqual(b[0]['content'][0]['text'].split('Additional physical')[0],
                             c[0]['content'][0]['text'].split('Additional physical')[0])
            self.assertNotIn('SECRET LABEL',json.dumps(b)+json.dumps(c))
            for arm,pno in [('B',2),('C',3)]:
                final=build_final(case,arm,'ordinary notes')
                self.assertIn(f'<retrieved_pages>1, {pno}',final[0]['content'][0]['text'])
                self.assertIn('same original summary',final[0]['content'][0]['text'])
                self.assertEqual([p['page']for p in final[0]['content']if p['type']=='image_ref'],[1,pno])
                self.assertNotIn('SECRET LABEL',json.dumps(final))

    def test_no_trigger_B_C_messages_identical(self):
        with tempfile.TemporaryDirectory()as directory:
            case=self.make_case(directory,b=(2,),c=(2,))
            self.assertEqual(build_initial(case,'B'),build_initial(case,'C'))
            self.assertEqual(build_final(case,'B','notes'),build_final(case,'C','notes'))

    def test_unwhitelisted_page_rejected(self):
        with tempfile.TemporaryDirectory()as directory:
            case=self.make_case(directory,c=(4,))
            with self.assertRaises(ValueError):build_initial(case,'C')

    def test_A_initial_is_baseline_final_is_none(self):
        with tempfile.TemporaryDirectory()as directory:
            case=self.make_case(directory)
            initial=build_initial(case,'A')
            self.assertEqual([p['page']for p in initial[0]['content']if p['type']=='image_ref'],[1])
            self.assertIsNone(build_final(case,'A','original baseline answer'))

    def test_D_over_context_fallback_is_exact_B(self):
        with tempfile.TemporaryDirectory()as directory:
            case=self.make_case(directory)
            case['method_context']['D_execution_arm']='B'
            self.assertEqual(build_initial(case,'D'),build_initial(case,'B'))
            self.assertEqual(build_final(case,'D','same notes'),build_final(case,'B','same notes'))


if __name__=='__main__':unittest.main()
