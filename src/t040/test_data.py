from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import fitz

from src.t040 import data


def row(i, pdf=None, question=None):
    return dict(sample_id=f'mmlb-{i:04}',dataset_index=i,
                input=dict(doc_id=f'doc{i}.pdf',question=question or f'What is the difference for target {i}?'),
                question_sha256='a'*64,pdf_path=f'/source/{i}.pdf',pdf_sha256=pdf or f'{i:064x}',
                known_pdf_identity_anomaly=False,known_anomaly_pdf_sha=False)


def chars(text):
    return [dict(c=c,bbox=[i,0,i+1,1]) for i,c in enumerate(text)]


class SelectionTest(unittest.TestCase):
    def test_hash_and_split_are_question_only_and_exact(self):
        population=[row(i,pdf=f'{i//2:064x}') for i in range(12)]
        eligible,chosen=data.fixed_selection(population,expected_eligible=12,sizes=(2,1,3))
        expected=hashlib.sha256(('T040-v1'+population[0]['pdf_sha256']+population[0]['input']['question']).encode()).hexdigest()
        self.assertEqual(data.selection_key(population[0]),expected)
        self.assertEqual(len({r['pdf_sha256'] for r in chosen}),6)
        self.assertEqual([r['split'] for r in chosen],['dev','dev','interface','formal','formal','formal'])
        self.assertEqual([r['sample_id'] for r in chosen],
                         [r['sample_id'] for r in data.fixed_selection(list(reversed(population)),expected_eligible=12,sizes=(2,1,3))[1]])

    def test_insufficient_pdf_no_silent_relaxation(self):
        with self.assertRaisesRegex(ValueError,'physical PDFs'):
            data.fixed_selection([row(i,pdf='a'*64) for i in range(10)],expected_eligible=10,sizes=(1,1,1))

    def test_public_projection_never_returns_scores_or_labels(self):
        source=[dict(sample_id='mmlb-0000',dataset_index=0,input={'doc_id':'x.pdf','question':'What is the ratio?'},
                     analysis_input={'answer':'SECRET'},historical_scores={'sd':0})]
        identities=[dict(sample_id='mmlb-0000',doc_id='x.pdf',question='What is the ratio?',pdf_path='/x.pdf',pdf_sha256='b'*64)]
        projected=data.public_population(source,identities)
        self.assertNotIn('SECRET',json.dumps(projected))
        self.assertNotIn('historical_scores',projected[0])
        self.assertNotIn('analysis_input',projected[0])

    def test_regex_fixed_no_semantic_cleanup(self):
        population=[row(0,question='What is the average session duration?'),
                    row(1,question='How many more cars are in the image?'),
                    row(2,question='What is the name?')]
        eligible,chosen=data.fixed_selection(population,expected_eligible=2,sizes=(1,0,1))
        self.assertEqual({r['sample_id'] for r in eligible},{'mmlb-0000','mmlb-0001'})

    def test_native_zero_and_list_preserved_after_identity_join(self):
        selected=[row(0),row(1)]
        native=[dict(doc_id=r['input']['doc_id'],question=r['input']['question'],answer=answer,
                     evidence_pages=[],answer_format='x',doc_type='x') for r,answer in zip(selected,[0,['a','b']])]
        for r in selected:r['split']='formal'
        labels=data.join_native_labels(selected,native)
        self.assertIs(type(labels[0]['input']['answer']),int)
        self.assertEqual(labels[1]['input']['answer'],['a','b'])
        native[0]['question']='replaced'
        with self.assertRaisesRegex(ValueError,'identity'):data.join_native_labels(selected,native)


class SourceTest(unittest.TestCase):
    def test_page_order_cap_invalid_and_no_replacement(self):
        selected,receipt=data.frozen_page_choice([9,2,2,True,0,8,7,6,5,4,3,1,20],10,'q',[])
        self.assertEqual(selected,[2,3,4,5,6,7,8,9])
        self.assertTrue(receipt['truncated']);self.assertFalse(receipt['fallback_used'])
        self.assertEqual(receipt['invalid_original_pages'],[True,0,20])

    def test_bm25_fallback_fixed_tie_order(self):
        selected,receipt=data.frozen_page_choice([],3,'cat',['dog','cat cat','bird'])
        self.assertEqual(selected,[1,2,3]);self.assertTrue(receipt['fallback_used'])
        self.assertEqual(data.bm25_pages('cat',['dog','cat cat','bird'],1),[2])

    def test_utf8_exact_number_and_unit_proofs(self):
        text='é revenue $1,234.50 million; rate 10%; loss (25.0); delta −3.5'
        tokens=data.numeric_tokens('p1:b0:l0:s0','p1:b0:l0',1,text,chars(text),text)
        self.assertEqual([t['value'] for t in tokens],['1234.50','10','-25.0','-3.5'])
        self.assertEqual(tokens[0]['raw'],'$1,234.50 million')
        self.assertEqual([u['unit'] for u in tokens[0]['unit_sources']],['$','million'])
        self.assertNotIn('unit_source',tokens[0])
        self.assertEqual(tokens[1]['unit_source']['unit'],'%')
        for token in tokens:
            self.assertEqual(text[token['char_start']:token['char_end']],token['raw'])
            self.assertEqual(text.encode()[token['utf8_start']:token['utf8_end']].decode(),token['raw'])
            for unit in token['unit_sources']:
                self.assertEqual(text[unit['char_start']:unit['char_end']],unit['raw'])
                self.assertTrue(unit['verified']);self.assertEqual(unit['source_span_id'],token['span_id'])

    def test_no_semantic_unit_inference(self):
        text='USD millions header\n2021 42'
        tokens=data.numeric_tokens('s','l',1,text,chars(text),text)
        self.assertEqual(len(tokens),2)
        self.assertTrue(all(t['unit_sources']==[] for t in tokens))

    def test_synthetic_pdf_exact_spans_word_geometry_and_ids(self):
        document=fitz.open();page=document.new_page();page.insert_text((40,50),'Revenue $125 million. Rate 20%.')
        index,raw=data.page_index(page,7)
        self.assertEqual(index['page_1based'],7)
        self.assertEqual([t['raw'] for t in index['numeric_tokens']],['$125 million','20%'])
        self.assertTrue(index['words'])
        self.assertTrue(all(t['token_id'].startswith('p7:') for t in index['numeric_tokens']))
        for span in index['spans']:
            self.assertEqual(span['text'],''.join(char['c'] for char in span['chars']))
        inventory=data.prompt_inventory({'pages':[index]})
        self.assertIn('Revenue',inventory);self.assertIn(index['numeric_tokens'][0]['token_id'],inventory)
        document.close()

    def test_frozen_output_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'receipt.json';data.save_new(p,{'a':1});data.save_new(p,{'a':1})
            with self.assertRaisesRegex(ValueError,'Frozen output differs'):data.save_new(p,{'a':2})


if __name__=='__main__':unittest.main()
