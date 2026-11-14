"""Contract and mechanism tests for budgeted baseline adapters."""
from __future__ import annotations

import unittest
from copy import deepcopy

from . import baselines as b


CASE = {'sample_id':'contract', 'doc_id':'test.pdf', 'question':'What is the ratio in 2020?',
        'n_pages':5, 'candidate_pages':[3, 1, 4, 2, 5],
        'summaries':{'1':'2020 revenue table', '2':'2021 revenues', '3':'2020 income and assets',
                     '4':'appendix', '5':'conclusions'}}


class Fake:
    def __init__(self):
        self.calls=[]
    def ask(self, case, stage, prompt, pages, max_tokens=2048, temperature=0):
        self.calls.append({'stage':stage,'pages':pages, 'prompt':prompt})
        if stage.endswith('navigation'):
            value={'pages':[3,1], 'overview':'Find ratio'}
        elif stage.startswith('doclens_sample'):
            value={'analysis':'page 1 gives 2 and 4', 'prediction':'0.5'}
        elif stage == 'doclens_adjudicate':
            value={'analysis':'supported observation', 'prediction':'0.5'}
        elif stage == 'docmemo_first_read':
            value={'answer':'0.5','useful_pages':[1], 'irrelevant_pages':[3],
                   'missing':'definition','notes':'2 divided by 4 on page 1'}
        elif stage == 'docmemo_second_read':
            value={'answer':'0.5','notes':'same definition'}
        elif stage == 'docatlas_local_search':
            value={'query':'2020 ratio revenue'}
        elif stage == 'docatlas_local_read_note':
            value={'notes':'page 1 has 2 and 4', 'next_query':'appendix definition','answer':'0.5'}
        elif stage == 'docatlas_local_second_read':
            value={'notes':'definition agrees'}
        elif stage.startswith('docpilot_local_step_'):
            i=int(stage.rsplit('_',1)[1])
            value=({'action':'search','query':'2020 revenues'}, {'action':'read','pages':[1]},
                   {'action':'calculate','expression':'2/4','notes':'page 1 gives 2 and 4'},
                   {'action':'finish','answer':'0.5'})[min(i,3)]
        else:
            value={'answer':'0.5'}
        return {'parsed':value, 'text':'', 'request_id':len(self.calls), 'finish_reason':'stop'}


class Tests(unittest.TestCase):
    def test_all_controls_use_bounded_calls_and_real_page_actions(self):
        for arm in b.ARMS:
            api=Fake()
            result=b.run(CASE,api,arm)
            self.assertTrue(result['valid'], arm)
            self.assertEqual(result['answer'],'0.5')
            self.assertLessEqual(len(api.calls),6)
            self.assertTrue(any(call['pages'] for call in api.calls), arm)
            self.assertTrue(all(len(call['pages']) <= 3 for call in api.calls))
            self.assertTrue(result['mechanism']['baseline']['deviations'])
            if arm == 'b_docatlas_protocol':
                self.assertFalse(result['mechanism']['baseline']['official_harness_executed'])
                self.assertTrue(all(x['source']=='mutable_nodes' for x in result['mechanism']['search_receipts']))
                self.assertNotEqual(result['mechanism']['search_receipts'][0]['queried_snapshot_sha256'],
                                    result['mechanism']['search_receipts'][1]['queried_snapshot_sha256'])
                self.assertNotEqual(result['mechanism']['mutable_node_hash_before'],
                                    result['mechanism']['mutable_node_hash_after'])
            if arm == 'b_docpilot_prompt':
                tools=result['mechanism']['tool_history']
                self.assertEqual(tools[2]['result'], '0.5')

    def test_search_reads_mutated_tree_and_receipts_bind_exact_snapshot(self):
        nodes={p: CASE['summaries'][str(p)] for p in CASE['candidate_pages']}
        before, first=b.search(CASE,'unique_source_fact',node_texts=nodes,return_receipt=True,limit=1)
        nodes[5]+=' unique_source_fact'
        after, second=b.search(CASE,'unique_source_fact',node_texts=nodes,return_receipt=True,limit=1)
        self.assertNotEqual(before,after)
        self.assertEqual(after,[5])
        self.assertEqual(second['scores'][5],1)
        self.assertNotEqual(first['queried_snapshot_sha256'],second['queried_snapshot_sha256'])
        static=b.search(CASE,'unique_source_fact',limit=1)
        self.assertEqual(before,static)

    def test_pages_do_not_convert_boolean_or_unknown_pages(self):
        self.assertEqual(b.valid_pages([True,False,1,5,6,1],CASE),[1,5])
        self.assertEqual(b.valid_pages('[3,1]',CASE,allowed=[1]),[1])
        self.assertEqual(b.valid_pages('not JSON',CASE),[])

    def test_private_fields_rejected_before_request(self):
        for key in ('answer','evidence_pages','truth','historical_scores'):
            case={**CASE,key:'forbidden'}
            api=Fake()
            with self.assertRaises(ValueError): b.run(case,api,'b_simpledoc')
            self.assertEqual(api.calls,[])

    def test_docmemo_spatial_propagation_changes_neighbor_alpha_only(self):
        prior=[0.,.2,.4,.6,1.]
        _,before_a,before_b=b.beta_update(prior,[],[],5)
        _,after_a,after_b=b.beta_update(prior,[3],[1],5)
        self.assertEqual([round(a-bb,6) for a,bb in zip(after_a,before_a)],[.25,.5,1,.5,.25])
        self.assertEqual([a-bb for a,bb in zip(after_b,before_b)],[1,0,0,0,0])

    def test_no_model_code_execution(self):
        self.assertEqual(b.calculate('(2+3)/5'), '1')
        for expression in ('__import__("os").system("id")', '2**100000', '(lambda:1)()', '1e101', 'nan'):
            with self.assertRaises(ValueError): b.calculate(expression)
        with self.assertRaises(ZeroDivisionError): b.calculate('1/0')

    def test_doclens_prompt_literals_are_source_read(self):
        prompt=b.official_doclens_prompt('ADJUDICATOR_SYSTEM_PROMPT')
        self.assertIn('Avoid Frequency Bias',prompt)
        self.assertIn('prediction',prompt)

    def test_inputs_not_mutated(self):
        original=deepcopy(CASE)
        for arm in b.ARMS:
            b.run(CASE,Fake(),arm)
        self.assertEqual(CASE,original)


if __name__=='__main__':unittest.main()
