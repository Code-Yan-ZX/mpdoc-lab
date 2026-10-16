"""Meaningful no-model regressions for budget semantics and evidence routing."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.t016.cycles import execute


class CyclesTest(unittest.TestCase):
    def callbacks(self):
        self.queries, self.read_questions, self.finals = [], [], []
        def retrieve(query, visited, remaining, limit, previous):
            self.queries.append(query)
            return {'pages':remaining[:limit]}
        def read(question, pages):
            self.read_questions.append(question)
            return {'raw':'need another year', 'parse_valid':True,
                    'query_update':'look for 2021 on another page'}
        def decide(*args):
            return {'action':'search','unresolved_requirements':['2021 value'],
                    'current_support':[],'coverage_complete':False}
        def finalize(question, state, reason):
            self.finals.append((question,state,reason))
            return {'answer':'uncertain'}
        return dict(retrieve=retrieve,read=read,decide=decide,finalize=finalize)

    def test_complete_budget_and_query_feedback(self):
        for budget in (1,3,5,8):
            callbacks=self.callbacks()
            result=execute('original question',list(range(1,31)),max_cycles=budget,
                           page_budget=30,stop_early=False,**callbacks)
            self.assertEqual(result['completed_cycles'],budget)
            self.assertEqual(len(self.read_questions),budget)
            self.assertEqual(len(self.finals),1)
            self.assertEqual(self.read_questions,['original question']*budget)
            self.assertEqual(self.queries[1:],['look for 2021 on another page']*(budget-1))
            self.assertEqual([len(r['new_pages']) for r in result['rounds']],[5]+[2]*(budget-1))
            self.assertEqual(result['rounds'][0]['pages'],[1,2,3,4,5])

    def test_no_repeated_read_and_uncertain_exhaustion(self):
        callbacks=self.callbacks()
        callbacks['retrieve']=lambda *args: {'pages':[1]}
        result=execute('q',list(range(1,10)),max_cycles=8,page_budget=9,**callbacks)
        self.assertEqual(result['completed_cycles'],1)
        self.assertEqual(result['retrieval_attempts'],2)
        self.assertEqual(result['stop_reason'],'no_new_pages')
        self.assertFalse(result['document_absence_proven'])
        self.assertEqual(len(self.finals),1)

    def test_budget_exhaustion_still_finalizes(self):
        result=execute('q',[1,2],max_cycles=8,page_budget=2,**self.callbacks())
        self.assertEqual(result['completed_cycles'],1)
        self.assertEqual(result['stop_reason'],'candidate_pool_exhausted')
        self.assertEqual(len(self.finals),1)

    def test_unread_support_cannot_stop_as_answer(self):
        callbacks=self.callbacks()
        callbacks['decide']=lambda *args:{'action':'answer','current_support':[{'page':30}],
            'coverage_complete':True,'unresolved_requirements':[]}
        result=execute('q',list(range(1,31)),max_cycles=3,page_budget=9,**callbacks)
        self.assertEqual(result['completed_cycles'],3)
        self.assertEqual(result['stop_reason'],'cycle_budget_exhausted')

    def test_missing_conditions_reach_search(self):
        callbacks=self.callbacks()
        callbacks['read']=lambda *args:{'raw':'one operand', 'parse_valid':True}
        execute('growth rate',list(range(1,31)),max_cycles=3,page_budget=9,**callbacks)
        self.assertIn('2021 value',self.queries[1])


if __name__=='__main__':
    unittest.main()
