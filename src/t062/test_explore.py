"""Tests of source guards, dynamic scheduling and real stopping behavior."""
import unittest

from .explore import accept_observations, can_merge, relation_plan, run, states


class Guards(unittest.TestCase):
    def setUp(self):
        self.case=dict(sample_id='x',question='What is Alice revenue minus Bob revenue?',n_pages=7,
            candidate_pages=[1,2,3,4,5,6,7],summaries={str(p):'Alice Bob revenue year 2020' for p in range(1,8)},
            native_text={str(p):'Alice revenue 20 million. Bob revenue 10 million.' for p in range(1,8)})
        self.plan=dict(valid=True,scope_required=False,relations=[dict(id='r1',subject='Alice',attribute='revenue',scope='current',query='Alice'),
                                                               dict(id='r2',subject='Bob',attribute='revenue',scope='current',query='Bob')])
        self.obs=[dict(relation_id='r1',page=1,status='supported',value='20 million',quote='Alice revenue 20 million.')]
    def test_wrong_source_and_nonliteral_rejected(self):
        response=dict(parsed={'observations':[dict(self.obs[0],page=True),dict(self.obs[0],quote='invented revenue is 20 million')]})
        good,bad=accept_observations(self.case,response,1,self.plan)
        self.assertEqual(good,[]);self.assertEqual(len(bad),2)
    def test_conflict_reopens(self):
        self.assertEqual(states(self.plan,self.obs)['r1']['status'],'anchored')
        conflict=self.obs+[dict(self.obs[0],value='30 million')]
        self.assertEqual(states(self.plan,conflict)['r1']['status'],'conflict')
        self.assertFalse(can_merge(self.case,self.plan,conflict,[1]))
    def test_scope_and_missing_relation_prevent_stop(self):
        self.assertFalse(can_merge(self.case,self.plan,self.obs,[1]))
        both=self.obs+[dict(self.obs[0],relation_id='r2',value='10 million',quote='Bob revenue 10 million.')]
        self.assertTrue(can_merge(self.case,self.plan,both,[1]))
        self.assertFalse(can_merge(self.case,dict(self.plan,scope_required=True),both,[1]))
        self.assertTrue(can_merge(self.case,dict(self.plan,scope_required=True),both,list(range(1,8))))
    def test_invalid_plan_never_closes(self):
        plan=relation_plan(self.case,dict(parsed={},finish_reason='stop'))
        self.assertFalse(plan['valid'])
        self.assertFalse(can_merge(self.case,plan,[],list(range(1,8))))
    def test_literal_quote_for_wrong_subject_or_value_cannot_merge(self):
        forged=self.obs+[dict(self.obs[0],relation_id='r2',value='999')]
        self.assertFalse(can_merge(self.case,self.plan,forged,[1]))
        self.assertFalse(states(self.plan,forged)['r2']['merge_safe'])
        dated=dict(self.plan,relations=[dict(self.plan['relations'][0],scope='2020')])
        self.assertFalse(can_merge(self.case,dated,self.obs,[1]))
    def test_dynamic_reassigns_then_merges(self):
        class API:
            def __init__(self):self.calls=[]
            def ask(api,case,stage,prompt,pages,**kwargs):
                api.calls.append(dict(stage=stage,prompt=prompt,pages=pages))
                return dict(parsed={'observations':[dict(self.obs[0],relation_id='r2',page=pages[0],value='10 million',quote='Bob revenue 10 million.')]} if stage.startswith('dynamic') else {'answer':'10 million'},
                            finish_reason='stop',request_id=len(api.calls))
        api=API()
        result=run(self.case,api,'dynamic',dict(plan=self.plan,first_page=1,accepted=self.obs,rejected=[]))
        self.assertEqual(result['mechanism']['rounds'],1)
        self.assertTrue(result['mechanism']['early_merge'])
        self.assertEqual([h['target']['id'] for h in result['mechanism']['history']],['r2','r2'])
        self.assertEqual(len(api.calls),3)
        self.assertEqual(len(set(result['mechanism']['read_pages'])),3)
    def test_static_covers_all_relations_without_feedback_reallocation(self):
        plan=dict(self.plan,relations=self.plan['relations']+[dict(self.plan['relations'][0],id='r3'),dict(self.plan['relations'][1],id='r4')])
        class API:
            def __init__(api):api.i=0
            def ask(api,*args,**kwargs):
                api.i+=1
                return dict(parsed={'answer':'10 million'},finish_reason='stop',request_id=api.i)
        result=run(self.case,API(),'static',dict(plan=plan,first_page=1,accepted=self.obs,rejected=[]))
        self.assertEqual([h['target']['id'] for h in result['mechanism']['history']],['r1','r2','r3','r4'])


if __name__=='__main__':unittest.main()
