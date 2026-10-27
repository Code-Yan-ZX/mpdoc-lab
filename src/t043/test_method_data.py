"""CPU checks for the label boundary, image preservation and fixed selection."""
from copy import deepcopy
import hashlib
import unittest

from src.t043 import data, method


class MethodTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(sample_id='case',split='formal',input=dict(doc_id='doc',question='Which year?',
            answer='PRIVATE_ANSWER_SENTINEL',evidence_pages=[7]),pdf_sha256='a'*64,
            images=[dict(page=p,path=f'/not-read/{p}',sha256='b'*64) for p in (2,7,9)],
            images_by_arm={'O':[dict(page=7)]},source={'support_pages':[7]},
            method_context={'kind':'t039_conditional'})

    @staticmethod
    def refs(messages):
        return [p['page'] for m in messages for p in m['content'] if p['type']=='image_ref']

    def test_private_fields_never_reach_messages(self):
        for arm in ('A','O','B','C'):
            safe=data.public_case(self.case)
            if arm=='O':safe['images']=self.case['images_by_arm']['O']
            messages=method.build_initial(safe,arm,{})
            self.assertNotIn('PRIVATE_ANSWER_SENTINEL',str(messages))
            self.assertNotIn('support_pages',str(messages))
            self.assertNotIn('answer',safe['input'])

    def test_O_uses_only_runner_supplied_images(self):
        case=data.public_case(self.case);case['images']=self.case['images_by_arm']['O']
        self.assertEqual(self.refs(method.build_initial(case,'O',{})),[7])
        self.assertIsNone(method.build_final(case,'O','ignored',{}))

    def test_B_C_final_same_template_and_complete_images(self):
        case=data.public_case(self.case)
        b=method.build_final(case,'B','same evidence',{})
        c=method.build_final(case,'C','same evidence',{})
        self.assertEqual(b,c)
        self.assertEqual(self.refs(b),[2,7,9])
        for arm in ('B','C'):
            self.assertEqual(self.refs(method.build_initial(case,arm,{})),[2,7,9])

    def test_natural_A_restores_exact_messages_without_mutation(self):
        case=data.public_case(self.case)
        original=[{'role':'user','content':[{'type':'text','text':'original QA text'},
            *[{'type':'image_ref','page':p} for p in (2,7,9)]]}]
        case['method_context']={'kind':'exact_frozen_qa','messages':deepcopy(original)}
        self.assertEqual(method.build_initial(case,'A',{}),original)
        method.build_final(case,'B','notes',{})
        self.assertEqual(case['method_context']['messages'],original)


class SelectionTests(unittest.TestCase):
    def test_natural_order_and_exclusion_ignore_outcomes(self):
        public=[dict(sample_id=f'id{i}',input={'doc_id':f'doc{i}'},historical_scores=i%2,
                     predicted_answer='not a selection key') for i in range(1091)]
        pdfs={f'doc{i}':dict(sha256=f'{i:064x}',real_path='/unused',pages=10) for i in range(1091)}
        selected,_=data.select_natural_candidates(public,pdfs)
        expected=sorted(public,key=lambda r:(hashlib.sha256(('T043-natural:'+r['sample_id']).encode()).hexdigest(),r['sample_id']))[:48]
        self.assertEqual([r['sample_id'] for r in selected],[r['sample_id'] for r in expected])
        changed=deepcopy(public)
        for row in changed:row['historical_scores']=99;row['predicted_answer']='different'
        second,_=data.select_natural_candidates(changed,pdfs)
        self.assertEqual([r['sample_id'] for r in selected],[r['sample_id'] for r in second])
        excluded=selected[0]['sample_id']
        third,_=data.select_natural_candidates(public,pdfs,exclude_sample_ids=[excluded])
        self.assertNotIn(excluded,{r['sample_id'] for r in third})


if __name__=='__main__':unittest.main()
