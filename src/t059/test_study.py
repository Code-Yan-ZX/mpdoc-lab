"""CPU contract tests; no service, external endpoint, or labels are used."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.t059.source import load_case, page_pool, image_inventory
from src.t059.study import (Journal, adjudication_payload, choose_page, digest,
                            inspect_case, planner_payload, require_interface_gate)


class TestSourceAndProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = load_case('mmlb-0431')
        cls.plan = {'model_alias':'docmemo-model','deadline_unix':9999999999,
                    'limits':{'generation_http':5,'max_images':256,
                              'planner_max_tokens':1024,'final_max_tokens':4096}}

    def test_source_pages_and_equal_c_d_visual_input(self):
        case=self.case; pages=case['page_pool']
        self.assertEqual([p['page'] for p in pages], [29,30,31,32,33,51,53,61])
        selected={'page':pages[0]['page'],'check':'inspect this','fallback':False}
        b=adjudication_payload(case,self.plan,'B')
        c=adjudication_payload(case,self.plan,'C',selected)
        d=adjudication_payload(case,self.plan,'D',selected)
        images=lambda payload: image_inventory(payload['messages'][1]['content'])
        self.assertEqual(len(images(b)),len(pages))
        self.assertEqual(images(c),images(d))
        self.assertEqual(images(c),image_inventory(pages[0]['parts']))
        self.assertEqual(c,d)
        self.assertNotEqual(planner_payload(case,self.plan,'C'),planner_payload(case,self.plan,'D'))
        original=case['historical_adjudicator_request']['messages'][1]['content']
        self.assertEqual(b['messages'][1]['content'][:len(original)],original)
        self.assertEqual(c['messages'][1]['content'][:len(original)],original)

    def test_invalid_page_falls_back_without_reference(self):
        pool=self.case['page_pool']
        body={'choices':[{'message':{'content':json.dumps({'page':999999,'check':'x'})}}]}
        result=choose_page(body,pool)
        self.assertTrue(result['fallback'])
        self.assertEqual(result['page'],pool[0]['page'])
        good={'choices':[{'message':{'content':json.dumps({'page':pool[-1]['page'],'check':'look'})}}]}
        self.assertFalse(choose_page(good,pool)['fallback'])
        self.assertEqual(choose_page(good,pool)['page'],pool[-1]['page'])

    def test_missing_source_image_rejected(self):
        with self.assertRaises(ValueError): page_pool([{'type':'text','text':'---- Screenshot of page 1 ----'}])

    def test_formal_requires_complete_interface_and_reviewed_gate(self):
        plan={'samples':{'interface':['one','two']}}
        observed=[]
        for sid in plan['samples']['interface']:
            for arm in ('B','C','D'):
                row=dict(sample_id=sid,arm=arm,split='interface',plan_sha256='hash',execution_status='success')
                if arm != 'B': row['selection']=dict(page=1,fallback=True,request_id='test')
                observed.append(row)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'interface_gate.json'
            with self.assertRaisesRegex(RuntimeError,'gate is missing'):
                require_interface_gate(plan,'hash',temp,observed)
            path.write_text(json.dumps({'plan_sha256':'hash','passed':True}))
            require_interface_gate(plan,'hash',temp,observed)
            with self.assertRaisesRegex(RuntimeError,'six unique'):
                require_interface_gate(plan,'hash',temp,observed[:-1])
            bad=[dict(x) for x in observed]
            bad[0]['execution_status']=bad[1]['execution_status']='failed'
            with self.assertRaisesRegex(RuntimeError,'At least five'):
                require_interface_gate(plan,'hash',temp,bad)
            bad=[dict(x) for x in observed]; bad[1]['selection']={'page':1}
            with self.assertRaisesRegex(RuntimeError,'fallback record'):
                require_interface_gate(plan,'hash',temp,bad)
            path.write_text(json.dumps({'plan_sha256':'other','passed':True}))
            with self.assertRaisesRegex(RuntimeError,'current frozen plan'):
                require_interface_gate(plan,'hash',temp,observed)

    def test_unknown_transport_stops_replay_without_resend(self):
        with tempfile.TemporaryDirectory() as temp:
            plan=dict(self.plan,endpoint='http://example')
            case=self.case
            with patch('src.t059.study.check_service',return_value={'pid':1}), patch('httpx.Client', side_effect=OSError('test')):
                journal=Journal(plan,'frozen',Path(temp)/'out',Path(temp)/'art')
                with self.assertRaises(OSError): journal.call(case,'B','final',adjudication_payload(case,plan,'B'))
                with self.assertRaisesRegex(RuntimeError,'Unresolved'):
                    Journal(plan,'frozen',Path(temp)/'out',Path(temp)/'art')

    def test_received_request_replays_exactly_once(self):
        class Response:
            status_code=200
            content=json.dumps({'choices':[{'message':{'content':'{"prediction":"x"}'},'finish_reason':'stop'}],
                                'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}}).encode()
        class Client:
            calls=0
            def __init__(self,*args,**kwargs): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def post(self,*args,**kwargs): Client.calls += 1; return Response()
        with tempfile.TemporaryDirectory() as temp:
            plan=dict(self.plan,endpoint='http://example'); payload=planner_payload(self.case,plan,'C')
            with patch('src.t059.study.check_service',return_value={'pid':1}), patch('httpx.Client',Client):
                journal=Journal(plan,'frozen',Path(temp)/'out',Path(temp)/'art')
                first,_=journal.call(self.case,'C','plan',payload)
                journal=Journal(plan,'frozen',Path(temp)/'out',Path(temp)/'art')
                second,_=journal.call(self.case,'C','plan',payload)
                self.assertEqual(first,second); self.assertEqual(Client.calls,1)
                changed=dict(payload,seed=42)
                with self.assertRaisesRegex(RuntimeError,'payload differs'):
                    journal.call(self.case,'C','plan',changed)

if __name__=='__main__': unittest.main()
