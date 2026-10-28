"""No-network tests: explicit fake transports and immutable temporary receipts."""
import asyncio
from copy import deepcopy
from pathlib import Path
import tempfile
import time
import unittest
from src.t046.common import digest, wire
from src.t046.prepare import public_reference_generation
from src.t046.runner import (ARM, Journal, OutcomeUnknown, SharedServiceFailure, known_result, reused_result, attributed_cost,
                            interface_gate, validate_payload)


def fixture():
    payload = dict(messages=[dict(role='user',content=[dict(type='text',text='q')])],
        temperature=.1,top_p=.001,repetition_penalty=1.05,model='docmemo-model',max_tokens=16384,
        seed=9,stream=False,chat_template_kwargs={'enable_thinking':False})
    public = dict(sample_id='s',split='interface',pdf_sha256='pdf',input_sha256='opaque',seed=9,
        reuse_generation=False,pages_changed=True,selected_reader_pages=[],target_payload_sha256=digest(payload))
    plan = dict(deadline_unix=time.time()+600,limits={'generation_http':166})
    return plan, public, payload


class RunnerTests(unittest.TestCase):
    def test_saved_received_response_replays_without_second_http(self):
        plan, public, payload = fixture()
        calls = []
        async def fake(value):
            calls.append(value)
            return 200, {'choices':[{'message':{'content':'<answer>7</answer>'},'finish_reason':'stop'}],
                         'usage':{'prompt_tokens':91,'completion_tokens':6}}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            j=Journal(plan,'ph',art=root/'art',out=root/'out')
            first,event=asyncio.run(j.complete(public,payload,fake))
            recovered=Journal(plan,'ph',art=root/'art',out=root/'out')
            second,event2=asyncio.run(recovered.complete(public,payload,fake))
            self.assertEqual(first,second);self.assertEqual(event,event2);self.assertEqual(len(calls),1)
            self.assertEqual(known_result(first,200,[])['predicted_answer'],'7')

    def test_unknown_transport_blocks_resume_and_writes_no_result(self):
        plan, public, payload=fixture()
        async def fail(value): raise TimeoutError('unknown remote outcome')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); j=Journal(plan,'ph',art=root/'art',out=root/'out')
            with self.assertRaises(OutcomeUnknown):asyncio.run(j.complete(public,payload,fail))
            with self.assertRaises(OutcomeUnknown):Journal(plan,'ph',art=root/'art',out=root/'out')
            self.assertFalse((root/'out/results.jsonl').exists())

    def test_known_bad_response_is_failure_but_no_retry(self):
        plan, public, payload=fixture(); calls=[]
        async def fake(value): calls.append(1);return 400,{'error':{'message':'known invalid'}}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);j=Journal(plan,'ph',art=root/'art',out=root/'out')
            body,end=asyncio.run(j.complete(public,payload,fake))
            known=known_result(body,end['status_code'],[])
            self.assertEqual(known['execution_status'],'failed');self.assertTrue(known['outcome_known'])
            asyncio.run(j.complete(public,payload,fake));self.assertEqual(len(calls),1)

    def test_malformed_observed_objects_are_known_but_server_5xx_is_not_zero(self):
        for body in ({'choices': None}, {'choices': [{'message': None}]}, {'choices': [None]}):
            self.assertEqual(known_result(body, 200, [1])['execution_status'], 'failed')
            self.assertTrue(known_result(body, 200, [1])['outcome_known'])
        with self.assertRaises(SharedServiceFailure):
            known_result({'error': 'server is unhealthy'}, 503, [1])
        cost = attributed_cost(dict(usage=['malformed'], image_count=1, seconds=2, finish_reasons=['stop'], request_id='r'))
        self.assertEqual(cost['unknown_usage_calls'], 1)
        self.assertEqual(cost['prompt_tokens'], 0)  # recorded subtotal, marked unknown

    def test_reused_old_failure_keeps_outcome_and_nonzero_attributed_cost(self):
        _,public,payload=fixture();public.update(reuse_generation=True,pages_changed=False,reference_payload_sha256=digest(payload))
        old=dict(sample_id='s',split='interface',arm='C_hybrid',plan_sha256='old',pdf_sha256='pdf',input_sha256='opaque',
            predicted_answer='',execution_status='failed',pages_for_qa=[],calls=1,prompt_tokens=10,completion_tokens=5,
            unknown_usage_calls=0,image_exposures=0,model_http_seconds=2,length_choices=1,request_ids=['old-http'],
            group='PRIVATE_NA_GROUP', answer='PRIVATE_GT', evidence_pages=['PRIVATE_EVIDENCE'])
        with tempfile.TemporaryDirectory() as temp:
            ref=public_reference_generation(old,dict(original_plan_sha256='old',original_generation_sha256=digest(old),
                request=wire(Path(temp)/'old.gz',payload)),digest(payload))
            row=reused_result(public,ref,'new')
            self.assertEqual(row['execution_status'],'failed');self.assertEqual(row['new_http_calls'],0)
            self.assertEqual(row['prompt_tokens'],10);self.assertEqual(row['reused_http_calls'],1)
            self.assertEqual(row['reference_generation_sha256'],digest(old))
            self.assertNotEqual(row['reference_generation_sha256'],digest(ref['generation']))
            for key in ('group','answer','evidence_pages'):
                self.assertNotIn(key,ref['generation']);self.assertNotIn(key,row)
            changed=deepcopy(public);changed['target_payload_sha256']=digest(dict(payload,seed=10))
            with self.assertRaises(ValueError):reused_result(changed,ref,'new')

    def test_tampered_seed_and_reuse_new_call_are_refused(self):
        plan,public,payload=fixture()
        with self.assertRaises(ValueError):validate_payload(dict(payload,seed=10),public)
        public['reuse_generation']=True
        async def forbidden(value):self.fail('network should not be reached')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);j=Journal(plan,'ph',art=root/'art',out=root/'out')
            with self.assertRaises(ValueError):asyncio.run(j.complete(public,payload,forbidden))

    def test_deadline_and_physical_budget_stop_before_transport(self):
        plan,public,payload=fixture();plan['deadline_unix']=0
        async def forbidden(value):self.fail('network should not be reached')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);j=Journal(plan,'ph',art=root/'art',out=root/'out')
            with self.assertRaises(RuntimeError):asyncio.run(j.complete(public,payload,forbidden))
            plan['deadline_unix']=time.time()+100;plan['limits']['generation_http']=0
            with self.assertRaises(RuntimeError):asyncio.run(j.complete(public,payload,forbidden))
            self.assertEqual(j.starts,{})

    def test_formal_gate_requires_all_six_bound_labels_regardless_of_score(self):
        cases=[dict(sample_id=str(i),split='interface') for i in range(6)]
        results=[dict(sample_id=str(i),split='interface',predicted_answer='x') for i in range(6)]
        labels=[dict(sample_id=r['sample_id'],split='interface',arm=ARM,
            predicted_answer='x',result_sha256=digest(r),label_sha256='a'*64) for r in results]
        receipt=dict(plan_sha256='ph',settled=True,count=6,entries=labels,generation_results_sha256=digest(results))
        interface_gate(results,receipt,cases,'ph')
        with self.assertRaises(ValueError):interface_gate(results,dict(receipt,entries=labels[:-1]),cases,'ph')
        changed=deepcopy(receipt);changed['entries'][0]['result_sha256']='bad'
        with self.assertRaises(ValueError):interface_gate(results,changed,cases,'ph')

if __name__ == '__main__':unittest.main()
