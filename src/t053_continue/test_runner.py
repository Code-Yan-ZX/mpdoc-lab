"""CPU-only boundary injections; no model, judge, network, or GPU allocation."""
import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from src.t053 import runner as original
from src.t053.common import append, digest, encoded, rows, save, sha, wire
from src.t053_continue import runner


def body(text='<answer>5</answer>'):
    return dict(choices=[dict(message=dict(content=text), finish_reason='stop')],
                usage=dict(prompt_tokens=20, completion_tokens=5))


class ContinuationDurability(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.art, self.out = self.root/'art', self.root/'out'
        self.cout, self.cart = self.out/'continuation', self.art/'continuation'
        self.cout.mkdir(parents=True); self.cart.mkdir(parents=True)
        self.patches = [patch.object(original, 'ART', self.art), patch.object(original, 'OUT', self.out),
                        patch.object(runner, 'ART', self.art), patch.object(runner, 'OUT', self.out),
                        patch.object(runner, 'COUT', self.cout), patch.object(runner, 'CART', self.cart),
                        patch('src.t053.runtime.process_start_ticks', return_value=99),
                        patch('src.t053.runtime.listener_owned', return_value=True)]
        for item in self.patches: item.start()
        self.cases = [dict(sample_id=f'case-{i}', input=dict(doc_id=f'{i}.pdf', question=f'Q{i}'),
                           seed=i, pdf_sha256=str(i)*64) for i in range(3)]
        public = self.art/'public.jsonl'
        public.write_bytes(b''.join(encoded(case)+b'\n' for case in self.cases))
        rankings = [dict(sample_id=case['sample_id'], arms={arm:dict(pages=[1])
                    for arm in ('fixed10','visar10')}) for case in self.cases]
        self.ranking_path = self.out/'retrieval.jsonl'
        self.ranking_path.write_bytes(b''.join(encoded(row)+b'\n' for row in rankings))
        self.deadline = time.time()+600
        canonical = self.art/'model.sha256'
        canonical.write_text('CPU test canonical model evidence; no weights\n')
        checks = [dict(path=f'cpu-file-{i}',sha256=str(i),bytes=i) for i in range(17)]
        verification = dict(status='PASS',checks=checks,manifest=str(canonical),manifest_sha256=sha(canonical))
        config = dict(port=8053,max_model_len=65536,max_num_seqs=2,
                      max_num_batched_tokens=4096,memory=.47,reserve_mib=3072,deadline_unix=self.deadline)
        for folder,pid,ticks in [(self.art,1,11),(self.cart,2,99)]:
            save(folder/'model_verification.json',verification)
            save(folder/'server_ready.json',dict(pid=pid,proc_start_ticks=ticks,command=['cpu-test'],
                 config=config,deadline_unix=self.deadline,health_status=200,quantization=None,
                 gpu_memory_utilization=.47,model_verification_sha256=sha(folder/'model_verification.json')))
        self.identity = dict(pid=2,proc_start_ticks=99,service_ready_sha256=sha(self.cart/'server_ready.json'))
        self.plan = dict(public_cases_path=str(public),cases_path=str(self.art/'PRIVATE_MUST_NOT_OPEN'),
                         retrieval_path=str(self.ranking_path),deadline_unix=self.deadline,n=3,
                         arms=['fixed10','visar10'],max_generation_requests=20,max_judge_requests=3000,
                         endpoint='http://no-network.invalid/v1',manifest={str(public):sha(public)},
                         service_identity=dict(pid=1,proc_start_ticks=11,
                                               service_ready_sha256=sha(self.art/'server_ready.json')))
        save(self.out/'plan.json',self.plan)
        self.ph=sha(self.out/'plan.json')
        save(self.out/'smoke_gate.json',dict(plan_sha256=self.ph,passed=False))
        save(self.out/'workflow_started.json',dict(plan_sha256=self.ph,old_owner=True))
        save(self.out/'supervisor_stopped.json',dict(error='original smoke failed'))
        save(self.art/'server_released.json',dict(pid=1,returncode=0))
        self.calls,self.status=0,200
        owner=self
        class Response:
            def __init__(self,status): self.status_code=status
            def json(self):
                return dict(error='injected 5xx') if self.status_code>=500 else body()
        class Client:
            def __init__(self,**kwargs): pass
            async def __aenter__(self): return self
            async def __aexit__(self,*args): pass
            async def post(self,url,json):
                owner.calls+=1
                await asyncio.sleep(.01)
                return Response(owner.status)
        def payload(case,ranking,arm,plan):
            return dict(seed=case['seed'],messages=[case['input']]),dict(
                pages=[1],image_sha256=['pixel'],pixel_signatures=[],text_source='cpu',image_pipeline='cpu')
        self.payload=payload
        for item in [patch.object(original,'payload_for',side_effect=payload),patch('httpx.AsyncClient',Client)]:
            item.start();self.patches.append(item)
        # A settled old navigation-only outcome already shared across both arms.
        case=self.cases[0]
        payload_value,info=payload(case,rankings[0],'fixed10',self.plan)
        request=wire(self.art/'old.request.json.gz',payload_value)
        response=wire(self.art/'old.response.json.gz',body('<query_update>another page</query_update>'))
        start=dict(event='start',request_id='old-request',sample_id=case['sample_id'],arm='fixed10',
                   plan_sha256=self.ph,payload_sha256=digest(payload_value),request=request,seed=case['seed'],
                   pages=info['pages'],image_sha256=info['image_sha256'])
        end=dict(start,event='end',outcome='received',response=response,status_code=200,seconds=.1)
        append(self.out/'generation_requests.jsonl',start);append(self.out/'generation_requests.jsonl',end)
        for arm in self.plan['arms']:
            original.materialize(case,arm,self.plan,self.ph,info,digest(payload_value),end,
                                 reused_from='fixed10' if arm=='visar10' else None)
        protected=[self.out/'plan.json',self.out/'smoke_gate.json',self.out/'workflow_started.json',
                   self.out/'supervisor_stopped.json',self.art/'server_released.json',
                   self.out/'generation_requests.jsonl']
        protected += [self.out/'arms'/arm/'results.jsonl' for arm in self.plan['arms']]
        self.old_bytes={str(path):path.read_bytes() for path in protected}
        manifest={str(Path(runner.__file__).resolve()):sha(runner.__file__)}
        smoke=dict(technical_wire_integrity_passed=True,original_smoke_gate_passed=False,
                   original_plan_sha256=self.ph,original_gate_sha256=sha(self.out/'smoke_gate.json'),
                   unknown_generation_outcomes=0,model_calls_by_reviewer=0,standing_judge_calls_by_reviewer=0)
        save(self.cout/'smoke_review.json',smoke)
        review=dict(passed=True,approved_dynamic_service_binding=True,parent_plan_sha256=self.ph,
                    parent_smoke_gate_sha256=sha(self.out/'smoke_gate.json'),
                    smoke_review_sha256=sha(self.cout/'smoke_review.json'),source_sha256=manifest)
        save(self.cout/'prelaunch_cpu_review.json',review)
        save(self.cout/'plan.json',dict(parent_plan_sha256=self.ph,deadline_unix=self.deadline,
                                       service_identity=self.identity))
        save(self.cout/'workflow_started.json',dict(plan_sha256=sha(self.cout/'plan.json'),controller_owner=True))
        check=dict(passed=True,parent_plan_sha256=self.ph,service_binding_plan_sha256=sha(self.cout/'plan.json'),
                   prelaunch_cpu_review_sha256=sha(self.cout/'prelaunch_cpu_review.json'),
                   service_ready_path=str(self.cart/'server_ready.json'),
                   service_ready_sha256=self.identity['service_ready_sha256'],service_identity=self.identity,
                   source_sha256=manifest)
        save(self.cout/'runtime_binding_check.json',check)
        self.receipt=dict(parent_plan_sha256=self.ph,parent_smoke_gate_sha256=sha(self.out/'smoke_gate.json'),
                          scientific_deadline_unix=self.deadline,max_generation_requests=20,max_judge_requests=3000,
                          allow_known_navigation_only=True,reuse_all_prior_results=True,original_gate_passed=False,
                          manifest=manifest,smoke_review_sha256=sha(self.cout/'smoke_review.json'),
                          prelaunch_cpu_review_path=str(self.cout/'prelaunch_cpu_review.json'),
                          prelaunch_cpu_review_sha256=sha(self.cout/'prelaunch_cpu_review.json'),
                          runtime_binding_check_path=str(self.cout/'runtime_binding_check.json'),
                          runtime_binding_check_sha256=sha(self.cout/'runtime_binding_check.json'),
                          service_binding_plan_sha256=sha(self.cout/'plan.json'),
                          service_ready_path=str(self.cart/'server_ready.json'),service_identity=self.identity,
                          protected_prefixes={path:dict(bytes=len(value),sha256=hashlib.sha256(value).hexdigest())
                                              for path,value in self.old_bytes.items()})
        save(self.cout/'continuation.json',self.receipt)

    async def asyncTearDown(self):
        for item in reversed(self.patches): item.stop()
        self.directory.cleanup()

    async def test_known_failed_payloads_and_all_old_bytes_are_reused_without_retry(self):
        binding_start=(self.cout/'workflow_started.json').read_bytes()
        await runner.run()
        self.assertEqual(self.calls,2)
        for arm in self.plan['arms']:
            records=rows(self.out/'arms'/arm/'results.jsonl')
            self.assertEqual(len(records),3)
            old=next(row for row in records if row['sample_id']=='case-0')
            self.assertEqual((old['execution_status'],old['predicted_answer']),('failed',''))
        for path,value in self.old_bytes.items(): self.assertTrue(Path(path).read_bytes().startswith(value))
        self.assertEqual((self.cout/'workflow_started.json').read_bytes(),binding_start)
        self.assertFalse(json.loads((self.out/'smoke_gate.json').read_text())['passed'])
        await runner.run()
        self.assertEqual(self.calls,2)
        events=rows(self.out/'generation_requests.jsonl')[2:]
        self.assertTrue(all(e['plan_sha256']==self.ph and e['service_identity']==self.identity for e in events))

    async def test_received_end_without_new_result_replays_without_http(self):
        await runner.run()
        path=self.out/'arms/visar10/results.jsonl'
        path.write_bytes(self.old_bytes[str(path)])
        await runner.run()
        self.assertEqual(self.calls,2)
        self.assertEqual(len(rows(path)),3)

    async def test_5xx_settles_concurrent_calls_and_blocks_resume_without_zero(self):
        self.status=500
        with self.assertRaises(runner.UnsettledRequest): await runner.run()
        self.assertLessEqual(self.calls,2)
        events=rows(self.out/'generation_requests.jsonl')
        self.assertEqual(sum(e['event']=='start' for e in events),sum(e['event']=='end' for e in events))
        self.assertEqual(sum(len(rows(self.out/'arms'/arm/'results.jsonl')) for arm in self.plan['arms']),2)
        with self.assertRaises(runner.UnsettledRequest): await runner.run()
        self.assertLessEqual(self.calls,2)

    async def test_dangling_or_unknown_request_never_dispatches(self):
        path=self.out/'generation_requests.jsonl'
        prior=path.read_bytes()
        start=dict(rows(path)[0],request_id='unsettled')
        for unknown in (False,True):
            path.write_bytes(prior)
            append(path,start)
            if unknown: append(path,dict(start,event='end',outcome='unknown'))
            with self.assertRaises(runner.UnsettledRequest): await runner.run()
            self.assertEqual(self.calls,0)

    async def test_review_source_and_original_prefix_tampering_refuse_before_http(self):
        path=self.cout/'prelaunch_cpu_review.json'
        original_review=path.read_bytes()
        save(path,dict(json.loads(original_review),passed=False))
        with self.assertRaises(ValueError): await runner.run()
        path.write_bytes(original_review)
        old_result=self.out/'arms/visar10/results.jsonl'
        old_result.write_bytes(old_result.read_bytes().replace(b'failed',b'FAILEd'))
        with self.assertRaises(ValueError): await runner.run()
        self.assertEqual(self.calls,0)

    async def test_pid_reuse_ready_swap_and_socket_loss_are_rejected(self):
        context=runner.load_continuation(self.plan,self.ph)
        runner.verify_service(context)
        for target,value in [('src.t053.runtime.process_start_ticks',100),
                             ('src.t053.runtime.listener_owned',False)]:
            with patch(target,return_value=value),self.assertRaises(runner.UnsettledRequest):
                runner.verify_service(context)
        ready=self.cart/'server_ready.json'
        ready.write_bytes(ready.read_bytes()+b' ')
        with self.assertRaises(runner.UnsettledRequest): runner.verify_service(context)
        self.assertEqual(self.calls,0)

    async def test_cumulative_cap_counts_old_physical_call_and_is_locked(self):
        context=runner.load_continuation(self.plan,self.ph)
        self.plan['max_generation_requests']=2  # one old + at most one additional call
        with patch.object(original,'load_plan',return_value=(self.plan,self.ph)), \
             patch.object(runner,'load_continuation',return_value=context):
            with self.assertRaises(RuntimeError): await runner.run()
        self.assertEqual(self.calls,1)
        self.assertEqual(sum(e['event']=='start' for e in rows(self.out/'generation_requests.jsonl')),2)

    async def test_deadline_rechecked_after_awaited_service_check(self):
        context=runner.load_continuation(self.plan,self.ph)
        def expire(_): self.plan['deadline_unix']=0
        with patch.object(original,'load_plan',return_value=(self.plan,self.ph)), \
             patch.object(runner,'load_continuation',return_value=context), \
             patch.object(runner,'verify_service',side_effect=expire):
            with self.assertRaises(RuntimeError): await runner.run()
        self.assertEqual(self.calls,0)


if __name__=='__main__': unittest.main()
