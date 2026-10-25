"""CPU-only summary dispatch contracts; every HTTP response is synthetic."""
from __future__ import annotations

import base64
import ast
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import inspect
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from . import summary_runner as runner
from .common import ROOT, encoded, rows, save, sha


ORIGINAL_OWNED_SERVICE = runner.owned_service


class CharacterTokenizer:
    def __call__(self,text,**kwargs):
        return dict(input_ids=list(range(len(text))),offset_mapping=[(i,i+1) for i in range(len(text))])

    def encode(self,text,**kwargs):
        return list(range(len(text)))


class Response:
    def __init__(self,content=None,status=200):
        self.status_code = status
        self.content = content if content is not None else encoded(dict(model='docmemo-model',
            choices=[dict(message=dict(content='summary '*100),finish_reason='stop')],
            usage=dict(prompt_tokens=19,completion_tokens=7,total_tokens=26)))

    def raise_for_status(self):
        if not 200 <= self.status_code < 300:
            raise RuntimeError('synthetic HTTP failure')


class SummaryContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='t037-summary-test-')
        self.base = Path(self.temp.name)
        self.art,self.root = self.base/'artifacts',self.base/'results'
        self.art.mkdir();self.root.mkdir()
        self.image = self.art/'image.png'
        self.image.write_bytes(b'synthetic-original-page-png')
        self.plan_path = self.root/'preparation_plan.json'
        self.tok = CharacterTokenizer()
        self.patches = [patch.object(runner,'ART',self.art),
                        patch.object(runner,'tokenizer',return_value=self.tok),
                        patch.object(runner,'owned_service',return_value=True)]
        for item in self.patches:item.start()
        self.make_plan(1)

    def tearDown(self):
        for item in reversed(self.patches):item.stop()
        self.temp.cleanup()

    def make_plan(self,n,*,deadline=None,max_seqs=2):
        deadline = time.time()+3600 if deadline is None else deadline
        self.jobs = [dict(job_id=f'sample-{i}:p1',sample_id=f'sample-{i}',page=1,
                          text='Question-blind source page and fixed summary prompt.',seed=2026103701,
                          pdf_sha256='a'*64,image=dict(path=str(self.image),sha256=sha(self.image),page=1,dpi=150))
                     for i in range(n)]
        jobs_path = self.art/'summary_jobs.jsonl'
        jobs_path.write_bytes(b''.join(encoded(j)+b'\n' for j in self.jobs))
        self.plan = dict(experiment='T037_PREP',jobs_path=str(jobs_path),jobs_sha256=sha(jobs_path),summary_job_count=n,
                         config=dict(endpoint=runner.runtime.ENDPOINT,model='docmemo-model',context_tokens=131072,
                                     deadline_unix=deadline,gpu_limit_seconds=28800,max_num_seqs=max_seqs,
                                     study_output_dir=str(self.root),completion_marker='preparation_complete.json'))
        save(self.plan_path,self.plan)
        self.ph = sha(self.plan_path)
        sources = {str(p):sha(p) for p in [Path(runner.__file__).resolve(),ROOT/'src/t037/prepare.py',
                   ROOT/'src/t037/common.py',ROOT/'src/t037/runtime.py',ROOT/'src/t037/runner.py']}
        save(self.root/'preparation_freeze.json',dict(plan_sha256=self.ph,sources=sources,
             resources={str(jobs_path):sha(jobs_path),str(self.image):sha(self.image)}))
        save(self.root/'study_start.json',dict(start_unix=deadline-172800,deadline_unix=deadline,total_wall_limit_seconds=172800))

    def run_mocked(self,callback=None,*,workers=2,abort=None):
        with patch('httpx.Client') as client:
            mock = client.return_value.__enter__.return_value
            mock.post.side_effect = callback or (lambda *a,**kw:Response())
            report = runner.execute(self.plan_path,mode='run',workers=workers,abort=abort)
            return report,mock.post.call_count

    def test_v2_plan_filename_uses_separate_matching_freeze(self):
        target=self.root/'preparation_v2_plan.json'
        target.write_bytes(self.plan_path.read_bytes())
        (self.root/'preparation_v2_freeze.json').write_bytes((self.root/'preparation_freeze.json').read_bytes())
        (self.root/'preparation_freeze.json').unlink()
        with patch('httpx.Client') as client:
            result=runner.execute(target,mode='check',workers=2)
            self.assertFalse(result['api_allowed'])
            self.assertEqual(result['pending'],1)
            client.assert_not_called()

    def test_exact_reference_payload_and_literal_summary_prefix(self):
        job = self.jobs[0]
        expected = dict(model='docmemo-model',max_tokens=2048,temperature=.1,top_p=.001,seed=job['seed'],
             repetition_penalty=1.05,chat_template_kwargs=dict(enable_thinking=False),
             messages=[dict(role='user',content=[dict(type='text',text=job['text']),
               dict(type='image_url',image_url=dict(url='data:image/png;base64,'+
                    base64.b64encode(self.image.read_bytes()).decode(),detail='high'))])])
        self.assertEqual(encoded(runner.build_payload(job)),encoded(expected))
        # Read the independent, already-frozen producer reference. Evaluate only
        # its payload expression on this synthetic page; never execute summarize.
        from . import prepare
        parsed = ast.parse(inspect.getsource(prepare.summarize))
        reference = next(node.value for node in ast.walk(parsed) if isinstance(node,ast.Assign)
                         and any(isinstance(target,ast.Name) and target.id=='payload' for target in node.targets))
        expression = compile(ast.Expression(body=reference),'<frozen prepare payload>','eval')
        reference_payload = eval(expression,{'job':job,'Path':Path,'base64':base64})
        self.assertEqual(encoded(runner.build_payload(job)),encoded(reference_payload))
        body = json.loads(Response().content)
        result = runner.result_from_wire(job,body,Path('response'),self.tok)
        self.assertEqual(result['summary'],runner.prefix(result['raw'],320,self.tok))
        self.assertTrue(result['raw'].startswith(result['summary']))
        self.assertEqual(len(self.tok.encode(result['summary'])),320)
        self.assertNotIn(job['sample_id'],json.dumps(expected))
        self.assertNotIn('pdf_sha256',json.dumps(expected))

    def test_check_constructs_neither_http_client_nor_tokenizer(self):
        with patch('httpx.Client') as client,patch.object(runner,'tokenizer') as tok:
            report = runner.execute(self.plan_path,mode='check')
        self.assertFalse(report['api_allowed'])
        self.assertEqual(report['physical_requests'],0)
        self.assertFalse(client.mock_calls)
        self.assertFalse(tok.mock_calls)
        self.assertFalse((self.root/'summary_requests.jsonl').exists())

    def test_actual_http_bytes_equal_the_durable_request_wire(self):
        sent = []
        def response(url,**kwargs):
            self.assertNotIn('json',kwargs)
            self.assertEqual(kwargs['headers'],{'Content-Type':'application/json'})
            sent.append(kwargs['content'])
            return Response()
        self.run_mocked(response,workers=1)
        start = rows(self.root/'summary_requests.jsonl')[0]
        self.assertEqual(sent,[runner.read_wire(start['request_wire'])])
        self.assertEqual(sent,[encoded(runner.build_payload(self.jobs[0]))])

    def test_sources_and_two_sequence_capacity_are_required_before_dispatch(self):
        frozen_path = self.root/'preparation_freeze.json'
        frozen = json.loads(frozen_path.read_text())
        del frozen['sources'][str(Path(runner.__file__).resolve())]
        save(frozen_path,frozen)
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(ValueError,'dependencies'):
                runner.execute(self.plan_path,mode='run')
            self.assertFalse(client.mock_calls)
        self.make_plan(1,max_seqs=1)
        with self.assertRaisesRegex(ValueError,'capacity'):
            runner.execute(self.plan_path,workers=2)
        self.assertFalse(runner.execute(self.plan_path,workers=1)['api_allowed'])

    def test_owned_child_wrapper_endpoint_and_plan_must_all_match(self):
        record = dict(state='running',plan_sha256=self.ph,endpoint=self.plan['config']['endpoint'],
                      pid=123,child_identity={'start_ticks':1},wrapper_pid=456,wrapper_identity={'start_ticks':2})
        save(self.root/'server.json',record)
        with patch.object(runner.runtime,'owned',return_value=True):
            self.assertTrue(ORIGINAL_OWNED_SERVICE(self.plan,self.ph,self.root))
        for field,value in [('state','stopped'),('plan_sha256','foreign'),('endpoint','http://foreign')]:
            save(self.root/'server.json',dict(record,**{field:value}))
            with patch.object(runner.runtime,'owned',return_value=True):
                with self.assertRaisesRegex(RuntimeError,'owned'):
                    ORIGINAL_OWNED_SERVICE(self.plan,self.ph,self.root)
        save(self.root/'server.json',record)
        with patch.object(runner.runtime,'owned',side_effect=[True,False]):
            self.assertFalse(ORIGINAL_OWNED_SERVICE(self.plan,self.ph,self.root,required=False))

    def test_two_workers_share_one_journal_and_complete_once(self):
        self.make_plan(4)
        lock,barrier = threading.Lock(),threading.Barrier(2)
        active,maximum = 0,0
        def response(*args,**kwargs):
            nonlocal active,maximum
            with lock:active+=1;maximum=max(maximum,active)
            barrier.wait(timeout=3)
            time.sleep(.01)
            with lock:active-=1
            return Response()
        report,calls = self.run_mocked(response)
        self.assertEqual(calls,4)
        self.assertEqual(maximum,2)
        self.assertEqual(report['maximum_inflight'],2)
        self.assertTrue(report['complete'])
        events = rows(self.root/'summary_requests.jsonl')
        self.assertEqual(sum(e['event']=='start' for e in events),4)
        self.assertEqual(sum(e['event']=='end' for e in events),4)
        self.assertEqual(json.loads((self.root/'preparation_complete.json').read_text())['summary_calls'],4)
        replay,reissued = self.run_mocked()
        self.assertEqual(reissued,0)
        self.assertEqual(replay['completed'],4)

    def test_concurrent_reservations_obey_the_global_cap(self):
        self.make_plan(6)
        abort = threading.Event()
        journal = runner.SummaryJournal(self.root,self.plan,self.ph,self.jobs,2,abort,limit=2)
        def reserve():
            try:return journal.reserve_next()
            except RuntimeError:return None
        with ThreadPoolExecutor(max_workers=6) as pool:
            reservations = list(pool.map(lambda _:reserve(),range(6)))
        self.assertEqual(sum(r is not None for r in reservations),2)
        self.assertEqual(len(journal.starts),2)
        self.assertTrue(abort.is_set())
        self.assertEqual(len({e['job_id'] for e in rows(self.root/'summary_requests.jsonl')}),2)

    def test_unknown_outcome_blocks_check_and_run_without_reissue(self):
        runner.append(self.root/'summary_requests.jsonl',dict(event='start',job_id=self.jobs[0]['job_id']))
        for mode in ('check','run'):
            with patch('httpx.Client') as client:
                with self.assertRaisesRegex(RuntimeError,'Unknown'):
                    runner.execute(self.plan_path,mode=mode)
                self.assertFalse(client.mock_calls)

    def test_error_response_wire_is_persisted_before_status_parse(self):
        self.make_plan(3)
        with patch('httpx.Client') as client:
            mock = client.return_value.__enter__.return_value
            mock.post.return_value = Response(b'raw synthetic HTTP error body',503)
            with self.assertRaisesRegex(RuntimeError,'failed'):
                runner.execute(self.plan_path,mode='run',workers=1)
            self.assertEqual(mock.post.call_count,1)
        events = rows(self.root/'summary_requests.jsonl')
        self.assertEqual(len(events),2)
        self.assertEqual(events[1]['outcome'],'transport_or_parse_failure')
        self.assertEqual(runner.read_wire(events[1]['response_wire']),b'raw synthetic HTTP error body')
        self.assertEqual(sha(events[1]['response_wire']),events[1]['response_wire_sha256'])
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError,'Failed'):
                runner.execute(self.plan_path,mode='run')
            self.assertFalse(client.mock_calls)

    def test_invalid_json_wire_is_preserved_and_never_retried(self):
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.return_value = Response(b'not-json',200)
            with self.assertRaisesRegex(RuntimeError,'failed'):
                runner.execute(self.plan_path,mode='run',workers=1)
        end = rows(self.root/'summary_requests.jsonl')[1]
        self.assertEqual(runner.read_wire(end['response_wire']),b'not-json')
        self.assertEqual(end['status_code'],200)

    def test_missing_output_replays_durable_success_without_http(self):
        self.run_mocked(workers=1)
        output = runner.job_paths(self.jobs[0])[0]
        expected = output.read_bytes()
        output.unlink()
        check = runner.execute(self.plan_path,mode='check')
        self.assertEqual(check['local_replay_needed'],1)
        with patch('httpx.Client') as client:
            report = runner.execute(self.plan_path,mode='run')
            self.assertFalse(client.mock_calls)
        self.assertEqual(output.read_bytes(),expected)
        self.assertEqual(report['local_replayed_outputs'],1)
        self.assertEqual(len(rows(self.root/'summary_requests.jsonl')),2)

    def test_modified_output_is_not_silently_restored(self):
        self.run_mocked(workers=1)
        runner.job_paths(self.jobs[0])[0].write_text('{}')
        with self.assertRaisesRegex(ValueError,'changed'):
            runner.execute(self.plan_path)

    def test_expired_deadline_reserves_no_request(self):
        self.make_plan(1,deadline=time.time()-1)
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError,'deadline'):
                runner.execute(self.plan_path,mode='run')
            self.assertFalse(client.return_value.__enter__.return_value.post.mock_calls)
        self.assertFalse((self.root/'summary_requests.jsonl').exists())

    def test_cancellation_settles_only_the_two_reserved_calls(self):
        self.make_plan(5)
        abort,barrier = threading.Event(),threading.Barrier(2)
        def response(*args,**kwargs):
            barrier.wait(timeout=3)
            abort.set()
            return Response()
        with patch('httpx.Client') as client:
            mock = client.return_value.__enter__.return_value
            mock.post.side_effect = response
            with self.assertRaisesRegex(RuntimeError,'cancelled/incomplete'):
                runner.execute(self.plan_path,mode='run',abort=abort)
            self.assertEqual(mock.post.call_count,2)
        events = rows(self.root/'summary_requests.jsonl')
        self.assertEqual(sum(e['event']=='start' for e in events),2)
        self.assertEqual(sum(e['event']=='end' for e in events),2)
        self.assertFalse((self.root/'preparation_complete.json').exists())

    def test_global_process_lock_prevents_competing_runners(self):
        with (self.root/'.summary.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with patch('httpx.Client') as client:
                with self.assertRaises(BlockingIOError):
                    runner.execute(self.plan_path,mode='run')
                self.assertFalse(client.mock_calls)


if __name__=='__main__':
    unittest.main()
