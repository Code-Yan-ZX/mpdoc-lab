"""Synthetic scorer-probe wiring, raw durability and no-retry CPU checks."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from . import runner, scorer_probe as probe
from .common import append, encoded, rows, save


class FakeTokenizer:
    def encode(self,text,**kwargs):
        return list(range(len(text)//4+1))
    def apply_chat_template(self,messages,**kwargs):
        return list(range(len(encoded(messages))//4+10))


class ProbeContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='t037-scorer-probe-')
        self.root=Path(self.temp.name)
        self.plan_path=self.root/'preparation_plan.json'
        self.config=dict(study_output_dir=str(self.root),endpoint='http://127.0.0.1:8037/v1',
            deadline_unix=time.time()+3600,nav_max_tokens=8192,final_max_tokens=8192,
            nav_text_token_cap=20000,final_text_token_cap=20000,max_visual_tokens=65536,
            page_budget=8,context_tokens=131072,tokenizer_path='fake')
        self.plan=dict(experiment='T037_PREP',config=self.config)
        save(self.plan_path,self.plan)
        self.plan_hash=probe.sha(self.plan_path)
        self.fixture=dict(question='Find source clues about the chapter count of the fictional novel.',
            source_clue='The fictional novel The Amber Atlas consists of 37 chapters.',
            retained_summary='There are thirty-seven chapters in the made-up novel The Amber Atlas.',
            omitted_summary='The Amber Atlas is a fictional novel organized into chapters.')
        old_usage=[dict(prompt_tokens=100,completion_tokens=10,total_tokens=110)]*3
        self.history=dict(physical_requests=3,usage=old_usage,request_seconds=30,journal_events=[],
            controls_passed=True,manifest_sha256='fixture-history-sha',
            attempts=[dict(version='v1',status='FAIL',passed=False,physical_requests=3)])
        self.patches=[patch.object(probe,'_fixture_spec',return_value=self.fixture),
                      patch.object(probe,'prior_probe_attempts',return_value=self.history),
                      patch.object(probe,'ART',self.root/'artifact'),
                      patch.object(probe,'load_runtime_plan',return_value=(self.plan,self.plan_hash)),
                      patch.object(runner,'_tokenizer',return_value=FakeTokenizer()),
                      patch.object(probe,'owned',return_value=True)]
        for item in self.patches:item.start()
        save(self.root/'server.json',dict(state='running',plan_sha256=self.plan_hash,
            endpoint=self.config['endpoint'],pid=11,wrapper_pid=12,child_identity={},wrapper_identity={}))

    def tearDown(self):
        for item in reversed(self.patches):item.stop()
        self.temp.cleanup()

    def args(self,mode):
        return argparse.Namespace(mode=mode,plan=self.plan_path)

    def response(self,url,*,content,headers,constant_c=None):
        public=json.loads(json.loads(content)['messages'][0]['content'].split('\nINPUT:\n',1)[1])
        units=[]
        for page in public['pages']:
            for unit in page['source_units']:
                known=unit['source_valid'] is not None
                c=(1.0 if page['summary']==self.fixture['retained_summary'] else 0.0) if known else None
                if constant_c is not None and known:c=constant_c
                units.append(dict(unit_id=unit['unit_id'],r=.9 if known else None,c=c))
        scored=dict(overview='Procedure source navigation.',
            pages=[dict(page_id=page['page_id'],relevance=.9) for page in public['pages']],units=units)
        body=dict(choices=[dict(message=dict(content=json.dumps(scored)),finish_reason='stop')],
                  usage=dict(prompt_tokens=100,completion_tokens=10,total_tokens=110))
        return type('Response',(),dict(status_code=200,content=encoded(body)))()

    def check(self):
        return probe.execute(self.args('check'))

    def test_check_generates_actual_pdf_anchors_without_any_model_calls(self):
        with patch('httpx.Client') as client:
            ready=self.check()
            client.assert_not_called()
        self.assertEqual(ready['status'],'READY')
        self.assertEqual(ready['physical_requests'],0)
        cases=probe.synthetic_cases(self.root/'artifact/scorer_probe_v2')
        self.assertEqual(cases[0]['pdf_sha256'],cases[1]['pdf_sha256'])
        retained=copy.deepcopy(cases[0]);omitted=copy.deepcopy(cases[1])
        retained.pop('sample_id');omitted.pop('sample_id')
        retained['pages'][0]['summary']=omitted['pages'][0]['summary']
        self.assertEqual(retained,omitted)
        for case in cases:
            body=runner.build_navigation_request(case,'shared_navigation',self.config)
            self.assertNotIn(case['sample_id'],json.dumps(body))
            self.assertNotIn('answer',case['input'])
            self.assertTrue(case['pages'][0]['source_units'][0]['source_valid'])
            self.assertIsNotNone(case['pages'][0]['source_units'][0]['bbox'])

    def test_two_actual_builder_parser_calls_pass_and_replay_without_new_requests(self):
        self.check()
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect=self.response
            report=probe.execute(self.args('run'))
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count,2)
        self.assertTrue(report['passed'])
        self.assertEqual(report['physical_requests'],2)
        self.assertEqual(report['study_physical_requests'],5)
        self.assertFalse(report['prior_attempts'][0]['passed'])
        self.assertEqual(report['observed']['retained']['c'],1)
        self.assertEqual(report['observed']['omitted']['c'],0)
        self.assertTrue(report['historical_controls_passed'])
        starts,ends=probe.probe_journal(self.root/'scorer_probe_requests.jsonl',self.plan_hash)
        self.assertEqual(len(starts),2)
        self.assertEqual(len(ends),2)
        for key in probe.PROBE_IDS:
            self.assertEqual(starts[key]['seed'],probe.SEED)
            self.assertEqual(ends[key]['usage']['total_tokens'],110)
            self.assertEqual(ends[key]['finish_reason'],'stop')
        evidence=probe.completed_probe(self.root)
        self.assertTrue(evidence['passed'])
        self.assertEqual(evidence['physical_requests'],2)
        self.assertEqual(evidence['study_physical_requests'],5)
        self.assertEqual(len(evidence['usage']),5)
        with patch('httpx.Client') as client:
            replay=probe.execute(self.args('run'))
            client.assert_not_called()
        self.assertEqual(replay,report)

    def test_analysis_requires_probe_and_counts_all_five_physical_calls(self):
        from .analysis import costs
        from .test_analysis import synthetic
        self.check()
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect=self.response
            probe.execute(self.args('run'))
        for name in ('prep_gpu_sessions.jsonl','service_sessions.jsonl'):
            append(self.root/name,dict(event='start',session_id=name,plan_sha256='session',unix=time.time()))
            append(self.root/name,dict(event='end',session_id=name,plan_sha256='session',
                                      unix=time.time(),occupied_seconds=60))
        for index in range(50):
            append(self.root/'summary_requests.jsonl',dict(event='start',job_id=str(index),unix=time.time()))
            append(self.root/'summary_requests.jsonl',dict(event='end',job_id=str(index),unix=time.time(),
                outcome='response_received',status_code=200,usage=dict(prompt_tokens=10,completion_tokens=2,total_tokens=12)))
        save(self.root/'summary_job_index.json',dict(jobs=50))
        save(self.root/'source_index.json',dict(seconds=1))
        save(self.root/'candidate_index.json',{})
        plan,results,_,_=synthetic()
        run=self.root/'formal';run.mkdir()
        plan['config'].update(study_output_dir=str(self.root),deadline_unix=self.config['deadline_unix'],
                              study_run_dirs=[str(run)])
        with patch('src.t037.analysis.checked_journal',return_value=({},{})), \
             patch('src.t037.analysis.study_request_count',return_value=0), \
             patch('src.t037.analysis.integrity_checks',return_value={}):
            summary=costs(plan,'formal-hash',run,self.root/'alternate-output',results,study_root=self.root)
        self.assertTrue(summary['checks']['synthetic_scorer_probe_passed'])
        self.assertTrue(summary['all_checks_passed'])
        self.assertEqual(summary['offline_scorer_probe_requests'],5)
        self.assertEqual(summary['current_scorer_probe_requests'],2)
        self.assertFalse(summary['prior_scorer_probe_attempts'][0]['passed'])
        self.assertEqual(summary['study_physical_qwen_requests'],55)
        self.assertEqual(summary['study_physical_qwen_usage']['token_sums']['total_tokens'],1150)

    def test_unchanged_scorer_c_fails_after_two_calls_and_cannot_be_retuned(self):
        self.check()
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect=lambda *a,**kw:self.response(*a,**kw,constant_c=.5)
            with self.assertRaisesRegex(RuntimeError,'mechanism probe failed'):
                probe.execute(self.args('run'))
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count,2)
        report=json.loads((self.root/'scorer_probe.json').read_text())
        self.assertFalse(report['passed'])
        self.assertFalse(report['checks']['deletion_lowers_actual_scorer_c'])
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError,'already failed'):
                probe.execute(self.args('run'))
            client.assert_not_called()

    def test_retention_change_without_related_source_cannot_pass(self):
        self.check()
        def unrelated(*a,**kw):
            response=self.response(*a,**kw)
            body=json.loads(response.content)
            scored=json.loads(body['choices'][0]['message']['content'])
            for unit in scored['units']:
                if unit['unit_id'] in ('probe_main','probe_copy'):unit['r']=.1
            body['choices'][0]['message']['content']=json.dumps(scored)
            return type('Response',(),dict(status_code=200,content=encoded(body)))()
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect=unrelated
            with self.assertRaisesRegex(RuntimeError,'mechanism probe failed'):
                probe.execute(self.args('run'))
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count,2)
        report=json.loads((self.root/'scorer_probe.json').read_text())
        self.assertFalse(report['checks']['valid_related_r_and_known_retention'])
        self.assertIsNone(report['observed']['omitted_omission'])

    def test_unsettled_request_blocks_without_constructing_client(self):
        self.check()
        append(self.root/'scorer_probe_requests.jsonl',dict(event='start',probe_id='retained',plan_sha256=self.plan_hash))
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError,'Unknown'):
                probe.execute(self.args('run'))
            client.assert_not_called()

    def test_non200_raw_body_and_event_are_durable_before_parse_failure(self):
        self.check()
        response=type('Response',(),dict(status_code=503,content=b'{"error":"synthetic transport error"}'))()
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.return_value=response
            with self.assertRaisesRegex(RuntimeError,'output failed'):
                probe.execute(self.args('run'))
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count,1)
        events=rows(self.root/'scorer_probe_requests.jsonl')
        self.assertEqual(events[-1]['status_code'],503)
        self.assertEqual(probe.read_wire(events[-1]['response_wire']),response.content)
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError,'transport failed'):
                probe.execute(self.args('run'))
            client.assert_not_called()

    def test_malformed_score_preserves_raw_response_and_never_retries(self):
        self.check()
        body=dict(choices=[dict(message=dict(content='not score JSON'),finish_reason='stop')])
        response=type('Response',(),dict(status_code=200,content=encoded(body)))()
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.return_value=response
            with self.assertRaisesRegex(RuntimeError,'output failed'):
                probe.execute(self.args('run'))
        events=rows(self.root/'scorer_probe_requests.jsonl')
        self.assertEqual(probe.read_wire(events[-1]['response_wire']),response.content)
        self.assertEqual(len(events),2)
        self.assertEqual(json.loads((self.root/'scorer_probe.json').read_text())['status'],'FAIL')

    def test_expired_deadline_and_foreign_service_reserve_no_calls(self):
        self.check()
        self.config['deadline_unix']=time.time()-1
        # Changing the frozen request configuration is itself rejected before a call.
        with patch('httpx.Client') as client:
            with self.assertRaises(RuntimeError):
                probe.execute(self.args('run'))
            client.assert_not_called()
        self.assertFalse((self.root/'scorer_probe_requests.jsonl').exists())
        self.config['deadline_unix']=time.time()+3600
        with patch.object(probe,'owned',return_value=False),patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError,'owned'):
                probe.execute(self.args('run'))
            client.assert_not_called()

    def test_transport_unknown_is_permanently_reserved(self):
        self.check()
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect=TimeoutError('synthetic')
            with self.assertRaisesRegex(RuntimeError,'transport failed/unknown'):
                probe.execute(self.args('run'))
        self.assertEqual(len(rows(self.root/'scorer_probe_requests.jsonl')),2)
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError,'Prior scorer-probe transport failed'):
                probe.execute(self.args('run'))
            client.assert_not_called()

    def test_cancellation_settles_reserved_call_and_reserves_no_next_call(self):
        self.check()
        args=self.args('run');args.abort_event=threading.Event()
        def cancel_after_response(*a,**kw):
            response=self.response(*a,**kw)
            args.abort_event.set()
            return response
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect=cancel_after_response
            with self.assertRaisesRegex(RuntimeError,'cancelled'):
                probe.execute(args)
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count,1)
        starts,ends=probe.probe_journal(self.root/'scorer_probe_requests.jsonl',self.plan_hash)
        self.assertEqual(set(starts),{'retained'})
        self.assertEqual(set(ends),set(starts))
        self.assertFalse((self.root/'scorer_probe.json').exists())

    def test_accounting_metadata_tampering_is_rejected_against_durable_wire(self):
        self.check()
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect=self.response
            probe.execute(self.args('run'))
        path=self.root/'scorer_probe_requests.jsonl'
        events=rows(path)
        events[1]['usage']['total_tokens']=999
        path.write_bytes(b''.join(encoded(event)+b'\n' for event in events))
        with self.assertRaisesRegex(ValueError,'usage/finish metadata'):
            probe.probe_journal(path,self.plan_hash)


if __name__=='__main__':
    unittest.main()
