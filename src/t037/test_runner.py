"""CPU contracts for frozen T037 requests, one-shot recovery and GPU ownership."""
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

from PIL import Image

from . import runner, runtime
from .runner import ARMS, append, digest, encoded, save, sha


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return list(range(len(text.encode()) // 4 + 1))

    def apply_chat_template(self, messages, **kwargs):
        return {'input_ids': list(range(len(encoded(messages)) // 4 + 10))}


class RunnerContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='t037-runtime-test-')
        self.root = Path(self.temp.name)
        self.path = self.root / 'plan.json'
        pdf = self.root / 'document.pdf'
        pdf.write_bytes(b'%PDF-test-source')
        image = self.root / 'page.png'
        Image.new('RGB', (56, 56), 'white').save(image)
        self.case = dict(sample_id='external_01', seed=20261025, split='confirm', dataset_index=0,
                         input=dict(question='PUBLIC_QUESTION', doc_id='PUBLIC_DOC'),
                         candidate_pages=[2, 1], pdf_path=str(pdf), pdf_sha256=sha(pdf),
                         analysis_input=dict(answer='PRIVATE_GT_SENTINEL', evidence_pages=[99]),
                         evaluation_only=dict(score='PRIVATE_SCORE_SENTINEL'),
                         pages=[dict(page=page, summary=f'PUBLIC_SUMMARY_{page}', source_units=[dict(
                             unit_id=f'p{page}_u1', page_id=page, text=f'PUBLIC_SOURCE_{page}',
                             bbox=[0, 0, 20, 20], source_valid=True)], image=dict(
                             path=str(image), sha256=sha(image), page=page, width=56, height=56,
                             visual_tokens=4, dpi=150)) for page in (1, 2)])
        self.config = dict(nav_max_tokens=8192, final_max_tokens=8192, context_tokens=131072,
                           page_budget=8, nav_text_token_cap=20000, final_text_token_cap=20000,
                           max_visual_tokens=32, image_dpi=150, generation_hard_cap=6,
                           study_generation_hard_cap=300, deadline_unix=time.time() + 86400,
                           endpoint='http://127.0.0.1:8037/v1')
        self.plan = dict(experiment='T037', arms=list(ARMS), version=1, config=self.config, cases=[self.case])
        self.tokenizer = patch.object(runner, '_tokenizer', return_value=FakeTokenizer())
        self.tokenizer.start()
        self.service = patch.object(runner, 'validate_service')
        self.service.start()

    def tearDown(self):
        self.tokenizer.stop()
        self.service.stop()
        self.temp.cleanup()

    def freeze(self, sources=None):
        save(self.path, self.plan)
        save(self.root / 'freeze.json', dict(plan_sha256=sha(self.path), sources=sources or {}))

    def args(self, mode='run'):
        return argparse.Namespace(plan=self.path, mode=mode, split='all', sample_ids=None, workers=1, timeout=1)

    def response(self, content, *, finish='stop', usage=42):
        value = dict(choices=[dict(message=dict(content=content), finish_reason=finish)],
                     usage=dict(prompt_tokens=usage, completion_tokens=10, total_tokens=usage + 10))
        return type('Response', (), dict(status_code=200, content=encoded(value)))()

    def shared_content(self, **kwargs):
        value = dict(overview='SHARED_OVERVIEW', pages=[dict(page_id=p, relevance=.8) for p in (1, 2)],
                     units=[dict(unit_id=f'p{p}_u1', r=.9, c=.2) for p in (1, 2)])
        value.update(kwargs)
        return json.dumps(value)

    def mock_response(self, url, *, content, headers):
        payload = json.loads(content)
        text = payload['messages'][0]['content']
        if isinstance(text, list):
            return self.response('<answer>57.3</answer>')
        if 'Score the supplied original' in text:
            return self.response(self.shared_content())
        return self.response('<document_summary>A_OVERVIEW</document_summary><selected_pages>2,1</selected_pages>')

    def test_public_input_whitelist_and_shared_bcd_final_request(self):
        for stage in runner.NAVIGATION_STAGES:
            body = encoded(runner.build_navigation_request(self.case, stage, self.config))
            self.assertNotIn(self.case['sample_id'].encode(), body)
            for secret in (b'PRIVATE_GT_SENTINEL', b'PRIVATE_SCORE_SENTINEL'):
                self.assertNotIn(secret, body)
        a_body = encoded(runner.build_navigation_request(self.case, 'A_navigation', self.config))
        self.assertNotIn(b'PUBLIC_SOURCE', a_body)
        self.assertIn(b'PUBLIC_SUMMARY', a_body)
        shared = runner.build_navigation_request(self.case, 'shared_navigation', self.config)
        public = json.loads(shared['messages'][0]['content'].split('\nINPUT:\n', 1)[1])
        for page in public['pages']:
            self.assertEqual(set(page), {'page_id', 'summary', 'source_units'})
            for unit in page['source_units']:
                self.assertEqual(set(unit), {'unit_id', 'text', 'source_valid'})
        self.assertTrue(all({'bbox', 'page_id'} <= set(unit) for unit in runner.source_index(self.case).values()))
        body = encoded(runner.build_final_request(self.case, [1, 2], 'SHARED', self.config))
        self.assertNotIn(b'PRIVATE_', body)
        self.assertNotIn(b'PUBLIC_SOURCE', body)
        self.assertNotIn(b'arm', body)
        self.assertEqual(len({encoded(runner.build_final_request(self.case, [1, 2], 'SHARED', self.config)) for a in 'BCD'}), 1)

    def test_shared_retention_prompt_binds_only_input_summary_without_schema_or_decode_change(self):
        prompt=runner.SHARED_INSTRUCTION
        self.assertIn('ONLY the literal INPUT.pages',prompt)
        self.assertIn('source_valid, r, the question, other pages, and your generated overview do NOT count',prompt)
        self.assertIn('A shared topic alone gives c=0',prompt)
        self.assertIn('Semantic paraphrases can retain facts',prompt)
        self.assertIn('keys overview, pages, units',prompt)
        self.assertEqual(prompt.count('One rubric-only contrast:'),1)
        self.assertNotIn('Amber Atlas',prompt)
        self.assertNotIn('supervisor signature',prompt)
        request=runner.build_navigation_request(self.case,'shared_navigation',self.config)
        self.assertEqual((request['max_tokens'],request['temperature'],request['top_p']),(8192,.6,.95))
        self.assertEqual(request['seed'],self.case['seed'])

    def test_draft_check_never_calls_api_and_run_requires_freeze(self):
        save(self.path, self.plan)
        with patch('httpx.Client') as client:
            result = runner.execute(self.args('check'))
            self.assertFalse(result['api_allowed'])
            self.assertFalse(result['frozen'])
            with self.assertRaisesRegex(ValueError, 'Frozen plan required'):
                runner.execute(self.args())
            client.assert_not_called()

    def test_unknown_inflight_prevents_api(self):
        self.freeze()
        append(self.root / 'requests.jsonl', dict(event='start', job_id='shared_navigation:external_01',
                                                plan_sha256=sha(self.path)))
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError, 'Unsettled'):
                runner.execute(self.args())
            client.assert_not_called()

    def test_single_shared_score_and_alias_final_resume(self):
        self.freeze()
        with patch.object(runner, 'ART', self.root / 'artifacts'), patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect = self.mock_response
            result = runner.execute(self.args())
            self.assertEqual(result['results'], 4)
            self.assertEqual(result['physical_requests'], 4)  # A nav, shared nav, A QA, shared BCD QA
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count, 4)
            result = runner.execute(self.args())
            self.assertEqual(result['physical_requests'], 4)
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count, 4)
        journal = runner.rows(self.root / 'requests.jsonl')
        self.assertEqual(sum(r['event'] == 'start' and r['stage'] == 'shared_navigation' for r in journal), 1)
        self.assertTrue(all('usage' in r and 'finish_reason' in r for r in journal if r['event'] == 'end'))
        results = runner.collect_results(self.root, self.plan, sha(self.path))
        self.assertEqual({tuple(v['pages_for_qa']) for v in results.values()}, {(1, 2)})
        self.assertEqual(len(runner.rows(self.root / 'logical_aliases.jsonl')), 2)
        original = runner.rows(self.root / 'arms/A/results.jsonl')[0]
        original['seed'] += 1
        save(self.root / 'arms/A/results.jsonl', original)
        with self.assertRaisesRegex(ValueError, 'binding mismatch'):
            runner.collect_results(self.root, self.plan, sha(self.path))

    def test_cancellation_settles_reserved_request_and_issues_no_next_call(self):
        self.freeze()
        abort=threading.Event()
        def response(url, *, content, headers):
            result=self.mock_response(url,content=content,headers=headers)
            abort.set()
            return result
        with patch.object(runner,'ART',self.root/'artifacts'),patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect=response
            with self.assertRaisesRegex(RuntimeError,'Generation stop requested'):
                runner.execute(self.args(),abort=abort)
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count,1)
        starts,ends=runner.checked_journal(self.root,sha(self.path),self.plan)
        self.assertEqual(len(starts),1)
        self.assertEqual(set(starts),set(ends))
        self.assertTrue(all(event['outcome']=='response_received' for event in ends.values()))

    def test_navigation_failure_is_recorded_without_retry_or_dependent_qa(self):
        self.freeze()
        def response(url, *, content, headers):
            payload = json.loads(content)
            text = payload['messages'][0]['content']
            if isinstance(text, str) and 'Score the supplied original' in text:
                return self.response(self.shared_content(units=[]))
            return self.mock_response(url, content=content, headers=headers)
        with patch.object(runner, 'ART', self.root / 'artifacts'), patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.post.side_effect = response
            runner.execute(self.args())
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count, 3)
            runner.execute(self.args())
            self.assertEqual(client.return_value.__enter__.return_value.post.call_count, 3)
        found = runner.collect_results(self.root, self.plan, sha(self.path))
        self.assertEqual(found['external_01', 'A']['execution_status'], 'success')
        self.assertTrue(all(found['external_01', arm]['execution_status'] == 'failed' and
                            found['external_01', arm]['request_id'] is None for arm in 'BCD'))

    def test_deadline_blocks_request_without_network(self):
        self.plan['config']['deadline_unix'] = time.time() - 1
        self.freeze()
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError, 'deadline reached'):
                runner.execute(self.args())
            client.assert_not_called()

    def test_navigation_null_and_duplicate_fields_preserve_unknown(self):
        raw = json.loads(self.response(self.shared_content(units=[dict(unit_id=f'p{p}_u1', r=None, c=None)
                                                                  for p in (1, 2)])).content)
        parsed = runner.parse_navigation(self.case, 'shared_navigation', raw, self.config)
        self.assertEqual(parsed['status'], 'success')
        bad = self.shared_content().replace('"overview": "SHARED_OVERVIEW"',
                                            '"overview": "one", "overview": "two"')
        with self.assertRaises(ValueError):
            runner.parse_navigation(self.case, 'shared_navigation', json.loads(self.response(bad).content), self.config)

    def test_frozen_pdf_pixels_source_and_caps_enforced(self):
        source = self.root / 'source.py'
        source.write_text('x=1\n')
        self.freeze({str(source): sha(source)})
        source.write_text('x=2\n')
        with self.assertRaisesRegex(ValueError, 'sources changed'):
            runner.load_plan(self.path)
        self.freeze()
        Path(self.case['pages'][0]['image']['path']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'image changed'):
            runner.load_plan(self.path)
        with self.assertRaisesRegex(ValueError, 'image budget'):
            runner.request_budget(runner.build_navigation_request(self.case, 'A_navigation', self.config),
                                  self.config, visual_tokens=33)

    def test_overview_cap_is_common_to_a_and_shared(self):
        oversized = 'x' * 2100
        a = '<document_summary>' + oversized + '</document_summary><selected_pages>1</selected_pages>'
        shared = self.shared_content(overview=oversized)
        for stage, content in (('A_navigation', a), ('shared_navigation', shared)):
            with self.assertRaisesRegex(ValueError, 'overview exceeds'):
                runner.parse_navigation(self.case, stage, json.loads(self.response(content).content), self.config)

    def test_study_counts_interface_directory_and_blocks_unknown_outcome(self):
        interface = self.root / 'interface'
        confirm = self.root / 'confirm'
        self.config['study_run_dirs'] = [str(interface), str(confirm)]
        append(interface / 'requests.jsonl', dict(event='start', job_id='A_navigation:other',
                                                 plan_sha256='interface'))
        self.freeze()
        self.assertEqual(runner.study_request_count(self.root, self.config), 1)
        with patch('httpx.Client') as client:
            with self.assertRaisesRegex(RuntimeError, 'Unsettled'):
                runner.execute(self.args())
            client.assert_not_called()

    def test_owned_service_required_before_network(self):
        self.freeze()
        self.service.stop()
        try:
            with patch('httpx.Client') as client:
                with self.assertRaisesRegex(RuntimeError, 'owned service record missing'):
                    runner.execute(self.args())
                client.assert_not_called()
        finally:
            self.service.start()

    def test_full_thirty_page_score_schema_fits_output_capacity(self):
        case = copy.deepcopy(self.case)
        template = case['pages'][0]
        case['candidate_pages'] = list(range(1, 31))
        case['pages'] = []
        for page_id in case['candidate_pages']:
            page = copy.deepcopy(template)
            page['page'] = page_id
            page['image']['page'] = page_id
            page['source_units'] = [dict(template['source_units'][0], unit_id=f'p{page_id}b{index}', page_id=page_id)
                                    for index in (1, 2)]
            case['pages'].append(page)
        plan = dict(self.plan, cases=[case])
        capacity = runner.preflight(plan)[0]['shared_output_capacity']
        self.assertEqual(capacity['page_records'], 30)
        self.assertEqual(capacity['unit_records'], 60)
        self.assertEqual(capacity['score_precision_decimal_places'], 3)
        self.assertEqual(capacity['overview_token_reservation'], 512)
        self.assertGreaterEqual(capacity['overview_json_escape_margin_tokens'], 512)
        self.assertLessEqual(capacity['planned_tokens'], capacity['output_token_ceiling'])

    def test_token_counter_uses_input_ids_and_budget_limit(self):
        payload = runner.build_navigation_request(self.case, 'A_navigation', self.config)
        count = runner.request_budget(payload, self.config)['text_tokens']
        self.assertGreater(count, 100)
        config = dict(self.config, nav_text_token_cap=count - 1)
        with self.assertRaisesRegex(ValueError, 'token budget'):
            runner.request_budget(payload, config)


class RuntimeContracts(unittest.TestCase):
    def test_gpu_sessions_count_and_unknown_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sessions.jsonl'
            append(path, dict(event='start', session_id='one', plan_sha256='a'))
            append(path, dict(event='end', session_id='one', plan_sha256='a', occupied_seconds=100))
            append(path, dict(event='start', session_id='two', plan_sha256='b'))
            elapsed, unknown = runtime.session_totals(path)
            self.assertEqual(elapsed, 100)
            self.assertEqual(set(unknown), {'two'})
            append(path, dict(event='end', session_id='two', plan_sha256='wrong', occupied_seconds=10))
            with self.assertRaisesRegex(ValueError, 'settlement differs'):
                runtime.session_totals(path)

    def test_pid_ownership_checks_start_ticks_and_group(self):
        with patch.object(runtime, 'identity', return_value=dict(start_ticks=12, pgid=23)):
            self.assertTrue(runtime.owned(1, dict(start_ticks=12, pgid=23)))
            self.assertFalse(runtime.owned(1, dict(start_ticks=13, pgid=23)))
            self.assertFalse(runtime.owned(1, dict(start_ticks=12, pgid=24)))

    def test_encoder_and_service_share_eight_hour_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'preparation_plan.json'
            config = dict(endpoint=runtime.ENDPOINT, context_tokens=131072,
                          deadline_unix=time.time() + 86400, gpu_limit_seconds=28800)
            save(path, dict(experiment='T037_PREP', config=config, jobs=[]))
            save(path.with_name('preparation_freeze.json'), dict(plan_sha256=sha(path)))
            for filename, seconds in (('prep_gpu_sessions.jsonl', 28700), ('service_sessions.jsonl', 100)):
                ledger = Path(tmp) / filename
                append(ledger, dict(event='start', session_id=filename, plan_sha256='a'))
                append(ledger, dict(event='end', session_id=filename, plan_sha256='a', occupied_seconds=seconds))
            with patch.object(runtime, 'ART', Path(tmp) / 'artifacts'), patch.object(runtime.subprocess, 'Popen') as process:
                with self.assertRaisesRegex(RuntimeError, 'Combined preparation and inference'):
                    runtime.serve(path)
                process.assert_not_called()

    def test_preparation_service_requires_frozen_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'preparation_plan.json'
            config = dict(endpoint=runtime.ENDPOINT, context_tokens=131072,
                          deadline_unix=time.time() + 86400, gpu_limit_seconds=28800)
            save(path, dict(experiment='T037_PREP', config=config, jobs=[]))
            self.assertEqual(runtime.load_runtime_plan(path, require_frozen=False)[0]['experiment'], 'T037_PREP')
            with self.assertRaisesRegex(ValueError, 'Frozen plan required'):
                runtime.load_runtime_plan(path)
            save(path.with_name('preparation_freeze.json'), dict(plan_sha256=sha(path)))
            self.assertEqual(runtime.load_runtime_plan(path)[1], sha(path))


if __name__ == '__main__':
    unittest.main()
