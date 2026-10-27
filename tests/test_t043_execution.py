"""CPU-only execution contracts. All HTTP/model/judge calls are mocked."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from src.t043 import runner, runtime, grade


class Fixture(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        image = self.root / 'page.png'
        image.write_bytes(b'frozen synthetic image')
        self.case = dict(sample_id='sample', split='interface', input=dict(doc_id='doc', question='Question?',
                         answer='PRIVATE_ANSWER', evidence_pages=[7]), pdf_sha256='a' * 64,
                         images=[dict(page=7, path=str(image), sha256=runner.sha(image))],
                         support_pages=[7], certification='PRIVATE_CERT', old_prediction='PRIVATE_OLD', score=1,
                         method_context=dict(kind='explicit_public', text='PUBLIC'))
        self.plan = dict(experiment='T043', output_dir=str(self.root / 'out'), artifact_dir=str(self.root / 'art'),
                         endpoint='http://127.0.0.1:8043/v1', max_generation_requests=12, max_judge_requests=8,
                         seed=43001, arms=['A', 'B', 'C', 'O'], deadline_unix=time.time() + 3600,
                         max_output_tokens=16384, stage_config=dict(initial=dict(max_output_tokens=3072,
                         max_output_tokens_by_arm=dict(A=16384, O=16384)), final=dict(max_output_tokens=16384)))

    def session(self, raw=None, status=200):
        session = MagicMock()
        session.__enter__.return_value = session
        session.post.return_value.content = raw if raw is not None else runner.encoded(dict(
            choices=[dict(message=dict(content='<answer>37</answer>'), finish_reason='stop')],
            usage=dict(prompt_tokens=10, completion_tokens=2)))
        session.post.return_value.status_code = status
        return session


class InputContract(Fixture):
    def test_public_projection_never_exposes_private_fields_or_other_arm_images(self):
        self.case['images_by_arm'] = dict(O=[self.case['images'][0]])
        public = runner.public_case(self.case, 'O')
        self.assertEqual(public['input'], dict(doc_id='doc', question='Question?'))
        self.assertEqual(public['method_context']['text'], 'PUBLIC')
        text = json.dumps(public)
        for private in ('PRIVATE_', 'support_pages', 'certification', 'images_by_arm', 'old_prediction', 'score'):
            self.assertNotIn(private, text)

    def test_image_ref_budgets_and_original_extra_sampling_are_preserved(self):
        self.case['seed'] = 20261042
        self.plan['preserve_case_seed'] = True
        source = self.root / 'source.json'
        original = dict(model='docmemo-model', repetition_penalty=1.05, stream=False, endpoint='DROP')
        source.write_bytes(runner.encoded(original))
        self.case.update(source_qa_payload_path=str(source), source_qa_payload_sha256=runner.sha(source))
        messages = [dict(role='user', content=[dict(type='text', text='Question?'), dict(type='image_ref', page=7)])]
        safe = runner.public_case(self.case)
        actual = runner.payload(self.plan, safe, 'A', 'initial', messages)
        self.assertEqual(actual['seed'], 20261042)
        self.assertEqual(actual['max_tokens'], 16384)
        self.assertEqual(actual['repetition_penalty'], 1.05)
        self.assertIs(actual['stream'], False)
        self.assertNotIn('endpoint', actual)
        self.assertEqual(actual['messages'][0]['content'][1]['type'], 'image_url')
        self.assertEqual(runner.payload(self.plan, safe, 'B', 'initial', messages)['max_tokens'], 3072)
        with self.assertRaisesRegex(ValueError, 'unselected image'):
            runner.hydrate_messages([dict(role='user', content=[dict(type='image_ref', page=8)])], safe)

    def test_arm_order_is_deterministic_per_case(self):
        self.assertEqual(runner.arm_order(self.plan, self.case), runner.arm_order(self.plan, self.case))
        self.assertEqual(set(runner.arm_order(self.plan, self.case)), set(self.plan['arms']))

    def test_native_judge_zero_and_lists_are_complete_json_and_source_unchanged(self):
        for native, expected in ((0, '0'), ([1, '01', 1], '[1,"01",1]')):
            self.case['input']['answer'] = native
            sample = grade.judge_sample(self.case)
            self.assertEqual(sample['answer'], expected)
            self.assertEqual(self.case['input']['answer'], native)


class GenerationJournal(Fixture):
    def call(self, journal):
        return journal.call('sample/A/initial', dict(model='mock', messages=[dict(role='user', content='safe')]),
                            dict(sample_id='sample', split='interface', arm='A', stage='initial'))

    def test_wire_is_durable_and_resume_does_not_dispatch_again(self):
        session = self.session()
        with patch('requests.Session', return_value=session):
            first = self.call(runner.Journal(self.plan, 'ph'))
        self.assertEqual(session.post.call_count, 1)
        self.assertFalse(session.trust_env)
        with patch('requests.Session', side_effect=AssertionError('unexpected network')):
            self.assertEqual(self.call(runner.Journal(self.plan, 'ph')), first)
        self.assertEqual([row['event'] for row in runner.rows(Path(self.plan['output_dir']) / 'generation_requests.jsonl')],
                         ['pending', 'end'])

    def test_received_wire_receipt_recovers_missing_end_without_retry(self):
        with patch('requests.Session', return_value=self.session()):
            first = self.call(runner.Journal(self.plan, 'ph'))
        path = Path(self.plan['output_dir']) / 'generation_requests.jsonl'
        pending = runner.rows(path)[0]
        path.write_bytes(runner.encoded(pending) + b'\n')
        with patch('requests.Session', side_effect=AssertionError('network after durable response')):
            self.assertEqual(self.call(runner.Journal(self.plan, 'ph')), first)
        self.assertEqual(len(runner.rows(path)), 2)

    def test_unknown_transport_and_http500_block_new_dispatch_and_resume(self):
        session = self.session()
        session.post.side_effect = TimeoutError('sensitive error text must not be printed')
        with patch('requests.Session', return_value=session):
            with self.assertRaisesRegex(RuntimeError, 'Unknown generation outcome'):
                self.call(runner.Journal(self.plan, 'ph'))
        with self.assertRaisesRegex(RuntimeError, 'Unknown generation transport'):
            runner.Journal(self.plan, 'ph')
        self.assertEqual(session.post.call_count, 1)
        self.plan['output_dir'] = str(self.root / 'http500')
        self.plan['artifact_dir'] = str(self.root / 'http500art')
        with patch('requests.Session', return_value=self.session(raw=b'{"error":"cache"}', status=500)):
            with self.assertRaisesRegex(RuntimeError, 'infrastructure failure'):
                self.call(runner.Journal(self.plan, 'ph'))
        with self.assertRaisesRegex(RuntimeError, 'infrastructure failure'):
            runner.Journal(self.plan, 'ph')

    def test_strict_interface_failure_prohibits_formal_dispatch(self):
        self.plan.update(strict_interface=True, method_module='src.t043.method')
        formal = dict(self.case, sample_id='formal', split='formal')
        method = MagicMock()
        method.build_initial.return_value = [dict(role='user', content='safe')]
        method.build_final.return_value = None
        response = self.session(raw=runner.encoded(dict(choices=[dict(
            message=dict(content='no terminal answer'), finish_reason='length')], usage={})))
        with patch.object(runner, 'load_plan', return_value=(self.plan, 'ph', [formal, self.case])), \
             patch.object(runner.importlib, 'import_module', return_value=method), \
             patch('requests.Session', return_value=response):
            with self.assertRaisesRegex(RuntimeError, 'Interface technical failure'):
                runner.execute('unused')
        results = runner.rows(Path(self.plan['output_dir']) / 'results.jsonl')
        self.assertEqual(len(results), 4)
        self.assertTrue(all(row['sample_id'] == 'sample' for row in results))
        self.assertEqual(response.post.call_count, 4)


class JudgeJournal(Fixture):
    def setUp(self):
        super().setUp()
        self.plan['judge_retry_policy'] = dict(max_explicit_retries=1,
            eligible_error_types=['APIConnectionError', 'APITimeoutError'])
        self.kwargs = dict(model='gpt-6-luna', temperature=0, max_tokens=512,
                           messages=[dict(role='user', content='unchanged judge prompt')])

    def test_explicit_connection_retry_gets_new_id_and_retains_failure(self):
        client = MagicMock()
        error = type('APIConnectionError', (Exception,), {})('private transport details')
        response = MagicMock()
        response.model_dump.return_value = dict(choices=[dict(message=dict(content='{"binary_correctness":1}'),
                                                               finish_reason='stop')], usage=dict(total_tokens=4))
        client.with_options.return_value.chat.completions.create.side_effect = [error, response]
        journal = grade.BudgetJournal(self.plan, 'ph')
        result = journal.create(client, 'logical', self.kwargs)
        self.assertEqual(result.choices[0].message.content, '{"binary_correctness":1}')
        self.assertEqual(client.with_options.return_value.chat.completions.create.call_count, 2)
        self.assertEqual(journal.starts[2]['retry_of_request_id'], 1)
        self.assertFalse(journal.ends[1]['success'])
        self.assertTrue(journal.ends[2]['success'])
        resumed = grade.BudgetJournal(self.plan, 'ph')
        with patch.object(client, 'with_options', side_effect=AssertionError('network during replay')):
            replay = resumed.create(client, 'logical', self.kwargs)
        self.assertEqual(replay.choices[0].message.content, result.choices[0].message.content)

    def test_orphan_pending_is_not_retried(self):
        client = MagicMock()
        response = MagicMock()
        response.model_dump.return_value = dict(choices=[dict(message=dict(content='{}'), finish_reason='stop')])
        client.with_options.return_value.chat.completions.create.return_value = response
        journal = grade.BudgetJournal(self.plan, 'ph')
        journal.create(client, 'logical', self.kwargs)
        path = Path(self.plan['output_dir']) / 'judge_requests.jsonl'
        path.write_bytes(runner.encoded(runner.rows(path)[0]) + b'\n')
        with self.assertRaisesRegex(RuntimeError, 'Orphan pending'):
            grade.BudgetJournal(self.plan, 'ph')


class RuntimeOwnership(unittest.TestCase):
    def test_cache_is_off_and_existing_pid_reuse_is_not_signalled(self):
        command = runtime.command_for(dict(port=8043))
        self.assertEqual(command[command.index('--mm-processor-cache-gb') + 1], '0')
        with self.assertRaises(ValueError):
            runtime.command_for(dict(runtime=dict(mm_processor_cache_gb=.25)))
        identity = dict(pid=987654, pgid=987654, session_id=987654, start_ticks='1', state='S')
        with patch.object(runtime, 'process_identity', return_value=dict(identity, start_ticks='2')), \
             patch.object(runtime.os, 'killpg') as kill:
            with self.assertRaisesRegex(RuntimeError, 'PID was reused'):
                runtime.stop_owned_group(MagicMock(pid=987654), identity)
            kill.assert_not_called()

    def test_orphan_cpu_worker_is_released_after_its_leader_exits(self):
        with tempfile.TemporaryDirectory() as folder:
            ready = Path(folder) / 'ready'
            script = ('import subprocess,sys,time,pathlib; '
                      'subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"]); '
                      'pathlib.Path(sys.argv[1]).write_text("ready");time.sleep(30)')
            process = subprocess.Popen([sys.executable, '-c', script, str(ready)], start_new_session=True)
            identity = runtime.process_identity(process.pid)
            try:
                until = time.monotonic() + 3
                while not ready.exists() and time.monotonic() < until:
                    time.sleep(.02)
                self.assertTrue(ready.exists())
                os.kill(process.pid, signal.SIGTERM)
                process.wait(timeout=2)
                self.assertTrue(runtime.group_members(process.pid))
                runtime.stop_owned_group(process, identity, term_seconds=2, kill_seconds=2)
                self.assertFalse(runtime.group_members(process.pid))
            finally:
                if runtime.group_members(process.pid):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)


if __name__ == '__main__':
    unittest.main()
