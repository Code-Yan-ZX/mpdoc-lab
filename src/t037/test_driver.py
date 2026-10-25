"""CPU-only driver state guards; every inference/process boundary is mocked."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from . import driver
from .common import append, save, sha


class DriverContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='t037-driver-test-')
        self.root = Path(self.temp.name)
        self.art, self.out = self.root/'artifacts', self.root/'results'
        self.art.mkdir();self.out.mkdir()
        self.patches=[patch.object(driver,'ART',self.art),patch.object(driver,'OUT',self.out),
                      patch.object(driver,'study',return_value=dict(deadline_unix=time.time()+86400))]
        for item in self.patches:item.start()
        manifest=self.art/'data_manifest.jsonl'
        manifest.write_text(''.join(json.dumps(dict(sample_id=f'case{i}'))+'\n' for i in range(50)))
        labels=self.art/'labels.jsonl';labels.write_text('ISOLATED_LABEL_BYTES_NOT_PARSED')
        save(self.out/'data_audit.json',dict(passed=True,manifest_sha256=sha(manifest),labels_sha256=sha(labels)))
        save(self.out/'data_independent_review.json',dict(status='PASS'))
        save(self.out/'implementation_review.json',dict(status='PASS',reviewed_sources={
            name:sha(driver.ROOT/name) for name in driver.IMPLEMENTATION_FILES}))
        save(self.out/'grading_analysis_review.json',dict(status='PASS',unresolved_critical_findings=[],source_sha256={
            name:sha(driver.ROOT/name) for name in driver.GRADING_FILES}))
        append(self.out/'prep_gpu_sessions.jsonl',dict(event='start',session_id='prepared',plan_sha256='frozen'))
        append(self.out/'prep_gpu_sessions.jsonl',dict(event='end',session_id='prepared',plan_sha256='frozen',occupied_seconds=1))
        payload=self.art/'candidate.json';save(payload,dict(top_pages=[1]))
        save(self.out/'candidate_index.json',dict(cases=[dict(sample_id=f'case{i}',path=str(payload),sha256=sha(payload)) for i in range(50)]))

    def tearDown(self):
        for item in reversed(self.patches):item.stop()
        self.temp.cleanup()

    def test_check_launches_no_process_or_http(self):
        with patch('sys.argv',['driver','check']),patch.object(driver.subprocess,'Popen') as process, \
                patch('httpx.Client') as client,patch('sys.stdout',new_callable=io.StringIO) as output:
            driver.main()
        result=json.loads(output.getvalue())
        self.assertFalse(result['api_allowed'])
        self.assertNotIn('candidate_index_50',result['pending'])
        self.assertFalse(result['model_launch_allowed'])
        process.assert_not_called();client.assert_not_called()

    def test_encoder_must_be_complete_and_settled(self):
        append(self.out/'prep_gpu_sessions.jsonl',dict(event='start',session_id='encoder',plan_sha256='frozen'))
        result=driver.prerequisites()
        self.assertFalse(result['ready'])
        self.assertIn('encoder_session_not_settled',result['pending'])
        (self.out/'candidate_index.json').unlink()
        self.assertIn('candidate_index_50',driver.prerequisites()['pending'])

    def test_missing_encoder_cost_ledger_is_not_zero_ready(self):
        (self.out/'prep_gpu_sessions.jsonl').unlink()
        result=driver.prerequisites()
        self.assertFalse(result['ready'])
        self.assertIn('encoder_ledger_missing_or_empty',result['pending'])

    def test_source_review_hash_change_blocks_run_before_process(self):
        value=json.loads((self.out/'implementation_review.json').read_text())
        value['reviewed_sources']['src/t037/runner.py']='wrong'
        save(self.out/'implementation_review.json',value)
        with patch.object(driver.subprocess,'Popen') as process:
            with self.assertRaisesRegex(ValueError,'review no longer binds'):
                driver.prerequisites()
            process.assert_not_called()

    def test_inflight_and_failed_stages_never_automatically_reenter(self):
        journal=self.art/'driver_events.jsonl'
        event=dict(stage='cpu_tests',sources={'version':'one'})
        append(journal,dict(event,event='stage_start'))
        with self.assertRaisesRegex(RuntimeError,'Unsettled driver stage'):
            driver.checked_stages()
        append(journal,dict(event,event='stage_end',outcome='failed'))
        with self.assertRaisesRegex(RuntimeError,'no automatic retry'):
            driver.checked_stages()

    def test_completed_stage_artifacts_bound_on_resume(self):
        artifact=self.art/'receipt.json';save(artifact,dict(status='PASS'))
        event=dict(stage='cpu_tests',sources={'version':'one'})
        append(self.art/'driver_events.jsonl',dict(event,event='stage_start'))
        append(self.art/'driver_events.jsonl',dict(event,event='stage_end',outcome='success',artifacts={str(artifact):sha(artifact)}))
        self.assertEqual(list(driver.checked_stages()),['cpu_tests'])
        save(artifact,dict(status='CHANGED'))
        with self.assertRaisesRegex(ValueError,'Completed driver artifact changed'):
            driver.checked_stages()

    def test_source_mutation_during_run_blocks_next_stage(self):
        with patch.object(driver,'source_hashes',return_value={'module':'before'}):
            instance=driver.Driver()
        with patch.object(driver,'source_hashes',return_value={'module':'after'}):
            with self.assertRaisesRegex(ValueError,'source changed'):
                instance.guard()

    def test_interface_gate_allows_reader_logic_failure_without_judging(self):
        plan=dict(cases=[dict(sample_id=f'i{i}',split='interface') for i in range(2)],config={})
        ends={f'{stage}:i{i}':dict(response_wire={}) for i in range(2) for stage in ('A_navigation','shared_navigation')}
        results={}
        for i in range(2):
            for arm in 'ABCD':
                trace=self.art/f'i{i}_{arm}.json'
                save(trace,dict(request=dict(status_code=200,outcome='response_received'),
                     raw_response=dict(choices=[dict(message=dict(content='<scratchpad>Need another page.</scratchpad><query_update>Find the reported evidence.</query_update><notes>Evidence not supplied.</notes>'),finish_reason='stop')])))
                results[f'i{i}',arm]=dict(navigation_status='success',execution_status='failed',trace_path=str(trace))
        instance=driver.Driver.__new__(driver.Driver)
        with patch('src.t037.runner.load_plan',return_value=(plan,'frozen')), \
             patch('src.t037.runner.checked_journal',return_value=({},ends)), \
             patch('src.t037.runner.collect_results',return_value=results), \
             patch('src.t037.runner.read_wire',return_value=b'{}'), \
             patch('src.t037.runner.parse_navigation',return_value=dict(status='success')):
            instance.interface_gate()
        result=json.loads((self.out/'interface_smoke.json').read_text())
        self.assertEqual(result['status'],'PASS')
        self.assertFalse(result['accuracy_evaluated'])
        self.assertEqual(result['observed_reader_execution_failures'],8)
        self.assertEqual(result['reader_response_types']['query_update'],8)
        self.assertTrue(result['all_reader_logic_failures'])

    def test_interface_bad_navigation_stops_feasibility(self):
        plan=dict(cases=[dict(sample_id=f'i{i}',split='interface') for i in range(2)],config={})
        ends={f'{stage}:i{i}':dict(response_wire={}) for i in range(2) for stage in ('A_navigation','shared_navigation')}
        instance=driver.Driver.__new__(driver.Driver)
        with patch('src.t037.runner.load_plan',return_value=(plan,'frozen')), \
             patch('src.t037.runner.checked_journal',return_value=({},ends)), \
             patch('src.t037.runner.collect_results',return_value={i:dict(navigation_status='failed') for i in range(8)}), \
             patch('src.t037.runner.read_wire',return_value=b'{}'), \
             patch('src.t037.runner.parse_navigation',side_effect=ValueError('bad score JSON')):
            with self.assertRaisesRegex(ValueError,'bad score JSON'):
                instance.interface_gate()
        self.assertFalse((self.out/'interface_smoke.json').exists())

    def test_probe_failure_blocks_summaries_and_does_not_retry(self):
        instance=driver.Driver.__new__(driver.Driver)
        save(self.out/'scorer_probe.json',dict(status='FAIL',passed=False,physical_requests=3,completed_calls=3))
        with patch.object(instance,'command') as command:
            with self.assertRaisesRegex(RuntimeError,'stop feasibility before page summaries'):
                instance.scorer_probe(self.out/'preparation_plan.json')
            self.assertEqual(command.call_count,1)
        self.assertLess(driver.STAGES.index('scorer_probe'),driver.STAGES.index('summaries'))
        self.assertGreater(driver.STAGES.index('scorer_probe'),driver.STAGES.index('prep_service'))

    def test_probe_gate_requires_exactly_three_successful_physical_calls(self):
        instance=driver.Driver.__new__(driver.Driver)
        save(self.out/'scorer_probe.json',dict(status='PASS',passed=True,physical_requests=2,completed_calls=2))
        with patch.object(instance,'command'):
            with self.assertRaisesRegex(RuntimeError,'One-shot synthetic scorer check failed'):
                instance.scorer_probe(self.out/'preparation_plan.json')

    def test_reader_protocol_rejects_malformed_missing_and_truncated_terminals(self):
        for text,finish in (('<answer>unclosed','stop'),('<answer>complete</answer>','length'),
                            ('unstructured text','stop'),('<query_update>x</query_update><answer>y</answer>','stop'),
                            ('<scratchpad>unclosed\n<answer>x</answer>','stop')):
            raw=dict(choices=[dict(message=dict(content=text),finish_reason=finish)])
            with self.subTest(text=text,finish=finish),self.assertRaises(RuntimeError):
                driver.reader_protocol(raw)
        for kind in ('answer','not_answerable'):
            raw=dict(choices=[dict(message=dict(content=f'<scratchpad>Analysis.</scratchpad><{kind}>response</{kind}>'),finish_reason='stop')])
            self.assertEqual(driver.reader_protocol(raw),kind)

    def test_manifest_hash_and_candidate_identity_are_bound_to_data_audit(self):
        with (self.art/'data_manifest.jsonl').open('a') as handle:handle.write('changed')
        with self.assertRaisesRegex(ValueError,'hashes differ from the data audit'):
            driver.prerequisites()

    def test_v2_final_plan_keeps_phase_history_and_original_budgets(self):
        for split in ('interface','confirm'):
            save(self.art/split/'plan.json',dict(config=dict(page_budget=8,nav_max_tokens=8192,final_max_tokens=8192)))
        options=dict(scorer_phase='v2_summary_only',scorer_probe_expected_calls=2,study_scorer_probe_hard_cap=5,
                     prior_scorer_attempt_manifest='/fixed/archive.json')
        instance=driver.Driver.__new__(driver.Driver)
        with patch.object(instance,'command'),patch.object(driver,'v2_settings',return_value=options):
            instance.build_plans()
        for split in ('interface','confirm'):
            config=json.loads((self.art/split/'plan.json').read_text())['config']
            self.assertEqual(config['scorer_probe_expected_calls'],2)
            self.assertEqual(config['study_scorer_probe_hard_cap'],5)
            self.assertEqual(config['page_budget'],8)
            self.assertEqual(config['nav_max_tokens']+config['final_max_tokens'],16384)

    def test_v2_gpu_ledger_guard_requires_unchanged_v1_prefix(self):
        from .runtime import verify_prior_ledgers
        receipts={}
        for filename in ('prep_gpu_sessions.jsonl','service_sessions.jsonl'):
            original=self.out/filename;original.write_bytes(b'original-record\n')
            snapshot=self.art/('archived_'+filename);snapshot.write_bytes(original.read_bytes())
            receipts[str(original)]=dict(path=str(snapshot),sha256=sha(snapshot))
        manifest=self.art/'archive.json';save(manifest,dict(receipts=receipts))
        config=dict(scorer_phase='v2_summary_only',prior_scorer_attempt_manifest=str(manifest),
                    prior_scorer_attempt_manifest_sha256=sha(manifest))
        verify_prior_ledgers(self.out,config)
        with (self.out/'service_sessions.jsonl').open('ab') as handle:handle.write(b'new-v2-record\n')
        verify_prior_ledgers(self.out,config)
        (self.out/'service_sessions.jsonl').write_bytes(b'')
        with self.assertRaisesRegex(ValueError,'reset or rewritten'):
            verify_prior_ledgers(self.out,config)

    def test_v2_adopts_all_existing_jobs_and_leaves_v1_plan_unchanged(self):
        image=self.art/'original.png';image.write_bytes(b'original-pixels')
        jobs=self.art/'summary_jobs.jsonl'
        jobs.write_bytes(b''.join(json.dumps(dict(job_id=i)).encode()+b'\n' for i in range(1500)))
        plan=self.out/'preparation_plan.json'
        save(plan,dict(experiment='T037_PREP',config=dict(page_budget=8),jobs_path=str(jobs),jobs_sha256=sha(jobs),summary_job_count=1500))
        frozen=self.out/'preparation_freeze.json'
        save(frozen,dict(plan_sha256=sha(plan),sources={},resources={str(jobs):sha(jobs),str(image):sha(image)}))
        index=self.out/'summary_job_index.json';save(index,dict(jobs=1500))
        receipts={}
        for source in (plan,frozen,index):
            snapshot=self.art/('archived_'+source.name);snapshot.write_bytes(source.read_bytes())
            receipts[str(source)]=dict(path=str(snapshot),sha256=sha(snapshot))
        manifest=self.art/'manifest.json';save(manifest,dict(receipts=receipts))
        prior=self.out/'scorer_probe_prior_attempts.json';save(prior,dict(attempts=[]))
        options=dict(scorer_phase='v2_summary_only',scorer_probe_expected_calls=2,study_scorer_probe_hard_cap=5,
                     prior_scorer_attempt_manifest=str(manifest),prior_scorer_attempts_path=str(prior))
        original_sha=sha(plan)
        with patch.object(driver,'v2_settings',return_value=options),patch.object(driver,'prior_phase_gate'):
            driver.adopt_summary_jobs()
        adopted=json.loads((self.out/'preparation_v2_plan.json').read_text())
        self.assertEqual(sha(plan),original_sha)
        self.assertEqual(adopted['jobs_sha256'],sha(jobs))
        self.assertEqual(adopted['config']['scorer_probe_expected_calls'],2)
        receipt=json.loads((self.out/'summary_jobs_v2_adoption.json').read_text())
        self.assertEqual(receipt['rerendered_pages'],0)
        image.write_bytes(b'changed')
        with patch.object(driver,'v2_settings',return_value=options),patch.object(driver,'prior_phase_gate'):
            with self.assertRaisesRegex(ValueError,'job/image/resource changed'):
                driver.adopt_summary_jobs()

    def test_cleanup_only_signals_owned_child(self):
        instance=driver.Driver.__new__(driver.Driver)
        process=type('Process',(),dict(pid=123,poll=lambda self:None))()
        with patch.object(driver,'owned',return_value=False),patch.object(driver.os,'killpg') as kill:
            with self.assertRaisesRegex(RuntimeError,'ownership changed'):
                instance.stop_process(process,dict(start_ticks=1,pgid=123))
            kill.assert_not_called()


if __name__=='__main__':unittest.main()
