"""Offline adversarial fixtures for T057 accounting and denominator safeguards."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import t057_analyze as audit
from src.t053.judge import append, digest, encoded, write_bytes


class StatisticsTests(unittest.TestCase):
    def paired(self):
        return [dict(sample_id=str(i), pdf_sha256='pdf-' + str(i),
                     split='formal' if i < 24 else 'interface',
                     scores=dict(A=0, B=1 if i < 2 else 0, L=0),
                     execution_status=dict(A='success', B='success', L='success'))
                for i in range(26)]

    def test_interfaces_cannot_raise_formal_score_or_shrink_pdf_denominator(self):
        rows = self.paired()
        rows[24]['scores'] = rows[25]['scores'] = dict(A=0, B=1, L=0)
        first = audit.paired_statistics(rows)
        self.assertEqual(first['formal_correct']['B'], 2)
        self.assertEqual(first['comparisons']['B-A']['net_correct'], 2)
        self.assertAlmostEqual(first['comparisons']['B-A']['delta_percentage_points'], 100 / 12)
        self.assertEqual(first, audit.paired_statistics(rows))
        rows[1]['pdf_sha256'] = rows[0]['pdf_sha256']
        with self.assertRaisesRegex(ValueError, 'distinct PDFs'):
            audit.paired_statistics(rows)

    def test_parallel_owners_are_not_added_as_gpu_wall_time(self):
        merged = audit.merged_intervals([(5, 15), (0, 10), (30, 35), (35, 40)])
        self.assertEqual(merged, [[0, 15], [30, 40]])
        self.assertEqual(sum(b - a for a, b in merged), 25)
        with self.assertRaises(ValueError):
            audit.merged_intervals([(3, 2)])

    def test_exited_or_reused_owner_pid_is_inactive_but_live_worker_is_not(self):
        with patch('src.t053.runtime.process_start_ticks', side_effect=FileNotFoundError):
            self.assertFalse(audit.owned_process_alive(123, 10))
        with patch('src.t053.runtime.process_start_ticks', return_value=11):
            self.assertFalse(audit.owned_process_alive(123, 10))
        with patch('src.t053.runtime.process_start_ticks', return_value=10), \
                patch.object(Path, 'read_text', return_value='123 (worker) S 1 2'):
            self.assertTrue(audit.owned_process_alive(123, 10))
        with patch('src.t053.runtime.process_start_ticks', return_value=10), \
                patch.object(Path, 'read_text', return_value='123 (worker) Z 1 2'):
            self.assertFalse(audit.owned_process_alive(123, 10))

    def test_unknown_usage_is_not_zero_and_nested_fields_have_coverage(self):
        rows = [dict(usage=dict(prompt_tokens=10, completion_tokens=20, total_tokens=30,
                               completion_tokens_details=dict(reasoning_tokens=7)),
                     n=8, choice_count=8, image_count=3, seconds=2., status_code=200),
                dict(usage=None, n=1, choice_count=0, image_count=2, seconds=1., status_code=400)]
        cost = audit.cost_group(rows)
        self.assertIsNone(cost['total_usage']['total_tokens'])
        self.assertEqual(cost['known_usage_sum']['total_tokens'], 30)
        self.assertEqual(cost['unknown_usage_requests'], 1)
        self.assertEqual(cost['requested_candidates'], 9)
        self.assertEqual(cost['returned_candidates'], 8)
        self.assertEqual(cost['image_instances'], 5)
        self.assertEqual(cost['candidate_weighted_image_exposures'], 26)
        details = cost['all_usage_fields']['completion_tokens_details.reasoning_tokens']
        self.assertEqual(details['numeric_requests'], 1)
        self.assertEqual(details['total_requests'], 2)
        self.assertEqual(details['known_numeric_sum'], 7)

    def test_missing_context_needs_received_failure_or_actual_exhausted_cap(self):
        successful = dict(known_wire_failure=None)
        failed = dict(known_wire_failure='Received HTTP/schema failure: 400')
        self.assertEqual(audit.known_extraction_failure_proof(failed['known_wire_failure'],
                         [successful, failed], 1000, set()), 'original_received_method_failure')
        with self.assertRaises(ValueError):
            audit.known_extraction_failure_proof('missing context', [successful], 1000, set())
        with self.assertRaises(ValueError):
            audit.known_extraction_failure_proof('Per-case method call budget exhausted',
                                                [successful], 1000, {'attempt'})
        self.assertEqual(audit.known_extraction_failure_proof('Per-case method call budget exhausted',
                         [successful], 1, {'attempt'}), 'exhausted_per_case_cap_with_undispatched_attempt')
        with self.assertRaises(ValueError):
            audit.known_extraction_failure_proof(failed['known_wire_failure'],
                                                [failed, successful], 1000, set())


class WireTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        self.plan = dict(services=dict(reader=dict(model_alias='original-9b')), max_generation_requests=20,
                         max_extraction_http_per_case=10, max_reader_http_per_case=10)
        self.case = dict(sample_id='s', split='formal')
        self.identity = dict(role='reader', pid=123, proc_start_ticks=1, service_ready_sha256='ready')
        self.owners = dict(owners=dict(reader=dict(ready_unix=0., ended_unix=10.)))
        self.payload = dict(model='original-9b', n=1, max_tokens=4096, messages=[dict(role='user', content='query')])
        self.body = dict(choices=[dict(message=dict(content='<answer>x</answer>'), finish_reason='stop')],
                         usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15))
        self.start = dict(event='start', request_id='id', sample_id='s', split='formal', arm='A', role='reader',
                          stage='qa/attempt1', step=1, plan_sha256='plan', payload_sha256=digest(self.payload),
                          request=write_bytes(self.out/'request.gz', gzip.compress(encoded(self.payload))),
                          service_identity=self.identity, n=1, images=[], max_tokens=4096, unix=1.)
        self.end = dict(self.start, event='end', outcome='received', status_code=200,
                        response=write_bytes(self.out/'response', encoded(self.body)), seconds=1., unix=2.,
                        usage=self.body['usage'], unknown_usage=False)

    def tearDown(self):
        self.temp.cleanup()

    def write_events(self, events):
        (self.out/'generation_requests.jsonl').unlink(missing_ok=True)
        for event in events:
            append(self.out/'generation_requests.jsonl', event)
        (self.out/'generation_budget.json').write_text(json.dumps(dict(plan_sha256='plan', reserved=1, per_sample={'s/A': 1})))

    def run_audit(self):
        return audit.generation_audit(self.plan, 'plan', {'s': self.case}, self.out,
                                       {'reader': self.identity}, self.owners)

    def test_raw_wire_replay_and_orphaned_reference_rejection(self):
        self.write_events([self.start, self.end])
        records = self.run_audit()
        cost = dict(request_ids=['id'], physical_requests=1, known_usage=self.body['usage'],
                    http_seconds=1., unknown_usage_requests=0)
        self.assertEqual(len(audit.references(cost, records, 's', 'A')), 1)
        cost['request_ids'] = []
        with self.assertRaisesRegex(ValueError, 'omits/adds'):
            audit.references(cost, records, 's', 'A')

    def test_unsettled_or_unknown_request_cannot_be_a_completed_audit(self):
        self.write_events([self.start])
        with self.assertRaisesRegex(ValueError, 'Unsettled'):
            self.run_audit()
        end = dict(self.end, outcome='unknown')
        self.write_events([self.start, end])
        with self.assertRaisesRegex(ValueError, 'Unknown generation outcome'):
            self.run_audit()

    def test_response_usage_or_wire_mutation_cannot_pass_reconciliation(self):
        changed = copy.deepcopy(self.end)
        changed['usage']['total_tokens'] = 14
        self.write_events([self.start, changed])
        with self.assertRaisesRegex(ValueError, 'usage differs'):
            self.run_audit()
        self.write_events([self.start, self.end])
        (self.out/'request.gz').write_bytes(b'changed original request')
        with self.assertRaisesRegex(ValueError, 'wire bytes changed'):
            self.run_audit()

    def test_received_service_stop_error_cannot_be_recast_as_known_failure(self):
        for code in (429, 500):
            self.write_events([self.start, dict(self.end, status_code=code)])
            with self.assertRaisesRegex(ValueError, 'global stop contract'):
                self.run_audit()
        self.write_events([self.start, dict(self.end, status_code=400)])
        self.assertTrue(self.run_audit()['id']['known_wire_failure'])
        self.write_events([self.start, self.end])
        self.plan['max_reader_http_per_case'] = 0
        with self.assertRaisesRegex(ValueError, 'Per-case physical'):
            self.run_audit()

    def test_completion_guard_runs_before_any_private_or_network_work(self):
        (self.out/'workflow_complete.json').write_text(json.dumps(dict(plan_sha256='plan', logical_results=77, logical_labels=77)))
        with patch.object(audit, 'load_plan', return_value=(self.plan, 'plan', self.out)), \
                patch.object(audit.standing, 'load_inputs', side_effect=AssertionError('private truth opened')), \
                patch.object(audit, 'service_audit', side_effect=AssertionError('later audit entered')):
            with self.assertRaisesRegex(ValueError, 'not fully complete'):
                audit.analyze(self.out/'plan.json', self.out)


if __name__ == '__main__':
    unittest.main()
