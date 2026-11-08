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


class StartupRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.out, self.art = base/'out', base/'art'
        self.archive_dir = self.out/'startup_attempts/attempt0'
        self.service_dir = self.art/'startup_attempts/attempt0/services'
        self.archive_dir.mkdir(parents=True)
        cfg = {role: dict(gpu=0, model_path=role) for role in ('extractor', 'mineru', 'reader')}
        self.initial = dict(experiment='T057', created_unix=0., deadline_unix=100., service_seconds=40.,
                            services=cfg, manifest={}, arms=['A', 'B', 'L'], max_generation_requests=16000)
        self.initial_path = self.archive_dir/'plan.json'
        audit.save(self.initial_path, self.initial)
        self.initial_sha = audit.sha(self.initial_path)
        self.archive = dict(experiment='T057', initial_plan_sha256=self.initial_sha, archived_unix=35.,
                            initial_services_path=str(self.service_dir), zero_scientific_requests=True,
                            zero_judge_requests=True, original_deadline_unix=100., extraction_phase_deadline_unix=50.,
                            redirects={str(self.out/'plan.json'): dict(path=str(self.initial_path), sha256=self.initial_sha)})
        for i, role in enumerate(('extractor', 'mineru')):
            directory = self.service_dir/role
            directory.mkdir(parents=True)
            leader = 100 + i * 10
            record = dict(role=role, config=cfg[role], plan_sha256=self.initial_sha,
                          pid=leader, proc_start_ticks=1, started_unix=10. + 2*i)
            released = dict(record, launched=True, released=True, cleanup_pending_pids=[],
                            ended_unix=20. + 10*i, release_reason='startup_failed',
                            observed_owned_processes={str(leader+j): j+1 for j in range(6+i)})
            for name, value in [('server.json', record), ('server_released.json', released)]:
                path = directory/name
                audit.save(path, value)
                self.archive['redirects'][str(self.art/'services'/role/name)] = dict(path=str(path), sha256=audit.sha(path))
        self.plan = copy.deepcopy(self.initial)
        self.plan['created_unix'] = 36.
        for role, cfg in self.plan['services'].items():
            cfg.update(cuda_home='/toolkit', flashinfer_workspace_base='/owned')
            if role != 'reader':
                cfg['phase_deadline_unix'] = 50.
        self.archive_path = self.archive_dir/'archive.json'
        self.plan['recovery'] = dict(kind='explicit_one_startup_environment_recovery',
            initial_plan_path=str(self.initial_path), initial_plan_sha256=self.initial_sha,
            archive_path=str(self.archive_path), initial_services_path=str(self.service_dir),
            scientific_requests_before_recovery=0, judge_requests_before_recovery=0, source_changes={},
            original_extraction_phase_deadline_unix=50., absolute_research_deadline_not_reset=True)
        self.refresh_archive()
        self.alive = patch.object(audit, 'owned_process_alive', return_value=False)
        self.alive.start()

    def tearDown(self):
        self.alive.stop()
        self.temp.cleanup()

    def refresh_archive(self):
        for value in self.archive['redirects'].values():
            value['sha256'] = audit.sha(value['path'])
        audit.save(self.archive_path, self.archive)
        self.plan['recovery']['archive_sha256'] = audit.sha(self.archive_path)

    def run_audit(self):
        return audit.startup_recovery_audit(self.plan, self.out, self.art)

    def test_failed_startup_cost_is_separate_and_all_owner_union_is_not_sum(self):
        startup = self.run_audit()
        self.assertEqual(startup['inactive_observed_processes'], 13)
        self.assertEqual(startup['prediction_rows'], 0)
        self.assertFalse(startup['method_failure'])
        self.assertEqual(startup['summed_gpu_owner_union_seconds'], 20.)
        self.assertEqual(startup['summed_model_owner_seconds'], 28.)
        primary = audit.owner_cost({role: dict(gpu=0, started_unix=a, ended_unix=b, owner_seconds=b-a)
                    for role, a, b in [('extractor', 40., 55.), ('mineru', 42., 58.), ('reader', 60., 70.)]}, 'primary')
        overall = audit.overall_service_cost(primary, startup)
        self.assertEqual(len(overall['owners']), 5)
        self.assertEqual(overall['gpu_owner_interval_unions'], {'0': [[10., 30.], [40., 58.], [60., 70.]]})
        self.assertEqual(overall['summed_gpu_owner_union_seconds'], 48.)
        self.assertEqual(overall['summed_model_owner_seconds'], 69.)
        self.assertEqual(audit.overall_service_cost(primary, None)['summed_gpu_owner_union_seconds'], 28.)
        self.assertIsNone(audit.startup_recovery_audit(self.initial, self.out, self.art))

    def test_archive_or_archived_release_mutation_cannot_pass(self):
        self.archive_path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'archive SHA'):
            self.run_audit()
        self.refresh_archive()
        (self.service_dir/'extractor/server_released.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Archived startup bytes'):
            self.run_audit()

    def test_legacy_ready_or_scientific_artifact_invalidates_zero_question_claim(self):
        for path in (self.service_dir/'mineru/server_ready.json', self.archive_dir/'generation_requests.jsonl'):
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'readiness|scientific or judge'):
                self.run_audit()
            path.unlink()

    def test_matching_live_worker_or_missing_inventory_cannot_be_called_released(self):
        with patch.object(audit, 'owned_process_alive', side_effect=lambda pid, ticks: int(pid) == 115):
            with self.assertRaisesRegex(ValueError, 'still alive'):
                self.run_audit()
        path = self.service_dir/'mineru/server_released.json'
        value = audit.read_json(path)
        value['observed_owned_processes'].pop('116')
        audit.save(path, value)
        self.refresh_archive()
        with self.assertRaisesRegex(ValueError, 'all 13'):
            self.run_audit()

    def test_recovery_cannot_reset_deadlines_or_change_scientific_parameters(self):
        original = copy.deepcopy(self.plan)
        for mutate in (lambda p: p.update(deadline_unix=101.),
                       lambda p: p['services']['mineru'].update(phase_deadline_unix=51.),
                       lambda p: p['services']['extractor'].update(model_path='replacement'),
                       lambda p: p.update(max_generation_requests=16001)):
            self.plan = copy.deepcopy(original)
            mutate(self.plan)
            with self.assertRaisesRegex(ValueError, 'deadline|parameters|scientific plan'):
                self.run_audit()

    def test_old_release_must_bind_initial_plan_and_confirm_cleanup(self):
        path = self.service_dir/'mineru/server_released.json'
        original = audit.read_json(path)
        for key, value in [('plan_sha256', 'another-plan'), ('released', False), ('cleanup_pending_pids', [111])]:
            audit.save(path, dict(original, **{key: value}))
            self.refresh_archive()
            with self.assertRaisesRegex(ValueError, 'identity/config|cleanup not confirmed'):
                self.run_audit()

    def add_second_archive(self):
        directory = self.out/'startup_attempts/attempt1'
        directory.mkdir(parents=True)
        initial_path = directory/'plan.json'
        audit.save(initial_path, self.plan)
        initial_sha = audit.sha(initial_path)
        service_dir = self.art/'startup_attempts/attempt1/services'
        archive = dict(experiment='T057', initial_plan_sha256=initial_sha, archived_unix=65.,
                       failure_class='startup_kv_profile_failure', inactive_observed_processes=10,
                       initial_services_path=str(service_dir), zero_scientific_requests=True,
                       zero_judge_requests=True, original_deadline_unix=100., extraction_phase_deadline_unix=50.,
                       redirects={str(self.out/'plan.json'): dict(path=str(initial_path), sha256=initial_sha)})
        for i, role in enumerate(('extractor', 'mineru')):
            role_dir = service_dir/role
            role_dir.mkdir(parents=True)
            leader = 200 + i*10
            record = dict(role=role, config=self.plan['services'][role], plan_sha256=initial_sha,
                          pid=leader, proc_start_ticks=1, started_unix=40. + 2*i)
            released = dict(record, launched=True, released=True, cleanup_pending_pids=[],
                            ended_unix=50. + 10*i, release_reason='startup_failed',
                            observed_owned_processes={str(leader+j): j+1 for j in range(5)})
            for name, value in [('server.json', record), ('server_released.json', released)]:
                path = role_dir/name
                audit.save(path, value)
                archive['redirects'][str(self.art/'services'/role/name)] = dict(path=str(path), sha256=audit.sha(path))
        archive_path = directory/'archive.json'
        audit.save(archive_path, archive)
        self.plan['created_unix'] = 66.
        self.plan['recovery']['additional_startup_failures'] = [dict(
            kind='explicit_zero_question_profile_recovery', initial_plan_path=str(initial_path),
            initial_plan_sha256=initial_sha, archive_path=str(archive_path), archive_sha256=audit.sha(archive_path),
            initial_services_path=str(service_dir), inactive_observed_processes=10,
            scientific_requests_before_recovery=0, judge_requests_before_recovery=0,
            original_extraction_phase_deadline_unix=50.)]

    def test_two_failed_startups_keep_zero_predictions_and_seven_owner_union(self):
        self.add_second_archive()
        first = self.run_audit()
        additional = audit.additional_startup_audits(self.plan, self.out, self.art)
        self.assertEqual(len(additional), 1)
        self.assertEqual(additional[0]['inactive_observed_processes'], 10)
        self.assertEqual(first['prediction_rows'] + additional[0]['prediction_rows'], 0)
        primary = audit.owner_cost({role: dict(gpu=0, started_unix=a, ended_unix=b, owner_seconds=b-a)
                    for role, a, b in [('extractor', 70., 85.), ('mineru', 72., 88.), ('reader', 90., 100.)]}, 'primary')
        overall = audit.overall_service_cost(primary, first, additional)
        self.assertEqual(len(overall['owners']), 7)
        self.assertEqual(overall['summed_gpu_owner_union_seconds'], 68.)
        self.assertEqual(overall['summed_model_owner_seconds'], 97.)
        self.assertEqual(overall['gpu_owner_interval_unions'], {'0': [[10., 30.], [40., 60.], [70., 88.], [90., 100.]]})

    def test_additional_failure_cannot_change_original_anchor_deadline_or_claim_zero_http(self):
        self.add_second_archive()
        original = copy.deepcopy(self.plan)
        for mutate in (lambda p: p['recovery'].update(initial_plan_sha256='wrong-origin'),
                       lambda p: p['recovery']['additional_startup_failures'][0].update(scientific_requests_before_recovery=1),
                       lambda p: p['recovery']['additional_startup_failures'][0].update(original_extraction_phase_deadline_unix=51.),
                       lambda p: p['services']['mineru'].update(cuda_home='/different-toolkit')):
            self.plan = copy.deepcopy(original)
            mutate(self.plan)
            with self.assertRaisesRegex(ValueError, 'anchor|zero-question|parameters'):
                audit.additional_startup_audits(self.plan, self.out, self.art)

    def test_additional_failure_cannot_be_counted_twice_or_hide_remaining_worker(self):
        self.add_second_archive()
        with patch.object(audit, 'owned_process_alive', side_effect=lambda pid, ticks: int(pid) == 214):
            with self.assertRaisesRegex(ValueError, 'still alive'):
                audit.additional_startup_audits(self.plan, self.out, self.art)
        self.plan['recovery']['additional_startup_failures'] *= 2
        with self.assertRaisesRegex(ValueError, 'Unregistered additional'):
            audit.additional_startup_audits(self.plan, self.out, self.art)


if __name__ == '__main__':
    unittest.main()
