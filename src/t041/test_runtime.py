"""Synthetic-only tests: no GPU query, service, encoder, HTTP or real signaling."""
from copy import deepcopy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from src.t041 import runtime as rt


class RuntimeFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.output, self.art = self.base / 'runtime', self.base / 'artifacts'
        self.output.mkdir()
        self.art.mkdir()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(rt, 'RUNTIME_DIR', self.output))
        stack.enter_context(patch.object(rt, 'ARTIFACT_DIR', self.art))
        # Isolate lifecycle tests from the separately tested114-job runner.
        self.prepared_guard=stack.enter_context(patch.object(rt, '_verify_runner_preparation'))
        self.model_roots = [self.base / name for name in ('reader', 'adapter', 'base')]
        for name, root in zip(('MODEL', 'ENCODER_MODEL', 'ENCODER_BASE'), self.model_roots):
            stack.enter_context(patch.object(rt, name, str(root)))
            root.mkdir()
        self.inventory = self.base / 'model_inventory.json'
        stack.enter_context(patch.object(rt, 'MODEL_INVENTORY', self.inventory))
        self.prior_inventory = self.base / 'prior_model_inventory.json'
        stack.enter_context(patch.object(rt, 'PRIOR_MODEL_INVENTORY', self.prior_inventory))
        common = {'config.json', 'tokenizer.json', 'tokenizer_config.json',
                  'preprocessor_config.json', 'vocab.json', 'merges.txt'}
        for root in self.model_roots:
            for name in common:
                (root / name).write_text('{}')
        for root, template in ((self.model_roots[0], 'chat_template.jinja'),
                               (self.model_roots[2], 'chat_template.json')):
            (root / template).write_text('synthetic template')
            (root / 'part.safetensors').write_bytes(b'synthetic weights')
            (root / 'model.safetensors.index.json').write_bytes(
                rt.encoded({'weight_map': {'synthetic.tensor': 'part.safetensors'}}))
        adapter = self.model_roots[1]
        (adapter / 'adapter_config.json').write_bytes(rt.encoded(
            {'base_model_name_or_path': str(self.model_roots[2])}))
        (adapter / 'adapter_model.safetensors').write_bytes(b'synthetic adapter')
        (adapter / 'chat_template.jinja').write_text('synthetic adapter template')
        (adapter / 'config.json').unlink()
        self.inventory.write_bytes(rt.encoded({'files': [dict(path=str(p), resolved=str(p),
            bytes=p.stat().st_size, sha256=rt.sha(p)) for root in self.model_roots
            for p in sorted(root.iterdir())]}))
        self.prior_inventory.write_bytes(self.inventory.read_bytes())
        self.prior_binding = dict(path=str(self.prior_inventory), sha256=rt.sha(self.prior_inventory))
        initial = json.loads(self.inventory.read_text())
        initial['prior_inventory'] = self.prior_binding
        self.inventory.write_bytes(rt.encoded(initial))
        self.protocol = self.base / 'next_protocol.md'
        self.protocol.write_text('Synthetic future protocol, not authorization.\n')
        self.amendments=[self.base/name.name for name in rt.AMENDMENTS]
        for name in self.amendments:name.write_text('Synthetic pre-inference amendment.')
        stack.enter_context(patch.object(rt,'AMENDMENTS',tuple(self.amendments)))
        self.resource = self.base / 'synthetic_provenance.txt'
        self.resource.write_text('Original source receipt.\n')
        self.path = self.base / 't041_plan.json'
        self.plan = dict(schema_version=1, experiment='T041',
            config=dict(rt.FIXED, gpu_id=1,runtime_dir=str(self.output), artifact_dir=str(self.art),
                started_unix=time.time() - 10, deadline_unix=time.time() + 1000,
                completion_marker='generation_complete.json'),
            protocol=dict(path=str(self.protocol), sha256=rt.sha(self.protocol)),
            amendments=[dict(path=str(p),sha256=rt.sha(p)) for p in self.amendments],
            model_inventory=dict(path=str(self.inventory), sha256=rt.sha(self.inventory)),
)
        self.freeze()

    def freeze(self):
        self.plan['model_inventory']['sha256'] = rt.sha(self.inventory)
        self.path.write_bytes(rt.encoded(self.plan))
        self.bound = dict(schema_version=1, experiment='T041',
            plan_sha256=rt.sha(self.path),
            sources={str(Path(rt.__file__).resolve()): rt.sha(rt.__file__),
                     str(self.protocol): rt.sha(self.protocol)},
            resources={str(self.resource): rt.sha(self.resource)})
        self.bound['sources'].update({str(p):rt.sha(p) for p in self.amendments})
        self.bound['resources'][str(self.inventory)] = rt.sha(self.inventory)
        self.bound['resources'][str(self.prior_inventory)] = rt.sha(self.prior_inventory)
        self.bound['resources'].update({row['resolved']: row['sha256']
            for row in json.loads(self.inventory.read_text())['files']})
        rt.freeze_path(self.path).write_bytes(rt.encoded(self.bound))

    def event(self, event='start', sid='synthetic-session', kind='service', **kw):
        record = dict(event=event, session_id=sid, kind=kind, gpu_id=1,
            experiment='T041', plan_sha256=rt.sha(self.path), unix=100.0)
        if event == 'end':
            record.update(occupied_seconds=50.0, process_group_released=True)
        record.update(kw)
        return record

    def ledger(self, *events):
        path = self.output / 'gpu_sessions.jsonl'
        path.write_bytes(b''.join(rt.encoded(row) + b'\n' for row in events))
        return path


class FrozenPlanTests(RuntimeFixture):
    def test_required_inventory_membership_and_index_closure(self):
        original = deepcopy(self.bound)
        for problem in ('inventory', 'weight', 'tokenizer', 'duplicate', 'hidden_export', 'hidden_shard'):
            with self.subTest(problem=problem):
                self.bound = deepcopy(original)
                if problem == 'inventory':
                    self.bound['resources'].pop(str(self.inventory))
                elif problem in ('weight', 'tokenizer'):
                    suffix = 'part.safetensors' if problem == 'weight' else 'tokenizer.json'
                    self.bound['resources'].pop(str(self.model_roots[0] / suffix))
                elif problem == 'duplicate':
                    data = json.loads(self.inventory.read_text())
                    data['files'].append(dict(data['files'][0], sha256='0' * 64))
                    self.inventory.write_bytes(rt.encoded(data))
                    self.bound['resources'][str(self.inventory)] = rt.sha(self.inventory)
                elif problem == 'hidden_export':
                    subdir = self.model_roots[1] / '1_Dense'
                    subdir.mkdir()
                    (subdir / 'model.safetensors').write_bytes(b'unlisted synthetic export')
                else:
                    self.freeze()
                    index = self.model_roots[0] / 'model.safetensors.index.json'
                    index.write_bytes(rt.encoded({'weight_map': {'tensor': 'unlisted.safetensors'}}))
                    self.bound['resources'][str(index)] = rt.sha(index)
                    data = json.loads(self.inventory.read_text())
                    for row in data['files']:
                        if row['path'] == str(index):
                            row.update(sha256=rt.sha(index), bytes=index.stat().st_size)
                    self.inventory.write_bytes(rt.encoded(data))
                    self.bound['resources'][str(self.inventory)] = rt.sha(self.inventory)
                rt.freeze_path(self.path).write_bytes(rt.encoded(self.bound))
                with self.assertRaises(ValueError):
                    rt.load_plan(self.path)
                # Restore the original complete inventory for the next corruption.
                self.inventory.write_bytes(rt.encoded({'files': [dict(path=str(p), resolved=str(p),
                    bytes=p.stat().st_size, sha256=rt.sha(p)) for root in self.model_roots
                    for p in sorted(root.iterdir()) if p.is_file()],
                    'prior_inventory': self.prior_binding}))
                hidden = self.model_roots[1] / '1_Dense' / 'model.safetensors'
                if hidden.exists():
                    hidden.unlink()
                    hidden.parent.rmdir()

    def test_cpu_check_rehashes_all_bindings_without_external_operations(self):
        with patch.object(rt, 'gpu_snapshot', side_effect=AssertionError('GPU')), \
                patch.object(rt.subprocess, 'Popen', side_effect=AssertionError('launch')), \
                patch.object(rt.socket, 'socket', side_effect=AssertionError('port')), \
                patch('builtins.print'):
            loaded, digest = rt.load_plan(self.path)
            self.assertEqual(loaded, self.plan)
            self.assertEqual(digest, rt.sha(self.path))
            self.assertEqual(rt.main(['check', '--plan', str(self.path)]), 0)
            report = rt.status(self.path)
            self.assertEqual(report['gpu_queries'], 0)
            self.assertFalse(report['live_child'])



    def test_protocol_runtime_and_prepared_closure_are_mandatory(self):
        loaded,_=rt.load_plan(self.path)
        self.prepared_guard.assert_called_with(self.path)
        for missing in (str(self.protocol),str(Path(rt.__file__).resolve())):
            self.freeze();self.bound['sources'].pop(missing)
            rt.freeze_path(self.path).write_bytes(rt.encoded(self.bound))
            with self.subTest(missing=missing),self.assertRaises(ValueError):rt.load_plan(self.path)
    def test_GPU_index_can_be_selected_before_freeze_then_cannot_change_study(self):
        for gpu in (0,1,2):
            self.plan['config']['gpu_id']=gpu;self.freeze()
            self.assertEqual(rt.load_plan(self.path)[0]['config']['gpu_id'],gpu)
        rt._save(self.output/'study_binding.json',rt._study_binding(self.plan))
        self.plan['config']['gpu_id']=0;self.freeze()
        with self.assertRaisesRegex(ValueError,'reset'):rt._verify_study_binding(self.output,self.plan)

    def test_fixed_resources_limits_and_paths_cannot_be_overridden(self):
        original = deepcopy(self.plan)
        for key, value in [('gpu_id', 3), ('gpu_id', True), ('gpu_limit_seconds', 14401),
                ('gpu_limit_seconds', 14400.0), ('release_reserve_seconds', 0),
                ('max_num_seqs', 2), ('endpoint', 'http://remote:8042/v1'),
                ('gpu_reserve_mib', 4095), ('runtime_dir', str(self.base / 'reset')),
                ('artifact_dir', 'relative'), ('completion_marker', '../done.json')]:
            with self.subTest(key=key, value=value):
                self.plan = deepcopy(original)
                self.plan['config'][key] = value
                self.freeze()
                with self.assertRaises(ValueError):
                    rt.load_plan(self.path)
        self.plan = deepcopy(original)
        self.plan['config']['deadline_unix'] = self.plan['config']['started_unix'] + 28801
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'eight hours'):
            rt.load_plan(self.path)



class SharedBudgetTests(RuntimeFixture):
    def test_repeated_service_sessions_charge_single_ledger(self):
        path = self.ledger(self.event(), self.event('end', occupied_seconds=1000),
            self.event(sid='reader', kind='service'),
            self.event('end', sid='reader', kind='service', occupied_seconds=2000))
        result = rt.session_totals(path)
        self.assertEqual(result['occupied_seconds'], 3000)
        self.assertEqual(result['unresolved_sessions'], [])
        cfg = dict(self.plan['config'], started_unix=1, deadline_unix=100000)
        self.assertEqual(rt.remaining_budget(cfg, 3000, 100), 11400)

    def test_cap_reserve_absolute_deadline_and_prestart(self):
        cfg = dict(self.plan['config'], started_unix=100, deadline_unix=2000)
        self.assertEqual(rt.remaining_budget(cfg, 0, 1000), 1000)
        self.assertEqual(rt.remaining_budget(cfg, 14000, 1000), 400)
        for spent, now in ((14339, 1000), (14400, 1000), (0, 1940), (0, 2001), (0, 99)):
            with self.subTest(spent=spent, now=now), self.assertRaises(RuntimeError):
                rt.remaining_budget(cfg, spent, now)

    def test_unknown_session_blocks_launch_without_gpu_or_process(self):
        self.ledger(self.event())
        with patch.object(rt, 'prelaunch_checks') as guard, patch.object(rt.subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, 'Unresolved GPU session'):
                rt.run(self.path)
        guard.assert_not_called()
        launch.assert_not_called()
        self.assertEqual(len(rt.session_totals(self.output / 'gpu_sessions.jsonl')['events']), 1)

    def test_duplicate_overlap_unpaired_changed_and_truncated_ledgers_rejected(self):
        for rows in ([self.event(), self.event(sid='overlap')],
                [self.event('end')], [self.event(), self.event('end', kind='encoder')],
                [self.event(), self.event('end', occupied_seconds=float('inf'))],
                [self.event(), self.event('end', process_group_released=False)],
                [self.event(), self.event('end', unix=99)],
                [self.event(), self.event('end'), self.event(sid='later', unix=99)],
                [self.event(), self.event('end'), self.event()]):
            with self.subTest(rows=repr(rows)):
                path = self.output / 'gpu_sessions.jsonl'
                # Deliberately allow nonfinite JSON on this corrupt-input fixture.
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                with self.assertRaises(ValueError):
                    rt.session_totals(path)
        path.write_bytes(rt.encoded(self.event()))
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            rt.session_totals(path)

    def test_single_study_cannot_charge_sessions_on_different_GPUs(self):
        path=self.ledger(self.event(gpu_id=0),self.event('end',gpu_id=0),
                         self.event(sid='foreign-card',gpu_id=1))
        with self.assertRaisesRegex(ValueError,'GPU cannot change'):rt.session_totals(path)

    def test_common_flock_disallows_service_overlap(self):
        with rt.launch_lock(self.output):
            with self.assertRaisesRegex(RuntimeError, 'shared GPU lock'):
                with rt.launch_lock(self.output):
                    self.fail('Overlapping lock acquired')

    def test_new_plan_cannot_reset_deadline_or_delete_settled_ledger(self):
        rt._save(self.output / 'study_binding.json', rt._study_binding(self.plan))
        self.plan['config']['started_unix'] += 10
        self.plan['config']['deadline_unix'] += 10
        self.freeze()
        with patch.object(rt, 'prelaunch_checks') as guard:
            with self.assertRaisesRegex(ValueError, 'was reset'):
                rt.run(self.path)
        guard.assert_not_called()
        (self.output / 'study_binding.json').unlink()
        path = self.ledger(self.event(), self.event('end'))
        record = dict(state='released', settled_ledger_sha256=rt.sha(path))
        rt._verify_worker_ledger(record, path)
        path.write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'ledger differ'):
            rt._verify_worker_ledger(record, path)


class OwnershipTests(RuntimeFixture):
    def test_current_identity_has_ticks_group_session_and_command(self):
        item = rt.identity(os.getpid())
        self.assertGreater(item['start_ticks'], 0)
        self.assertEqual(item['pgid'], os.getpgid(os.getpid()))
        self.assertEqual(item['sid'], os.getsid(os.getpid()))
        self.assertTrue(rt.owned(os.getpid(), item))
        for field in ('start_ticks', 'pgid', 'sid', 'command'):
            altered = dict(item)
            altered[field] = [] if field == 'command' else item[field] + 1
            self.assertFalse(rt.owned(os.getpid(), altered))
        self.assertFalse(rt.owned(True, item))

    def worker(self):
        item = dict(start_ticks=42, pgid=500, sid=500, command=['synthetic'])
        record = dict(plan_sha256=rt.sha(self.path), wrapper_pid=400,
            wrapper_identity=dict(item, pgid=400, sid=400), child_pid=500, child_identity=item)
        rt._save(self.output / 'worker.json', record)
        return record

    def test_stop_only_own_wrapper_or_own_group_never_pid_alone(self):
        self.worker()
        with patch.object(rt, 'owned', side_effect=lambda pid, expected: pid == 400), \
                patch.object(rt.os, 'kill') as kill, patch.object(rt.os, 'killpg') as group:
            self.assertEqual(rt.stop(self.path)['signal_sent'], 'owned_wrapper_sigterm')
            kill.assert_called_once_with(400, signal.SIGTERM)
            group.assert_not_called()
        with patch.object(rt, 'owned', return_value=False), \
                patch.object(rt.os, 'kill') as kill, patch.object(rt.os, 'killpg') as group:
            self.assertIsNone(rt.stop(self.path)['signal_sent'])
            kill.assert_not_called()
            group.assert_not_called()
        self.assertFalse((self.output / 'gpu_sessions.jsonl').exists())

    def test_stop_refuses_another_plan_and_unproven_group(self):
        record = self.worker()
        record['plan_sha256'] = '0' * 64
        rt._save(self.output / 'worker.json', record)
        with patch.object(rt.os, 'kill') as kill, patch.object(rt.os, 'killpg') as group:
            with self.assertRaisesRegex(RuntimeError, 'another frozen plan'):
                rt.stop(self.path)
            kill.assert_not_called()
            group.assert_not_called()
        item = record['child_identity']
        with patch.object(rt, 'group_members', return_value={500: item}), \
                patch.object(rt, 'owned', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'ownership is unresolved'):
                rt._owned_group(500, item, {500: item})

    def test_owned_child_only_stop_keeps_unknown_cost_unsettled(self):
        record = self.worker()
        self.ledger(self.event())
        with patch.object(rt, 'owned', side_effect=lambda pid, expected: pid == 500), \
                patch.object(rt, 'group_members', return_value={500: record['child_identity']}), \
                patch.object(rt.os, 'killpg') as kill:
            result = rt.stop(self.path)
        kill.assert_called_once_with(500, signal.SIGTERM)
        self.assertIn('unsettled', result['signal_sent'])
        self.assertEqual(len(rt.session_totals(self.output / 'gpu_sessions.jsonl')['events']), 1)

    def test_release_checks_remaining_workers_after_leader_exits(self):
        child = Mock(pid=500)
        item = dict(start_ticks=42, pgid=500, sid=500, command=['synthetic'])
        with patch.object(rt, '_owned_group', side_effect=[{501: item}, {}]), \
                patch.object(rt.os, 'killpg') as kill:
            rt._release(child, item, {501: item})
        kill.assert_called_once_with(500, signal.SIGTERM)
        child.poll.assert_called()

    def test_release_uses_bounded_term_then_kill_only_for_proven_group(self):
        child = Mock(pid=500)
        item = dict(start_ticks=42, pgid=500, sid=500, command=['synthetic'])
        with patch.object(rt, '_owned_group', side_effect=[{500: item}, {501: item}, {}]), \
                patch.object(rt.os, 'killpg') as kill, \
                patch.object(rt.time, 'monotonic', side_effect=[0, 31, 32, 33]):
            rt._release(child, item, {500: item})
        self.assertEqual([call.args for call in kill.call_args_list],
                         [(500, signal.SIGTERM), (500, signal.SIGKILL)])


class PrelaunchAndSettlementTests(RuntimeFixture):
    def test_exact_service_command_and_offline_environment(self):
        command = rt.service_command(self.plan['config'])
        self.assertEqual(command[:3], [rt.PYTHON, '-m', 'vllm.entrypoints.openai.api_server'])
        self.assertIn('{"image":8}', command)
        self.assertEqual(command[command.index('--port') + 1], '8042')
        self.assertEqual(command[command.index('--max-num-seqs') + 1], '1')
        with patch.dict(os.environ, {'HTTP_PROXY': 'secret-proxy', 'all_proxy': 'other'}):
            env = rt.runtime_environment(1)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1')
        self.assertEqual(env['HF_HUB_OFFLINE'], '1')
        self.assertEqual(env['TRANSFORMERS_OFFLINE'], '1')
        self.assertEqual(env['OMP_NUM_THREADS'], '4')
        self.assertFalse(any(k in env for k in ('HTTP_PROXY', 'all_proxy')))

    def test_prelaunch_guard_checks_local_port_and_allocation_plus_reserve(self):
        sock = Mock()
        sock.__enter__ = Mock(return_value=sock)
        sock.__exit__ = Mock(return_value=None)
        with patch.object(rt.socket, 'socket', return_value=sock), \
                patch.object(rt, 'gpu_snapshot', return_value=dict(total_mib=40000, free_mib=26096)):
            rt.prelaunch_checks(self.plan['config'])
        sock.bind.assert_called_once_with(('127.0.0.1', 8042))
        with patch.object(rt.socket, 'socket', return_value=sock), \
                patch.object(rt, 'gpu_snapshot', return_value=dict(total_mib=40000, free_mib=26095)):
            with self.assertRaisesRegex(RuntimeError, '4 GiB reserve'):
                rt.prelaunch_checks(self.plan['config'])

    def test_completion_marker_is_bound_to_the_same_plan(self):
        marker = self.output / 'generation_complete.json'
        self.assertFalse(rt._completion(marker, rt.sha(self.path)))
        rt._save(marker, dict(experiment='T041', plan_sha256='0' * 64))
        with self.assertRaisesRegex(ValueError, 'Completion marker differs'):
            rt._completion(marker, rt.sha(self.path))
        rt._save(marker, dict(experiment='T041', plan_sha256=rt.sha(self.path)))
        with patch.object(rt, 'prelaunch_checks') as guard:
            with self.assertRaisesRegex(RuntimeError, 'already complete'):
                rt.run(self.path)
        guard.assert_not_called()

    def test_mocked_launch_and_model_loading_are_charged_until_release(self):
        child = Mock(pid=500, returncode=0)
        child.poll.return_value = 0
        item = dict(start_ticks=42, pgid=500, sid=500, command=['synthetic'])
        with patch.object(rt, 'prelaunch_checks', return_value={'free_mib': 50000}), \
                patch.object(rt.subprocess, 'Popen', return_value=child) as launch, \
                patch.object(rt, 'identity', side_effect=lambda pid: item if pid == 500 else
                             dict(item, pgid=400, sid=400)), \
                patch.object(rt, 'owned', return_value=False), \
                patch.object(rt, '_release') as release, \
                patch.object(rt.time, 'monotonic', side_effect=[100, 125]):
            result = rt.run(self.path)
        self.assertEqual(result['state'], 'released')
        self.assertEqual(result['occupied_seconds'], 25)
        self.assertEqual(result['freeze_sha256'], rt.sha(rt.freeze_path(self.path)))
        launch.assert_called_once()
        self.assertTrue(launch.call_args.kwargs['start_new_session'])
        release.assert_called_once()
        totals = rt.session_totals(self.output / 'gpu_sessions.jsonl')
        self.assertEqual(totals['occupied_seconds'], 25)
        self.assertEqual(len(totals['events']), 2)

    def test_failed_ownership_release_never_settles_or_launches_another_worker(self):
        child = Mock(pid=500, returncode=0)
        child.poll.return_value = 0
        item = dict(start_ticks=42, pgid=500, sid=500, command=['synthetic'])
        with patch.object(rt, 'prelaunch_checks', return_value={}), \
                patch.object(rt.subprocess, 'Popen', return_value=child), \
                patch.object(rt, 'identity', return_value=item), \
                patch.object(rt, 'owned', return_value=False), \
                patch.object(rt, '_release', side_effect=RuntimeError('synthetic unresolved')):
            with self.assertRaisesRegex(RuntimeError, 'synthetic unresolved'):
                rt.run(self.path)
        totals = rt.session_totals(self.output / 'gpu_sessions.jsonl')
        self.assertEqual(totals['occupied_seconds'], 0)
        self.assertEqual(len(totals['unresolved_sessions']), 1)
        self.assertEqual(rt._read(self.output / 'worker.json')['state'], 'unresolved')
        with patch.object(rt.subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, 'Unresolved GPU session'):
                rt.run(self.path)
        launch.assert_not_called()

    def test_running_worker_starts_release_before_cap_with_reserved_time(self):
        child = Mock(pid=500, returncode=-15)
        child.poll.return_value = None
        item = dict(start_ticks=42, pgid=500, sid=500, command=['synthetic'])
        # Full budget=1000s, begin release at elapsed941s, settle945s.
        began = time.time()
        self.plan['config'].update(started_unix=began - 10, deadline_unix=began + 1000)
        self.freeze()
        with patch.object(rt, 'prelaunch_checks', return_value={}), \
                patch.object(rt.subprocess, 'Popen', return_value=child), \
                patch.object(rt, 'identity', return_value=item), \
                patch.object(rt, 'owned', return_value=False), \
                patch.object(rt, '_release') as release, \
                patch.object(rt, 'gpu_snapshot', side_effect=AssertionError('late GPU query')), \
                patch.object(rt.time, 'monotonic', side_effect=[100, 1041, 1045]):
            record = rt.run(self.path)
        self.assertEqual(record['reason'], 'occupancy_or_absolute_cap')
        self.assertEqual(record['occupied_seconds'], 945)
        self.assertFalse(record['success'])
        release.assert_called_once()

    def test_large_resource_read_once_before_fresh_gpu_snapshot(self):
        weights = self.base / 'synthetic_weights.bin'
        weights.write_bytes(b'synthetic weights only')
        self.bound['resources'][str(weights)] = rt.sha(weights)
        rt.freeze_path(self.path).write_bytes(rt.encoded(self.bound))
        original_sha = rt.sha
        hashed, snapshot_index = [], []

        def tracked_sha(path):
            hashed.append(str(Path(path)))
            return original_sha(path)

        def guard(*_):
            snapshot_index.append(len(hashed))
            return {}

        child = Mock(pid=500, returncode=0)
        child.poll.return_value = 0
        item = dict(start_ticks=42, pgid=500, sid=500, command=['synthetic'])
        with patch.object(rt, 'sha', side_effect=tracked_sha), \
                patch.object(rt, 'prelaunch_checks', side_effect=guard), \
                patch.object(rt.subprocess, 'Popen', return_value=child), \
                patch.object(rt, 'identity', return_value=item), \
                patch.object(rt, 'owned', return_value=False), patch.object(rt, '_release'):
            rt.run(self.path)
        self.assertEqual(hashed.count(str(weights)), 1)
        self.assertLess(hashed.index(str(weights)), snapshot_index[0])
        self.assertNotIn(str(weights), hashed[snapshot_index[0]:])

    def test_small_metadata_change_after_snapshot_blocks_process_reservation(self):
        def guard(*_):
            self.protocol.write_text('Changed after full verification.')
            return {}

        with patch.object(rt, 'prelaunch_checks', side_effect=guard), \
                patch.object(rt.subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(ValueError, 'source changed'):
                rt.run(self.path)
        launch.assert_not_called()
        self.assertFalse((self.output / 'gpu_sessions.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
