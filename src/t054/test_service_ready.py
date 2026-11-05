"""CPU-only default/continuation ready routing and identity rejection checks."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from .common import ART, plan, save, sha


def run_service_guards():
    from . import service
    from src.t053.runtime import ServiceConfig, command
    cfg = plan()
    root = Path(tempfile.mkdtemp(prefix='ready-routing-', dir=ART / 'cpu'))
    default, continuation = root / 'default/server_ready.json', root / 'continuation/server_ready.json'
    original_verification = json.loads((ART.parent / 'T053/model_verification.json').read_text())
    fixture = dict(config={'gpu': 2, 'port': 8053, 'memory': .47, 'max_model_len': 65536,
                          'max_num_seqs': 2, 'max_num_batched_tokens': 4096},
                   quantization=None, command=command(ServiceConfig()), pid=100, proc_start_ticks=200,
                   models_response={'data': [{'id': cfg['model_alias'], 'root': cfg['model_path'],
                                             'max_model_len': 65536}]})
    for ready_path in (default, continuation):
        verification = ready_path.parent / 'model_verification.json'
        save(verification, original_verification)
        save(ready_path, dict(fixture, model_verification_sha256=sha(verification)))
    continuation_fixture = json.loads(continuation.read_text())
    passed = []

    # Check the read-only command contract without accessing an actual device.
    with patch('src.t054.service.subprocess.check_output',
               return_value='0, NVIDIA GeForce RTX 4090 D, GPU-cpu-fixture-0\n') as query:
        assert service.query_hardware(0) == {'index': 0, 'name': service.EXPECTED_GPU_NAME,
                                             'uuid': 'GPU-cpu-fixture-0'}
        assert query.call_args.args[0] == ['nvidia-smi', '--id=0', '--query-gpu=index,name,uuid',
                                          '--format=csv,noheader,nounits']
        assert query.call_args.kwargs == {'text': True, 'timeout': 10}
    passed.append('hardware_query_is_read_only_index_name_uuid')

    def fake_hardware(gpu):
        if type(gpu) is not int or gpu not in (0, 1, 2):
            raise ValueError('CPU fixture has no such physical GPU')
        return {'index': gpu, 'name': service.EXPECTED_GPU_NAME, 'uuid': f'GPU-cpu-fixture-{gpu}'}

    with patch.object(service, 'SERVICE_READY', default), patch.dict(os.environ), \
            patch.object(service, 'query_hardware', side_effect=fake_hardware), \
            patch('src.t053.runtime.process_start_ticks', return_value=200), \
            patch('src.t053.runtime.listener_owned', return_value=True), \
            patch('urllib.request.build_opener', side_effect=AssertionError('No network in CPU test')):
        os.environ.pop('T054_SHARED_READY', None)
        original = service.bind_service('http://127.0.0.1:8053/v1', cfg)
        assert original['service_ready_path'] == str(default)
        passed.append('default_ready_path_preserved')
        os.environ['T054_SHARED_READY'] = str(continuation)
        bound = service.bind_service('http://127.0.0.1:8053/v1', cfg)
        assert bound['service_ready_path'] == str(continuation)
        assert bound['model_verification_path'] == str(continuation.parent / 'model_verification.json')
        passed.append('explicit_continuation_ready_and_model_receipt_bound')
        service.verify_service(original)
        service.verify_service(bound)
        passed.append('per_call_uses_pinned_path_not_current_env')

        def rejected(callback, label):
            try:
                callback()
            except (OSError, ValueError):
                passed.append(label)
            else:
                raise AssertionError(label + ' was not rejected')

        changed = dict(continuation_fixture, pid=101)
        save(continuation, changed)
        rejected(lambda: service.verify_service(bound), 'changed_ready_sha_rejected')
        save(continuation, continuation_fixture)
        with patch('src.t053.runtime.process_start_ticks', return_value=201):
            rejected(lambda: service.verify_service(bound), 'changed_owner_start_ticks_rejected')
        with patch('src.t053.runtime.listener_owned', return_value=False):
            rejected(lambda: service.verify_service(bound), 'unowned_listener_rejected')
        changed_identity = deepcopy(bound)
        changed_identity['gpu'] = 1
        rejected(lambda: service.verify_service(changed_identity), 'changed_bound_gpu_identity_rejected')
        for gpu in (0, 1, 2):
            changed = deepcopy(continuation_fixture)
            changed['config']['gpu'] = gpu
            save(continuation, changed)
            same_model = service.bind_service('http://127.0.0.1:8053/v1', cfg)
            assert same_model['gpu'] == gpu and same_model['hardware'] == fake_hardware(gpu)
            with patch.object(service, 'query_hardware', side_effect=AssertionError('Per-call GPU requery forbidden')):
                service.verify_service(same_model)
            passed.append(f'identical_GPU{gpu}_accepted_and_identity_pinned_without_requery')
        for bad in (-1, True, '1', 99):
            changed = deepcopy(continuation_fixture)
            changed['config']['gpu'] = bad
            save(continuation, changed)
            rejected(lambda: service.bind_service('http://127.0.0.1:8053/v1', cfg), f'invalid_physical_gpu_{bad!r}_rejected')
        save(continuation, continuation_fixture)
        with patch.object(service, 'query_hardware', return_value={
                'index': 2, 'name': 'NVIDIA A100-SXM4-80GB', 'uuid': 'GPU-other-model'}):
            rejected(lambda: service.bind_service('http://127.0.0.1:8053/v1', cfg), 'different_gpu_model_rejected')
        with patch.object(service, 'query_hardware', return_value={
                'index': 1, 'name': service.EXPECTED_GPU_NAME, 'uuid': 'GPU-wrong-index'}):
            rejected(lambda: service.bind_service('http://127.0.0.1:8053/v1', cfg), 'queried_index_mismatch_rejected')
        for field, bad in (('memory', .48), ('max_model_len', 32768), ('max_num_seqs', 3),
                           ('port', 8054)):
            changed = deepcopy(continuation_fixture)
            changed['config'][field] = bad
            save(continuation, changed)
            rejected(lambda: service.bind_service('http://127.0.0.1:8053/v1', cfg), field + '_configuration_rejected')
        for flag, bad in (('--dtype', 'float16'), ('--limit-mm-per-prompt', '{"image":16}'),
                          ('--gpu-memory-utilization', '0.48'), ('--max-num-seqs', '3')):
            changed = deepcopy(continuation_fixture)
            changed['command'][changed['command'].index(flag) + 1] = bad
            save(continuation, changed)
            rejected(lambda: service.bind_service('http://127.0.0.1:8053/v1', cfg), flag[2:] + '_command_rejected')
        verification = continuation.parent / 'model_verification.json'
        changed_verification = deepcopy(original_verification)
        changed_verification['checks'][0]['sha256'] = '0' * 64
        save(verification, changed_verification)
        save(continuation, dict(continuation_fixture, model_verification_sha256=sha(verification)))
        rejected(lambda: service.bind_service('http://127.0.0.1:8053/v1', cfg), 'noncanonical_17_file_receipt_rejected')
        save(verification, original_verification)
        save(continuation, continuation_fixture)
        os.environ['T054_SHARED_READY'] = str(root / 'absent/server_ready.json')
        rejected(lambda: service.bind_service('http://127.0.0.1:8053/v1', cfg), 'missing_explicit_path_does_not_fall_back')
        os.environ['T054_SHARED_READY'] = 'relative/server_ready.json'
        rejected(lambda: service.bind_service('http://127.0.0.1:8053/v1', cfg), 'relative_explicit_path_rejected')
    return passed
