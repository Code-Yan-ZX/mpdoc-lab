"""Bind every physical call to the independently owned T053 9B service."""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import urlparse

from .common import ART, ROOT, sha

SERVICE_READY = ART.parent / 'T053/server_ready.json'
MODEL_MANIFEST = ART.parent / 'files_qwen35_9b.sha256'
SERVICE_HELPERS = [ROOT / 'src/t053' / name for name in ('runtime.py', 'common.py')]
EXPECTED_GPU_NAME = 'NVIDIA GeForce RTX 4090 D'


def query_hardware(gpu):
    """Read physical GPU identity without allocating memory or running a model."""
    if type(gpu) is not int or gpu < 0:
        raise ValueError('Physical GPU index must be a non-negative integer')
    output = subprocess.check_output(
        ['nvidia-smi', f'--id={gpu}', '--query-gpu=index,name,uuid', '--format=csv,noheader,nounits'],
        text=True, timeout=10)
    records = list(csv.reader(io.StringIO(output.strip())))
    if len(records) != 1 or len(records[0]) != 3:
        raise ValueError('Hardware query did not return one physical GPU identity')
    index, name, uuid = (part.strip() for part in records[0])
    return {'index': int(index), 'name': name, 'uuid': uuid}


def selected_ready_path():
    """Select once at binding; subsequent calls use the pinned runtime path."""
    raw = os.environ.get('T054_SHARED_READY')
    path = SERVICE_READY if raw is None else Path(raw)
    if not path.is_absolute():
        raise ValueError('T054_SHARED_READY must explicitly name an absolute ready path')
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError('T054 shared ready is not a regular file')
    return path


def check_model_verification(verification, ready, cfg):
    if sha(verification) != ready['model_verification_sha256']:
        raise ValueError('Model verification receipt changed')
    checked = json.loads(verification.read_text())
    if (checked.get('status') != 'PASS' or checked.get('manifest') != str(MODEL_MANIFEST)
            or checked.get('manifest_sha256') != sha(MODEL_MANIFEST)):
        raise ValueError('Canonical model verification manifest differs')
    model = Path(cfg['model_path']).resolve(strict=True)
    expected = []
    for line in MODEL_MANIFEST.read_text().splitlines():
        name, size, value = line.rsplit(' ', 2)
        path = (model / name).resolve(strict=True)
        if model not in path.parents or path.stat().st_size != int(size):
            raise ValueError('Verified model file location/size differs: ' + name)
        expected.append({'path': str(path), 'bytes': int(size), 'sha256': value})
    actual = checked.get('checks', [])
    if (len(expected) != 17 or len(actual) != 17
            or len({item['path'] for item in actual}) != 17
            or sorted(actual, key=lambda item: item['path']) != sorted(expected, key=lambda item: item['path'])):
        raise ValueError('Full 17-file canonical model identity verification differs')
    return checked


def bind_service(endpoint, cfg):
    parsed = urlparse(endpoint)
    if (parsed.scheme != 'http' or parsed.hostname not in {'localhost', '127.0.0.1'}
            or parsed.port != 8053 or parsed.path.rstrip('/') != '/v1'
            or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment):
        raise ValueError('T054 requires the owned T053 localhost:8053/v1 service')
    ready_path = selected_ready_path()
    ready = json.loads(ready_path.read_text())
    required_config = {'port': 8053, 'memory': .47, 'max_model_len': 65536,
                       'max_num_seqs': 2, 'max_num_batched_tokens': 4096}
    if any(ready['config'].get(key) != value for key, value in required_config.items()):
        raise ValueError('Service placement/memory/context/sequence configuration differs')
    gpu = ready['config'].get('gpu')
    if type(gpu) is not int or gpu < 0:
        raise ValueError('Invalid physical GPU index in service configuration')
    if 'gpus' in ready and ready['gpus'] != [gpu]:
        raise ValueError('Service receipt does not identify one physical GPU')
    hardware = query_hardware(gpu)
    if (type(hardware.get('index')) is not int or hardware['index'] != gpu
            or hardware.get('name') != EXPECTED_GPU_NAME
            or not isinstance(hardware.get('uuid'), str) or not hardware['uuid'].startswith('GPU-')):
        raise ValueError('Service physical GPU index/model/UUID differs')
    if cfg['context_tokens'] != 65536 or cfg['max_input_images'] != 32:
        raise ValueError('T054 frozen context/image configuration differs')
    if ready.get('quantization') is not None:
        raise ValueError('Quantized service is not authorized')
    command = ready['command']
    for flag, expected in (('--model', cfg['model_path']), ('--served-model-name', cfg['model_alias']),
                           ('--dtype', 'bfloat16'), ('--tool-call-parser', 'qwen3_xml'),
                           ('--host', '127.0.0.1'), ('--port', '8053'), ('--tensor-parallel-size', '1'),
                           ('--max-model-len', '65536'), ('--gpu-memory-utilization', '0.47'),
                           ('--max-num-seqs', '2'), ('--max-num-batched-tokens', '4096')):
        if command.count(flag) != 1 or command[command.index(flag) + 1] != expected:
            raise ValueError(f'Unexpected service command: {flag}')
    if '--quantization' in command or '--enable-auto-tool-choice' not in command:
        raise ValueError('Service quantization/tool choice configuration differs')
    if json.loads(command[command.index('--limit-mm-per-prompt') + 1]) != {'image': cfg['max_input_images']}:
        raise ValueError('Service image cap differs')
    model_rows = ready['models_response']['data']
    matching = [row for row in model_rows if row.get('id') == cfg['model_alias']
                and row.get('root') == cfg['model_path'] and row.get('max_model_len') == cfg['context_tokens']]
    if len(matching) != 1:
        raise ValueError('Ready receipt does not identify the frozen 9B model')
    verification = ready_path.parent / 'model_verification.json'
    check_model_verification(verification, ready, cfg)
    identity = dict(pid=ready['pid'], proc_start_ticks=ready['proc_start_ticks'],
                    gpu=gpu, hardware=hardware,
                    service_ready_path=str(ready_path), service_ready_sha256=sha(ready_path),
                    model_verification_path=str(verification),
                    model_verification_sha256=sha(verification),
                    model_manifest_path=str(MODEL_MANIFEST), model_manifest_sha256=sha(MODEL_MANIFEST),
                    helper_sha256={str(path): sha(path) for path in SERVICE_HELPERS})
    verify_service(identity)
    return identity


def verify_service(identity):
    # T053.runner.verify_service hardcodes ART/server_ready.json, so only its
    # unchanged, ready-path-independent runtime process/listener helpers are
    # reused. No T053 plan, answer, source file, or owner state is modified.
    for path, expected in identity['helper_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Service identity helper changed')
    ready_path = Path(identity['service_ready_path'])
    if sha(ready_path) != identity['service_ready_sha256']:
        raise ValueError('Frozen model-service ready identity changed')
    ready = json.loads(ready_path.read_text())
    hardware = identity['hardware']
    if (ready['config']['gpu'] != identity['gpu'] or hardware['index'] != identity['gpu']
            or hardware['name'] != EXPECTED_GPU_NAME or not hardware['uuid'].startswith('GPU-')):
        raise ValueError('Frozen physical GPU identity differs from the bound service')
    if sha(identity['model_verification_path']) != identity['model_verification_sha256']:
        raise ValueError('Frozen model verification receipt changed')
    if sha(identity['model_manifest_path']) != identity['model_manifest_sha256']:
        raise ValueError('Frozen canonical model manifest changed')
    from src.t053.runtime import listener_owned, process_start_ticks
    try:
        ticks = process_start_ticks(identity['pid'])
    except (OSError, ValueError, IndexError) as exc:
        raise ValueError('Frozen model service is no longer alive') from exc
    if ticks != identity['proc_start_ticks'] or not listener_owned(identity['pid'], 8053):
        raise ValueError('Frozen process no longer owns the model endpoint')
