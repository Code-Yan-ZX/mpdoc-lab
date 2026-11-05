"""Bind every physical call to the independently owned T053 9B service."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

from .common import ART, ROOT, sha

SERVICE_READY = ART.parent / 'T053/server_ready.json'
SERVICE_HELPERS = [ROOT / 'src/t053' / name for name in ('runner.py', 'runtime.py', 'common.py')]


def bind_service(endpoint, cfg):
    parsed = urlparse(endpoint)
    if parsed.hostname not in {'localhost', '127.0.0.1'} or parsed.port != 8053 or parsed.path.rstrip('/') != '/v1':
        raise ValueError('T054 requires the owned T053 localhost:8053/v1 service')
    ready = json.loads(SERVICE_READY.read_text())
    if ready['config']['max_model_len'] != cfg['context_tokens']:
        raise ValueError('Service context differs from T054 frozen configuration')
    if ready.get('quantization') is not None:
        raise ValueError('Quantized service is not authorized')
    command = ready['command']
    for flag, expected in (('--model', cfg['model_path']), ('--served-model-name', cfg['model_alias']),
                           ('--dtype', 'bfloat16'), ('--tool-call-parser', 'qwen3_xml')):
        if flag not in command or command[command.index(flag) + 1] != expected:
            raise ValueError(f'Unexpected service command: {flag}')
    if json.loads(command[command.index('--limit-mm-per-prompt') + 1]) != {'image': cfg['max_input_images']}:
        raise ValueError('Service image cap differs')
    model_rows = ready['models_response']['data']
    matching = [row for row in model_rows if row.get('id') == cfg['model_alias']
                and row.get('root') == cfg['model_path'] and row.get('max_model_len') == cfg['context_tokens']]
    if len(matching) != 1:
        raise ValueError('Ready receipt does not identify the frozen 9B model')
    verification = ART.parent / 'T053/model_verification.json'
    if sha(verification) != ready['model_verification_sha256']:
        raise ValueError('Model verification receipt changed')
    checked = json.loads(verification.read_text())
    if checked.get('status') != 'PASS' or len(checked.get('checks', [])) != 17:
        raise ValueError('Full model identity verification did not pass')
    identity = dict(pid=ready['pid'], proc_start_ticks=ready['proc_start_ticks'],
                    service_ready_sha256=sha(SERVICE_READY),
                    model_verification_sha256=sha(verification),
                    helper_sha256={str(path): sha(path) for path in SERVICE_HELPERS})
    verify_service(identity)
    return identity


def verify_service(identity):
    # The reused helper reads only a supplied service identity plus the ready
    # receipt and /proc. It does not load or mutate the T053 experiment plan.
    for path, expected in identity['helper_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Service identity helper changed')
    from src.t053.runner import verify_service as verify_t053_service
    verify_t053_service({'service_identity': identity})
