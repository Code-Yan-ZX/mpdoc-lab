"""CPU failure-injection checks; no network, GPU, or grader is contacted."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from .common import ART, append, save, sha, plan
from .transport import Recorder, GlobalBudget, BudgetExceeded, FatalTransport


def run_guards():
    from . import runner, transport
    root = Path(tempfile.mkdtemp(prefix='guards-', dir=ART / 'cpu'))
    out, art = root / 'out', root / 'art'
    out.mkdir(); art.mkdir()
    cfg = plan()
    cfg['max_generation_requests'] = 1
    cfg['max_online_calls_per_sample'] = 1
    save(out / 'plan.json', cfg)
    path = root / 'runtime.json'
    configuration = dict(plan=cfg, endpoint='http://127.0.0.1:8053/v1', seed=1,
                          plan_sha256=sha(out / 'plan.json'), deadline_unix=time.time() + 60,
                          service_identity={'cpu_fixture': True})
    save(path, configuration)
    case = {'sample_id': 'cpu-case'}
    messages = [{'role': 'user', 'content': 'CPU failure injection'}]
    passed = []
    with patch.object(runner, 'ART', art), patch.object(runner, 'OUT', out), \
            patch.object(transport, 'ART', art), patch.object(transport, 'OUT', out):
        session = art / 'sessions/cpu-case'
        session.mkdir(parents=True)
        try:
            runner.require_unstarted_sample(case, {}, [])
        except FatalTransport:
            passed.append('unsettled_session_pauses_without_result')
        else:
            raise AssertionError('Unsettled session was reused')
        session.rmdir()
        try:
            runner.require_unstarted_sample(case, {}, [{'sample_id': 'cpu-case', 'scope': 'online'}])
        except FatalTransport:
            passed.append('paid_sample_without_result_pauses')
        else:
            raise AssertionError('Paid sample was implicitly retried')
        with patch('src.t054.service.verify_service', return_value=None), \
                patch('urllib.request.build_opener', side_effect=AssertionError('Unexpected network attempt')):
            expired = dict(configuration, deadline_unix=time.time() - 1)
            save(path, expired)
            try:
                Recorder(path, 'cpu-case').request(messages, stage='agent', max_tokens=10)
            except GlobalBudget:
                passed.append('global_deadline_is_baseexception_pause')
            else:
                raise AssertionError('Global deadline became a scientific result')
            save(path, configuration)
            append(out / 'generation_requests.jsonl', {'event': 'start', 'request_id': 'paid', 'sample_id': 'old', 'scope': 'online'})
            append(out / 'generation_requests.jsonl', {'event': 'end', 'request_id': 'paid', 'sample_id': 'old', 'scope': 'online'})
            try:
                Recorder(path, 'cpu-case').request(messages, stage='agent', max_tokens=10)
            except GlobalBudget:
                passed.append('global_call_budget_is_baseexception_pause')
            else:
                raise AssertionError('Global budget became a scientific result')
            cfg['max_generation_requests'] = 10
            save(out / 'plan.json', cfg)
            configuration.update(plan=cfg, plan_sha256=sha(out / 'plan.json'))
            save(path, configuration)
            try:
                Recorder(path, 'old').request(messages, stage='agent', max_tokens=10)
            except BudgetExceeded:
                passed.append('per_sample_budget_remains_known_failure')
            else:
                raise AssertionError('Per-sample budget not enforced')
        with patch('src.t054.service.verify_service', side_effect=ValueError('CPU pid changed')), \
                patch('urllib.request.build_opener', side_effect=AssertionError('Unexpected network attempt')):
            try:
                Recorder(path, 'cpu-case').request(messages, stage='agent', max_tokens=10)
            except FatalTransport:
                passed.append('service_identity_change_pauses_before_http')
            else:
                raise AssertionError('Changed service allowed an HTTP call')
        assert not (out / 'results.jsonl').exists()
        assert len((out / 'generation_requests.jsonl').read_text().splitlines()) == 2
    return passed
