"""Bounded sequential T037 execution; check is read-only and launches nothing.

The driver starts only after the separately launched encoder has completed.
Every stage is journaled; failed or interrupted stages require inspection and
are never retried automatically. It never judges interface cases or computes
partial confirmation accuracy. Source-mechanism certification stays separate.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import threading
import time

from src.t037.common import ART, OUT, ROOT, append, save, sha, study
from src.t037.runner import rows
from src.t037.runtime import identity, owned, session_totals, verify_prior_ledgers

PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
STAGES = ('cpu_tests', 'capacity', 'summary_jobs', 'scorer_probe_check', 'prep_service', 'scorer_probe', 'summaries', 'prep_release',
          'build_plans', 'freeze_plans', 'final_service', 'interface', 'interface_gate',
          'confirmation', 'final_release', 'complete_generation_gate', 'grading_check', 'grading', 'analysis')
IMPLEMENTATION_FILES = ('src/t037/runner.py', 'src/t037/runtime.py', 'src/t037/selector.py', 'src/t037/prepare.py')
GRADING_FILES = ('src/t037/grade.py', 'src/t037/analysis.py', 'evaluation/evaluate_responses.py',
                 'src/t024/grade.py', 'src/t021/judge.py')


def read(path):
    return json.loads(Path(path).read_text())


def source_hashes():
    paths = sorted((ROOT / 'src/t037').glob('*.py'))
    paths += [ROOT / 'prompts/page_retrieval_prompt.txt', ROOT / 'prompts/doc_qa_prompt.txt',
              ROOT / 'research/protocols/T037_omission_navigation.md',
              ROOT / 'research/protocols/T037_scorer_repair_v2.md']
    return {str(path): sha(path) for path in paths}


def v2_settings():
    manifest = OUT / 'attempts/scorer_v1/attempt_manifest.json'
    prior = OUT / 'scorer_probe_prior_attempts.json'
    amendment = ROOT / 'research/protocols/T037_scorer_repair_v2.md'
    return dict(scorer_phase='v2_summary_only', scorer_probe_expected_calls=2,
                study_scorer_probe_hard_cap=5, prior_scorer_attempt_manifest=str(manifest),
                prior_scorer_attempt_manifest_sha256=sha(manifest),
                prior_scorer_attempts_path=str(prior), prior_scorer_attempts_sha256=sha(prior),
                scorer_amendment_path=str(amendment), scorer_amendment_sha256=sha(amendment))


def prior_phase_gate():
    from src.t037.scorer_probe import prior_probe_attempts
    config = v2_settings()
    prior = prior_probe_attempts(OUT)
    if prior['physical_requests'] != 3 or prior.get('controls_passed') is not True:
        raise ValueError('V2 requires the complete immutable three-call v1 history')
    verify_prior_ledgers(OUT, config)
    return prior


def adopt_summary_jobs():
    """Reuse byte-identical v1 jobs/images, with a separate v2 source freeze."""
    config = v2_settings()
    prior_phase_gate()
    archive = read(config['prior_scorer_attempt_manifest'])
    original_plan = OUT / 'preparation_plan.json'
    original_freeze = OUT / 'preparation_freeze.json'
    for path in (original_plan, original_freeze, OUT / 'summary_job_index.json'):
        snapshot = archive['receipts'][str(path)]
        if sha(path) != snapshot['sha256'] or sha(snapshot['path']) != snapshot['sha256']:
            raise ValueError('Original preparation plan/freeze/jobs receipt differs from immutable v1 archive')
    plan, frozen = read(original_plan), read(original_freeze)
    if frozen['plan_sha256'] != sha(original_plan):
        raise ValueError('Original preparation freeze no longer binds its plan')
    for name, expected in frozen['resources'].items():
        expected = expected['sha256'] if isinstance(expected, dict) else expected
        if sha(name) != expected:
            raise ValueError('Original summary job/image/resource changed; do not rerender or replace it')
    jobs = rows(plan['jobs_path'])
    if len(jobs) != 1500 or len(jobs) != plan['summary_job_count'] or sha(plan['jobs_path']) != plan['jobs_sha256']:
        raise ValueError('V2 must adopt all1500 original frozen summary jobs')
    plan['config'] = dict(plan['config'], **config, completion_marker='preparation_v2_complete.json')
    plan['adopted_v1_plan_sha256'] = sha(original_plan)
    target = OUT / 'preparation_v2_plan.json'
    if target.exists() and read(target) != plan:
        raise ValueError('V2 preparation plan already exists with different inputs')
    save(target, plan)
    sources = {name:sha(name) for name in frozen['sources']}
    sources.update(source_hashes())
    resources = dict(frozen['resources'])
    for path in (original_plan, original_freeze, Path(config['prior_scorer_attempt_manifest']),
                 Path(config['prior_scorer_attempts_path'])):
        resources[str(path)] = sha(path)
    save(OUT / 'preparation_v2_freeze.json', dict(plan_sha256=sha(target), sources=sources,
         resources=resources, adopted_v1_plan_sha256=sha(original_plan)))
    save(OUT / 'summary_jobs_v2_adoption.json', dict(status='PASS', jobs=len(jobs),
         original_jobs_path=plan['jobs_path'], original_jobs_sha256=plan['jobs_sha256'],
         preparation_plan_sha256=sha(target), images_verified=len(jobs),
         source_recipe_unchanged=True, rerendered_pages=0, model_requests=0))


def review_hashes(review, field, required):
    bound = review.get(field, {})
    for name in required:
        expected = bound.get(name, bound.get(str(ROOT / name)))
        if isinstance(expected, dict):
            expected = expected.get('sha256')
        if expected != sha(ROOT / name):
            raise ValueError(f'Independent review no longer binds current source: {name}')


def prerequisites():
    """Inspect frozen artifacts only; no secret reads, HTTP, model weights or processes."""
    pending = []
    audit_path = OUT / 'data_audit.json'
    manifest_ids = None
    if not audit_path.exists() or read(audit_path).get('passed') is not True:
        pending.append('data_audit')
    else:
        audit = read(audit_path)
        manifest, labels = ART / 'data_manifest.jsonl', ART / 'labels.jsonl'
        if (not manifest.exists() or not labels.exists() or
                audit.get('manifest_sha256') != sha(manifest) or audit.get('labels_sha256') != sha(labels)):
            raise ValueError('Current public manifest/isolated label hashes differ from the data audit')
        public = rows(manifest)
        manifest_ids = {case['sample_id'] for case in public}
        if len(public) != 50 or len(manifest_ids) != 50:
            raise ValueError('Audited public manifest must contain exactly50 unique identities')
    data_review = OUT / 'data_independent_review.json'
    if not data_review.exists() or not str(read(data_review).get('status', '')).startswith('PASS'):
        pending.append('data_independent_review')
    implementation = OUT / 'implementation_review.json'
    if not implementation.exists() or not str(read(implementation).get('status', '')).startswith('PASS'):
        pending.append('implementation_review')
    else:
        review_hashes(read(implementation), 'reviewed_sources', IMPLEMENTATION_FILES)
    grading = OUT / 'grading_analysis_review.json'
    if not grading.exists() or not str(read(grading).get('status', '')).startswith('PASS'):
        pending.append('grading_analysis_review')
    else:
        review = read(grading)
        if review.get('unresolved_critical_findings'):
            raise ValueError('Independent grading review has unresolved critical findings')
        review_hashes(review, 'source_sha256', GRADING_FILES)
    candidates = OUT / 'candidate_index.json'
    if not candidates.exists():
        pending.append('candidate_index_50')
    else:
        value = read(candidates)
        if len(value.get('cases', [])) != 50 or len({c['sample_id'] for c in value['cases']}) != 50:
            raise ValueError('Expected complete50-case encoder receipt')
        if manifest_ids is not None and {case['sample_id'] for case in value['cases']} != manifest_ids:
            raise ValueError('Candidate receipt identities differ from the audited public manifest')
        for item in value['cases']:
            if sha(item['path']) != item['sha256']:
                raise ValueError('Frozen encoder candidate output changed')
    encoder_events = rows(OUT / 'prep_gpu_sessions.jsonl')
    if not encoder_events or not any(event.get('event') == 'end' for event in encoder_events):
        pending.append('encoder_ledger_missing_or_empty')
    encoder_seconds, encoder_unknown = session_totals(OUT / 'prep_gpu_sessions.jsonl')
    if encoder_unknown:
        pending.append('encoder_session_not_settled')
    encoder_starts = [event for event in rows(OUT / 'prep_gpu_sessions.jsonl') if event.get('event') == 'start']
    if encoder_starts:
        current = identity(encoder_starts[-1].get('pid'))
        command = current.get('command', []) if current else []
        if 'src.t037.prepare' in command and 'candidates' in command:
            pending.append('encoder_process_still_alive')
    service_seconds, service_unknown = session_totals(OUT / 'service_sessions.jsonl')
    if service_unknown:
        pending.append('service_session_not_settled')
    if encoder_seconds + service_seconds >= 28800:
        raise RuntimeError('Combined preparation/inference GPU occupancy cap exhausted')
    if time.time() >= study()['deadline_unix']:
        raise RuntimeError('Absolute48-hour study deadline reached')
    if not (ROOT / 'src/t037/summary_runner.py').exists():
        pending.append('summary_runner_not_ready')
    if not (ROOT / 'src/t037/scorer_probe.py').exists():
        pending.append('scorer_probe_not_ready')
    if not (OUT / 'scorer_probe_prior_attempts.json').exists():
        pending.append('immutable_v1_probe_history')
    else:
        prior_phase_gate()
    return dict(ready=not pending, pending=pending, encoder_seconds=encoder_seconds,
                service_seconds=service_seconds, api_allowed=False, model_launch_allowed=False)


def checked_stages():
    starts, ends = {}, {}
    journal = rows(ART / 'driver_events.jsonl')
    for row in journal:
        name, event = row.get('stage'), row.get('event')
        target = starts if event == 'stage_start' else ends if event == 'stage_end' else None
        if target is None or name not in STAGES or name in target:
            raise ValueError('Duplicate or invalid driver stage journal')
        target[name] = row
    if starts.keys() != ends.keys():
        raise RuntimeError('Unsettled driver stage; inspect child process and request journals before recovery')
    expected_prefix = list(STAGES[:len(ends)])
    if list(ends) != expected_prefix:
        raise ValueError('Driver stage sequence is not the registered prefix')
    for name, end in ends.items():
        if end.get('outcome') != 'success':
            raise RuntimeError(f'Prior driver stage failed; inspection required, no automatic retry: {name}')
        if end.get('sources') != starts[name].get('sources'):
            raise ValueError('Driver stage source binding differs')
        for path, expected in end.get('artifacts', {}).items():
            if sha(path) != expected:
                raise ValueError(f'Completed driver artifact changed: {path}')
    return ends


def reader_protocol(raw):
    """Technical original-SD terminal validation; no correctness judgment."""
    from src.t037.runner import _response_content
    from src.t021_revision.response import extract_final, postprocess_answer, _analysis_view, TAG
    text, finish = _response_content(raw)
    if finish != 'stop':
        raise RuntimeError('Interface reader truncated or did not finish normally')
    view = _analysis_view(text)
    if view.error or view.stack or view.repair:
        raise RuntimeError('Interface reader has malformed analysis tags')
    terminal_tags = re.findall(r'<\s*(answer|not_answerable|query_update)\s*>', view.clean, re.I)
    if len(terminal_tags) != 1:
        raise RuntimeError('Interface reader needs exactly one complete original-SD terminal')
    kind = terminal_tags[0].lower()
    if kind in ('answer','not_answerable'):
        final = extract_final(text, finish_reason=finish)
        if final['status'] != 'success' or final['response_type'] != kind or final.get('repair'):
            raise RuntimeError('Interface reader has an invalid answer terminal')
    else:
        parsed, parsed_kind = postprocess_answer(text, finish_reason=finish)
        match = re.fullmatch(r'\s*<query_update>(.*?)</query_update>\s*(?:<notes>(.*?)</notes>)?\s*',
                             view.clean, re.I|re.S)
        if (parsed_kind != 'query_update' or not match or not match.group(1).strip() or
                TAG.search(match.group(1)) or (match.group(2) is not None and TAG.search(match.group(2)))):
            raise RuntimeError('Interface reader has an invalid query_update terminal')
    return kind


class Driver:
    def __init__(self):
        self.abort = threading.Event()
        self.children = {}
        self.services = []
        self.deadline = study()['deadline_unix']
        self.completed = checked_stages()
        self.snapshot = source_hashes()
        if any(end.get('sources') != self.snapshot for end in self.completed.values()):
            raise ValueError('Completed driver stages bind different source; inspect rather than resume changed code')
        self.stage = 'preflight'

    def state(self, status, **extra):
        save(OUT / 'driver_state.json', dict(experiment='T037', status=status, stage=self.stage,
             completed_stages=list(self.completed), unix=time.time(), pid=os.getpid(), scorer_phase='v2_summary_only', **extra))

    def guard(self):
        if self.abort.is_set() or time.time() >= self.deadline:
            raise RuntimeError('Driver stop requested or absolute48-hour deadline reached')
        if source_hashes() != self.snapshot:
            raise ValueError('T037 source changed during the frozen driver execution')

    def command(self, name, arguments):
        """One owned subprocess, exclusive artifact log, no shell expansion."""
        self.guard()
        log_path = ART / 'logs/scorer_v2' / ('driver_' + name + '.log')
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('xb') as log:
            process = subprocess.Popen([PYTHON, *arguments], cwd=ROOT, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            process_identity = identity(process.pid)
            if not process_identity:
                raise RuntimeError(f'{name} exited before its process identity was recorded')
            self.children[process.pid] = (process, process_identity)
            save(ART / 'driver_process.json', dict(stage=name, pid=process.pid, identity=process_identity,
                 command=[PYTHON, *arguments], log=str(log_path), unix=time.time()))
            try:
                while process.poll() is None:
                    self.guard()
                    self.state('running', child_pid=process.pid)
                    time.sleep(2)
                if process.returncode != 0:
                    raise RuntimeError(f'{name} exited{process.returncode}; see artifact log, no automatic retry')
            finally:
                if process.poll() is None:
                    self.stop_process(process, process_identity)
                self.children.pop(process.pid, None)
        return log_path

    def stop_process(self, process, expected):
        if process.poll() is not None:
            return
        if not owned(process.pid, expected):
            raise RuntimeError('Child ownership changed; refusing to signal another process')
        os.killpg(process.pid, signal.SIGTERM)
        # API workers stop new reservations on SIGTERM. Give the bounded,
        # already reserved requests time to settle before service shutdown.
        grace = {'summaries':615, 'scorer_probe':615, 'interface':1215,
                 'confirmation':1215, 'grading':615}.get(self.stage, 45)
        deadline = time.monotonic() + max(0, min(grace, self.deadline-time.time()))
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(min(2, max(0, deadline-time.monotonic())))
        if process.poll() is None:
            if not owned(process.pid, expected):
                raise RuntimeError('Child ownership changed before forced termination')
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)

    def service(self, name, plan_path):
        self.guard()
        log_path = ART / 'logs/scorer_v2' / ('driver_' + name + '.log')
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open('xb')
        process = subprocess.Popen([PYTHON, '-m', 'src.t037.runtime', 'serve', '--plan', str(plan_path)],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        expected = identity(process.pid)
        if not expected:
            log.close()
            raise RuntimeError('Owned runtime wrapper exited before process identity was recorded')
        service = dict(process=process, identity=expected, log=log, name=name, plan=Path(plan_path))
        self.services.append(service)
        self.wait_health(service)

    def wait_health(self, service):
        import httpx
        began = time.monotonic()
        plan_hash = sha(service['plan'])
        endpoint = read(service['plan'])['config']['endpoint'].rstrip('/')
        with httpx.Client(trust_env=False, timeout=2, follow_redirects=False) as client:
            while True:
                self.guard()
                if service['process'].poll() is not None:
                    raise RuntimeError('Owned runtime exited during startup; inspect service log')
                if time.monotonic() - began > 900:
                    raise RuntimeError('Owned runtime startup exceeded900seconds')
                record_path = OUT / 'server.json'
                if record_path.exists():
                    record = read(record_path)
                    if (record.get('state') == 'running' and record.get('plan_sha256') == plan_hash and
                            record.get('endpoint') == endpoint and record.get('wrapper_pid') == service['process'].pid and
                            owned(record.get('wrapper_pid'), record.get('wrapper_identity')) and
                            owned(record.get('pid'), record.get('child_identity'))):
                        try:
                            response = client.get('http://127.0.0.1:8037/v1/models')
                            data = response.json() if response.status_code == 200 else {}
                            if any(row.get('id') == 'docmemo-model' for row in data.get('data', [])):
                                return
                        except (httpx.HTTPError, ValueError):
                            pass
                self.state('waiting_owned_service')
                time.sleep(2)

    def release(self, service):
        process = service['process']
        try:
            if process.poll() is None:
                if not owned(process.pid, service['identity']):
                    raise RuntimeError('Owned runtime wrapper identity changed')
                os.kill(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=55)
                except subprocess.TimeoutExpired:
                    # The wrapper's ordinary finally owns termination/settlement.
                    # An orphan is stopped only after rechecking recorded ownership.
                    record = read(OUT / 'server.json')
                    child = record.get('pid')
                    if owned(child, record.get('child_identity')):
                        os.killpg(child, signal.SIGTERM)
                        deadline = time.monotonic() + 15
                        while owned(child, record.get('child_identity')) and time.monotonic() < deadline:
                            time.sleep(.5)
                        if owned(child, record.get('child_identity')):
                            os.killpg(child, signal.SIGKILL)
                    process.wait(timeout=10)
        finally:
            service['log'].close()
        occupied, unknown = session_totals(OUT / 'service_sessions.jsonl')
        if unknown:
            raise RuntimeError('Owned service has unsettled occupancy; inspect before continuing')
        if read(OUT / 'server.json').get('state') != 'released':
            raise RuntimeError('Owned service did not report released state')
        return occupied

    def release_latest(self):
        if not self.services:
            raise RuntimeError('No driver-owned service exists for release stage')
        self.release(self.services[-1])

    def step(self, name, work, artifacts=()):
        self.stage = name
        self.guard()
        if name in self.completed:
            return
        if name != STAGES[len(self.completed)]:
            raise ValueError('Attempt to run an unregistered driver stage order')
        began = time.time()
        event = dict(stage=name, unix=began, sources=self.snapshot)
        append(ART / 'driver_events.jsonl', dict(event, event='stage_start'))
        self.state('running')
        try:
            work()
            self.guard()
            end = dict(event, event='stage_end', unix=time.time(), outcome='success',
                       seconds=time.time()-began, artifacts={str(path):sha(path) for path in artifacts})
        except BaseException as exc:
            append(ART / 'driver_events.jsonl', dict(event, event='stage_end', unix=time.time(),
                   outcome='failed', seconds=time.time()-began, error_type=type(exc).__name__))
            self.state('stopped_for_inspection', error_type=type(exc).__name__)
            raise
        append(ART / 'driver_events.jsonl', end)
        self.completed[name] = end
        self.state('running')

    def scorer_probe(self, plan_path):
        self.command('scorer_probe', ['-m','src.t037.scorer_probe','run','--plan',str(plan_path)])
        result = read(OUT / 'scorer_probe.json')
        config = read(plan_path).get('config', {}) if Path(plan_path).exists() else {}
        expected = config.get('scorer_probe_expected_calls', 3)
        if (result.get('status') != 'PASS' or result.get('passed') is not True or
                result.get('physical_requests') != expected or result.get('completed_calls') != expected):
            raise RuntimeError('One-shot synthetic scorer check failed; stop feasibility before page summaries')
        if config.get('scorer_phase') == 'v2_summary_only':
            from src.t037.scorer_probe import completed_probe
            verified = completed_probe(OUT)
            if (verified.get('passed') is not True or verified.get('physical_requests') != 2 or
                    verified.get('prior_physical_requests') != 3 or verified.get('study_physical_requests') != 5):
                raise RuntimeError('V2 probe gate requires exactly2 active and3 archived calls; no v3 retry')

    def build_plans(self):
        self.command('build_plans', ['-m','src.t037.prepare','build-plan'])
        config = v2_settings()
        for split in ('interface','confirm'):
            path = ART / split / 'plan.json'
            plan = read(path)
            plan['config'].update(config)
            save(path, plan)

    def freeze_plans(self):
        self.command('freeze_plans', ['-m','src.t037.prepare','freeze'])
        config = v2_settings()
        # prepare.py is kept byte-identical to the encoder/preparation recipe;
        # add explicit v2 history/amendment provenance before the reader runs.
        resources = {name:sha(name) for name in (config['prior_scorer_attempt_manifest'],
            config['prior_scorer_attempts_path'], str(OUT/'preparation_v2_plan.json'),
            str(OUT/'preparation_v2_freeze.json'), str(OUT/'scorer_probe.json'),
            str(OUT/'scorer_probe_freeze.json'), str(OUT/'scorer_probe_requests.jsonl'))}
        for split in ('interface','confirm'):
            path = ART / split / 'plan.json'
            for name in ('freeze.json','grading_freeze.json'):
                target = path.with_name(name)
                frozen = read(target)
                frozen['sources'][config['scorer_amendment_path']] = config['scorer_amendment_sha256']
                if name == 'freeze.json':
                    frozen['resources'].update(resources)
                save(target, frozen)

    def interface_gate(self):
        from src.t037.runner import load_plan, checked_journal, collect_results, parse_navigation, read_wire
        path = ART / 'interface/plan.json'
        plan, plan_hash = load_plan(path)
        if len(plan['cases']) != 2 or any(c['split'] != 'interface' for c in plan['cases']):
            raise ValueError('Interface gate requires exactly2 disjoint interface documents')
        _, ends = checked_journal(path.parent, plan_hash, plan)
        found = collect_results(path.parent, plan, plan_hash)
        if len(found) != 8:
            raise RuntimeError('Interface logical outputs are incomplete')
        for case in plan['cases']:
            for stage in ('A_navigation', 'shared_navigation'):
                event = ends[f'{stage}:{case["sample_id"]}']
                parsed = parse_navigation(case, stage, json.loads(read_wire(event['response_wire'])), plan['config'])
                if parsed['status'] != 'success':
                    raise RuntimeError('Interface navigation is malformed; stop feasibility without replacement')
        if any(row['navigation_status'] != 'success' for row in found.values()):
            raise RuntimeError('Interface navigation parse failed; stop feasibility')
        response_types = {'answer':0, 'not_answerable':0, 'query_update':0}
        for row in found.values():
            trace = read(row['trace_path'])
            request = trace.get('request') or {}
            if request.get('status_code') != 200 or request.get('outcome') != 'response_received':
                raise RuntimeError('Interface reader has no settled200 HTTP response')
            response_types[reader_protocol(trace['raw_response'])] += 1
        save(OUT / 'interface_smoke.json', dict(status='PASS', cases=2, navigation_outputs=4,
             reader_response_types=response_types, all_reader_logic_failures=response_types['query_update']==8,
             logical_finals=8, observed_reader_execution_failures=sum(r['execution_status'] != 'success' for r in found.values()),
             accuracy_evaluated=False, no_replacement=True, no_retry=True))

    def complete_gate(self):
        from src.t037.runner import load_plan, collect_results, checked_journal
        from src.t037.grade import require_complete_generation
        path = ART / 'confirm/plan.json'
        plan, plan_hash = load_plan(path, verify_images=False)
        checked_journal(path.parent, plan_hash, plan)
        results = collect_results(path.parent, plan, plan_hash)
        require_complete_generation(plan, results)
        save(OUT / 'complete_generation_gate.json', dict(status='PASS', logical_generations=192,
             cases=48, plan_sha256=plan_hash, no_partial_judging=True))

    def run(self):
        prior = prerequisites()
        if not prior['ready']:
            raise RuntimeError('Driver prerequisites pending: ' + ','.join(prior['pending']))
        prep = OUT / 'preparation_v2_plan.json'
        interface, confirm = ART / 'interface/plan.json', ART / 'confirm/plan.json'
        try:
            self.step('cpu_tests', lambda: self.command('cpu_tests', ['-m','unittest','discover','-s','src/t037','-t','.','-q']))
            self.step('capacity', lambda: self.command('capacity', ['-m','src.t037.prepare','capacity']), [OUT/'capacity_pre_summary.json'])
            self.step('summary_jobs', adopt_summary_jobs,
                      [prep, OUT/'preparation_v2_freeze.json', OUT/'summary_jobs_v2_adoption.json'])
            self.step('scorer_probe_check', lambda: self.command('scorer_probe_check', ['-m','src.t037.scorer_probe','check','--plan',str(prep)]),
                      [OUT/'scorer_probe_freeze.json'])
            self.step('prep_service', lambda: self.service('prep_service', prep))
            self.step('scorer_probe', lambda: self.scorer_probe(prep), [OUT/'scorer_probe.json'])
            self.step('summaries', lambda: self.command('summaries', ['-m','src.t037.summary_runner','run','--plan',str(prep),'--workers','2']),
                      [OUT/'preparation_v2_complete.json'])
            self.step('prep_release', self.release_latest)
            self.step('build_plans', self.build_plans, [interface, confirm])
            self.step('freeze_plans', self.freeze_plans,
                      [interface.with_name('freeze.json'), confirm.with_name('freeze.json'), OUT/'input_freeze_index.json'])
            self.step('final_service', lambda: self.service('final_service', confirm))
            self.step('interface', lambda: self.command('interface', ['-m','src.t037.runner','run','--plan',str(interface),'--workers','2']),
                      [interface.parent/'generation_complete.json'])
            self.step('interface_gate', self.interface_gate, [OUT/'interface_smoke.json'])
            self.step('confirmation', lambda: self.command('confirmation', ['-m','src.t037.runner','run','--plan',str(confirm),'--workers','2']),
                      [confirm.parent/'generation_complete.json'])
            self.step('final_release', self.release_latest)
            self.step('complete_generation_gate', self.complete_gate, [OUT/'complete_generation_gate.json'])
            self.step('grading_check', lambda: self.command('grading_check', ['-m','src.t037.grade','check','--plan',str(confirm)]))
            self.step('grading', lambda: self.command('grading', ['-m','src.t037.grade','grade','--plan',str(confirm),'--workers','4']),
                      [confirm.parent/'judgments.jsonl'])
            self.step('analysis', lambda: self.command('analysis', ['-m','src.t037.analysis','--plan',str(confirm)]),
                      [OUT/'analysis.json', OUT/'paired.csv', OUT/'mechanism_review_queue.json'])
            self.state('completed_pending_source_review', source_review_certified=False)
        finally:
            for service in reversed(self.services):
                if service['process'].poll() is None:
                    self.release(service)
            for process, expected in list(self.children.values()):
                if process.poll() is None:
                    self.stop_process(process, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check','run'))
    args = parser.parse_args()
    if args.mode == 'check':
        result = prerequisites()
        result['completed_stages'] = list(checked_stages())
        print(json.dumps(result, ensure_ascii=False))
        return
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / '.driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        driver = Driver()
        previous = {sig: signal.signal(sig, lambda *_: driver.abort.set()) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            driver.run()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == '__main__':
    main()
