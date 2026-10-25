"""Frozen, question-blind T037 summaries with at most two concurrent requests.

Uses the exact preparation payload and literal-prefix function. The existing
summary journal remains the physical cost ledger; this module only changes
dispatch concurrency. ``check`` never constructs an HTTP client or tokenizer.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import threading
import time

from src.t037.common import ART, OUT, ROOT, append, digest, encoded, rows, sha
from src.t037.prepare import prefix, tokenizer
from src.t037.runner import freeze_path
from src.t037 import runtime


HARD_CAP = 1500
DEFAULT_PLAN = OUT / 'preparation_plan.json'


def build_payload(job):
    """Byte-equivalent JSON content to prepare.summarize's reference payload."""
    return dict(model='docmemo-model', max_tokens=2048, temperature=.1, top_p=.001,
                seed=job['seed'], repetition_penalty=1.05,
                chat_template_kwargs=dict(enable_thinking=False),
                messages=[dict(role='user', content=[dict(type='text', text=job['text']),
                    dict(type='image_url', image_url=dict(url='data:image/png;base64,' +
                         base64.b64encode(Path(job['image']['path']).read_bytes()).decode(), detail='high'))])])


def atomic_json(path, value):
    """Same bytes as common.save, durably replaced before committing its end."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+'.', delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(encoded(value)+b'\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def wire_write(path, content):
    """Never overwrite an existing physical-response wire."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        with gzip.GzipFile(fileobj=handle, mode='wb') as compressed:
            compressed.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def read_wire(path):
    with gzip.open(path, 'rb') as handle:
        return handle.read()


def job_paths(job):
    request = ART / 'summary_wire' / f"{job['job_id']}.request.json.gz"
    return (ART / 'summaries' / f"{job['sample_id']}_p{job['page']}.json", request,
            request.with_name(request.name.replace('.request.', '.response.')))


def response_fields(body):
    if not isinstance(body, dict) or not isinstance(body.get('choices'), list) or not body['choices']:
        raise ValueError('Summary response has no choices')
    choice = body['choices'][0]
    raw = choice['message'].get('content') or ''
    if not isinstance(raw, str):
        raise ValueError('Summary content must be a string')
    return raw, choice.get('finish_reason')


def result_from_wire(job, body, response_path, tok):
    raw, finish = response_fields(body)
    return dict(job_id=job['job_id'], sample_id=job['sample_id'], page=job['page'], raw=raw,
                summary=prefix(raw, 320, tok), finish_reason=finish, usage=body.get('usage'),
                output_cap=2048, model=body.get('model'), response_wire=str(response_path),
                response_sha256=digest(body))


def load_inputs(plan_path, workers):
    if type(workers) is not int or workers not in (1, 2):
        raise ValueError('Summary workers must be one or two')
    plan_path = Path(plan_path).resolve()
    plan, plan_hash = runtime.load_runtime_plan(plan_path)
    if plan.get('experiment') != 'T037_PREP':
        raise ValueError('Summary runner requires the frozen preparation plan')
    cfg = plan['config']
    if type(cfg.get('max_num_seqs')) is not int or not workers <= cfg['max_num_seqs'] <= 2:
        raise ValueError('Summary workers exceed the frozen service sequence capacity')
    root = runtime.output_directory(plan_path, cfg)
    frozen = json.loads(freeze_path(plan_path).read_text())
    bound = {Path(name).resolve() for name in frozen.get('sources', {})}
    required = {Path(__file__).resolve(), ROOT/'src/t037/prepare.py', ROOT/'src/t037/common.py',
                ROOT/'src/t037/runtime.py', ROOT/'src/t037/runner.py'}
    if not required <= bound:
        raise ValueError('Summary implementation and scientific dependencies must be frozen before dispatch')
    study = json.loads((root/'study_start.json').read_text())
    deadline = cfg['deadline_unix']
    if (study.get('deadline_unix') != deadline or study.get('total_wall_limit_seconds') != 172800
            or type(study.get('start_unix')) not in (int,float)
            or abs(deadline-study['start_unix']-172800) > .01):
        raise ValueError('Summary deadline must be the original absolute 48-hour study deadline')
    jobs_path = Path(plan['jobs_path'])
    if sha(jobs_path) != plan.get('jobs_sha256'):
        raise ValueError('Frozen summary jobs differ')
    jobs = rows(jobs_path)
    if (not jobs or len(jobs) != plan.get('summary_job_count') or len(jobs) > HARD_CAP
            or len({job['job_id'] for job in jobs}) != len(jobs)):
        raise ValueError('Invalid frozen summary job count/identities')
    resources = frozen.get('resources', {})
    for job in jobs:
        for key in ('job_id', 'sample_id'):
            value = job.get(key)
            if not isinstance(value,str) or not value or Path(value).name != value or value in ('.','..'):
                raise ValueError('Summary file identity is not a safe basename')
        if (type(job.get('page')) is not int or job['page'] < 1 or type(job.get('seed')) is not int
                or not isinstance(job.get('text'),str) or not job['text']
                or job['job_id'] != f"{job['sample_id']}:p{job['page']}"
                or job['image'].get('page') != job['page'] or job['image'].get('dpi') != 150):
            raise ValueError('Summary page/seed/text identity differs')
        image_path = job['image']['path']
        binding = resources.get(image_path)
        binding = binding.get('sha256') if isinstance(binding,dict) else binding
        if binding != job['image']['sha256'] or sha(image_path) != binding:
            raise ValueError('Summary original-page image is not frozen')
    return plan, plan_hash, root, jobs


def owned_service(plan, plan_hash, root, *, required=True):
    path = root/'server.json'
    server = json.loads(path.read_text()) if path.exists() else {}
    ready = (server.get('state') == 'running' and server.get('plan_sha256') == plan_hash
             and server.get('endpoint') == plan['config']['endpoint']
             and runtime.owned(server.get('pid'),server.get('child_identity'))
             and runtime.owned(server.get('wrapper_pid'),server.get('wrapper_identity')))
    if required and not ready:
        raise RuntimeError('No owned frozen T037 preparation service; refusing summary dispatch')
    return bool(ready)


def scan_journal(root, plan_hash, jobs):
    """Unknown/failed physical attempts never become pending jobs."""
    known = {job['job_id']:job for job in jobs}
    starts, ends = {}, {}
    for event in rows(root/'summary_requests.jsonl'):
        target = starts if event.get('event') == 'start' else ends if event.get('event') == 'end' else None
        job_id = event.get('job_id')
        if target is None or job_id not in known or job_id in target:
            raise ValueError('Duplicate/foreign/malformed summary journal event')
        target[job_id] = event
    if starts.keys() != ends.keys():
        raise RuntimeError('Unknown summary outcome; preserve raw wires and never automatically reissue')
    if len(starts) > HARD_CAP:
        raise ValueError('Summary physical cap already exceeded')
    replay = []
    for job_id, start in starts.items():
        job, end = known[job_id], ends[job_id]
        output, request_path, response_path = job_paths(job)
        if (start.get('plan_sha256') != plan_hash or start.get('seed') != job['seed']
                or start.get('request_wire') != str(request_path)):
            raise ValueError('Summary journal input identity differs')
        payload = build_payload(job)
        if start.get('request_sha256') != digest(payload) or read_wire(request_path) != encoded(payload):
            raise ValueError('Durable summary payload differs from frozen reference')
        if end.get('outcome') != 'response_received' or end.get('status_code') != 200:
            raise RuntimeError('Failed summary outcome; no automatic retry')
        if end.get('response_wire') != str(response_path) or end.get('output_path') != str(output):
            raise ValueError('Summary completion artifact identity differs')
        if end.get('response_wire_sha256') is not None and sha(response_path) != end['response_wire_sha256']:
            raise ValueError('Durable summary response wire changed')
        body = json.loads(read_wire(response_path))
        raw, finish = response_fields(body)
        if end.get('usage') != body.get('usage') or end.get('finish_reason') != finish:
            raise ValueError('Summary raw usage/finish binding differs')
        if output.exists():
            saved = json.loads(output.read_text())
            if (sha(output) != end.get('output_sha256') or saved.get('raw') != raw
                    or saved.get('response_sha256') != digest(body) or saved.get('job_id') != job_id):
                raise ValueError('Existing summary output changed; refuse replacement')
        else:
            replay.append(job_id)
    return starts, ends, replay


class SummaryJournal:
    """Thread-safe fsynced global reservations; external flock owns the process."""

    def __init__(self, root, plan, plan_hash, jobs, workers, abort, *, limit=HARD_CAP):
        if type(limit) is not int or not 0 < limit <= HARD_CAP:
            raise ValueError('Invalid summary physical cap')
        self.root, self.plan, self.plan_hash = root, plan, plan_hash
        self.jobs, self.workers, self.abort, self.limit = jobs, workers, abort, limit
        self.starts, self.ends, self.replay = scan_journal(root, plan_hash, jobs)
        if len(self.starts) > limit:
            raise ValueError('Summary physical authorization already exhausted')
        self.pending = iter(job for job in jobs if job['job_id'] not in self.starts)
        self.lock = threading.RLock()
        self.began = time.monotonic()
        self.maximum_inflight = 0

    def reserve_next(self):
        with self.lock:
            if self.abort.is_set():
                return None
            job = next(self.pending, None)
            if job is None:
                return None
            remaining = self.plan['config']['deadline_unix']-time.time()
            if remaining <= 0:
                self.abort.set()
                raise RuntimeError('Absolute 48-hour summary deadline reached')
            if len(self.starts) >= self.limit:
                self.abort.set()
                raise RuntimeError('Summary physical cap exhausted')
            owned_service(self.plan,self.plan_hash,self.root)
            if sha(job['image']['path']) != job['image']['sha256']:
                self.abort.set()
                raise ValueError('Frozen summary image changed before dispatch')
            payload = build_payload(job)
            output, request_path, response_path = job_paths(job)
            if response_path.exists() or output.exists():
                self.abort.set()
                raise RuntimeError('Orphan summary artifacts without journal; inspect, never reissue')
            if request_path.exists():
                if read_wire(request_path) != encoded(payload):
                    raise ValueError('Orphan summary request differs from frozen payload')
            else:
                wire_write(request_path,encoded(payload))
            start = dict(event='start',job_id=job['job_id'],unix=time.time(),request_sha256=digest(payload),
                         request_wire=str(request_path),plan_sha256=self.plan_hash,seed=job['seed'],
                         sdk_max_retries=0,transport_timeout_seconds=min(600.,remaining))
            append(self.root/'summary_requests.jsonl',start)
            self.starts[job['job_id']] = start
            self.maximum_inflight = max(self.maximum_inflight,len(self.starts)-len(self.ends))
            return job,payload,start

    def settle(self, event):
        with self.lock:
            if event['job_id'] in self.ends:
                raise ValueError('Summary reservation already settled')
            append(self.root/'summary_requests.jsonl',event)
            self.ends[event['job_id']] = event
            status = self.status()
            atomic_json(self.root/'summary_runner_status.json',status)
            print(json.dumps(status),flush=True)

    def status(self):
        with self.lock:
            return dict(stage='summaries',total=len(self.jobs),physical_requests=len(self.starts),
                        completed=sum(e['outcome']=='response_received' for e in self.ends.values()),
                        failed=sum(e['outcome']!='response_received' for e in self.ends.values()),
                        unsettled=len(self.starts)-len(self.ends),pending=len(self.jobs)-len(self.starts),
                        workers=self.workers,maximum_inflight=self.maximum_inflight,
                        cancelled=self.abort.is_set(),elapsed_seconds=time.monotonic()-self.began,
                        plan_sha256=self.plan_hash)


def execute(plan_path=DEFAULT_PLAN, *, mode='check', workers=2, abort=None):
    if mode not in ('check','run'):
        raise ValueError('Summary mode must be check or run')
    plan, plan_hash, root, jobs = load_inputs(plan_path,workers)
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        abort = abort if abort is not None else threading.Event()
        journal = SummaryJournal(root,plan,plan_hash,jobs,workers,abort)
        if mode == 'check':
            return dict(**journal.status(),api_allowed=False,local_replay_needed=len(journal.replay),
                        owned_service_ready=owned_service(plan,plan_hash,root,required=False))
        tok = tokenizer() if journal.replay or len(journal.starts)<len(jobs) else None
        for job_id in journal.replay:
            job = next(job for job in jobs if job['job_id']==job_id)
            output,_,response_path = job_paths(job)
            restored = result_from_wire(job,json.loads(read_wire(response_path)),response_path,tok)
            if hashlib.sha256(encoded(restored)+b'\n').hexdigest() != journal.ends[job_id]['output_sha256']:
                raise ValueError('Local raw replay differs from the original committed summary')
            atomic_json(output,restored)
        if len(journal.starts)<len(jobs):
            owned_service(plan,plan_hash,root)
            import httpx
            # HTTPX has zero transport retries; a shared Client supports threads.
            with httpx.Client(trust_env=False,follow_redirects=False,timeout=600,
                              transport=httpx.HTTPTransport(retries=0)) as client:
                def worker():
                    try:
                        while not abort.is_set():
                            reservation = journal.reserve_next()
                            if reservation is None:
                                return
                            job,payload,start = reservation
                            output,_,response_path = job_paths(job)
                            began = time.monotonic()
                            response = None
                            try:
                                remaining = plan['config']['deadline_unix']-time.time()
                                if remaining <= 0:
                                    raise TimeoutError('Absolute summary deadline before dispatch')
                                response = client.post(plan['config']['endpoint']+'/chat/completions',
                                                       content=encoded(payload),headers={'Content-Type':'application/json'},
                                                       timeout=min(600.,remaining))
                                # Persist complete bytes before status or JSON interpretation.
                                wire_write(response_path,response.content)
                                response.raise_for_status()
                                body = json.loads(response.content)
                                result = result_from_wire(job,body,response_path,tok)
                                atomic_json(output,result)
                                event = dict(event='end',job_id=job['job_id'],unix=time.time(),
                                             seconds=time.monotonic()-began,outcome='response_received',
                                             status_code=response.status_code,output_path=str(output),
                                             output_sha256=sha(output),response_wire=str(response_path),
                                             response_wire_sha256=sha(response_path),usage=body.get('usage'),
                                             finish_reason=result['finish_reason'])
                            except BaseException as error:
                                abort.set()
                                event = dict(event='end',job_id=job['job_id'],unix=time.time(),
                                             outcome='transport_or_parse_failure',seconds=time.monotonic()-began,
                                             error_type=type(error).__name__,usage=None,
                                             status_code=response.status_code if response is not None else None,
                                             response_wire=str(response_path) if response_path.exists() else None,
                                             response_wire_sha256=sha(response_path) if response_path.exists() else None)
                                journal.settle(event)
                                raise RuntimeError('Summary request failed; no automatic retry') from error
                            journal.settle(event)
                    except BaseException:
                        abort.set()
                        raise
                errors = []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(worker) for _ in range(workers)]
                    try:
                        for future in as_completed(futures):
                            try:
                                future.result()
                            except BaseException as error:
                                abort.set()
                                errors.append(error)
                    except BaseException:
                        abort.set()
                        # At most workers already-reserved requests settle on exit.
                        raise
                if errors:
                    raise errors[0]
        status = journal.status()
        if abort.is_set() or len(journal.ends)!=len(jobs):
            atomic_json(root/'summary_runner_status.json',status)
            raise RuntimeError('Summary run cancelled/incomplete; no new reservations issued')
        marker = root/plan['config'].get('completion_marker','preparation_complete.json')
        if marker.exists():
            prior = json.loads(marker.read_text())
            if prior.get('plan_sha256')!=plan_hash or prior.get('summary_calls')!=len(journal.ends):
                raise ValueError('Summary completion marker differs')
        else:
            atomic_json(marker,dict(plan_sha256=plan_hash,summary_calls=len(journal.ends),unix=time.time()))
        return dict(**status,local_replayed_outputs=len(journal.replay),complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('check','run'),nargs='?',default='check')
    parser.add_argument('--plan',type=Path,default=DEFAULT_PLAN)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    abort = threading.Event()
    previous = {}
    if args.mode=='run':
        def cancel(signum,frame):
            abort.set()
        for signum in (signal.SIGINT,signal.SIGTERM):
            previous[signum] = signal.signal(signum,cancel)
    try:
        print(json.dumps(execute(args.plan,mode=args.mode,workers=args.workers,abort=abort),indent=2),flush=True)
    finally:
        for signum,handler in previous.items():
            signal.signal(signum,handler)


if __name__=='__main__':
    main()
