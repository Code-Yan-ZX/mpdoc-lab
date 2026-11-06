"""Append-only recovery evidence and actual physical-call accounting."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from src.t053.common import ART, OUT, ROOT, digest, rows, save, sha
from src.t053 import runner as original
from src.t053_continue import runner as previous

CONTROL = OUT/'resume_20261106'
SERVICE_ART = ART/'resume_20261106'
PERMITTED = {'c24ee64f3f4b4136818ada39677a55d3', 'b2545f9e329a44fcb82908e0874434f8'}


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prefix_spec(path):
    value = Path(path).read_bytes()
    return dict(bytes=len(value), sha256=hashlib.sha256(value).hexdigest())


def verify_prefixes(receipt):
    for name, spec in receipt['protected_prefixes'].items():
        path = Path(name)
        with path.open('rb') as handle:
            data = handle.read(spec['bytes'])
            extra = handle.read(1)
        require(len(data) == spec['bytes'] and hashlib.sha256(data).hexdigest() == spec['sha256'],
                'Original bytes changed: '+name)
        if name in receipt['immutable_files']:
            require(not extra, 'Original immutable file was extended: '+name)


def load_recovery(plan, ph):
    path = CONTROL/'recovery.json'
    receipt = read(path)
    require(receipt['parent_plan_sha256'] == ph, 'Recovery scientific plan differs')
    for new, old in [('deadline_unix','deadline_unix'), ('max_generation_requests','max_generation_requests'),
                     ('max_judge_requests','max_judge_requests')]:
        require(receipt[new] == plan[old], 'Original deadline or cumulative cap changed')
    require(set(receipt['old_unknown_starts']) == PERMITTED, 'Unknown-request registration differs')
    for name, expected in receipt['manifest'].items():
        require(sha(name) == expected, 'Frozen recovery source changed: '+name)
    verify_prefixes(receipt)
    identity = receipt['service_identity']
    require(sha(receipt['service_ready_path']) == identity['service_ready_sha256'], 'New ready changed')
    require(sha(CONTROL/'plan.json') == receipt['deployment_plan_sha256'], 'Deployment binding changed')
    previous.load_continuation(plan, ph)  # Original reviewed sources and original smoke evidence.
    return dict(receipt=receipt, recovery_sha256=sha(path),
                deployment_plan_sha256=receipt['deployment_plan_sha256'])


def verify_service(context):
    from src.t053.runtime import listener_owned, process_start_ticks
    receipt = context['receipt']; identity = receipt['service_identity']
    try:
        require(sha(CONTROL/'recovery.json') == context['recovery_sha256'], 'Recovery receipt changed')
        require(sha(CONTROL/'plan.json') == context['deployment_plan_sha256'], 'Deployment receipt changed')
        require(sha(receipt['service_ready_path']) == identity['service_ready_sha256'], 'Ready changed')
        require(process_start_ticks(identity['pid']) == identity['proc_start_ticks'] and
                listener_owned(identity['pid'], 8053), 'New service PID/start/socket changed')
    except (OSError, ValueError, IndexError, KeyError) as exc:
        raise original.UnsettledRequest('Restart service is no longer verifiably owned') from exc


def replacement_for(context, case, arm, fingerprint, info):
    found = [r for r in context['receipt']['old_unknown_starts'].values()
             if r['sample_id'] == case['sample_id'] and r['arm'] == arm]
    require(len(found) <= 1, 'Duplicate unknown sample/arm')
    if not found:
        return None
    old = found[0]
    require(old['payload_sha256'] == fingerprint and old['seed'] == case['seed'] and
            old['pages'] == info['pages'] and old['image_sha256'] == info['image_sha256'],
            'Technical replacement does not reproduce the exact interrupted payload')
    return old['request_id']


def validate_events(records, receipt, ph, recovery_sha, *, require_replacements):
    starts, ends = {}, {}
    for row in records:
        target = starts if row['event'] == 'start' else ends if row['event'] == 'end' else None
        require(target is not None and row['request_id'] not in target, 'Duplicate/invalid physical event')
        require(row['plan_sha256'] == ph, 'Foreign scientific request')
        target[row['request_id']] = row
    allowed = receipt['old_unknown_starts']
    require(set(ends) <= set(starts), 'Response without actual start')
    require(set(starts)-set(ends) == set(allowed), 'New unknown request: no automatic replay')
    require(len(starts) <= receipt['max_generation_requests'], 'Cumulative generation cap exceeded')
    original_ids = set(receipt['old_start_ids'])
    replacements = {}
    for rid, start in starts.items():
        if rid in allowed:
            require(start == allowed[rid], 'Original unknown start changed')
        if rid not in original_ids:
            require(start.get('recovery_sha256') == recovery_sha and
                    start.get('deployment_plan_sha256') == receipt['deployment_plan_sha256'] and
                    start.get('service_identity') == receipt['service_identity'], 'Foreign new service event')
            replaced = start.get('replaces_unknown_request_id')
            if replaced is not None:
                require(replaced in allowed and replaced not in replacements, 'Unknown replacement repeated')
                old = allowed[replaced]
                require(all(start[k] == old[k] for k in
                            ('sample_id','arm','payload_sha256','seed','pages','image_sha256')),
                        'Replacement identity/payload differs')
                replacements[replaced] = rid
        if rid not in ends:
            continue
        end = ends[rid]
        require(end.get('outcome') == 'received' and end.get('status_code',500) < 500,
                'Unknown or failed shared-service outcome')
        for k, value in start.items():
            if k not in {'event','unix'}:
                require(end.get(k) == value, 'Request/response identity differs: '+k)
        for spec in (start['request'], end['response']):
            require(sha(spec['path']) == spec['sha256'], 'Physical wire bytes changed')
            with gzip.open(spec['path'],'rt') as handle:
                value = json.load(handle)
            require(digest(value) == spec['decoded_sha256'], 'Decoded wire differs')
        with gzip.open(start['request']['path'],'rt') as handle:
            require(digest(json.load(handle)) == start['payload_sha256'], 'Actual payload fingerprint differs')
    if require_replacements:
        require(set(replacements) == set(allowed), 'Both interrupted requests need their registered replacements')
        require(all(rid in ends for rid in replacements.values()), 'Replacement did not settle')
    return starts, ends


def physical_events(expected_ph=None, *, require_replacements=True):
    plan, ph = original.load_plan()
    require(expected_ph is None or expected_ph == ph, 'Expected scientific plan differs')
    context = load_recovery(plan, ph)
    return validate_events(rows(OUT/'generation_requests.jsonl'),context['receipt'],ph,
                           context['recovery_sha256'],require_replacements=require_replacements)
