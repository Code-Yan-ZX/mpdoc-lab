"""Verify archived attempts and expose their costs, never their QA accuracy."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    need(not data or data.endswith(b'\n'), f'Incomplete archived JSONL: {path}')
    return [json.loads(s) for s in data.decode().splitlines() if s.strip()]


def add_usage(values):
    total = dict.fromkeys(KEYS, 0)
    for value in values:
        need(isinstance(value, dict) and all(type(value.get(k)) is int and value[k] >= 0 for k in KEYS), 'Archived returned response is missing usage')
        need(value['total_tokens'] == value['prompt_tokens'] + value['completion_tokens'], 'Archived usage sum differs')
        for key in KEYS:
            total[key] += value[key]
    return total


def read_wire(spec):
    need(sha(spec['path']) == spec['stored_sha256'], f'Archived stored wire changed: {spec["path"]}')
    body = gzip.decompress(Path(spec['path']).read_bytes())
    need(hashlib.sha256(body).hexdigest() == spec['sha256'], 'Archived wire content changed')
    return body


def verify_prior_attempts(directory, *, required=False):
    path = Path(directory) / 'prior_attempts.json'
    if not path.exists():
        need(not required, 'prior_attempts.json is required for the repaired attempt')
        return dict(path=str(path), sha256=None, total_generation_cap=448, attempts=[],
                    physical_qa_starts=0, physical_qa_returns=0, unknown_usage_requests=0,
                    qa_usage_known_sums=dict.fromkeys(KEYS, 0), service_occupied_seconds=0.)
    declared = load(path)
    need(declared.get('experiment') == 'T032' and declared.get('total_generation_cap') == 448, 'Prior attempt study/cap differs')
    verified, ids = [], set()
    for item in declared['attempts']:
        need(item['id'] not in ids, 'Duplicate prior attempt identity')
        ids.add(item['id'])
        archive = Path(item['archive_path'])
        need(sha(archive / 'plan.json') == item['plan_sha256'], 'Archived plan hash differs')
        starts, ends = {}, {}
        ledger = archive / 'requests.jsonl'
        for event in rows(ledger):
            need(event['plan_sha256'] == item['plan_sha256'], 'Archived request plan identity differs')
            target = starts if event['event'] == 'start' else ends if event['event'] == 'end' else None
            need(target is not None and event['request_id'] not in target, 'Duplicate/invalid archived physical event')
            target[event['request_id']] = event
        need(ends.keys() <= starts.keys(), 'Archived completion has no start')
        returned = {rid: event for rid, event in ends.items() if event['outcome'] == 'response_received'}
        unknown = sorted(starts.keys() - returned.keys())
        usages = []
        for rid, event in returned.items():
            need(event['request_sha256'] == starts[rid]['request_sha256'], 'Archived request/completion binding differs')
            request = read_wire(event['request_wire'])
            need(hashlib.sha256(request).hexdigest() == event['request_sha256'], 'Archived physical request hash differs')
            raw = json.loads(read_wire(event['response_wire']))
            usages.append(raw.get('usage'))
        known_usage = add_usage(usages)
        logical = sum(len(rows(archive / 'arms' / arm / 'results.jsonl')) for arm in ('A', 'I', 'G', 'J'))
        need(len(starts) == item['physical_qa_starts'] and len(returned) == item['physical_qa_returns'], 'Archived physical call declaration differs')
        need(len(unknown) == item['interrupted_or_unknown_requests'] and logical == item['logical_results'], 'Archived interrupted/logical declaration differs')
        need(known_usage == item['qa_usage_known_sums'], 'Archived known usage declaration differs')
        service = item['service']
        need(load(archive / 'server.json') == service, 'Archived service record differs')
        need(service.get('state') == 'released' and service['stopped_unix'] >= service['launched_unix'], 'Prior service is not a settled interval')
        need(math.isclose(service['occupied_seconds'], service['stopped_unix'] - service['launched_unix'], abs_tol=1e-6), 'Prior service duration differs')
        snapshot_path = Path(item['source_snapshot_path'])
        snapshot = load(snapshot_path)
        for original, entry in snapshot.items():
            need(sha(entry['archive_path']) == entry['sha256'], f'Archived source snapshot changed: {original}')
        for name in ('freeze.json', 'grading_freeze.json'):
            freeze = load(archive / name)
            need(freeze['plan_sha256'] == item['plan_sha256'], 'Archived freeze plan binding differs')
            for original, expected in freeze['sources'].items():
                need(original in snapshot and snapshot[original]['sha256'] == expected, 'Archived frozen source mapping differs')
        need(not rows(archive / 'judgments.jsonl') and not rows(archive / 'judge_requests.jsonl'), 'Aborted attempt unexpectedly contains correctness judgments')
        verified.append(dict(id=item['id'], archive_path=str(archive), plan_sha256=item['plan_sha256'],
                             ledger_path=str(ledger), ledger_sha256=sha(ledger), source_snapshot_sha256=sha(snapshot_path),
                             physical_qa_starts=len(starts), physical_qa_returns=len(returned), logical_results=logical,
                             unknown_usage_requests=len(unknown), unknown_request_ids=unknown,
                             qa_usage_known_sums=known_usage, returned_seconds=sum(r['seconds'] for r in returned.values()),
                             service=service, accuracy_contribution=0, calibration_counted_again=False))
    return dict(path=str(path), sha256=sha(path), total_generation_cap=declared['total_generation_cap'], attempts=verified,
                physical_qa_starts=sum(a['physical_qa_starts'] for a in verified),
                physical_qa_returns=sum(a['physical_qa_returns'] for a in verified),
                unknown_usage_requests=sum(a['unknown_usage_requests'] for a in verified),
                qa_usage_known_sums=add_usage([a['qa_usage_known_sums'] for a in verified]),
                service_occupied_seconds=sum(a['service']['occupied_seconds'] for a in verified),
                cost_scope='Archived QA only; shared calibration is counted once in the current study; no archived accuracy enters the new denominator.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path(__file__).resolve().parents[2] / 'research/results/T032')
    a = p.parse_args()
    print(json.dumps(verify_prior_attempts(a.directory, required=True), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
