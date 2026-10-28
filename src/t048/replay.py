"""Exact offline replay primitives for the explicit technical continuation.

No network client is present. A boundary exception is raised only after the
frozen adapter reconstructs the exact old unknown request and stage metadata.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import time
import uuid

from src.t048.common import ROOT, ART, OUT, ARMS, digest, encoded, rows, sha, read_wire, immutable

ORIGINAL_ART = Path('/home/yzx/doct/artifacts/T045')
ORIGINAL_OUT = ROOT / 'research/results/T045'
INTERRUPTED = {'B_doclens': 'mmlb-1086', 'D_docpilot': 'mmlb-0495'}


class ReplayMismatch(BaseException):
    pass


class BoundaryReached(BaseException):
    def __init__(self, value):
        self.value = value
        super().__init__('Exact original unknown request boundary reached without API dispatch')


def normalize_payload(payload, seed):
    """Byte-for-byte equivalent to the original T045 dispatch normalization."""
    value = deepcopy(payload)
    extra = value.pop('extra_body', {}) or {}
    value.update(extra)
    value.update(model='docmemo-model', max_tokens=16384, seed=seed, stream=False)
    value.pop('max_completion_tokens', None)
    value['chat_template_kwargs'] = {**value.get('chat_template_kwargs', {}), 'enable_thinking': False}
    if type(value.get('n', 1)) is not int or not 1 <= value.get('n', 1) <= 8:
        raise ReplayMismatch('Completion multiplicity differs from the original 1..8 contract')
    return value


def old_journal_pairs(sample_id, arm, events):
    selected = [event for event in events if event['sample_id'] == sample_id and event['arm'] == arm]
    starts, ends = {}, {}
    for event in selected:
        target = starts if event['event'] == 'start' else ends
        if event['request_id'] in target:
            raise ReplayMismatch('Duplicate original physical event')
        target[event['request_id']] = event
    if starts.keys() != ends.keys():
        raise ReplayMismatch('Original physical journal has a missing terminal receipt')
    ordered = sorted(starts.values(), key=lambda event: event['step'])
    if [event['step'] for event in ordered] != list(range(1, len(ordered) + 1)):
        raise ReplayMismatch('Original logical call steps are not contiguous')
    pairs = [(start, ends[start['request_id']]) for start in ordered]
    unknown = [index for index, (_, end) in enumerate(pairs) if end['outcome'] != 'received']
    if unknown != [len(pairs) - 1]:
        raise ReplayMismatch('Only the explicitly interrupted last request may be unknown')
    for start, end in pairs:
        if any(end.get(key) != value for key, value in start.items() if key not in ('event', 'unix')):
            raise ReplayMismatch('Original physical end changed its request identity')
        payload = read_wire(start['request'])
        if digest(payload) != start['payload_sha256']:
            raise ReplayMismatch('Original actual request hash differs')
        if end['outcome'] == 'received':
            body = read_wire(end['response'])
            if end.get('status_code') != 200 or len(body.get('choices', [])) != payload.get('n', 1):
                raise ReplayMismatch('Replay prefix must consist of settled actual HTTP200 completions')
    return pairs


def project_case(case):
    return {**{key: deepcopy(case[key]) for key in ('sample_id', 'dataset_index', 'pdf_path', 'pdf_sha256', 'seed')},
        'split': case['split'], 'input': {key: case['input'][key] for key in ('doc_id', 'question')},
        'candidate_pages': list(case['candidate_pages']), 'summary_path': case['summary_path']}


class ReplayRecorder:
    def __init__(self, case, arm, pairs):
        self.case, self.arm, self.pairs = case, arm, pairs
        self.step, self.replayed = 0, []

    def compare(self, payload, stage, attempt):
        value = normalize_payload(payload, self.case['seed'])
        self.step += 1
        if self.step > len(self.pairs):
            raise ReplayMismatch('Frozen adapter advanced beyond the original unknown boundary')
        start, end = self.pairs[self.step - 1]
        old = read_wire(start['request'])
        if (str(stage) != start['stage'] or attempt != start['attempt'] or self.step != start['step']
                or digest(value) != start['payload_sha256'] or encoded(value) != encoded(old)):
            detail = dict(arm=self.arm, sample_id=self.case['sample_id'], step=self.step,
                expected_stage=start['stage'], actual_stage=str(stage), expected_attempt=start['attempt'],
                actual_attempt=attempt, expected_payload_sha256=start['payload_sha256'], actual_payload_sha256=digest(value),
                original_request_id=start['request_id'], model_api_calls=0)
            # Metadata is sufficient to reproduce the discrepancy. Never print
            # complete prompts, images, or benchmark truth into an error log.
            raise ReplayMismatch(json.dumps(detail, sort_keys=True))
        return value, start, end

    async def complete(self, payload, stage='generation', attempt=1):
        _, start, end = self.compare(payload, stage, attempt)
        if end['outcome'] != 'received':
            raise BoundaryReached(dict(arm=self.arm, sample_id=self.case['sample_id'],
                step=self.step, stage=start['stage'], attempt=start['attempt'],
                payload_sha256=start['payload_sha256'], original_unknown_request_id=start['request_id'],
                prefix_received_responses_replayed=len(self.replayed), model_api_calls=0,
                judge_api_calls=0, boundary_exact=True))
        self.replayed.append(start['request_id'])
        return read_wire(end['response'])


def snapshot_tree(path):
    path = Path(path)
    return {str(item.relative_to(path)): sha(item) for item in path.rglob('*') if item.is_file()}


async def run_adapter(case, arm, plan, recorder, workspace=None):
    if arm == 'B_doclens':
        from src.t045.doclens_adapter import run
        return await run(project_case(case), dict(plan, seed=case['seed']), recorder)
    if arm == 'D_docpilot':
        from src.t045.docpilot_adapter import run
        if workspace is None:
            raise ReplayMismatch('DocPilot requires a separate explicit continuation workspace')
        return await run(project_case(case), dict(plan, seed=case['seed'], artifact_dir=str(ART),
            workspace_dir=str(workspace)), recorder)
    raise ReplayMismatch('Unknown continuation arm')


async def preflight(arm, *, namespace_child=False, namespace_spec=None):
    """Run the real frozen adapter with only original responses, never an API."""
    original_plan_path = ORIGINAL_OUT / 'plan.json'
    plan = json.loads(original_plan_path.read_text())
    freeze = json.loads((ORIGINAL_OUT / 'freeze.json').read_text())
    if freeze['plan_sha256'] != sha(original_plan_path):
        raise ReplayMismatch('Original T045 plan changed')
    for path, expected in freeze['sources'].items():
        if sha(path) != expected:
            raise ReplayMismatch('Original frozen source changed: ' + path)
    if sha(plan['cases_path']) != plan['cases_sha256']:
        raise ReplayMismatch('Original cohort changed')
    cases = rows(plan['cases_path'])
    case = next(case for case in cases if case['sample_id'] == INTERRUPTED[arm])
    pairs = old_journal_pairs(case['sample_id'], arm, rows(ORIGINAL_OUT / 'generation_requests.jsonl'))
    recorder = ReplayRecorder(case, arm, pairs)
    workspace, before, original_workspace = None, None, None
    location = ART / 'preflight' / arm / uuid.uuid4().hex
    location.mkdir(parents=True)
    if arm == 'D_docpilot':
        logical = ORIGINAL_ART / 'docpilot_workspaces' / case['sample_id']
        if namespace_child:
            if not namespace_spec:
                raise ReplayMismatch('Namespace child requires an explicit prebound IO mapping receipt')
            spec = json.loads(Path(namespace_spec).read_text())
            if not spec.get('host_workspaces') == str(ORIGINAL_ART / 'docpilot_workspaces'):
                raise ReplayMismatch('Namespace IO mapping does not bind the original logical workspace')
            workspace = logical
        else:
            original_workspace = logical
            before = snapshot_tree(original_workspace)
            workspace = location / 'docpilot_workspaces' / case['sample_id']
            shutil.copytree(original_workspace, workspace)
            # The author's relative JPEG cache also stays inside T048. No upstream
            # source or original workspace is edited or monkeypatched.
            runtime = location / 'runtime'
            runtime.mkdir()
            os.chdir(runtime)
    begun = time.time()
    try:
        await run_adapter(case, arm, plan, recorder, workspace)
        result = dict(status='FAILED', reason='Adapter returned before original unknown boundary', model_api_calls=0)
    except BoundaryReached as exc:
        result = dict(status='EXACT_UNKNOWN_BOUNDARY_REACHED', **exc.value)
    except ReplayMismatch as exc:
        result = dict(status='PAYLOAD_OR_CONTROL_FLOW_MISMATCH', reason=str(exc),
            arm=arm, sample_id=case['sample_id'], prefix_received_responses_replayed=len(recorder.replayed),
            stopped_before_request=True, model_api_calls=0, judge_api_calls=0)
    finally:
        if original_workspace is not None and snapshot_tree(original_workspace) != before:
            raise ReplayMismatch('Original workspace changed during isolated T048 CPU replay')
    result.update(elapsed_seconds=time.time() - begun, workspace=str(workspace) if workspace else None,
        original_workspace_unchanged=True if not namespace_child else None,
        host_workspace_verification='parent namespace launcher must verify outside child' if namespace_child else 'CPU before/after SHA inventory',
        namespace_child=namespace_child, namespace_spec=str(namespace_spec) if namespace_spec else None,
        original_plan_sha256=sha(original_plan_path),
        original_journal_sha256=sha(ORIGINAL_OUT / 'generation_requests.jsonl'), immutable_freeze_created=False,
        preflight_location=str(location))
    immutable(location / 'receipt.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--namespace-child', action='store_true')
    parser.add_argument('--namespace-spec', type=Path)
    args = parser.parse_args()
    result = asyncio.run(preflight(args.arm, namespace_child=args.namespace_child, namespace_spec=args.namespace_spec))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['status'] == 'EXACT_UNKNOWN_BOUNDARY_REACHED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
