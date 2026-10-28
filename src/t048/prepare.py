"""Freeze an explicitly disclosed technical continuation; no API or service IO.

Completed old results (including failures) are reused without score selection.
Exactly two interrupted samples require an offline exact-boundary receipt and
one declared replacement of their old unknown request. Original files remain
unchanged, and the original 9000/64/deadline bounds still include old physicals.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time

from src.t048.common import (ROOT, ART, OUT, ARMS, REFERENCE_ARMS, EXPECTED, COST_FIELDS,
    PUBLIC_REFERENCE_FIELDS, FINAL_EXTRACTION_FIELDS, digest, encoded, sha, rows,
    immutable, immutable_bytes, read_wire, process_identity, require_server_identity, usage_cost)
from src.t048.replay import ORIGINAL_ART, ORIGINAL_OUT, INTERRUPTED, old_journal_pairs, project_case

EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
DEADLINE = 1793310344
EXPECTED_COMPLETED = {'B_doclens': 54, 'D_docpilot': 78}
EXPECTED_OLD_REQUESTS = 2950


def require(value, message):
    if not value:
        raise ValueError(message)


def index_events(events):
    starts, ends = {}, {}
    for event in events:
        require(event['event'] in ('start', 'end'), 'Unknown original journal event')
        target = starts if event['event'] == 'start' else ends
        require(event['request_id'] not in target, 'Duplicate original physical event')
        target[event['request_id']] = event
    require(starts.keys() == ends.keys(), 'Original journal contains a request without its terminal receipt')
    return starts, ends


def cost_from_pairs(pairs):
    result = {key: [] if key == 'request_ids' else 0 for key in COST_FIELDS}
    for start, end in pairs:
        require(end['outcome'] in ('received', 'unknown'), 'Unclassified original physical outcome')
        body = read_wire(end['response']) if end['outcome'] == 'received' else None
        if body is not None:
            require(body.get('usage') == end.get('usage'), 'Original actual usage receipt differs')
        value = dict(calls=1, **usage_cost(body.get('usage') if body is not None else None),
            image_exposures=start['image_count'] * start['n'], model_http_seconds=end['seconds'],
            length_choices=sum(choice.get('finish_reason') == 'length' for choice in (body or {}).get('choices', [])),
            request_ids=[start['request_id']], requested_candidates=start['n'],
            generated_candidates=len((body or {}).get('choices', [])), image_blocks_sent=start['image_count'])
        for key in COST_FIELDS:
            result[key] += value[key]
    return result


def public_projection(result):
    projection = {key: deepcopy(result[key]) for key in PUBLIC_REFERENCE_FIELDS if key in result}
    if isinstance(projection.get('final_extraction'), dict):
        projection['final_extraction'] = {key: deepcopy(projection['final_extraction'][key])
            for key in FINAL_EXTRACTION_FIELDS if key in projection['final_extraction']}
    return projection


def public_pair(start, end):
    """Do not disclose old plan/full-input hashes or labels to generation."""
    allowed = ('request_id', 'sample_id', 'arm', 'split', 'stage', 'attempt', 'step', 'payload_sha256',
               'request', 'unix', 'n', 'image_count', 'images', 'temperature', 'top_p', 'max_tokens', 'enable_thinking', 'seed')
    first = {key: deepcopy(start[key]) for key in allowed if key in start}
    first['event'] = 'start'
    second = dict(first, event='end')
    for key in ('unix', 'seconds', 'status_code', 'response', 'usage', 'finish_reasons', 'choices_count', 'outcome', 'error_type'):
        if key in end:
            second[key] = deepcopy(end[key])
    return first, second


def read_state():
    old_plan_path, old_freeze_path = ORIGINAL_OUT / 'plan.json', ORIGINAL_OUT / 'freeze.json'
    plan, freeze = json.loads(old_plan_path.read_text()), json.loads(old_freeze_path.read_text())
    require(freeze['plan_sha256'] == sha(old_plan_path) and sha(plan['cases_path']) == plan['cases_sha256'], 'Original frozen cohort changed')
    cases = rows(plan['cases_path'])
    require(len(cases) == 166 and len({case['sample_id'] for case in cases}) == 166
            and dict(Counter(case['split'] for case in cases)) == EXPECTED, 'Original 6+160 cohort changed')
    events = rows(ORIGINAL_OUT / 'generation_requests.jsonl')
    starts, ends = index_events(events)
    require(len(starts) == EXPECTED_OLD_REQUESTS, 'Declared original 2950 physical requests changed')
    unknowns = {(start['arm'], start['sample_id']) for rid, start in starts.items() if ends[rid]['outcome'] == 'unknown'}
    require(unknowns == set(INTERRUPTED.items()), 'Original unknown requests differ from the two declared interruptions')
    completed = {}
    for arm in ARMS:
        values = rows(ORIGINAL_OUT / 'arms' / arm / 'results.jsonl')
        require(len(values) == EXPECTED_COMPLETED[arm] and len({value['sample_id'] for value in values}) == len(values), 'Original completed count drift')
        completed[arm] = {value['sample_id']: value for value in values}
        require(INTERRUPTED[arm] not in completed[arm], 'Interrupted case unexpectedly has a completed original result')
    return plan, freeze, cases, events, starts, ends, completed


def check():
    _, _, cases, _, starts, ends, completed = read_state()
    return dict(status='REFERENCES_READY_FOR_CPU_RECOVERY_REVIEW', model_api_calls=0, judge_api_calls=0,
        original_physical_requests=len(starts), original_unknown_physical_requests=sum(end['outcome'] == 'unknown' for end in ends.values()),
        completed_counts={arm: len(completed[arm]) for arm in ARMS}, original_cases=len(cases),
        no_new_plan_frozen=True)


def _write_rows(artifacts, name, path, values):
    immutable_bytes(path, b''.join(encoded(value) + b'\n' for value in values))
    artifacts[name] = dict(path=str(path), sha256=sha(path))


def prepare(server_receipt, boundary_receipts, namespace_spec):
    require(not (OUT / 'freeze.json').exists() and not (OUT / 'generation_requests.jsonl').exists(), 'T048 already frozen or started')
    original_plan, original_freeze, cases, events, starts, ends, completed = read_state()
    require(time.time() < DEADLINE and original_plan['deadline_unix'] == DEADLINE, 'Original unchanged scientific deadline reached')
    for path, expected in original_freeze['sources'].items():
        require(sha(path) == expected, 'Original frozen source changed: ' + path)
    require(sha(ROOT / 'evaluation/evaluate_responses.py') == EVALUATOR_SHA, 'Standing evaluator changed')
    resources = {}
    for category in ('resources', 'prepared_resources'):
        for path, expected in original_freeze[category].items():
            require(sha(path) == expected, 'Original frozen source resource changed: ' + path)
            resources[path] = expected
    # The original D prelaunch JSON gap remains disclosed. These byte hashes
    # bind the technical continuation prospectively; they do not repair T045.
    from src.t045.docpilot_adapter import DEFAULT_ASSETS, inspect_assets
    content_lists = {}
    for doc_id in sorted({case['input']['doc_id'] for case in cases}):
        directory = DEFAULT_ASSETS / Path(doc_id).stem
        inspect_assets(directory)
        for path in directory.glob('MinerU_Page*/*_content_list.json'):
            content_lists[str(path)] = sha(path)
    require(len(content_lists) == 3526, 'Expected all 3526 original D content JSON inputs')
    resources.update(content_lists)
    receipts = {}
    for arm, path in boundary_receipts.items():
        receipt = json.loads(Path(path).read_text())
        require(receipt.get('status') == 'EXACT_UNKNOWN_BOUNDARY_REACHED' and receipt.get('arm') == arm
                and receipt.get('sample_id') == INTERRUPTED[arm] and receipt.get('boundary_exact') is True
                and receipt.get('model_api_calls') == receipt.get('judge_api_calls') == 0,
                'Both interrupted samples need real exact-boundary CPU receipts')
        if arm == 'D_docpilot':
            require(receipt.get('namespace_child') is True and receipt.get('original_workspace_unchanged') is True,
                    'D exact-boundary receipt must include outside-child unchanged-host verification')
        require(receipt['original_journal_sha256'] == sha(ORIGINAL_OUT / 'generation_requests.jsonl'), 'Replay preflight old journal snapshot drift')
        receipts[arm] = dict(path=str(path), sha256=sha(path))
    require(set(receipts) == set(ARMS), 'Both exact-boundary receipts are required')
    namespace = json.loads(Path(namespace_spec).read_text())
    require(namespace.get('host_workspaces') == str(ORIGINAL_ART / 'docpilot_workspaces'), 'Unexpected D namespace mapping')
    server_receipt = Path(server_receipt)
    server = json.loads(server_receipt.read_text())
    old_server = json.loads((ORIGINAL_ART / 'server.json').read_text())
    require(server['pid'] != old_server['pid'] and server['command'] == old_server['command']
            and server['gpus'] == old_server['gpus'] and server.get('quantization') is None,
            'Replacement server must be explicitly new and otherwise match the original fixed backbone/configuration')
    command = (Path('/proc') / str(server['pid']) / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    require([part.decode() for part in command] == server['command'], 'Replacement actual model command differs')
    identity = dict(processes=[process_identity(pid) for pid in (server['pid'], server['engine_pid'])],
        model_config_sha256={str(path): sha(path) for path in Path(original_plan['model_path']).glob('*.json')},
        server_receipt_sha256=sha(server_receipt),
        note='Disclosed replacement service after infrastructure interruption; no claim that original process survived')
    require(identity['processes'][0]['ppid'] == server['supervisor_pid']
            and identity['processes'][1]['ppid'] == server['pid']
            and all(process['pgid'] == process['sid'] == server['pgid'] for process in identity['processes']),
            'Replacement server PPID/PGID/SID process tree differs from its explicit owner receipt')
    model_receipt_path = OUT / 'model_manifest_verification.json'
    require(sha(model_receipt_path) == server['model_verification_sha256'], 'Replacement model verification receipt changed')
    model_receipt = json.loads(model_receipt_path.read_text())
    require(model_receipt['status'] == 'PASS' and len(model_receipt['checks']) == 17, 'Historical 17-file model SHA verification required')
    for item in model_receipt['checks']:
        require(item['match'] is True and item['sha256'] == item['wanted_sha256']
                and Path(item['path']).stat().st_size == item['bytes'] == item['wanted_bytes']
                and sha(item['path']) == item['sha256'], 'Verified model file changed')
        resources[item['path']] = item['sha256']
    resources[str(model_receipt_path)] = sha(model_receipt_path)
    resources[str(server_receipt)] = sha(server_receipt)
    public_cases, public_refs, interrupted_pairs, truths, private_refs = [], [], [], [], []
    old_judgments = rows(ORIGINAL_OUT / 'judgments.jsonl')
    judgments = {(row['arm'], row['sample_id']): row for row in old_judgments}
    all_generations = {arm: {row['sample_id']: row for row in rows(ORIGINAL_OUT / 'arms' / arm / 'results.jsonl')}
                       for arm in (*ARMS, 'A_sd', 'C_hybrid', 'E_plain', 'F_context')}
    all_generations['C2_zero_bm25_fallback'] = {row['sample_id']: row for row in rows(ROOT / 'research/results/T046/results.jsonl')}
    c2_judgments = {row['sample_id']: row for row in rows(ROOT / 'research/results/T046/judgments.jsonl')}
    for case in cases:
        sid = case['sample_id']
        public = project_case(case)
        public.update(doc_id=public['input']['doc_id'], question=public['input']['question'],
            input_sha256=digest(public['input']), source_status={})
        source_refs = {}
        for arm in (*ARMS, *REFERENCE_ARMS):
            result = all_generations[arm].get(sid)
            if result is not None:
                judgment = c2_judgments.get(sid) if arm == 'C2_zero_bm25_fallback' else judgments.get((arm, sid))
                raw = None
                if judgment is not None and not judgment.get('execution_failure'):
                    raw = judgment.get('raw_judgment')
                    if raw is None and judgment.get('raw_result_path'):
                        raw = read_wire(dict(path=judgment['raw_result_path'], sha256=judgment['raw_result_sha256']))
                source_refs[arm] = dict(generation=deepcopy(result), judgment=deepcopy(judgment), raw_judgment=raw,
                    reference_provenance=dict(original_generation_sha256=digest(result),
                        original_judgment_sha256=digest(judgment) if judgment is not None else None))
        for arm in ARMS:
            result = completed[arm].get(sid)
            if result is not None:
                public['source_status'][arm] = 'reference_reuse'
                pairs = [(starts[rid], ends[rid]) for rid in result['request_ids']]
                require(all(end['outcome'] == 'received' for _, end in pairs), 'Completed result contains unknown physical inference')
                cost = cost_from_pairs(pairs)
                require(all(result.get(key) == cost[key] for key in COST_FIELDS if key in result), 'Completed result actual cost differs')
                projection = public_projection(result)
                public_refs.append(dict(sample_id=sid, split=case['split'], arm=arm,
                    generation=projection, projection_sha256=digest(projection), reference_cost=cost,
                    logical_request_ids=[start['request_id'] for start, end in pairs
                        if end.get('status_code') == 200 and end.get('choices_count') == start['n']]))
            elif sid == INTERRUPTED[arm]:
                public['source_status'][arm] = 'replay_unknown'
                pairs = old_journal_pairs(sid, arm, events)
                projected_pairs = [public_pair(start, end) for start, end in pairs]
                interrupted_pairs.append(dict(sample_id=sid, split=case['split'], arm=arm,
                    pairs=projected_pairs, reference_cost=cost_from_pairs(pairs),
                    unknown_request_id=pairs[-1][0]['request_id'],
                    unknown_payload_sha256=pairs[-1][0]['payload_sha256']))
            else:
                public['source_status'][arm] = 'new_generation'
        truth = {key: deepcopy(case[key]) for key in ('sample_id', 'split', 'group', 'pdf_sha256', 'input')}
        truths.append(truth)
        private_refs.append(dict(truth, references=source_refs))
        public_cases.append(public)
    # Reference summaries cannot change during snapshot; no score totals used.
    require(sha(ORIGINAL_OUT / 'generation_requests.jsonl') == json.loads(Path(next(iter(boundary_receipts.values()))).read_text())['original_journal_sha256'],
            'Original physical journal changed while preparing continuation')
    artifacts, private_artifacts = {}, {}
    _write_rows(artifacts, 'public_cases', ART / 'public_cases.jsonl', public_cases)
    _write_rows(artifacts, 'reference_public_generations', ART / 'reference/public_generations.jsonl', public_refs)
    _write_rows(artifacts, 'interrupted_replay', ART / 'reference/interrupted_replay.jsonl', interrupted_pairs)
    _write_rows(private_artifacts, 'truth_cases', ART / 'private/truth_cases.jsonl', truths)
    _write_rows(private_artifacts, 'reference_cases', ART / 'private/reference_cases.jsonl', private_refs)
    _write_rows(private_artifacts, 'original_judge_requests', ART / 'private/original_judge_requests.jsonl', rows(ORIGINAL_OUT / 'judge_requests.jsonl'))
    _write_rows(private_artifacts, 'original_generation_requests', ART / 'private/original_generation_requests.jsonl', events)
    for name, path in [('c2_generation_requests', ROOT / 'research/results/T046/generation_requests.jsonl'),
            ('c2_judge_requests', ROOT / 'research/results/T046/judge_requests.jsonl'),
            ('c2_reference_judge_requests', Path('/home/yzx/doct/artifacts/T046/reference/judge_requests.jsonl'))]:
        _write_rows(private_artifacts, name, ART / 'private/reference' / (name + '.jsonl'), rows(path))
    for name, path in [('original_cases', Path(original_plan['cases_path'])), ('original_plan', ORIGINAL_OUT / 'plan.json'),
            ('original_freeze', ORIGINAL_OUT / 'freeze.json'), ('replacement_server', server_receipt),
            ('namespace_spec', Path(namespace_spec)),
            ('c2_independent_final_audit', ROOT / 'research/results/T046/independent_final_audit.json')]:
        target = ART / 'private/reference' / (name + path.suffix)
        immutable_bytes(target, path.read_bytes())
        private_artifacts[name] = dict(path=str(target), sha256=sha(target))
    private_manifest = ART / 'private/judge_plan.json'
    immutable(private_manifest, dict(artifacts=private_artifacts))
    old_judge_events = rows(ORIGINAL_OUT / 'judge_requests.jsonl')
    old_judge_calls = sum(row['event'] == 'start' for row in old_judge_events)
    frozen_time = time.time()
    plan = dict(version=1, experiment='T048', arms=list(ARMS), reference_arms=list(REFERENCE_ARMS),
        design='Explicit technical continuation after infrastructure interruption; same frozen method control flow, no method or SOTA claim',
        formal_questions=160, interface_questions=6, primary_comparisons=['B_doclens minus A_sd', 'D_docpilot minus A_sd'],
        model=original_plan['model'], model_alias=original_plan['model_alias'], model_path=original_plan['model_path'],
        endpoint=original_plan['endpoint'], context_tokens=131072, max_output_tokens=16384, enable_thinking=False,
        sdk_max_retries=0, judge=original_plan['judge'], evaluator_sha256=EVALUATOR_SHA,
        frozen_unix=frozen_time, deadline_unix=DEADLINE, original_generation_physical_calls=len(starts),
        original_judge_physical_calls=old_judge_calls,
        limits=dict(generation_http=9000 - len(starts), generation_http_including_original=9000,
            per_case_generation_http_including_original=64, judge_http=400, judge_http_including_original=2200),
        max_generation_requests=9000 - len(starts), max_judge_requests=400, max_calls_per_sample=64,
        explicit_unknown_replacements={arm: INTERRUPTED[arm] for arm in ARMS},
        ordinary_generation_retries=0, reference_completed_counts=EXPECTED_COMPLETED,
        artifacts=artifacts, input_sha256_projection=['doc_id', 'question'], boundary_receipts=receipts,
        namespace_spec=dict(path=str(namespace_spec), sha256=sha(namespace_spec)),
        doclens=deepcopy(original_plan['doclens']), docpilot=deepcopy(original_plan.get('docpilot', {})),
        shared_server_identity=identity, original_D_prelaunch_JSON_gap_preserved=True,
        continuation_D_content_json_bound_prospectively=len(content_lists),
        original_unknown_outputs_never_filled_zero=True, automatic_full1091_or_training=False)
    protocol = ROOT / 'research/protocols/T048_operator_recovery.md'
    require(protocol.exists(), 'Reviewed T048 technical-continuation protocol required before freeze')
    source_paths = list((ROOT / 'src/t048').glob('*.py')) + [protocol, ROOT / 'evaluation/evaluate_responses.py', ROOT / 'scripts/t048_study.py']
    source_hashes = dict(original_freeze['sources'])
    source_hashes.update({str(path): sha(path) for path in source_paths if path.name not in ('analysis.py', 'test_analysis.py')})
    resources.update(identity['model_config_sha256'])
    # Explicit static whitelist: the shared service is already running, so
    # ART/logs, runtime copies, budgets, traces, and future response files must
    # never be swept into an immutable input manifest.
    resources.update({spec['path']: spec['sha256'] for spec in artifacts.values()})
    resources[str(namespace_spec)] = sha(namespace_spec)
    for spec in receipts.values():
        resources[spec['path']] = spec['sha256']
    for item in interrupted_pairs:
        for start, end in item['pairs']:
            resources[start['request']['path']] = start['request']['sha256']
            if end['outcome'] == 'received':
                resources[end['response']['path']] = end['response']['sha256']
    full_resources = dict(resources)
    full_resources.update({str(path): sha(path) for path in (ART / 'private').rglob('*') if path.is_file()})
    for ledger in (old_judge_events, rows(ROOT / 'research/results/T046/judge_requests.jsonl'),
                   rows('/home/yzx/doct/artifacts/T046/reference/judge_requests.jsonl')):
        for event in ledger:
            for key in ('request', 'response'):
                if key in event:
                    spec = event[key]
                    require(sha(spec['path']) == spec['sha256'], 'Original actual judge receipt changed')
                    full_resources[spec['path']] = spec['sha256']
    for item in private_refs:
        for reference in item['references'].values():
            generation, judgment = reference['generation'], reference.get('judgment')
            if generation.get('trace_path'):
                require(sha(generation['trace_path']) == generation['trace_sha256'], 'Original full generation trace changed')
                full_resources[generation['trace_path']] = generation['trace_sha256']
            if judgment is not None and judgment.get('raw_result_path'):
                require(sha(judgment['raw_result_path']) == judgment['raw_result_sha256'], 'Original raw judge result changed')
                full_resources[judgment['raw_result_path']] = judgment['raw_result_sha256']
    reporting_sources = {str(path): sha(path) for path in [ROOT / 'src/t048/analysis.py', ROOT / 'src/t048/test_analysis.py',
        ROOT / 'src/t045/analysis.py', ROOT / 'src/t045/common.py'] if path.exists()}
    require(all(sha(path) == expected for path, expected in source_hashes.items()), 'Source changed during CPU preparation')
    require_server_identity(plan)
    plan['frozen_unix'] = time.time()
    immutable(OUT / 'plan.json', plan)
    public_freeze = dict(plan_sha256=sha(OUT / 'plan.json'), sources=source_hashes, prepared_resources=resources,
        absent_paths=original_freeze.get('absent_paths', []), original_method_freeze_unchanged=True)
    immutable(OUT / 'public_freeze.json', public_freeze)
    immutable(OUT / 'freeze.json', dict(public_freeze, sources=dict(source_hashes, **reporting_sources),
        prepared_resources=full_resources, public_freeze_sha256=sha(OUT / 'public_freeze.json'),
        private_artifacts_manifest=dict(path=str(private_manifest), sha256=sha(private_manifest))))
    return dict(status='FROZEN', plan_sha256=sha(OUT / 'plan.json'), model_api_calls=0, judge_api_calls=0,
        original_physical_calls=len(starts), new_generation_cap=9000 - len(starts), deadline_unix=DEADLINE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--freeze', action='store_true')
    parser.add_argument('--server-receipt', type=Path)
    parser.add_argument('--boundary-b', type=Path)
    parser.add_argument('--boundary-d', type=Path)
    parser.add_argument('--namespace-spec', type=Path)
    args = parser.parse_args()
    if args.freeze:
        if not all((args.server_receipt, args.boundary_b, args.boundary_d, args.namespace_spec)):
            parser.error('--freeze requires server-receipt, both exact-boundary receipts and namespace-spec')
        result = prepare(args.server_receipt, dict(B_doclens=args.boundary_b, D_docpilot=args.boundary_d), args.namespace_spec)
    else:
        result = check()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
