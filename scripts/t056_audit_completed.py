"""Independent CPU-only T056 input audit and completed-wire evaluator replay.

No client is created. In complete mode the unchanged standing process_item is
replayed against recorded judge responses; all socket connections are blocked.
Prelaunch mode reads public source material and hashes private files, but does
not parse private answers. Neither mode changes frozen inputs or runtime code.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t053 import judge as standing
from src.t053.common import digest, rows, save, sha
from src.t056 import runtime

ART = Path('/home/yzx/doct/artifacts/T056')
OUT = ROOT / 'research/results/T056'
PREFIX = 'Source-local atomic words and numbers, with original PDF-point coordinates. '
RELATIONS = {'row_header_of', 'column_header_of', 'legend_of', 'scope_of'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_nodes_edges(sid, packet, annotation, review):
    """Reconstruct provenance independently of t056_build.source_graph."""
    if annotation['status'] == 'unknown' or review['status'] == 'reject':
        return [], []
    pages = {p['page']: p for p in packet['pages']}
    nodes, edges = {}, {}
    for number, obj in enumerate(annotation['objects']):
        page = pages[obj['page']]
        x0, y0, x1, y1 = obj['bbox']
        require(0 <= x0 < x1 <= page['width'] and 0 <= y0 < y1 <= page['height'], 'Object bounds')
        selected = {w['id']: w for w in page['words']
                    if x0 <= (w['bbox'][0]+w['bbox'][2])/2 <= x1
                    and y0 <= (w['bbox'][1]+w['bbox'][3])/2 <= y1}
        for word in obj.get('manual_nodes', []):
            require(word['id'] not in selected, 'Duplicate native/manual source ID')
            a, b, c, d = word['bbox']
            require(0 <= a < c <= page['width'] and 0 <= b < d <= page['height'], 'Manual node bounds')
            require(x0 <= (a+c)/2 <= x1 and y0 <= (b+d)/2 <= y1, 'Manual node outside object')
            selected[word['id']] = word
        mapping = {wid: digest(['T056-node', sid, number, wid])[:14] for wid in selected}
        for wid, word in selected.items():
            opaque = mapping[wid]
            require(opaque not in nodes, 'Opaque node collision')
            nodes[opaque] = dict(id=opaque, text=word['text'], bbox=word['bbox'], page=obj['page'], object=number)
        for edge in obj['edges']:
            require(set(edge) == {'relation', 'labels', 'values'} and edge['relation'] in RELATIONS, 'Source edge schema')
            require(edge['labels'] and edge['values'], 'Empty source edge')
            require(not set(edge['labels']) & set(edge['values']), 'Self source edge')
            require(set(edge['labels']+edge['values']) <= set(selected), 'Source edge outside object')
            mapped = dict(relation=edge['relation'], labels=[mapping[i] for i in edge['labels']],
                          values=[mapping[i] for i in edge['values']])
            edges[digest(mapped)] = mapped
    require(nodes and edges, 'Certified graph is empty')
    compact = {old: 'n'+format(i, '03x') for i, old in enumerate(sorted(nodes))}
    result = [dict(nodes[k], id=compact[k]) for k in sorted(nodes)]
    relations = [dict(relation=edges[k]['relation'], labels=[compact[x] for x in edges[k]['labels']],
                      values=[compact[x] for x in edges[k]['values']]) for k in sorted(edges)]
    return result, relations


def graph_and_base(text):
    if PREFIX not in text:
        return None, text
    require(text.count(PREFIX) == 1, 'Multiple graph supplements')
    start = text.index(PREFIX)
    json_start = text.index('\n{"node_columns":', start) + 1
    graph, length = json.JSONDecoder().raw_decode(text[json_start:])
    finish = json_start + length
    require(text[finish:finish+1] == '\n', 'Graph supplement terminator')
    require(set(graph) == {'node_columns', 'nodes', 'relation_columns', 'relations'}, 'Graph payload fields')
    require(graph['node_columns'] == ['id', 'physical_page', 'object', 'bbox_pdf_points', 'text'], 'Node columns differ')
    require(graph['relation_columns'] == ['relation', 'labels', 'values'], 'Relation columns differ')
    require(all(len(n) == 5 for n in graph['nodes']) and all(len(e) == 3 for e in graph['relations']), 'Array width differs')
    decoded = dict(nodes=[dict(id=n[0], page=n[1], object=n[2], bbox=n[3], text=n[4]) for n in graph['nodes']],
                   relations=[dict(relation=e[0], labels=e[1], values=e[2]) for e in graph['relations']])
    return decoded, text[:start] + text[finish+1:]


def audit_selection(cases, out):
    from src.t034.data import METRIC_RE, CONDITION_RE
    selection = json.loads((out/'selection.json').read_text())
    require(sha(selection['public_population']) == selection['public_population_sha256'], 'Public population changed')
    population = rows(selection['public_population'])
    index = {c['sample_id']: c for c in population}
    smoke = ['mmlb-0351', 'mmlb-0547']
    excluded = {index[s]['pdf_sha256'] for s in smoke}
    eligible = [c for c in population if not c['known_pdf_identity_anomaly']
                and not c['known_anomaly_pdf_sha'] and c['pdf_sha256'] not in excluded
                and METRIC_RE.search(c['input']['question'])
                and len(CONDITION_RE.findall(c['input']['question'])) >= 2]
    # Selection script uses standard JSON separators, unlike request digests.
    def order(c):
        raw = json.dumps(['T056-20261108-v1', c['sample_id']], ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()
    chosen, seen = list(smoke), set(excluded)
    for case in sorted(eligible, key=order):
        if case['pdf_sha256'] not in seen:
            seen.add(case['pdf_sha256']); chosen.append(case['sample_id'])
        if len(chosen) == 26:
            break
    require(list(cases) == chosen, 'Fixed public SHA cohort/order differs')
    require(len(eligible) == selection['eligible_questions'], 'Eligibility count differs')
    require(len({c['pdf_sha256'] for c in eligible}) == selection['eligible_pdfs'], 'Eligible PDF count differs')
    require(sorted(excluded) == selection['excluded_smoke_pdfs'], 'Smoke PDF exclusion differs')
    require(selection['selection_used_answers_or_old_scores'] is False, 'Selection disclosure differs')
    require(selection['historically_exposed_benchmark'] is True, 'Historical exposure disclosure missing')
    for record, sid in zip(selection['cases'], chosen):
        case = cases[sid]
        require(record['sample_id'] == sid and record['split'] == case['split'], 'Selection identity/split')
        require(record['pdf_sha256'] == case['pdf_sha256'] and record['pages'] == case['pages'], 'Selected input changed')
        require(record['packet_sha256'] == sha(case['packet']), 'Packet differs from initial selection')
        require(case['input'] == index[sid]['input'], 'Selected question changed')
    return selection


def audit_inputs(plan_path, art):
    plan, ph, out = runtime.load_plan(plan_path)
    cases, requests = runtime.load_requests(plan)
    from scripts.t056_build import geometric_edges  # Already SHA-verified frozen implementation.
    require(plan['arms'] == ['A', 'B', 'G', 'C'], 'Frozen four arms differ')
    require(len(cases) == 26 and len(requests) == 104, 'Fixed logical denominator differs')
    require(Counter(c['split'] for c in cases.values()) == {'smoke': 2, 'formal': 24}, 'Split denominator differs')
    require(len({c['pdf_sha256'] for c in cases.values()}) == 26, 'PDF overlap')
    require(str(ROOT/'src/t034/data.py') in plan['manifest'], 'Eligibility regex dependency missing from manifest')
    selection = audit_selection(cases, out)
    freeze = json.loads((out/'freeze.json').read_text())
    require(freeze['plan_sha256'] == ph and freeze['no_generation_dispatched'] is True, 'Freeze receipt differs')
    require(selection['unix'] <= plan['created_unix'] <= freeze['unix'], 'Selection/plan/freeze chronology')
    inventory = json.loads((out/'input_inventory.json').read_text())
    imap = {i['sample_id']: i for i in inventory['cases']}
    require(set(imap) == set(cases), 'Inventory cohort differs')
    by_key = {(r['sample_id'], r['arm']): r for r in requests}
    source_status, manual_total = Counter(), 0
    for sid, case in cases.items():
        packet = json.loads(Path(case['packet']).read_text())
        annotation_path, review_path = art/'annotations'/f'{sid}.json', art/'source_reviews'/f'{sid}.json'
        annotation, review = json.loads(annotation_path.read_text()), json.loads(review_path.read_text())
        require(review['annotation_sha256'] == sha(annotation_path), 'Independent review is stale')
        require(annotation['sample_id'] == review['sample_id'] == packet['sample_id'] == sid, 'Source identity')
        require(review['status'] in ('approved', 'reject'), 'Review status')
        require(annotation['status'] in ('certified', 'unknown'), 'Annotation status')
        for record in (annotation, review):
            if record.get('finished_unix') is not None:
                require(record['finished_unix'] <= freeze['unix'], 'Source annotation/review after freeze')
        nodes, edges = source_nodes_edges(sid, packet, annotation, review)
        manual_total += sum(len(o.get('manual_nodes', [])) for o in annotation.get('objects', [])) if nodes else 0
        status = 'certified' if nodes else 'unknown'
        source_status[status] += 1
        require(imap[sid]['source']['status'] == status, 'Source status differs')
        require(packet['question'] == case['input']['question'] and packet['pdf_sha256'] == case['pdf_sha256'], 'Packet question/PDF')
        hashes = [sha(p['image']) for p in packet['pages']]
        require(hashes == [p['image_sha256'] for p in packet['pages']], 'Original source PNG changed')
        original = by_key[sid, 'A']; base = original['payload']['messages'][0]['content'][0]['text']
        require(graph_and_base(base)[0] is None, 'Baseline unexpectedly contains graph')
        for arm in plan['arms']:
            request = by_key[sid, arm]; payload, info = request['payload'], request['info']
            graph, normalized = graph_and_base(payload['messages'][0]['content'][0]['text'])
            require(normalized == base, 'Arm modifies text beyond graph supplement')
            require(payload['seed'] == case['seed'], 'Case seed differs')
            require(payload['messages'][0]['content'][1:] == original['payload']['messages'][0]['content'][1:], 'Arm image content/order differs')
            require(info['image_sha256'] == hashes and info['pages'] == case['pages'], 'Arm page/image hashes differ')
            require(imap[sid]['payload_sha256'][arm] == digest(payload), 'Inventory payload SHA differs')
            if arm == 'A' or not nodes:
                require(graph is None, 'Empty/baseline graph differs')
            else:
                require(graph['nodes'] == nodes and info['node_payload_sha256'] == digest(nodes), 'B/G/C node provenance differs')
                if arm == 'B': require(graph['relations'] == [], 'Node-only arm has relations')
                if arm == 'C': require(graph['relations'] == edges, 'Certified source edges differ')
                if arm == 'G': require(graph['relations'] == geometric_edges(nodes), 'Frozen geometric baseline differs')
                ids = {n['id'] for n in nodes}
                for edge in graph['relations']:
                    require(edge['relation'] in RELATIONS and set(edge['labels']+edge['values']) <= ids, 'Foreign graph endpoint')
            require(info['nodes'] == (len(nodes) if arm != 'A' else 0), 'Node count differs')
    require(inventory['logical_requests'] == len(requests), 'Inventory logical count')
    require(inventory['physical_payloads'] == len({digest(r['payload']) for r in requests}), 'Inventory physical count')
    require(manual_total == inventory['annotation_manual_nodes'], 'Manual-node inventory count')
    report = dict(status='PASS', plan_sha256=ph, logical_requests=len(requests), public_cases=len(cases),
        fixed_public_sha_cohort_replayed=True, source_node_edge_provenance_replayed=True,
        source_png_hashes_verified=True, identical_B_G_C_nodes=True, identical_base_text_images_and_settings=True,
        independent_source_review_hashes_verified=True, source_status=dict(source_status), manual_nodes=manual_total,
        historical_benchmark_exposure=True, new_model_calls=0, private_answers_parsed=False,
        limitation='Public SHA replay and source-code inspection establish the recorded selection procedure; they do not establish a historically unseen benchmark or automatically verify semantic source annotations.')
    return plan, ph, out, cases, requests, freeze, report


def audit_service_attempts(plan, ph, out, art, generation_starts, judge_starts):
    """Verify the recorded service identity and count every explicit startup."""
    from dataclasses import asdict
    from src.t053 import runtime as owned
    released_path = art/'server_released.json'
    released = json.loads(released_path.read_text())
    ready_path = art/'server_ready.json'
    ready = json.loads(ready_path.read_text())
    workflow = json.loads((out/'workflow_started.json').read_text())
    require(released.get('launched') is True and released.get('ended_unix') is not None
            and released.get('elapsed_seconds', -1) >= 0, 'Final service release receipt absent')
    expected = asdict(owned.ServiceConfig(gpu=plan['service']['gpu'], port=plan['service']['port'],
        memory=plan['service']['memory'], deadline_unix=plan['service_deadline_unix']))
    seal_path = out/'startup_io_recovery_seal.json'
    archived_root = art/'service_attempts'
    archived = sorted(p.name for p in archived_root.iterdir() if p.is_dir()) if archived_root.exists() else []
    attempts = []
    if seal_path.exists():
        seal = json.loads(seal_path.read_text())
        old_dir = archived_root/'1'; old_path = old_dir/'server_released.json'
        old = json.loads(old_path.read_text())
        require(archived == ['1'], 'Unexpected additional service attempts')
        require(seal['plan_sha256'] == ph and seal['scientific_requests_before_recovery'] == 0,
                'Recovery changed scientific plan or followed scientific requests')
        require(seal['source_sha256'] == sha(ROOT/'scripts/t056_serve_prefetch.py'), 'Recovery launcher source changed')
        require(seal['previous_release_sha256'] == sha(old_path), 'Archived first release changed')
        require(seal['checkpoint_loading'] == 'prefetch' and seal['startup_seconds'] == 3600,
                'Recovery exceeds registered I/O-only change')
        require(old['config'] == expected and old['command'] == owned.command(owned.ServiceConfig(**expected)),
                'First attempt scientific settings differ')
        require(old.get('launched') is True and old['elapsed_seconds'] >= 0, 'First attempt cost missing')
        require(old['started_unix'] < old['ended_unix'] <= seal['unix'] <= released['started_unix'],
                'Service recovery chronology differs')
        require(not (old_dir/'server_ready.json').exists(), 'First attempt unexpectedly reached readiness')
        for journal in old_dir.rglob('*requests.jsonl'):
            require(not rows(journal), 'Archived first attempt dispatched scientific requests')
        expected['startup_seconds'] = 3600
        require(released['config'] == expected, 'Second attempt changes scientific service configuration')
        require(released['command'] == owned.command(owned.ServiceConfig(**expected))
                + ['--safetensors-load-strategy', 'prefetch'], 'Unexpected second-service CLI change')
        old_verification_path = old_dir/'model_verification.json'
        old_verification = json.loads(old_verification_path.read_text())
        require(old['model_verification_sha256'] == sha(old_verification_path), 'First model verification changed')
        attempts.append(dict(attempt=1, release_path=str(old_path), release_sha256=sha(old_path),
                             elapsed_seconds=old['elapsed_seconds'], scientific_requests=0,
                             release_reason=old.get('release_reason')))
    else:
        require(not archived, 'Archived attempts lack explicit recovery seal')
        require(released['config'] == expected and released['command'] == owned.command(owned.ServiceConfig(**expected)),
                'Unregistered service configuration/command change')
        old_verification = None
    for field in ('config', 'command', 'pid', 'pgid', 'proc_start_ticks', 'model_verification_sha256'):
        require(ready[field] == released[field], 'Ready/released service identity differs: '+field)
    require(ready['health_status'] == 200 and ready['ready_checked_unix'] >= released['started_unix'], 'Service readiness receipt')
    expected_identity = dict(pid=ready['pid'], proc_start_ticks=ready['proc_start_ticks'], service_ready_sha256=sha(ready_path))
    require(workflow['plan_sha256'] == ph and workflow['service_identity'] == expected_identity,
            'Workflow bound to another actual service')
    require(workflow['unix'] >= ready['ready_checked_unix'], 'Workflow precedes actual service readiness')
    require(released.get('gpus') == [plan['service']['gpu']] and released.get('quantization') is None
            and released.get('gpu_memory_utilization') == plan['service']['memory'], 'GPU/precision metadata differs')
    for start in list(generation_starts.values()) + list(judge_starts.values()):
        require(start['unix'] >= ready['ready_checked_unix'], 'Scientific request predates final service readiness')
        if seal_path.exists(): require(start['unix'] > seal['unix'], 'Scientific request predates recovery')
    verification_path = art/'model_verification.json'
    verification = json.loads(verification_path.read_text())
    require(released['model_verification_sha256'] == sha(verification_path), 'Final model verification changed')
    require(verification['status'] == 'PASS' and len(verification['checks']) == 17,
            'Expected original 17-file model identity verification')
    require(verification['manifest_sha256'] == sha(verification['manifest']), 'Model checksum manifest changed')
    if old_verification is not None:
        require(old_verification['status'] == 'PASS' and old_verification['manifest_sha256'] == verification['manifest_sha256']
                and old_verification['checks'] == verification['checks'], 'Recovery changed model file identities')
    attempts.append(dict(attempt=len(attempts)+1, release_path=str(released_path), release_sha256=sha(released_path),
                         elapsed_seconds=released['elapsed_seconds'], scientific_requests=len(generation_starts),
                         release_reason=released.get('release_reason')))
    total = sum(a['elapsed_seconds'] for a in attempts)
    aggregate_path = out/'service_attempts_cost.json'
    if aggregate_path.exists():
        aggregate = json.loads(aggregate_path.read_text())
        require(aggregate['plan_sha256'] == ph and len(aggregate['attempts']) == len(attempts), 'Aggregate service attempt count')
        require(abs(aggregate['total_service_seconds'] - total) < 1e-6, 'Aggregate omits or changes service cost')
        for actual, expected_attempt in zip(aggregate['attempts'], attempts):
            for field in ('attempt', 'release_path', 'release_sha256', 'elapsed_seconds'):
                require(actual[field] == expected_attempt[field], 'Aggregate service attempt receipt differs: '+field)
    return dict(service_released=True, service_release_reason=released.get('release_reason'),
                service_seconds=total, final_service_seconds=released['elapsed_seconds'], service_attempts=attempts,
                actual_service_identity_verified=True, original_model_verification_receipts_matched=True,
                io_only_recovery_verified=seal_path.exists(), aggregate_service_receipt_checked=aggregate_path.exists(),
                first_attempt_zero_scientific_requests_verified=seal_path.exists())


def audit_usage(receipts):
    """Account for every reported usage leaf without converting nulls to zero."""
    totals, fields = Counter(), {}
    unknown = incomplete = 0
    canonical = []
    core = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    for request_id, usage, unknown_flag in receipts:
        require(unknown_flag is (not isinstance(usage, dict)), 'Usage availability flag differs from response')
        canonical.append([request_id, usage, unknown_flag])
        if not isinstance(usage, dict):
            unknown += 1; incomplete += 1
            continue
        if not all(type(usage.get(k)) is int for k in core):
            incomplete += 1
        else:
            require(usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'],
                    'Reported total tokens differ from prompt plus completion')
        def visit(value, path):
            if isinstance(value, dict):
                if not value:
                    fields.setdefault(path, Counter())['empty_object'] += 1
                for key, item in value.items(): visit(item, path+'.'+key if path else key)
                return
            kind = 'null' if value is None else type(value).__name__
            fields.setdefault(path, Counter())[kind] += 1
            if value is not None and 'tokens' in path.rsplit('.', 1)[-1]:
                require(type(value) is int and value >= 0, 'Invalid token count at '+path)
            if type(value) is int:
                totals[path] += value
        visit(usage, '')
    coverage = {path: dict(observations=dict(counts), absent_requests=len(receipts)-sum(counts.values()))
                for path, counts in sorted(fields.items())}
    return dict(physical_requests=len(receipts), unknown_usage_requests=unknown,
                incomplete_standard_usage_requests=incomplete,
                all_numeric_field_totals=dict(sorted(totals.items())), field_coverage=coverage,
                exact_usage_receipts_sha256=digest(canonical), null_or_absent_fields_imputed_as_zero=False)


def audit_completed(plan, ph, out, cases, requests, freeze, art):
    starts, ends = runtime._generation_journal(out, ph)
    generated = runtime._results(plan, out, ph, cases, requests, ends)
    wanted = {(r['sample_id'], r['arm']): r for r in requests}
    require(set(generated) == set(wanted) and len(generated) == 104, 'Incomplete 104 logical results')
    expected_physical = {(r['sample_id'], digest(r['payload'])) for r in requests}
    require({(s['sample_id'], s['payload_sha256']) for s in starts.values()} == expected_physical, 'Physical request coverage differs')
    require(len(starts) == len(expected_physical) <= plan['max_generation_requests'], 'Duplicate/overbudget physical request')
    usage, exposures, generation_usage_receipts = Counter(), 0, []
    for rid, start in starts.items():
        end = ends[rid]; request = wanted[start['sample_id'], start['arm']]
        require(freeze['unix'] < start['unix'] <= end['unix'], 'Freeze did not precede request')
        require(end['unix'] <= plan['service_deadline_unix'], 'Generation exceeded frozen service deadline')
        require(start['pages'] == request['info']['pages'] and start['image_sha256'] == request['info']['image_sha256'], 'Physical image/page receipt')
        body = standing.strict_json(gzip.decompress(standing.read_bytes(start['request'])))
        require(body == request['payload'], 'Physical request differs from frozen payload')
        response = standing.strict_json(gzip.decompress(standing.read_bytes(end['response'])))
        require(response.get('usage') == end['usage'], 'Physical usage receipt differs')
        generation_usage_receipts.append((rid, response.get('usage'), end['unknown_usage']))
        exposures += len(start['pages'])
        for key, value in (end.get('usage') or {}).items():
            if type(value) == int: usage[key] += value
    _, private_ph, truth, loaded = standing.load_inputs(out)
    require(private_ph == ph and len(loaded) == 104 and set(truth) == set(cases), 'Private evaluator identity')
    labels = rows(out/'judgments.jsonl')
    label_map = {(r['sample_id'], r['arm']): r for r in labels}
    require(len(labels) == len(label_map) == 104 and set(label_map) == set(generated), 'Incomplete logical labels')
    journal = runtime.SingleAttemptJournal(plan, ph, art=art, out=out, min_interval=2)
    require(len(journal.starts) <= plan['limits']['judge_http'], 'Judge budget exceeded')
    require(all(len(attempts) == 1 for attempts in journal.by_label.values()), 'Unexpected judge retry')
    judge_usage_receipts = []
    for start in journal.starts.values():
        require(freeze['unix'] < start['unix'], 'Judge dispatch preceded freeze')
        end = journal.ends[start['request_id']]
        require(end['unix'] <= plan.get('judge_deadline_unix', plan['deadline_unix']), 'Judge deadline exceeded')
        body = standing.inspect_response(standing.read_bytes(end['response']), end['status_code'])['body']
        require(body.get('usage') == end['usage'], 'Judge usage receipt differs from raw response')
        judge_usage_receipts.append((start['request_id'], body.get('usage'), end['unknown_usage']))
    with contextlib.redirect_stdout(io.StringIO()):
        for key, label in label_map.items():
            # validate_label invokes unchanged evaluator process_item with a
            # local Replay.create that returns the original response bytes.
            standing.validate_label(label, generated[key], truth[key[0]], ph, journal)
    completion = json.loads((out/'generation_complete.json').read_text())
    require(completion['plan_sha256'] == ph and completion['logical_count'] == 104, 'Generation completion receipt')
    workflow_completion = json.loads((out/'workflow_complete.json').read_text())
    require(workflow_completion['plan_sha256'] == ph and workflow_completion['generation_count'] == 104
            and workflow_completion['judgment_count'] == 104, 'Workflow completion receipt differs')
    generation_usage_audit, judge_usage_audit = audit_usage(generation_usage_receipts), audit_usage(judge_usage_receipts)
    accounting_receipts_verified = []
    released_service = json.loads((art/'server_released.json').read_text())
    for name in ('runtime_accounting.json', 'cost_closeout.json'):
        account_path = out/name
        if account_path.exists():
            accounting = json.loads(account_path.read_text())
            require(accounting['plan_sha256'] == ph, 'Foreign token accounting receipt')
            require(accounting['service'] == released_service, 'Accounting service release snapshot differs: '+name)
            accounting_receipts_verified.append(name)
            for prefix, detailed in [('generation', generation_usage_audit), ('judge', judge_usage_audit)]:
                require(accounting[prefix]['pending'] == accounting[prefix]['unresolved'] == 0,
                        'Final accounting contains pending/unresolved requests: '+name+'/'+prefix)
                known = {k: v for k, v in detailed['all_numeric_field_totals'].items()
                         if k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
                require(accounting[prefix]['physical_requests'] == detailed['physical_requests']
                        and accounting[prefix]['known_usage'] == known
                        and accounting[prefix]['unknown_usage_requests'] == detailed['unknown_usage_requests'],
                        'Physical token accounting differs: '+name+'/'+prefix)
    service = audit_service_attempts(plan, ph, out, art, starts, journal.starts)
    return dict(service, logical_results=104, logical_labels=104, physical_generation=len(starts),
        physical_judge_requests=len(journal.starts), complete_request_response_hash_and_extraction_replay=True,
        standing_process_item_full_recorded_response_replay=True, no_automatic_generation_or_judge_resends=True,
        freeze_precedes_every_physical_request=True,
        physical_generation_usage=dict(usage), physical_image_exposures=exposures,
        full_generation_usage_audit=generation_usage_audit, full_judge_usage_audit=judge_usage_audit,
        all_recorded_usage_fields_verified=True,
        accounting_receipts_with_exact_release_and_token_match=accounting_receipts_verified,
        private_answers_parsed=True, new_model_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prelaunch', 'complete'])
    parser.add_argument('--plan', type=Path, default=OUT/'plan.json')
    parser.add_argument('--art', type=Path, default=ART)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    def forbidden(*_a, **_kw):
        raise RuntimeError('Network is disabled in the T056 CPU auditor')
    with patch.object(socket.socket, 'connect', forbidden), patch.object(socket, 'create_connection', forbidden):
        plan, ph, out, cases, requests, freeze, report = audit_inputs(args.plan, args.art)
        if args.mode == 'complete':
            report.update(audit_completed(plan, ph, out, cases, requests, freeze, args.art))
        else:
            require(not rows(out/'generation_requests.jsonl') and not rows(out/'judge_requests.jsonl'), 'Prelaunch audit called after dispatch')
        report.update(mode=args.mode, unix=time.time(), auditor_sha256=sha(__file__))
        target = args.output or out/('independent_completed_cpu_audit.json' if args.mode == 'complete' else 'independent_prelaunch_cpu_audit.json')
        save(target, report)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
