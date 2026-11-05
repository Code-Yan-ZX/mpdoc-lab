"""Explicit CLI; importing this module never launches models or workflows."""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from .common import ART, OUT, ROOT, append, digest, immutable, import_upstream, locked, plan, rows, save, sha
from .transport import Recorder, FatalTransport, GlobalBudget


def verify_freeze():
    frozen = json.loads((OUT / 'freeze.json').read_text())
    for path, value in frozen['files'].items():
        if sha(path) != value:
            raise ValueError(f'Frozen source/configuration changed: {path}')
    resources = json.loads((OUT / 'source_resources.json').read_text())
    for path, value in resources.items():
        if sha(path) != value:
            raise ValueError(f'Frozen source resource changed: {path}')
    upstream = json.loads((OUT / 'upstream.json').read_text())
    for path, value in upstream['files'].items():
        if sha(path) != value:
            raise ValueError(f'Pinned upstream changed: {path}')
    return frozen


def runtime(endpoint):
    frozen = verify_freeze()
    path = OUT / 'runtime.json'
    if path.exists():
        result = json.loads(path.read_text())
        if result['endpoint'] != endpoint or result['freeze_sha256'] != sha(OUT / 'freeze.json'):
            raise ValueError('Existing T054 runtime identity differs')
        return result
    cfg = plan()
    from .service import bind_service
    identity = bind_service(endpoint, cfg)
    result = dict(plan=cfg, plan_sha256=sha(OUT / 'plan.json'), endpoint=endpoint,
                  freeze_sha256=sha(OUT / 'freeze.json'), started_unix=time.time(),
                  deadline_unix=time.time() + cfg['wall_seconds'], seed=cfg['seed_base'],
                  service_identity=identity)
    immutable(path, result)
    return result


def scoped_runtime(base, identity, seed, scope):
    value = dict(base, seed=seed, sample_id=identity, scope=scope)
    path = ART / 'runtime' / f'{identity}_{scope}.json'
    immutable(path, value)
    return path


def ensure_tree(document, base):
    from .adapter import build_tree
    path = Path(document['tree_path'])
    receipt_path = ART / 'tree_receipts' / f'{document["doc_stem"]}.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['status'] == 'success' and path.is_file() and sha(path) == receipt['tree_sha256']:
            return True
        if receipt['status'] != 'success':
            return False
        raise ValueError('Tree cache changed')
    identity = 'doc-' + digest(document['doc_id'])[:16]
    if path.exists() or any(r['sample_id'] == identity and r['scope'] == 'tree'
                            for r in rows(OUT / 'generation_requests.jsonl')):
        raise FatalTransport('Unsettled document index state; refusing an implicit rebuild')
    cfg_path = scoped_runtime(base, identity, base['plan']['seed_base'], 'tree')
    recorder = Recorder(cfg_path, identity, scope='tree')
    try:
        result = build_tree(document, recorder)
        receipt = dict(status='success', doc_id=document['doc_id'], tree_sha256=sha(path), **result)
    except Exception as exc:
        receipt = dict(status='known_failure', doc_id=document['doc_id'],
                       error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    immutable(receipt_path, receipt)
    return receipt['status'] == 'success'


def require_unstarted_sample(case, completed, events=None):
    if case['sample_id'] in completed:
        return
    events = rows(OUT / 'generation_requests.jsonl') if events is None else events
    if ((ART / 'sessions' / case['sample_id']).exists()
            or (ART / 'traces' / f'{case["sample_id"]}.json').exists()
            or any(r['sample_id'] == case['sample_id'] and r['scope'] == 'online' for r in events)):
        raise FatalTransport('Unsettled paid sample/session without result: ' + case['sample_id'])


def run(args):
    from .adapter import run_case, extract_answer
    base = runtime(args.endpoint)
    cases = rows(base['plan']['cases_path'])
    selected = [case for case in cases if args.split == 'all' or case['split'] == args.split]
    if args.limit:
        selected = selected[:args.limit]
    docs = json.loads(Path(base['plan']['docs_path']).read_text())
    with locked(OUT / '.workflow.lock'):
        completed = {r['sample_id']: r for r in rows(OUT / 'results.jsonl')}
        if args.split != 'interface':
            gate = json.loads((OUT / 'interface_gate.json').read_text())
            if not gate.get('pass'):
                raise ValueError('A complete successful 2-question interface gate is required')
        for case in selected:
            if case['sample_id'] in completed:
                continue
            require_unstarted_sample(case, completed)
            if (OUT / 'STOP.json').exists():
                raise FatalTransport('Stopped before next sample')
            if time.time() >= base['deadline_unix']:
                raise GlobalBudget('Expired before next sample; no result assigned')
            start = time.time()
            cfg_path = scoped_runtime(base, case['sample_id'], case['seed'], 'online')
            recorder = Recorder(cfg_path, case['sample_id'])
            status, predicted, raw_answer, error, trace_path, session_path = 'success', '', '', None, None, None
            successful_reads = 0
            if not ensure_tree(docs[case['input']['doc_id']], base):
                status, error = 'known_failure', 'document_tree_build_failed'
            else:
                try:
                    result, trace_path, session_path = run_case(case, docs[case['input']['doc_id']], recorder)
                    raw_answer = result.answer
                    successful_reads = sum(tc.name == 'read' and tc.ok
                                           for turn in result.turns for tc in turn.tool_calls)
                    predicted = extract_answer(raw_answer)
                    error = result.error
                    if getattr(recorder, 'last_agent_finish_reason', None) == 'length':
                        error = 'final_agent_response_truncated'
                    if error or not predicted:
                        status, predicted = 'known_failure', ''
                except Exception as exc:
                    status, error = 'known_failure', f'{type(exc).__name__}: {exc}'
            events = [r for r in rows(OUT / 'generation_requests.jsonl') if r['sample_id'] == case['sample_id'] and r['scope'] == 'online']
            starts = [r for r in events if r['event'] == 'start']
            ends = [r for r in events if r['event'] == 'end']
            if len(starts) != len(ends) or any(r.get('unknown') for r in ends):
                raise FatalTransport('Sample has unresolved physical requests')
            record = dict(sample_id=case['sample_id'], split=case['split'], arm='T054_DocAtlas',
                pdf_sha256=case['pdf_sha256'], input_sha256=digest(case['input']),
                plan_sha256=base['plan_sha256'], execution_status=status, predicted_answer=predicted,
                raw_answer=raw_answer, error=error, calls=len(starts),
                request_ids=[r['request_id'] for r in starts],
                prompt_tokens=sum((r.get('usage') or {}).get('prompt_tokens', 0) for r in ends),
                completion_tokens=sum((r.get('usage') or {}).get('completion_tokens', 0) for r in ends),
                unknown_usage_calls=sum(not isinstance(r.get('usage'), dict) for r in ends),
                successful_reads=successful_reads,
                final_finish_reason=getattr(recorder, 'last_agent_finish_reason', None),
                image_exposures=sum(r['n_images'] for r in starts),
                elapsed_seconds=time.time() - start,
                trace_path=str(trace_path) if trace_path else None,
                trace_sha256=sha(trace_path) if trace_path else None,
                session_path=str(session_path) if session_path else None)
            append(OUT / 'results.jsonl', record)
            completed[case['sample_id']] = record
            print(json.dumps({k: record[k] for k in ('sample_id', 'execution_status', 'calls', 'elapsed_seconds')}, ensure_ascii=False), flush=True)
        if args.split == 'interface' and args.limit == 2:
            gate_rows = [completed[c['sample_id']] for c in selected]
            gate = dict(sample_ids=[c['sample_id'] for c in selected],
                        pass_=all(r['execution_status'] == 'success' and r['calls'] > 1
                                  and r['successful_reads'] >= 1 and r['unknown_usage_calls'] == 0
                                  for r in gate_rows),
                        quality_scores_not_used=True)
            gate['pass'] = gate.pop('pass_')
            immutable(OUT / 'interface_gate.json', gate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('prepare')
    subs.add_parser('freeze')
    subs.add_parser('cpu-smoke')
    execute = subs.add_parser('run')
    execute.add_argument('--endpoint', required=True)
    execute.add_argument('--split', choices=('interface', 'formal', 'all'), required=True)
    execute.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.command == 'prepare':
        from .prepare import prepare
        prepare()
    elif args.command == 'freeze':
        from .prepare import freeze
        freeze()
    elif args.command == 'cpu-smoke':
        from .test_cpu import smoke
        smoke()
    elif args.command == 'run':
        run(args)


if __name__ == '__main__':
    main()
