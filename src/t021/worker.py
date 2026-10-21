"""One persistent, isolated process per SD/SDP/DocMemo baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from src.t021.prepare import OUT, read_rows, verify_freeze
from src.t021.transport import ART, append, install, record_sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['sd', 'sdp', 'docmemo'], required=True)
    p.add_argument('--samples', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--endpoint', default='http://127.0.0.1:8044/v1')
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    verify_freeze()
    install()
    # Upstream module names collide, so no evaluator is imported in this worker.
    from src.t021.baselines import run_one
    a.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = a.output_dir / 'results.jsonl'
    rows = read_rows(a.samples)
    if a.limit:
        rows = rows[:a.limit]
    done = {r['sample_id'] for r in read_rows(results_path)}
    events = read_rows(a.output_dir / 'requests.jsonl')
    starts = {r['request_id'] for r in events if r['event'] == 'start'}
    ends = {r['request_id'] for r in events if r['event'] == 'end'}
    if starts - ends:
        raise RuntimeError('Unsettled physical requests: inspect before resuming')
    sample_events = read_rows(a.output_dir / 'samples.jsonl')
    unfinished = {r['sample_id'] for r in sample_events if r['event'] == 'start'} - done
    if unfinished:
        raise RuntimeError(f'Unsettled samples: inspect before resuming {sorted(unfinished)}')
    for row in rows:
        sid = row['sample_id']
        if sid in done:
            continue
        start = time.monotonic()
        append(a.output_dir / 'samples.jsonl', dict(event='start', sample_id=sid, unix=time.time()))
        with record_sample(a.method, sid, a.output_dir) as recorder:
            try:
                # Do not expose annotation, answer label, or evidence-page hints.
                public = {key: row['input'][key] for key in ('doc_id', 'question')}
                trace = run_one(public, a.method, a.output_dir, base_url=a.endpoint,
                                sample_id=sid, seed=20261021 + row['dataset_index'])
                final = trace['final_extraction']
                status = 'success' if final['status'] == 'success' else 'failed'
                error = None
            except Exception as exc:
                traceback.print_exc()
                trace = dict(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
                final = dict(answer='', status='exception', response_type='exception')
                status, error = 'failed', str(exc)
        path = ART / 'traces' / a.output_dir.parent.name / a.method / (sid + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(trace, ensure_ascii=False, indent=1).encode()
        path.write_bytes(body)
        qa_inputs = [r for r in trace.get('trace', []) if r.get('event') == 'qa_input']
        candidates = [r for r in trace.get('trace', []) if r.get('event') == 'candidates']
        result = dict(sample_id=sid, method=a.method, group=row['group'],
                      input=row['input'], predicted_answer=final['answer'],
                      execution_status=status, final_extraction=final,
                      trace_path=str(path), trace_sha256=hashlib.sha256(body).hexdigest(),
                      pages_for_qa=trace.get('pages_for_qa', []), qa_inputs=qa_inputs,
                      method_response_type=trace.get('response_type'),
                      candidates=candidates, elapsed_seconds=time.monotonic()-start,
                      error=error, **recorder.summary())
        result['prepared_qa_page_inputs'] = sum(len(r['pages_for_qa']) for r in qa_inputs)
        result['reading_pages'] = sum(r['image_count'] * r.get('n',1) for r in recorder.records
                                      if r.get('status_code') == 200)
        result['qa_reading_pages'] = result['reading_pages']
        result['answer_page_exposures'] = result['reading_pages']
        qa_raw = next((r.get('raw_content') for r in reversed(trace.get('trace', [])) if r.get('event')=='qa_raw'), None)
        final_choices = [c for r in recorder.records for c in r.get('choices', [])
                         if qa_raw is not None and (c.get('message', {}).get('content') or '') == qa_raw]
        result['final_finish_reason'] = final_choices[-1]['finish_reason'] if final_choices else None
        result['final_truncated'] = result['final_finish_reason'] == 'length'
        if status == 'success' and result['calls'] == 0:
            raise RuntimeError('Fresh run returned an answer without a physical request')
        append(results_path, result)
        append(a.output_dir / 'samples.jsonl', dict(event='end', sample_id=sid, unix=time.time()))
        print(json.dumps(dict(method=a.method, sample_id=sid, execution_status=status,
                              calls=result['calls'], seconds=result['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    main()
