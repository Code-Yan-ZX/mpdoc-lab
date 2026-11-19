"""One owned GPU phase; runs only explicitly frozen public cases."""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import os
import time

from .common import ART, OUT, PLAN, append, digest, encoded, load_plan, rows, save
from .journal import Journal, blob, serial


def result_base(case, arm, ph):
    return dict(sample_id=case['sample_id'], arm=arm, split=case['split'], doc_id=case['doc_id'],
                pdf_sha256=case['pdf_sha256'], case_sha256=digest(case), plan_sha256=ph,
                predicted_answer='', execution_status='failed', outcome_known=True,
                known_execution_failure=True, physical_request_ids=[])


def execute(arm, split):
    plan, ph = load_plan()
    if arm not in plan['arms'] or split not in ('smoke', 'formal'):
        raise ValueError('Unknown frozen arm/split')
    if split == 'formal':
        gate = __import__('json').loads((OUT / 'interface_gate.json').read_text())
        if gate.get('plan_sha256') != ph or gate.get('passed') is not True:
            raise RuntimeError('Both model smoke phases must pass before formal')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(plan['engine']['gpu']):
        raise RuntimeError('GPU differs from frozen owner assignment')
    cases = [c for c in rows(plan['public_cases_path']) if c['split'] == split]
    prior = {(r['sample_id'], r['arm']): r for r in rows(OUT / 'results.jsonl')}
    attempts = {(r['sample_id'], r['arm']): r for r in rows(OUT / 'case_attempts.jsonl')}
    work = []
    for case in cases:
        key = (case['sample_id'], arm)
        if key in prior:
            if prior[key]['plan_sha256'] != ph or prior[key]['case_sha256'] != digest(case):
                raise ValueError('Existing case result identity differs')
            continue
        if key in attempts:
            result = result_base(case, arm, ph)
            result.update(outcome_known=False, known_execution_failure=False,
                          error_type='InterruptedPriorCaseAttempt', seconds=None,
                          physical_request_ids=[e['request_id'] for e in rows(OUT / 'generation_requests.jsonl')
                              if e['event'] == 'start' and e['sample_id'] == case['sample_id'] and e['arm'] == arm])
            append(OUT / 'results.jsonl', result)
            continue
        work.append(case)
    if not work:
        return
    if time.time() >= plan['deadline_unix']:
        raise RuntimeError('Frozen generation deadline reached before model load')
    from vllm import LLM
    from .official_runtime import OfficialRunner, RuntimeSettings, LocalVLLMEndpointPool
    config = {k: v for k, v in plan['engine'].items() if k != 'gpu'}
    llm = LLM(model=plan['models'][arm], **config)
    pool = LocalVLLMEndpointPool(llm)
    runner = OfficialRunner(plan['models'][arm], RuntimeSettings(**plan['runtime']), pool)
    for case in work:
        if time.time() >= plan['deadline_unix']:
            raise RuntimeError('Frozen generation deadline reached between cases')
        attempt = dict(sample_id=case['sample_id'], arm=arm, split=split, plan_sha256=ph,
                       case_sha256=digest(case), started_unix=time.time(), owner_pid=os.getpid())
        append(OUT / 'case_attempts.jsonl', attempt)
        result = result_base(case, arm, ph)
        begun = time.monotonic()
        journal = Journal(plan, ph, arm, case)
        pool.journal = journal
        try:
            if case['preparation_status'] != 'complete':
                raise ValueError('Complete physical PDF page rendering unavailable')
            data = runner.run_case(case)
            raw = data.pop('raw_result')
            # Preserve original source images by frozen page references. All
            # processed/cropped images are snapshotted losslessly in raw_result.
            payload = {f.name: getattr(raw, f.name) for f in dataclasses.fields(raw)}
            export = payload.pop('export_payload')
            exported = {f.name: getattr(export, f.name) for f in dataclasses.fields(export)
                        if f.name != 'original_images'}
            exported['original_images'] = case['pages']
            payload['export_payload'] = exported
            payload.update(t063_runner_return=data, backend_calls=pool.calls)
            spec = blob(ART / 'author_outputs' / arm / (case['sample_id'] + '.json.gz'),
                        gzip.compress(encoded(serial(payload)), mtime=0))
            final = data['final_response']
            if not isinstance(final, str):
                raise TypeError('Author final assistant content must be text')
            good = (bool(final.strip()) and not data['critical_failure']
                    and not data['extra_fields'].get('response_truncated')
                    and '<tool_call>' not in final)
            result.update(author_artifact=spec, predicted_answer=final,
                          execution_status='success' if good else 'failed',
                          known_execution_failure=not good, outcome_known=journal.known(),
                          metrics=serial(data['metrics']), extra_fields=serial(data['extra_fields']),
                          presented_image_refs=serial(data['presented_image_refs']),
                          failure_reasons=serial(data['failure_reasons']),
                          export_failure_events=serial(data['export_failure_events']),
                          actual_initial_rescale=data['actual_initial_rescale'])
        except Exception as exc:
            result.update(error_type=type(exc).__name__, error_message=str(exc),
                          outcome_known=journal.known(), known_execution_failure=journal.known())
        finally:
            result.update(physical_request_ids=journal.request_ids, seconds=time.monotonic() - begun,
                          finished_unix=time.time())
            if not result['outcome_known']:
                result['known_execution_failure'] = False
            append(OUT / 'results.jsonl', result)
            pool.calls.clear()
            print(__import__('json').dumps(dict(sample_id=case['sample_id'], arm=arm, split=split,
                execution_status=result['execution_status'], outcome_known=result['outcome_known'],
                physical_requests=len(journal.request_ids), seconds=result['seconds'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=['base', 'insight'])
    parser.add_argument('--split', required=True, choices=['smoke', 'formal'])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit('Native inference requires --execute')
    execute(args.arm, args.split)


if __name__ == '__main__':
    main()
