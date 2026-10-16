"""Resumable harness around the unchanged official evaluation process_item.

Uses the exact repository judge prompt, no autogen cache, append-per-sample output.
Only identical predictions with identical GT identities can reuse supplied judgments.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
from pathlib import Path
import sys
import threading
import time

import httpx
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate_responses import (
    get_item_doc_question, get_item_evidence_pages, load_ground_truth, load_results, process_item,
)


def identity(row):
    doc, question = get_item_doc_question(row)
    return doc, question, tuple(sorted(get_item_evidence_pages(row)))


def prediction(row):
    if 'predicted_answer' in row:
        return row['predicted_answer']
    return row.get('final_answer') or row.get('processed_response') or ''


def fingerprint(row):
    return json.dumps([identity(row), prediction(row)], ensure_ascii=False, sort_keys=True)


def reusable(row):
    return row.get('score') in (0, 1) and not row.get('error') and not str(
        row.get('explanation', '')).startswith(('Evaluation error:', 'Exception during'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--key-file', default='/home/yzx/doct/artifacts/secrets/gpt6luna_key')
    p.add_argument('--ground-truth', default=str(ROOT/'data/MMLongBench/samples.json'))
    p.add_argument('--base-url', default='https://llm-api.net/v1')
    p.add_argument('--model', default='gpt-6-luna')
    p.add_argument('--workers', type=int, default=48)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--attempts', type=int, default=3)
    p.add_argument('--reuse', nargs='*', default=[])
    args = p.parse_args()
    logging.getLogger('httpx').setLevel(logging.WARNING)
    items = load_results(args.input)
    keys = [identity(item) for item in items]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate complete benchmark identities in evaluation input')
    targets = {identity(item): fingerprint(item) for item in items}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if output.exists():
        existing = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    done = {}
    for row in existing:
        key = identity(row)
        if key in done:
            raise ValueError(f'Duplicate output identity in {output}')
        if key not in targets or fingerprint(row) != targets[key]:
            raise ValueError('Existing output does not match current prediction input')
        if row.get('judge_model', args.model) != args.model:
            raise ValueError('Existing output used a different judge')
        done[key] = row
    cache = {}
    for filename in args.reuse:
        for row in load_results(filename):
            if reusable(row) and row.get('judge_model', args.model) == args.model:
                cache[fingerprint(row)] = (filename, row)
    client = OpenAI(api_key=Path(args.key_file).read_text().strip(), base_url=args.base_url,
                    timeout=180, max_retries=2, http_client=httpx.Client(trust_env=False))

    class Wrapper:
        def create(self, **kwargs):
            return client.chat.completions.create(**kwargs)

    exact_gt, dq_gt = load_ground_truth(args.ground_truth)
    started = time.time()
    pending = [item for item in items if identity(item) not in done]
    print(json.dumps(dict(event='start', total=len(items), completed=len(done), pending=len(pending),
                          model=args.model, workers=args.workers)), flush=True)

    def work(item):
        start = time.time()
        key = fingerprint(item)
        if key in cache:
            source, prior = cache[key]
            result = dict(prior, reused_from=source, judge_attempts=0)
        else:
            result = None
            for attempt in range(1, args.attempts + 1):
                result = process_item(item, Wrapper(), args.model, exact_gt, dq_gt,
                                      args.max_tokens, 0.0, True)
                if result is None:
                    raise RuntimeError('Judge unexpectedly skipped an input with NA enabled')
                if reusable(result):
                    break
                if attempt < args.attempts:
                    time.sleep(attempt)
            result['judge_attempts'] = attempt
        # Error paths in the original evaluator omit bookkeeping fields. Restore
        # identity from the input, never alter its score or substitute a GT answer.
        doc, question, pages = identity(item)
        result.update(doc_id=doc, question=question, evidence_pages=list(pages),
                      predicted_answer=prediction(item), judge_model=args.model,
                      judge_seconds=round(time.time()-start, 3))
        sample = item.get('input', item)
        if 'answer' in sample:
            result.setdefault('ground_truth', sample['answer'])
            result.setdefault('is_notanswerable_gt', sample['answer'] == 'Not answerable')
        if 'sample_id' in item:
            result['sample_id'] = item['sample_id']
        return result

    with output.open('a') as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, item) for item in pending]
        for future in as_completed(futures):
            row = future.result()
            handle.write(json.dumps(row, ensure_ascii=False)+'\n')
            handle.flush()
            done[identity(row)] = row
            if len(done) % 25 == 0 or len(done) == len(items):
                print(json.dumps(dict(event='progress', completed=len(done), total=len(items),
                                      seconds=round(time.time()-started, 1))), flush=True)
    meta = dict(model=args.model, base_url=args.base_url, total=len(items),
                completed=len(done), correct=sum(r.get('score') == 1 and not r.get('error') for r in done.values()),
                unresolved_judge_errors=sum(not reusable(r) for r in done.values()),
                reused=sum('reused_from' in r for r in done.values()),
                input_sha256=hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
                evaluator_sha256=hashlib.sha256((ROOT/'evaluation/evaluate_responses.py').read_bytes()).hexdigest())
    output.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps(dict(event='done', **meta)), flush=True)
    if len(done) != len(items):
        raise SystemExit('Incomplete evaluation')


if __name__ == '__main__':
    main()
