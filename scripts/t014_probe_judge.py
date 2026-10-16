"""Uncached credential/prompt probes; never print credentials."""
import argparse
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate_responses import evaluate_response
from openai import OpenAI
import httpx


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--key-file', default='/home/yzx/doct/artifacts/secrets/gpt6luna_key')
    p.add_argument('--output', default=str(ROOT/'research/results/T014/judge_probe.json'))
    args = p.parse_args()
    client = OpenAI(api_key=Path(args.key_file).read_text().strip(),
                    base_url='https://llm-api.net/v1', timeout=120, max_retries=2,
                    http_client=httpx.Client(trust_env=False))

    class Wrapper:
        def create(self, **kwargs):
            return client.chat.completions.create(**kwargs)

    examples = [
        ('Which city is the capital of France?', 'Paris', 'London'),
        ('What is 2 plus 3?', '5', '17'),
        ('What color is explicitly stated in the phrase red apple?', 'red', 'blue'),
    ]
    jobs = [(q, gt, prediction, expected, kind)
            for q, gt, wrong in examples
            for prediction, expected, kind in ((gt, 1, 'correct'), ('', 0, 'empty'), (wrong, 0, 'wrong'))]

    def run(job):
        q, gt, prediction, expected, kind = job
        result = evaluate_response(Wrapper(), 'gpt-6-luna', prediction, gt, q,
                                   max_tokens=1024, temperature=0)
        return dict(question=q, ground_truth=gt, prediction=prediction, kind=kind,
                    expected=expected, **result)

    with ThreadPoolExecutor(max_workers=9) as pool:
        results = list(pool.map(run, jobs))
    passed = sum(r['score'] == r['expected'] for r in results)
    out = dict(model='gpt-6-luna', base_url='https://llm-api.net/v1', cached=False,
               passed=passed, total=len(results), results=results)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(passed=passed, total=len(results), output=str(path))))
    if passed != len(results):
        raise SystemExit('Judge probes failed: inspect redacted probe results before evaluation.')


if __name__ == '__main__':
    main()
