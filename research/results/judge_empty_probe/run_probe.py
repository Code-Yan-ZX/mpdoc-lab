"""One-off probe (user-directed, 2026-10-10): does the GPT-4.1 judge really score
empty predicted answers as correct on answerable questions?

9 calls = 3 answerable questions x {correct answer, empty answer, obviously-wrong answer}.
Same endpoint (llm-api.net relay), same model (gpt-4.1), same judge prompt as
evaluation/evaluate_responses.py::evaluate_response, temperature 0.0, max_tokens 512.
Cache is fully bypassed: raw openai.OpenAI client, no autogen OpenAIWrapper/SqliteCache.

Outputs (this directory):
  probe_results.jsonl   one row per call: sanitized request + full raw response (model_dump)
No key or host secret is written anywhere.
"""
import json
import os
import time
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = "/home/yzx/doct/artifacts/secrets/gpt41_key"
BASE_URL = "https://llm-api.net/v1"
MODEL = "gpt-4.1"
TEMPERATURE = 0.0
MAX_TOKENS = 512

# Verbatim judge prompt template from evaluation/evaluate_responses.py::evaluate_response
PROMPT = """Question: {question}
Predicted Answer: {pred}
Ground Truth Answer: {gt}

Please evaluate if the predicted answer is correct compared to the ground truth.
Score the answer on:
Binary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect

Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {{"binary_correctness": 1}}"""

PROBES = [
    # (question, ground truth, correct PA, empty PA, obviously-wrong PA)
    (
        "Which attraction in Bergen is not friendly to people with wheelchair?",
        "ESCAPE BRYGGEN",
        "ESCAPE BRYGGEN",
        "",
        "Statue of Liberty",
    ),
    (
        "what is EBITDA  for costco in FY2021?",
        "8489",
        "8489",
        "",
        "12345",
    ),
    (
        "What is the Pier with the longest coast line?",
        "Pier 45",
        "Pier 45",
        "",
        "Pier 999",
    ),
]


def main():
    with open(KEY_FILE) as f:
        api_key = f.read().strip()
    client = OpenAI(api_key=api_key, base_url=BASE_URL, timeout=120)

    out_path = os.path.join(HERE, "probe_results.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                done.add(json.loads(line)["probe_id"])  # resumable

    with open(out_path, "a") as out:
        for qi, (question, gt, correct, empty, wrong) in enumerate(PROBES):
            for variant, pa in (("correct", correct), ("empty", empty), ("wrong", wrong)):
                pid = f"q{qi+1}_{variant}"
                if pid in done:
                    print(f"[skip] {pid} already done")
                    continue
                content = PROMPT.format(question=question, pred=pa, gt=gt)
                t0 = time.time()
                try:
                    resp = client.chat.completions.create(
                        model=MODEL,
                        messages=[{"role": "user", "content": content}],
                        max_tokens=MAX_TOKENS,
                        temperature=TEMPERATURE,
                    )
                    row = {
                        "probe_id": pid,
                        "question": question,
                        "predicted_answer": pa,
                        "ground_truth": gt,
                        "request_model": MODEL,
                        "request_temperature": TEMPERATURE,
                        "request_max_tokens": MAX_TOKENS,
                        "response_model": resp.model,
                        "finish_reason": resp.choices[0].finish_reason,
                        "response_content": resp.choices[0].message.content,
                        "usage": resp.usage.model_dump() if resp.usage else None,
                        "created": resp.created,
                        "latency_s": round(time.time() - t0, 2),
                        "raw_response": resp.model_dump(),
                        "error": None,
                    }
                except Exception as e:
                    row = {
                        "probe_id": pid,
                        "question": question,
                        "predicted_answer": pa,
                        "ground_truth": gt,
                        "request_model": MODEL,
                        "request_temperature": TEMPERATURE,
                        "request_max_tokens": MAX_TOKENS,
                        "response_model": None,
                        "finish_reason": None,
                        "response_content": None,
                        "usage": None,
                        "created": None,
                        "latency_s": round(time.time() - t0, 2),
                        "raw_response": None,
                        "error": f"{type(e).__name__}: {e}",
                    }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[done] {pid}: model={row['response_model']} "
                      f"out={str(row['response_content'])[:60]!r} err={row['error']}")
                time.sleep(1.0)  # be gentle with the relay


if __name__ == "__main__":
    main()
