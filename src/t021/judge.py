"""Concurrent, resumable final-answer grading through the unchanged evaluator."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import logging
import os
from pathlib import Path
import threading
import time

from src.t021.prepare import DATASET, OUT, ROOT, digest, read_rows, sha, verify_freeze

MODEL = "gpt-6-luna"


def append(path, value, lock):
    with lock:
        with Path(path).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def fingerprint(result, cohort_row):
    return digest({"sample_id": result["sample_id"], "method": result["method"],
                   "predicted_answer": result["predicted_answer"],
                   "execution_status": result["execution_status"],
                   "input_sha256": cohort_row["input_sha256"]})


def valid_judgment(result):
    if not result or result.get("error"):
        return False
    try:
        raw = json.loads(result["explanation"])
    except (ValueError, TypeError, KeyError):
        return False
    value = raw.get("binary_correctness") if isinstance(raw, dict) else None
    return type(value) in (int, float) and value in (0, 1) and result.get("score") == value


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.events = read_rows(self.path)
        starts = {row["request_id"] for row in self.events if row["event"] == "request_start"}
        ends = {row["request_id"] for row in self.events if row["event"] == "request_end"}
        if starts - ends:
            raise RuntimeError(f"Unresolved physical judge requests in {path}: {sorted(starts - ends)}; inspect before retrying")
        self.count = max(starts, default=0)

    def request(self, client, label, kwargs):
        with self.lock:
            self.count += 1
            request_id = self.count
            append(self.path, {"event": "request_start", "request_id": request_id,
                              "label": label, "unix": time.time(), "payload": kwargs,
                              "payload_sha256": digest(kwargs), "sdk_max_retries": 0}, self.lock)
        start = time.monotonic()
        try:
            response = client.chat.completions.create(**kwargs)
            event = {"success": True, "response": response.model_dump(mode="json")}
        except Exception as exc:
            event = {"success": False, "error_type": type(exc).__name__,
                     "status_code": getattr(exc, "status_code", None)}
        append(self.path, {"event": "request_end", "request_id": request_id,
                          "label": label, "unix": time.time(), "seconds": time.monotonic() - start,
                          **event}, self.lock)
        if not event["success"]:
            raise RuntimeError("Judge transport failed: " + event["error_type"])
        return response


class Wrapper:
    def __init__(self, client, journal, label):
        self.client, self.journal, self.label = client, journal, label
        self.truncated = False

    def create(self, **kwargs):
        if kwargs["model"] != MODEL or kwargs["temperature"] != 0:
            raise ValueError("Unexpected judge configuration")
        response = self.journal.request(self.client, self.label, kwargs)
        self.truncated = response.choices[0].finish_reason == "length"
        return response


def run_probes(client, journal, path, max_tokens, workers):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as probe_lock:
        fcntl.flock(probe_lock, fcntl.LOCK_EX)
        return _run_probes(client, journal, path, max_tokens, workers)


def _run_probes(client, journal, path, max_tokens, workers):
    from evaluation.evaluate_responses import evaluate_response
    path = Path(path)
    expected_config = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0,
                       "evaluator_sha256": sha(ROOT / "evaluation/evaluate_responses.py")}
    if path.exists():
        previous = read_rows(path)
        if all(previous.get(key) == value for key, value in expected_config.items()) and previous.get("passed") == 9:
            return previous
        raise ValueError("Existing judge probes are failed or incompatible; inspect before replacing")
    examples = [("Which city is the capital of France?", "Paris", "London"),
                ("What is 2 plus 3?", "5", "17"),
                ("What color is explicitly stated in the phrase red apple?", "red", "blue")]
    jobs = [(question, truth, prediction, expected)
            for question, truth, wrong in examples
            for prediction, expected in ((truth, 1), ("", 0), (wrong, 0))]

    def work(pair):
        index, (question, truth, prediction, expected) = pair
        wrapper = Wrapper(client, journal, f"probe:{index}")
        result = evaluate_response(wrapper, MODEL, prediction, truth, question, max_tokens, 0.)
        return {"question": question, "ground_truth": truth, "predicted_answer": prediction,
                "expected": expected, "valid": valid_judgment(result) and not wrapper.truncated, **result}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(work, enumerate(jobs)))
    passed = sum(row["valid"] and row["score"] == row["expected"] for row in results)
    result = {**expected_config, "passed": passed, "total": 9, "results": results}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if passed != 9:
        raise RuntimeError(f"Judge quality probes passed {passed}/9; grading prohibited")
    return result


def grade(args, client, journal):
    from evaluation.evaluate_responses import load_ground_truth, normalize_pages, process_item
    manifest = verify_freeze(args.freeze_dir)
    cohort = {row["sample_id"]: row for row in read_rows(args.cohort)}
    frozen = {row["sample_id"]: row for row in read_rows(args.freeze_dir / "cohort.jsonl")}
    if any(sid not in frozen or row != frozen[sid] for sid, row in cohort.items()):
        raise ValueError("Scoring cohort is not an exact subset of the frozen cohort")
    if sha(args.ground_truth_file) != manifest["dataset_sha256"]:
        raise ValueError("Ground truth differs from frozen dataset")
    exact, by_question = load_ground_truth(str(args.ground_truth_file))
    rows = read_rows(args.results_file)
    keys = set()
    for row in rows:
        key = (row["method"], row["sample_id"])
        if key in keys:
            raise ValueError(f"Duplicate generation result: {key}")
        keys.add(key)
        if row["sample_id"] not in cohort:
            raise ValueError(f"Unknown result identity: {key}")
        if not isinstance(row["predicted_answer"], str):
            raise TypeError(f"Final answer must be an extracted string: {key}")
        if row["execution_status"] not in ("success", "failed"):
            raise ValueError(f"Unknown execution status: {key}")
        sample = cohort[row["sample_id"]]["input"]
        gt = exact[(sample["doc_id"], sample["question"], normalize_pages(sample["evidence_pages"]))]
        if gt["answer"] != sample["answer"]:
            raise ValueError(f"Exact ground truth mismatch: {key}")
    prior = read_rows(args.output_file)
    latest = {(row["method"], row["sample_id"]): row for row in prior}
    jobs = []
    for row in rows:
        key = (row["method"], row["sample_id"])
        previous = latest.get(key)
        if previous:
            if previous["generation_fingerprint"] != fingerprint(row, cohort[row["sample_id"]]):
                raise ValueError(f"Generation changed since grading: {key}")
            if not previous["unresolved_judge"]:
                continue
        jobs.append(row)
    lock = threading.RLock()

    def work(row):
        sid, method = row["sample_id"], row["method"]
        sample = cohort[sid]["input"]
        previous = latest.get((method, sid), {})
        base_attempt = previous.get("attempt", -1) + 1
        for attempt in range(base_attempt, base_attempt + args.max_attempts):
            wrapper = Wrapper(client, journal, f"grade:{method}:{sid}:{attempt}")
            # No raw analysis/ori_response/error field is passed to the evaluator.
            item = {"input": sample, "final_answer": row["predicted_answer"],
                    "processed_response": row["predicted_answer"]}
            result = process_item(item, wrapper, MODEL, exact, by_question, args.max_tokens, 0., True)
            if result.get("ground_truth") != sample["answer"] or result.get("predicted_answer") != row["predicted_answer"]:
                raise RuntimeError(f"Evaluator input drift: {method}:{sid}")
            valid = valid_judgment(result) and not wrapper.truncated
            failure = row["execution_status"] != "success"
            record = {"sample_id": sid, "method": method, "group": cohort[sid]["group"],
                      "predicted_answer": row["predicted_answer"], "execution_status": row["execution_status"],
                      "generation_fingerprint": fingerprint(row, cohort[sid]),
                      "score": 0 if failure else result["score"] if valid else None,
                      "raw_judge_score": result.get("score"), "raw_result": result,
                      "unresolved_judge": not valid, "judge_truncated": wrapper.truncated,
                      "execution_failure": failure, "overlay_version": "execution_failure_zero_v1",
                      "judge_model": MODEL, "judge_max_tokens": args.max_tokens, "judge_temperature": 0,
                      "add_notanswerable": True, "attempt": attempt,
                      "evaluator_sha256": manifest["evaluator_sha256"],
                      "utc": datetime.now(timezone.utc).isoformat()}
            append(args.output_file, record, lock)
            if valid:
                break
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(work, row) for row in jobs]):
            result = future.result()
            print(json.dumps({key: result[key] for key in ("method", "sample_id", "score", "unresolved_judge")}), flush=True)
    print(json.dumps({"available_results": len(rows), "graded_now": len(jobs), "scores_file": str(args.output_file)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-file", type=Path)
    parser.add_argument("--output-file", type=Path, default=OUT / "scores.jsonl")
    parser.add_argument("--cohort", type=Path, default=OUT / "cohort.jsonl")
    parser.add_argument("--freeze-dir", type=Path, default=OUT)
    parser.add_argument("--ground-truth-file", type=Path, default=DATASET)
    parser.add_argument("--model", choices=[MODEL], required=True)
    parser.add_argument("--add_notanswerable", action="store_true", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--base-url", default="https://llm-api.net/v1")
    parser.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--requests-file", type=Path)
    parser.add_argument("--probe-file", type=Path, default=OUT / "judge_probes.json")
    parser.add_argument("--probes", action="store_true")
    args = parser.parse_args()
    if not args.probes and args.results_file is None:
        parser.error("--results-file is required unless --probes is used")
    if min(args.workers, args.max_tokens, args.max_attempts) <= 0:
        parser.error("workers, max-tokens, max-attempts must be positive")
    verify_freeze(args.freeze_dir)
    import httpx
    from openai import OpenAI
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_file.with_suffix(args.output_file.suffix + ".lock")
    with lock_path.open("a") as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(args.requests_file or args.output_file.with_suffix(".requests.jsonl"))
        with OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url,
                    timeout=120, max_retries=0,
                    http_client=httpx.Client(trust_env=False, follow_redirects=False)) as client:
            run_probes(client, journal, args.probe_file, args.max_tokens, args.workers)
            if not args.probes:
                grade(args, client, journal)


if __name__ == "__main__":
    main()
