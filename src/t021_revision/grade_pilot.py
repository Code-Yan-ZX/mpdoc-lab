"""CPU-only pilot grading bridge; prepare/finish never create an API client."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

from src.t021.judge import fingerprint, valid_judgment
from src.t021.prepare import OUT as ORIGINAL, ROOT, digest, sha, verify_freeze
from src.t021_revision.response import extract_final
from src.t021_revision.reextract import immutable_rows, read_rows, write_json

PILOT = ORIGINAL / "revision_v2/pilot"
MODEL = "gpt-6-luna"
CONFIG = dict(judge_model=MODEL, judge_max_tokens=512, judge_temperature=0, add_notanswerable=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_record(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def require_record(record):
    require(sha(record["path"]) == record["sha256"], "Bound input changed: " + record["path"])


def snapshot(path):
    """Score journals may still append; bind a complete immutable prefix."""
    path = Path(path).resolve()
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1
    prefix = raw[:end]
    rows = [(number, line, json.loads(line)) for number, line in enumerate(prefix.splitlines(), 1) if line.strip()]
    return rows, dict(path=str(path), prefix_bytes=end, prefix_sha256=hashlib.sha256(prefix).hexdigest())


def require_prefix(record):
    raw = Path(record["path"]).read_bytes()[:record["prefix_bytes"]]
    require(len(raw) == record["prefix_bytes"] and hashlib.sha256(raw).hexdigest() == record["prefix_sha256"],
            "Judge source prefix changed: " + record["path"])


def wire(path, expected):
    data = gzip.open(path, "rb").read() if str(path).endswith(".gz") else Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "Wire artifact changed: " + str(path))
    return json.loads(data)


def valid_score(score, result, cohort_row, evaluator):
    raw = score.get("raw_result")
    sample = cohort_row["input"]
    return bool(score.get("method") == result["method"] and score.get("sample_id") == result["sample_id"]
        and score.get("generation_fingerprint") == fingerprint(result, cohort_row)
        and score.get("predicted_answer") == result["predicted_answer"]
        and score.get("unresolved_judge") is False and score.get("judge_truncated") is False
        and all(score.get(key) == value for key, value in CONFIG.items())
        and score.get("evaluator_sha256") == evaluator and valid_judgment(raw)
        and raw.get("predicted_answer") == result["predicted_answer"]
        and raw.get("ground_truth") == sample["answer"] and raw.get("doc_id") == sample["doc_id"]
        and raw.get("question") == sample["question"] and raw.get("evidence_pages") == sample["evidence_pages"])


def copied_score(result, cohort_row, raw_result, source, evaluator):
    """Copy the raw decision, never the source arm's execution-zero overlay."""
    require(valid_judgment(raw_result), "Cannot reuse an invalid raw judge result")
    failed = result["execution_status"] != "success"
    return dict(sample_id=result["sample_id"], method=result["method"], group=cohort_row["group"],
        predicted_answer=result["predicted_answer"], execution_status=result["execution_status"],
        generation_fingerprint=fingerprint(result, cohort_row), score=0 if failed else raw_result["score"],
        raw_judge_score=raw_result["score"], raw_result=copy.deepcopy(raw_result), unresolved_judge=False,
        judge_truncated=False, execution_failure=failed, overlay_version="execution_failure_zero_v1",
        evaluator_sha256=evaluator, attempt=0, judgment_source=source, **CONFIG)


def verified_pilot(pilot):
    pilot = Path(pilot).resolve()
    frozen = verify_freeze(ORIGINAL)
    plan = json.loads((pilot / "plan.json").read_text())
    require(plan["cohort_freeze_sha256"] == sha(ORIGINAL / "freeze.json"), "Pilot cohort freeze differs")
    require(plan["original_freeze_sha256"] == sha(ORIGINAL / "run_freeze.json"), "Original run freeze differs")
    require(plan["parser_sha256"] == sha(ROOT / "src/t021_revision/response.py"), "Frozen pilot parser changed")
    require(plan["pilot_source_sha256"] == sha(ROOT / "src/t021_revision/pilot.py"), "Frozen pilot runner changed")
    jobs = {job["job_id"]: job for job in plan["jobs"]}
    require(len(jobs) == len(plan["jobs"]) == plan["planned_new_qa_requests"] == 16, "Pilot must have exactly 16 unique planned jobs")
    results = read_rows(pilot / "results.jsonl")
    require(len(results) == 16 and {row["job_id"] for row in results} == set(jobs), "Wait for all 16 exact pilot result IDs")
    events = read_rows(pilot / "requests.jsonl")
    starts, ends = {}, {}
    for event in events:
        require(event["event"] in ("start", "end"), "Unexpected pilot request event")
        target = starts if event["event"] == "start" else ends
        require(event["request_id"] not in target, "Duplicate pilot physical request event")
        target[event["request_id"]] = event
    require(set(starts) == set(ends) == set(jobs), "Wait for matching start/end events for every pilot job")
    cohort = {row["sample_id"]: row for row in read_rows(ORIGINAL / "cohort.jsonl")}
    cases = {case["case_id"]: case for case in plan["cases"]}
    probes = json.loads((ORIGINAL / "judge_probes.json").read_text())
    require(probes.get("passed") == probes.get("total") == 9
            and probes.get("model") == MODEL and probes.get("max_tokens") == 512 and probes.get("temperature") == 0
            and probes.get("evaluator_sha256") == frozen["evaluator_sha256"], "Original nine probes cannot be reused")
    bridge = []
    by_id = {row["job_id"]: row for row in results}
    for job_id, job in jobs.items():
        row, case = by_id[job_id], cases[job["case_id"]]
        sid = job["sample_id"]
        require(sid in cohort and case["input"] == cohort[sid]["input"], "Pilot input differs from frozen cohort")
        require(case["sample_id"] == sid and case["method"] == job["method"], "Pilot case/job identity mismatch")
        require(all(row.get(key) == job[key] for key in ("job_id", "case_id", "method", "sample_id", "arm", "payload_sha256")), "Pilot result identity/payload mismatch")
        start, end = starts[job_id], ends[job_id]
        require(start.get("job_id") == end.get("job_id") == job_id and start["request_sha256"] == end["request_sha256"] == job["payload_sha256"], "Physical pilot request differs from plan")
        wire(start["request_path"], start["request_sha256"])
        transport = end.get("status_code") == 200 and not end.get("error")
        choices = []
        if end.get("response_path"):
            try:
                response = wire(end["response_path"], end["response_sha256"])
            except json.JSONDecodeError:
                response = {}
            choices = response.get("choices", [])
        choice = choices[0] if choices else {}
        raw, finish = choice.get("message", {}).get("content") or "", choice.get("finish_reason")
        require(raw == row["raw_content"] and finish == row["finish_reason"] and transport == row["transport_success"], "Pilot raw/finish/transport is not bound to actual HTTP")
        parsed = extract_final(raw, finish_reason=finish)
        require(parsed == row["final_extraction"], "Pilot final is not produced by the frozen parser")
        result = dict(sample_id=sid, method="pilot:" + job_id, source_method=job["method"],
            pilot_job_id=job_id, case_id=job["case_id"], arm=job["arm"], purpose=case["purpose"],
            group=cohort[sid]["group"], input=cohort[sid]["input"], predicted_answer=parsed["answer"],
            execution_status="success" if transport and parsed["status"] == "success" else "failed",
            final_extraction=parsed, transport_success=transport, finish_reason=finish,
            pilot_payload_sha256=job["payload_sha256"],
            calls=row.get("calls"), reading_pages=row.get("reading_pages"), image_exposures=row.get("image_exposures"),
            elapsed_seconds=end.get("elapsed_seconds"))
        bridge.append(result)
    return frozen, cohort, bridge


def reuse_candidates(results, cohort, evaluator):
    wanted = {(row["source_method"], row["sample_id"], row["predicted_answer"]) for row in results}
    candidates, source_files, prefixes = {}, [], []
    for base in (ORIGINAL / "revision_v2", ORIGINAL):
        for method in sorted({row["source_method"] for row in results}):
            directory = base / "formal" / method
            if not (directory / "results.jsonl").exists() or not (directory / "scores.jsonl").exists():
                continue
            original_rows = {row["sample_id"]: row for row in read_rows(directory / "results.jsonl")}
            source_files.append(file_record(directory / "results.jsonl"))
            scores, prefix = snapshot(directory / "scores.jsonl")
            prefixes.append(prefix)
            latest = {}
            for line_number, line, score in scores:
                sid = score["sample_id"]
                key = method, sid, score.get("predicted_answer")
                old = original_rows.get(sid)
                if key not in wanted or not old or not valid_score(score, old, cohort[sid], evaluator):
                    continue
                if key not in latest or score["attempt"] > latest[key][0]["attempt"]:
                    latest[key] = score, dict(kind="historical_exact_raw_judgment", path=str(directory / "scores.jsonl"),
                        line=line_number, line_sha256=hashlib.sha256(line).hexdigest(), source_method=method,
                        source_sample_id=sid, source_generation_fingerprint=score["generation_fingerprint"])
            for key, value in latest.items():
                candidates.setdefault(key, value)  # Revision is preferred, then original.
    return candidates, source_files, prefixes


def verify_plan(pilot):
    grading = Path(pilot).resolve() / "grading"
    plan = json.loads((grading / "plan.json").read_text())
    for record in plan["files"] + plan["outputs"]:
        require_record(record)
    for prefix in plan["score_source_prefixes"]:
        require_prefix(prefix)
    return grading, plan


def prepare(pilot=PILOT):
    pilot = Path(pilot).resolve()
    if (pilot / "grading/plan.json").exists():
        return verify_plan(pilot)[1]
    frozen, cohort, results = verified_pilot(pilot)
    candidates, sources, prefixes = reuse_candidates(results, cohort, frozen["evaluator_sha256"])
    reused, pending, aliases = [], [], []
    representatives = {}
    for row in results:
        source_key = row["source_method"], row["sample_id"], row["predicted_answer"]
        if source_key in candidates:
            old, source = candidates[source_key]
            reused.append(copied_score(row, cohort[row["sample_id"]], old["raw_result"], source, frozen["evaluator_sha256"]))
            continue
        same_case = (row["case_id"], *source_key)
        if same_case in representatives:
            primary = representatives[same_case]
            aliases.append(dict(method=row["method"], sample_id=row["sample_id"],
                representative_method=primary["method"], representative_sample_id=primary["sample_id"],
                answer_sha256=digest(row["predicted_answer"]), execution_status=row["execution_status"],
                representative_execution_status=primary["execution_status"]))
        else:
            representatives[same_case] = row
            pending.append(row)
    grading = pilot / "grading"
    outputs = {"results.jsonl": results, "reused_scores.jsonl": reused,
               "pending_results.jsonl": pending, "aliases.jsonl": aliases}
    for name, rows in outputs.items():
        immutable_rows(grading / name, rows)
    files = [pilot / name for name in ("plan.json", "results.jsonl", "requests.jsonl")]
    files += [ROOT / "src/t021_revision/response.py", Path(__file__), ROOT / "src/t021/judge.py",
              ORIGINAL / "freeze.json", ORIGINAL / "cohort.jsonl", ORIGINAL / "judge_probes.json",
              ROOT / "evaluation/evaluate_responses.py"]
    command = ["/home/yzx/doct/artifacts/envs/mpdoc/bin/python", "-m", "src.t021.judge",
        "--results-file", str(grading / "pending_results.jsonl"), "--output-file", str(grading / "new_scores.jsonl"),
        "--requests-file", str(grading / "new_judge_requests.jsonl"), "--cohort", str(ORIGINAL / "cohort.jsonl"),
        "--probe-file", str(ORIGINAL / "judge_probes.json"), "--model", MODEL, "--add_notanswerable", "--workers", "12", "--max-tokens", "512"]
    plan = dict(version="T021_pilot_grading_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        expected_jobs=16, reused_jobs=len(reused), pending_unique_jobs=len(pending), alias_jobs=len(aliases),
        evaluator_sha256=frozen["evaluator_sha256"], files=[file_record(path) for path in files] + sources,
        score_source_prefixes=prefixes, outputs=[file_record(grading / name) for name in outputs],
        frozen_judge_command=command if pending else [], new_probe_calls=0,
        note="Diagnostic pilot only; raw verdicts reused by exact source method/sample/text. Every arm recomputes its own execution-zero overlay.")
    write_json(grading / "plan.json", plan)
    return plan


def judge_cost(path, pending):
    events = read_rows(path)
    starts = {event["request_id"]: event for event in events if event["event"] == "request_start"}
    ends = {event["request_id"]: event for event in events if event["event"] == "request_end"}
    require(len(starts) + len(ends) == len(events) and set(starts) == set(ends), "New judge journal has duplicates or unfinished calls")
    for event in starts.values():
        require(any(event["label"].startswith(f"grade:{row['method']}:{row['sample_id']}:") for row in pending), "Unplanned new judge request/probe")
        require(ends[event["request_id"]]["label"] == event["label"], "New judge start/end labels differ")
    known = [event for event in ends.values() if event.get("response", {}).get("usage")]
    return dict(physical_requests=len(starts), new_probe_requests=0,
        transport_failed_requests=sum(not event.get("success") for event in ends.values()),
        usage_unknown_request_ids=[rid for rid, event in ends.items() if not event.get("response", {}).get("usage")],
        known_prompt_tokens=sum(event["response"]["usage"].get("prompt_tokens", 0) for event in known),
        known_completion_tokens=sum(event["response"]["usage"].get("completion_tokens", 0) for event in known),
        elapsed_seconds=sum(event.get("seconds", 0) for event in ends.values()))


def finish(pilot=PILOT):
    grading, plan = verify_plan(pilot)
    frozen, cohort, actual = verified_pilot(pilot)
    results = read_rows(grading / "results.jsonl")
    require(results == actual, "Grading inputs no longer represent actual pilot finals")
    index = {(row["method"], row["sample_id"]): row for row in results}
    pending = read_rows(grading / "pending_results.jsonl")
    wanted = {(row["method"], row["sample_id"]) for row in pending}
    new = {}
    for score in read_rows(grading / "new_scores.jsonl"):
        key = score["method"], score["sample_id"]
        require(key in wanted, "Judge output contains an unplanned job")
        require(key not in new or score["attempt"] > new[key]["attempt"], "Non-increasing judge attempt")
        new[key] = score
    require(set(new) == wanted, "Pending pilot judgments are incomplete")
    for key, score in new.items():
        require(valid_score(score, index[key], cohort[key[1]], plan["evaluator_sha256"]), "Unresolved or incompatible new pilot judgment")
    costs = judge_cost(grading / "new_judge_requests.jsonl", pending)
    require(not pending or costs["physical_requests"] >= len(pending), "New scores lack physical judge requests")
    complete = {(row["method"], row["sample_id"]): row for row in read_rows(grading / "reused_scores.jsonl")}
    for key, score in new.items():
        complete[key] = copied_score(index[key], cohort[key[1]], score["raw_result"],
            dict(kind="new_pilot_judgment", source_method=key[0], source_sample_id=key[1],
                 file=str(grading / "new_scores.jsonl"), file_sha256=sha(grading / "new_scores.jsonl")), frozen["evaluator_sha256"])
    for alias in read_rows(grading / "aliases.jsonl"):
        key = alias["method"], alias["sample_id"]
        primary = alias["representative_method"], alias["representative_sample_id"]
        require(primary in complete and index[key]["predicted_answer"] == index[primary]["predicted_answer"], "Pilot alias answer differs")
        complete[key] = copied_score(index[key], cohort[key[1]], complete[primary]["raw_result"],
            dict(kind="same_case_exact_answer_alias", representative_method=primary[0], representative_sample_id=primary[1]), frozen["evaluator_sha256"])
    require(set(complete) == set(index) and len(complete) == 16, "Pilot merged grading is not exactly 16 jobs")
    merged = [complete[(row["method"], row["sample_id"])] for row in results]
    immutable_rows(grading / "scores.jsonl", merged)
    arms = defaultdict(list)
    for row in results:
        arms[row["arm"]].append(row)
    arm_metrics = {}
    for arm, rows in arms.items():
        successes = sum(row["execution_status"] == "success" for row in rows)
        correct = sum(complete[(row["method"], row["sample_id"])]["score"] for row in rows)
        arm_metrics[arm] = dict(count=len(rows), execution_successes=successes,
            execution_success_rate=successes / len(rows), correct=correct, accuracy=correct / len(rows))
    summary = dict(version="T021_pilot_grading_v1", complete=True, count=16,
        historical_reused_jobs=plan["reused_jobs"], same_answer_alias_jobs=plan["alias_jobs"],
        newly_judged_unique_jobs=plan["pending_unique_jobs"], new_judge_cost=costs,
        additional_generation_calls=0, historical_judge_cost_charged_again=0,
        arm_diagnostics=arm_metrics, scores=file_record(grading / "scores.jsonl"),
        note="Exploratory execution diagnostic only; correctness is the unchanged judge verdict with each arm's own execution-failure zero overlay. No automatic expansion.")
    write_json(grading / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "finish"))
    parser.add_argument("--pilot-dir", type=Path, default=PILOT)
    args = parser.parse_args()
    result = prepare(args.pilot_dir) if args.action == "prepare" else finish(args.pilot_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
