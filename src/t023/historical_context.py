"""Read-only historical SD/legacy-SDP pairing; no model or judge requests.

This is observational context for the already frozen summary-swap pilot. It
does not select pilot cases, alter generation parameters, or estimate a causal
contribution from summaries. Candidate cache order is not prompt page order.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T023/historical_context.json"
HISTORY = ROOT / "research/results/T021"
EVALUATOR_SHA256 = "f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21"
METHODS = ("sd", "sdp")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def index(values, label):
    found = {}
    for row in values:
        sid = row["sample_id"]
        if sid in found:
            raise ValueError(f"Duplicate {label} sample: {sid}")
        found[sid] = row
    return found


def first(events, event):
    return next((row for row in events if row.get("event") == event), None)


def pages(value):
    if not isinstance(value, list) or any(type(p) is not int for p in value):
        raise ValueError("Historical page labels must be integer lists")
    if len(value) != len(set(value)):
        raise ValueError("Historical page labels contain duplicates")
    return value


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n) if n else 1.


def pair_summary(ids, values):
    wins = [sid for sid in ids if values["sdp"][sid] > values["sd"][sid]]
    losses = [sid for sid in ids if values["sdp"][sid] < values["sd"][sid]]
    correct = {method: sum(values[method][sid] for sid in ids) for method in METHODS}
    n = len(ids)
    return dict(n=n, correct=correct,
                accuracy={m: correct[m]/n if n else None for m in METHODS},
                sdp_only_correct=len(wins), sd_only_correct=len(losses),
                both_correct=sum(values["sdp"][s] == values["sd"][s] == 1 for s in ids),
                both_wrong=sum(values["sdp"][s] == values["sd"][s] == 0 for s in ids),
                net_sdp_minus_sd_correct=len(wins)-len(losses),
                delta=(len(wins)-len(losses))/n if n else None,
                exact_mcnemar_p=exact_mcnemar(len(wins), len(losses)) if n else None,
                win_ids=wins, loss_ids=losses)


def verify_score(result, score, case, method):
    expected = digest(dict(sample_id=result["sample_id"], method=method,
                           predicted_answer=result["predicted_answer"],
                           execution_status=result["execution_status"],
                           input_sha256=case["input_sha256"]))
    if (result.get("method") != method or score.get("method") != method
            or result["input"] != case["input"]
            or score.get("generation_fingerprint") != expected
            or score.get("predicted_answer") != result["predicted_answer"]
            or score.get("execution_status") != result["execution_status"]
            or score.get("unresolved_judge") is not False
            or type(score.get("score")) not in (int, float) or score["score"] not in (0, 1)
            or score.get("judge_model") != "gpt-6-luna"
            or score.get("judge_max_tokens") != 512
            or score.get("judge_temperature") != 0
            or score.get("add_notanswerable") is not True
            or score.get("evaluator_sha256") != EVALUATOR_SHA256):
        raise ValueError(f"Historical score binding failed: {method}:{case['sample_id']}")
    if score.get("execution_failure"):
        if result["execution_status"] != "failed" or score["score"] != 0:
            raise ValueError("Invalid historical execution-zero overlay")
        return
    raw, sample = score.get("raw_result", {}), case["input"]
    explanation = json.loads(raw.get("explanation", "null"))
    if (result["execution_status"] != "success" or score.get("judge_truncated")
            or not isinstance(explanation, dict)
            or type(explanation.get("binary_correctness")) not in (int, float)
            or explanation["binary_correctness"] != score["score"]
            or raw.get("score") != score["score"] or score.get("raw_judge_score") != score["score"]
            or raw.get("predicted_answer") != result["predicted_answer"]
            or raw.get("doc_id") != sample["doc_id"] or raw.get("question") != sample["question"]
            or raw.get("ground_truth") != sample["answer"]
            or tuple(raw.get("evidence_pages", [])) != tuple(sample.get("evidence_pages", []))):
        raise ValueError(f"Historical raw judgment invalid: {method}:{case['sample_id']}")


def analyze(output):
    inputs = {}

    def bind(path):
        path = Path(path).resolve()
        inputs[str(path)] = sha(path)
        return path

    cohort = index(rows(bind(HISTORY / "cohort.jsonl")), "cohort")
    if len(cohort) != 1091:
        raise ValueError("Expected all 1091 frozen cases; no exclusions allowed")
    evaluator = bind(ROOT / "evaluation/evaluate_responses.py")
    if inputs[str(evaluator)] != EVALUATOR_SHA256:
        raise ValueError("Standing evaluator changed")
    bind(Path(__file__))
    source_evidence = []
    expected_line = "for page_num, page_data in sorted(page_summaries.items(), key=lambda x: int(x[0])):"
    for method, source in (("sd", Path("/home/yzx/doct/artifacts/SimpleDoc/modules/step02_page_retrieval.py")),
                           ("sdp", ROOT / "modules/step02_page_retrieval.py")):
        source = bind(source)
        matches = [i for i, line in enumerate(source.read_text().splitlines(), 1) if line.strip() == expected_line]
        if len(matches) != 1:
            raise ValueError(f"Expected numerical page-block ordering was not found: {source}")
        source_evidence.append(dict(method=method, path=str(source), sha256=sha(source),
                                    line=matches[0], code=expected_line))
    data, values, counters = {}, {}, {}
    for method in METHODS:
        results = index(rows(bind(HISTORY / f"revision_v2/formal/{method}/results.jsonl")), method+" results")
        scores = index(rows(bind(HISTORY / f"revision_v2/formal/{method}/scores.jsonl")), method+" scores")
        if results.keys() != cohort.keys() or scores.keys() != cohort.keys():
            raise ValueError("Historical identities do not exactly match the full frozen cohort")
        request_rows = rows(bind(HISTORY / f"formal/{method}/requests.jsonl"))
        requests = defaultdict(list)
        request_ends = {}
        for row in request_rows:
            if row.get("event") == "start":
                if row.get("method") != method or row["sample_id"] not in cohort:
                    raise ValueError("Unknown historical physical request identity")
                requests[row["sample_id"]].append(row)
            elif row.get("event") == "end":
                if row["request_id"] in request_ends:
                    raise ValueError("Duplicate physical request completion")
                request_ends[row["request_id"]] = row
        data[method], values[method], counters[method] = {}, {}, Counter()
        for sid, case in cohort.items():
            result, score = results[sid], scores[sid]
            verify_score(result, score, case, method)
            values[method][sid] = score["score"]
            trace_path = Path(result["trace_path"])
            actual_hash = sha(trace_path)
            if actual_hash != result["trace_sha256"]:
                raise ValueError(f"Historical trace hash mismatch: {method}:{sid}")
            trace = json.loads(trace_path.read_text())
            counters[method]["trace_hash_verified"] += 1
            if "sample_id" in trace:
                if (trace["sample_id"] != sid or trace.get("method") != method
                        or trace.get("input") != {k: case["input"][k] for k in ("doc_id", "question")}):
                    raise ValueError(f"Trace identity differs: {method}:{sid}")
                counters[method]["trace_embedded_identity_verified"] += 1
            events = trace.get("trace", [])
            candidate, qa, images, qa_raw = [first(events, kind) for kind in
                                            ("candidates", "qa_input", "qa_images", "qa_raw")]
            if candidate and candidate.get("question_used") != case["input"]["question"]:
                raise ValueError("First historical retrieval used a different question")
            candidate_pages = pages(candidate["candidates"]) if candidate else None
            qa_pages = pages(qa["image_physical_pages"]) if qa else None
            ordered_requests = sorted(requests[sid], key=lambda r: r["started_unix"])
            response_matches = [r for r in ordered_requests if qa_raw and qa_raw.get("raw_content") and any(
                choice.get("message", {}).get("content") == qa_raw["raw_content"]
                for choice in request_ends.get(r["request_id"], {}).get("choices", []))]
            image_matches = [r for r in ordered_requests if images and images.get("image_sha256")
                             and images["image_sha256"] == [i["sha256"] for i in r["images"]]]
            qa_request = (image_matches[0] if image_matches else
                          response_matches[0] if len(response_matches) == 1 else None)
            image_match = False
            qa_response_binding = None
            if qa:
                if (not images or not qa_request or qa_pages != qa["pages_for_qa"]
                        or qa_pages != images["image_physical_pages"]
                        or qa_pages != images["pages_for_qa"]
                        or images["image_sha256"] != [i["sha256"] for i in qa_request["images"]]
                        or len(qa_pages) != qa_request["image_count"]):
                    raise ValueError(f"First QA image labels/order do not match physical request ledger: {method}:{sid}")
                image_match = True
                counters[method]["first_qa_trace_images_match_request_ledger"] += 1
                qa_end = request_ends.get(qa_request["request_id"], {})
                if qa_raw and qa_raw.get("raw_content"):
                    if qa_request not in response_matches:
                        raise ValueError("First QA raw answer differs from its physical response")
                    qa_response_binding = "raw_answer_matches_physical_response"
                elif (qa_end.get("server_error") or qa_end.get("error") or
                      qa_end.get("status_code", 200) >= 400):
                    qa_response_binding = "raw_none_with_recorded_physical_failure"
                else:
                    raise ValueError("Missing first QA raw answer lacks a recorded physical failure")
                counters[method][qa_response_binding] += 1
                counters[method]["zero_image_qa" if not qa_pages else "image_bearing_qa"] += 1
            elif qa_request or any(r.get("image_count", 0) for r in requests[sid]):
                raise ValueError(f"Physical QA has no corresponding trace QA: {method}:{sid}")
            data[method][sid] = dict(
                trace_path=str(trace_path), trace_sha256=actual_hash, trace_hash_verified=True,
                score=score["score"], execution_status=result["execution_status"],
                first_candidate_pages=candidate_pages,
                first_candidate_source=candidate.get("candidate_source") if candidate else None,
                first_qa_physical_page_order=qa_pages,
                first_qa_request_id=qa_request.get("request_id") if qa_request else None,
                first_qa_status_code=request_ends.get(qa_request["request_id"], {}).get("status_code") if qa_request else None,
                first_qa_response_binding=qa_response_binding,
                qa_trace_image_hashes_match_request_ledger=image_match)
    buckets, pairs = defaultdict(list), []
    qa_same_order, qa_same_set, qa_different_set, qa_missing = [], [], [], []
    candidate_same_metadata_order = []
    for sid in cohort:
        sd, sdp = data["sd"][sid], data["sdp"][sid]
        candidates = [r["first_candidate_pages"] for r in (sd, sdp)]
        if any(p is None for p in candidates):
            bucket = "missing"
        else:
            bucket = "same_set" if set(candidates[0]) == set(candidates[1]) else "different_set"
            if candidates[0] == candidates[1]:
                candidate_same_metadata_order.append(sid)
        buckets[bucket].append(sid)
        qa_pages = [r["first_qa_physical_page_order"] for r in (sd, sdp)]
        if any(p is None for p in qa_pages):
            qa_missing.append(sid)
        else:
            if qa_pages[0] == qa_pages[1]:
                qa_same_order.append(sid)
            (qa_same_set if set(qa_pages[0]) == set(qa_pages[1]) else qa_different_set).append(sid)
        pairs.append(dict(sample_id=sid, doc_id=cohort[sid]["input"]["doc_id"],
                          candidate_set_bucket=bucket, sd=sd, sdp=sdp))
    for path, expected in inputs.items():
        if sha(path) != expected:
            raise ValueError(f"Historical input changed during analysis: {path}")
    result = dict(
        version="T023_historical_observation_v1", analysis_kind="historical_observation_only",
        reproduction_command="/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.historical_context",
        input_sha256=inputs, trace_verification={m: dict(counters[m]) for m in METHODS},
        original_full_pairing=pair_summary(list(cohort), values),
        candidate_set_buckets={name: dict(pair_summary(buckets[name], values), sample_ids=buckets[name])
                               for name in ("same_set", "different_set", "missing")},
        first_qa_page_agreement=dict(
            n_total=len(cohort), n_comparable=len(qa_same_set)+len(qa_different_set),
            same_order_n=len(qa_same_order), same_set_n=len(qa_same_set),
            different_set_n=len(qa_different_set), missing_n=len(qa_missing),
            same_order_ids=qa_same_order, same_set_ids=qa_same_set,
            different_set_ids=qa_different_set, missing_ids=qa_missing),
        candidate_order_interpretation=dict(
            metadata_identical_order_n=len(candidate_same_metadata_order),
            metadata_identical_order_ids=candidate_same_metadata_order,
            comparable_pairs=len(cohort)-len(buckets["missing"]),
            source_evidence=source_evidence,
            note="Both retrieval formatters sort page blocks by numeric page ID. Cache/live ranking order differences do not show different presented page-block order. Same sets imply the same numerical page-ID order, while summary text may differ."),
        new_generation_requests=0, new_judge_requests=0, per_case=pairs,
        limitations=[
            "All 1091 historical pairs are retained, including the two documents excluded prospectively from the separate T023 pilot because of source anomalies.",
            "Scores are fixed T021-v2 results, bound to their original final answers and standing-judge raw records or recorded execution-zero overlays.",
            "Candidate buckets use the first recorded candidates event; they do not condition on historical correctness.",
            "First QA pages describe the first physical attempt, including failed attempts. Ordered image hashes identify the corresponding request; a nonempty raw answer must match its response, and a missing raw answer must have a recorded physical failure. Zero-image QA calls are identified by exact raw-response matching and retained as empty page lists, not treated as missing.",
            "Full compressed request bodies are not reopened; the physical request ledgers themselves are SHA-256-bound inputs.",
            "The historical systems also differ in candidate retrieval, summary resources, retries and page caps. Equal candidate sets do not hold those other factors fixed.",
            "These observations establish association only. They cannot quantify summary contribution, explain a percentage of the historical advantage, or replace the frozen paired intervention.",
            "This script never reads or modifies T023 pilot membership, parameters, generations, judgments or frozen source files."])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    result = analyze(args.output)
    print(json.dumps(dict(output=str(args.output), pairing=result["original_full_pairing"],
                          buckets={k: {f: v[f] for f in ("n", "sdp_only_correct", "sd_only_correct", "net_sdp_minus_sd_correct")}
                                   for k, v in result["candidate_set_buckets"].items()},
                          qa={k: v for k, v in result["first_qa_page_agreement"].items() if not k.endswith("ids")},
                          trace_verification=result["trace_verification"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
