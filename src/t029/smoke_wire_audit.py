"""Independent read-only wire gate for the frozen T029116-job smoke.

No model or judge client is instantiated. Original-renderer PNG hashes are
linked through per-exposure provenance to actual canonical wire pixels. The
separate actual-input audit owns independent PDF rerendering and factor checks.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path

from src.t029 import runner as r
from src.t021_revision.response import extract_final


def readiness(output):
    output = Path(output)
    plan = json.loads((output / "plan.json").read_text())
    state_path = output / "driver_state.json"
    if not state_path.exists():
        return dict(ready=False, reason="driver state absent")
    state = json.loads(state_path.read_text())
    if state.get("stage") != "waiting_for_smoke_audits":
        return dict(ready=False, reason="driver has not completed smoke", stage=state.get("stage"))
    expected = {(sid, 1, arm) for sid in plan["smoke_ids"] for arm in plan["arms"]}
    values = [row for arm in plan["arms"] for row in r.rows(r.job_dir(output, arm, 1) / "results.jsonl")]
    found = {(row["sample_id"], row["replica"], row["arm"]) for row in values}
    if found != expected or len(values) != len(expected):
        return dict(ready=False, reason="smoke results incomplete/duplicate", results=len(values), expected=len(expected))
    events = r.rows(output / "physical_requests.jsonl")
    starts = {event["request_id"] for event in events if event["event"] == "start"}
    ends = {event["request_id"] for event in events if event["event"] == "end"}
    return dict(ready=starts == ends, reason=None if starts == ends else "physical requests unsettled",
                jobs=len(values), physical_calls=len(starts))


def audit(output):
    output = Path(output)
    ready = readiness(output)
    if not ready["ready"]:
        raise RuntimeError(json.dumps(ready))
    from PIL import Image
    checks = []

    def check(value, label):
        if not value:
            raise AssertionError(label)
        checks.append(label)

    plan = json.loads((output / "plan.json").read_text())
    freeze = json.loads((output / "freeze.json").read_text())
    plan_hash, freeze_hash = r.sha((output / "plan.json").read_bytes()), r.sha((output / "freeze.json").read_bytes())
    check(plan_hash == freeze["plan_sha256"], "current_plan_matches_freeze")
    for path, expected_hash in r.bindings(freeze["sources"]):
        check(r.sha(r.resolve(path).read_bytes()) == expected_hash, "frozen_source:" + path)
    cases = {case["sample_id"]: case for case in r.rows(output / "cohort.jsonl")}
    expected = {(sid, 1, arm) for sid in plan["smoke_ids"] for arm in plan["arms"]}
    check(len(expected) == 116, "exactly116_smoke_jobs")
    physical = r.rows(output / "physical_requests.jsonl")
    starts, ends = {}, {}
    for event in physical:
        target = starts if event["event"] == "start" else ends
        check(event["request_id"] not in target, "unique_physical_event:" + event["request_id"] + event["event"])
        target[event["request_id"]] = event
    check(starts.keys() == ends.keys(), "all_physical_requests_settled")
    budget = json.loads((output / "physical_budget.json").read_text())
    check(budget["reserved"] == len(starts) and budget["plan_sha256"] == plan_hash, "durable_budget_matches_physical_starts")
    check(len(starts) <= budget["limit"] == plan["config"]["max_physical_calls"], "physical_budget_obeyed")
    metadata = {}
    physical_tokens = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    for request_id, end in ends.items():
        start = starts[request_id]
        check(end["outcome"] == "response_received", "known_outcome:" + request_id)
        check(end["sample_id"] in plan["smoke_ids"] and end["replica"] == 1, "physical_smoke_scope:" + request_id)
        check(start["request_wire"] == end["request_wire"], "start_end_wire:" + request_id)
        request_body, response_body = r.read_wire(end["request_wire"]), r.read_wire(end["response_wire"])
        payload, response = json.loads(request_body), json.loads(response_body)
        check(r.sha(request_body) == end["request_sha256"], "actual_full_request_hash:" + request_id)
        check(end["request_wire"]["path"].startswith(str(r.resolve(plan["config"]["artifact_dir"]) / "wire")), "fresh_T029_wire_only:" + request_id)
        check(end["choices"] == response.get("choices") and end["usage"] == response.get("usage"), "raw_response_choices_usage:" + request_id)
        case = cases[end["sample_id"]]
        gpu = r.assigned_gpu(case, 1)
        endpoint = r.endpoint_for(plan["config"], case, 1)
        check(end["gpu_id"] == gpu and end["endpoint"] == endpoint and start["url"] == endpoint + "/chat/completions", "actual_assigned_GPU_endpoint:" + request_id)
        check(payload["seed"] == r.seed_for(plan["config"], case, 1), "actual_seed:" + request_id)
        check(payload["model"] == "docmemo-model" and payload["max_tokens"] == 16384 and payload["chat_template_kwargs"]["enable_thinking"] is False, "common_model_budget_thinking:" + request_id)
        stage = end["stage"]
        check(payload["temperature"] == (.6 if stage == "retrieval" else .1) and payload["top_p"] == (.95 if stage == "retrieval" else .001), "stage_sampling:" + request_id)
        images = []
        for message in payload["messages"]:
            if not isinstance(message.get("content"), list):
                continue
            for part in message["content"]:
                if part.get("type") == "image_url":
                    original = base64.b64decode(part["image_url"]["url"].split(";base64,", 1)[1], validate=True)
                    with Image.open(BytesIO(original)) as image:
                        check(image.mode == "RGB" and image.format == "PNG", "wire_is_RGB_PNG:" + request_id)
                        images.append(dict(sha256=r.sha(original), bytes=len(original), width=image.width,
                                           height=image.height, decoded_rgb_sha256=r.sha(image.tobytes())))
        check([dict(sha256=image["sha256"], bytes=image["bytes"]) for image in images] == end["images"], "wire_PNG_hashes_match_physical_log:" + request_id)
        check(len(images) == end["image_count"], "wire_image_count:" + request_id)
        metadata[request_id] = dict(images=images, choices=response.get("choices") or [],
                                   messages=payload["messages"] if stage == "retrieval" else None)
        for field in physical_tokens:
            physical_tokens[field] += (end.get("usage") or {}).get(field, 0)
    results, exposures = {}, {}
    for arm in plan["arms"]:
        destination = r.job_dir(output, arm, 1)
        for result in r.rows(destination / "results.jsonl"):
            key = result["sample_id"], result["replica"], result["arm"]
            check(key in expected and key not in results, "unique_planned_smoke_result:" + str(key))
            results[key] = result
        events = r.rows(destination / "requests.jsonl")
        logical_starts = {event["logical_id"]: event for event in events if event["event"] == "start"}
        logical_ends = {event["logical_id"]: event for event in events if event["event"] == "end"}
        check(logical_starts.keys() == logical_ends.keys(), "logical_requests_settled:" + arm)
        check(len(logical_starts) + len(logical_ends) == len(events), "logical_request_uniqueness:" + arm)
        for event in logical_ends.values():
            key = event["sample_id"], event["replica"], event["arm"]
            check(key in expected, "logical_smoke_scope:" + str(key))
            exposures.setdefault(key, {})
            check(event["stage"] not in exposures[key], "single_attempt_per_stage:" + str(key))
            exposures[key][event["stage"]] = event
    check(results.keys() == expected, "all116_results_present")
    for key, result in results.items():
        sid, replica, arm = key
        case = cases[sid]
        check(result["input"] == case["input"] and set(result["input"]) == {"doc_id", "question"}, "public_model_input_only:" + str(key))
        check(result["plan_sha256"] == plan_hash and result["gpu_id"] == r.assigned_gpu(case, replica), "result_identity_GPU:" + str(key))
        check(r.sha(Path(result["trace_path"]).read_bytes()) == result["trace_sha256"], "trace_hash:" + str(key))
        trace = json.loads(Path(result["trace_path"]).read_text())
        stages = exposures[key]
        check("retrieval" in stages and set(stages) <= {"retrieval", "qa"}, "effective_prefix_stages:" + str(key))
        check(result["logical_calls"] == len(stages), "logical_count:" + str(key))
        check(result["physical_calls"] == sum(event["physical"] for event in stages.values()) and result["reused_calls"] == sum(event["reused"] for event in stages.values()), "physical_and_reuse_count:" + str(key))
        for stage, event in stages.items():
            request_id = event["physical_request_id"]
            check(request_id in ends, "reuse_has_real_T029_origin:" + str(key) + stage)
            origin = ends[request_id]
            check(event["request_wire"] == origin["request_wire"] and event["response_wire"] == origin["response_wire"] and event["request_sha256"] == origin["request_sha256"], "reuse_exact_full_request_and_response:" + str(key) + stage)
            check(event["sample_id"] == origin["sample_id"] and event["replica"] == origin["replica"] and event["gpu_id"] == origin["gpu_id"], "reuse_same_case_replica_GPU:" + str(key) + stage)
            cache_key = r.sha(r.encoded(dict(plan=plan_hash, replica=replica, sample=sid, gpu_id=event["gpu_id"], stage=stage, endpoint=event["endpoint"], body_sha256=event["request_sha256"])))
            check(cache_key == event["payload_cache_key"], "full_body_cache_key:" + str(key) + stage)
            cached = json.loads((output / "response_cache" / (cache_key + ".json")).read_text())
            check(cached["physical_request_id"] == request_id and cached["response_wire"] == origin["response_wire"], "cache_origin_binding:" + str(key) + stage)
            check(len(event["image_provenance"]) == len(metadata[request_id]["images"]), "image_provenance_count:" + str(key) + stage)
            for provenance, image in zip(event["image_provenance"], metadata[request_id]["images"]):
                check(provenance["canonical_png_sha256"] == image["sha256"] and provenance["decoded_rgb_sha256"] == image["decoded_rgb_sha256"]
                      and provenance["width"] == image["width"] and provenance["height"] == image["height"], "canonical_PNG_and_actual_RGB_pixels:" + str(key) + stage)
        qa = stages.get("qa")
        choices = metadata[qa["physical_request_id"]]["choices"] if qa else []
        finish = choices[0].get("finish_reason") if choices else None
        raw = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        parsed = extract_final(raw, finish_reason=finish)
        check(result["final_extraction"] == parsed and result["predicted_answer"] == parsed["answer"], "v2_bound_to_actual_QA_response:" + str(key))
        check(result["execution_status"] == ("success" if parsed["status"] == "success" else "failed"), "v2_execution_failure_retained:" + str(key))
        if qa:
            image_trace = next(event for event in trace["trace"] if event["event"] == "qa_images")
            check(image_trace["image_sha256"] == [image["original_png_sha256"] for image in qa["image_provenance"]], "original_renderer_hash_to_provenance:" + str(key))
            check(len(result["pages_for_qa"]) == qa["image_count"], "physical_images_match_actual_page_labels:" + str(key))
            if arm in r.ARMS:
                s, c, p = r.arm_values(arm)
                retrieval_message = trace["retriever_messages"][-1]["content"]
                retrieval_message = json.loads(retrieval_message) if isinstance(retrieval_message, str) else retrieval_message
                check(image_trace["requested_pages"] == (retrieval_message["relevant_pages"][:9] if p else retrieval_message["relevant_pages"]), "P_exact_selected_order:" + str(key))
                check(not p or qa["image_count"] <= 9, "P9_cap_obeyed:" + str(key))
            else:
                check(qa["image_count"] <= 9, "bridge9_cap_obeyed:" + str(key))
    for sid in plan["smoke_ids"]:
        for s in (0, 1):
            for c in (0, 1):
                low, high = exposures[sid, 1, f"s{s}c{c}p0"]["retrieval"], exposures[sid, 1, f"s{s}c{c}p1"]["retrieval"]
                check(low["request_sha256"] == high["request_sha256"] and low["physical_request_id"] == high["physical_request_id"], f"P_navigation_one_physical_generation:{sid}:s{s}c{c}")
    check(sum(result["physical_calls"] for result in results.values()) == len(starts), "physical_cost_partition")
    for field, tokens in physical_tokens.items():
        check(sum(result[field] for result in results.values()) == tokens, "physical_token_cost_partition:" + field)
    proof = dict(version="T029_independent_smoke_wire_audit_v1", passed=True, plan_sha256=plan_hash,
                 freeze_sha256=freeze_hash, created_utc=datetime.now(timezone.utc).isoformat(), assertions=len(checks),
                 sample_ids=plan["smoke_ids"], jobs=116, physical_calls=len(starts),
                 logical_exposures=sum(len(value) for value in exposures.values()),
                 reused_exposures=sum(result["reused_calls"] for result in results.values()),
                 generation_tokens=physical_tokens, no_API_calls_by_auditor=True, accuracy_not_examined=True,
                 original_PNG_to_canonical_pixels_verified=True,
                 independent_PDF_rerender_scope="Separate smoke_actual_audit gate; this audit verifies original renderer trace hash through provenance to actual wire pixels.",
                 audit_source_sha256=r.sha(Path(__file__).read_bytes()), checks=checks)
    # Last mutation: the driver may start the full run immediately after this
    # atomic gate appears. Do not read live generation ledgers after publication.
    r.save(output / "smoke_wire_audit.json", proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=r.OUT)
    parser.add_argument("--check-ready", action="store_true")
    args = parser.parse_args()
    if args.check_ready:
        print(json.dumps(readiness(args.output)))
    else:
        result = audit(args.output)
        print(json.dumps({key: value for key, value in result.items() if key != "checks"}))


if __name__ == "__main__":
    main()
