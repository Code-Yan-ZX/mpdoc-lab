"""Independent terminal audit of the fixed T028 experiment, with no API calls.

Wait for the generation-complete sentinel and all planned generations/scores
before invoking this module. ``--check-ready`` only reports readiness and never
writes a failed final audit while generation or grading is still in progress.
The auditor reads original judge labels; it never judges answer correctness.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path

from src.t028 import runner
from src.t021_revision.response import extract_final

ROOT = runner.ROOT
OUT = runner.OUT
ARMS = runner.ARMS


def digest(value):
    # Independent implementation of the standing compact canonical serializer.
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    digest_value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest_value.update(block)
    return digest_value.hexdigest()


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise RuntimeError(f"Append in flight: {path}")
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def arm(bits):
    return f"s{bits[0]}c{bits[1]}p{bits[2]}"


def coefficients():
    """Independent inclusion-exclusion construction, not analyze.contrasts."""
    result = {}
    for name in ARMS:
        result[f"accuracy_{name}"] = {name: 1}
    result["endpoint_local_minus_SD"] = {"s1c1p1": 1, "s0c0p0": -1}
    names = ("S", "C", "P")
    for size in (1, 2, 3):
        for indices in itertools.combinations(range(3), size):
            mapping = {}
            for bits in itertools.product((0, 1), repeat=size):
                values = [0, 0, 0]
                for index, bit in zip(indices, bits):
                    values[index] = bit
                mapping[arm(values)] = (-1) ** (size - sum(bits))
            result["anchor_" + "x".join(names[index] for index in indices)] = mapping
    for index, name in enumerate(names):
        others = [other for other in range(3) if other != index]
        marginal = defaultdict(float)
        for settings in itertools.product((0, 1), repeat=2):
            low = [0, 0, 0]
            for other, bit in zip(others, settings):
                low[other] = bit
            high = low.copy()
            high[index] = 1
            mapping = {arm(high): 1, arm(low): -1}
            key = f"simple_{name}_given_{names[others[0]]}{settings[0]}_{names[others[1]]}{settings[1]}"
            result[key] = mapping
            for cell, value in mapping.items():
                marginal[cell] += value / 4
        result[f"marginal_{name}"] = dict(marginal)
    return result


def ready(output):
    output = Path(output)
    try:
        plan = json.loads((output / "plan.json").read_text())
        cases = read_rows(output / "cohort.jsonl")
        expected = {(case["sample_id"], repetition, cell) for case in cases
                    for repetition in case["replicas"] for cell in ARMS}
        sentinel_path = output / "generation_complete.json"
        if not sentinel_path.exists():
            return dict(ready=False, reason="generation_complete sentinel absent")
        sentinel = json.loads(sentinel_path.read_text())
        if not (sentinel.get("completed") is True and sentinel.get("expected_jobs") == len(expected)
                and sentinel.get("plan_sha256") == file_hash(output / "plan.json")):
            return dict(ready=False, reason="generation_complete sentinel identity differs")
        results = [row for repetition in plan["config"]["repeats"] for cell in ARMS
                   for row in read_rows(runner.job_dir(output, cell, repetition) / "results.jsonl")]
        scores = read_rows(output / "judgments.jsonl")
        keys = lambda values: {(row["sample_id"], row["replica"], row["arm"]) for row in values}
        if keys(results) != expected or len(results) != len(expected):
            return dict(ready=False, reason="generation results incomplete/duplicate", results=len(results), expected=len(expected))
        if keys(scores) != expected or len(scores) != len(expected):
            return dict(ready=False, reason="judgments incomplete/duplicate", scores=len(scores), expected=len(expected))
        for name, start_name, end_name in (("physical_requests.jsonl", "start", "end"),
                                           ("judge_requests.jsonl", "request_start", "request_end")):
            events = read_rows(output / name)
            starts = {event["request_id"] for event in events if event["event"] == start_name}
            ends = {event["request_id"] for event in events if event["event"] == end_name}
            if starts != ends:
                return dict(ready=False, reason=f"unsettled {name}")
        if not (output / "metrics.json").exists():
            return dict(ready=False, reason="final metrics absent")
        metrics = json.loads((output / "metrics.json").read_text())
        if metrics.get("generated_logical_results") != len(expected) or metrics.get("saved_judgments") != len(expected):
            return dict(ready=False, reason="metrics not final")
        return dict(ready=True, expected_jobs=len(expected), results=len(results), scores=len(scores))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        return dict(ready=False, reason=str(exc))


def run(output):
    output = Path(output)
    readiness = ready(output)
    if not readiness["ready"]:
        raise RuntimeError(json.dumps(readiness))
    checks = []

    def check(condition, label):
        if not condition:
            raise AssertionError(label)
        checks.append(label)

    def close(left, right, label):
        if left is None or right is None:
            check(left is right, label)
        else:
            check(math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-10), label)

    plan_path, freeze_path = output / "plan.json", output / "freeze.json"
    plan, freeze = json.loads(plan_path.read_text()), json.loads(freeze_path.read_text())
    plan_hash = file_hash(plan_path)
    cases_list = read_rows(output / "cohort.jsonl")
    cases = {case["sample_id"]: case for case in cases_list}
    expected = {(sid, repetition, cell) for sid, case in cases.items() for repetition in case["replicas"] for cell in ARMS}
    check(len(cases) == 36 and len(expected) == 320, "exact_fixed36_and320_jobs")
    check(plan["cases"] == cases_list and freeze["plan_sha256"] == plan_hash, "plan_cases_and_hash")
    check(file_hash(output / "cohort.jsonl") == freeze["cohort_sha256"], "cohort_hash")
    check(plan["config"]["seed_stride"] == 0, "same_seed_repetition_contract")
    check(tuple(plan["arms"]) == ARMS, "complete_8_cells")
    check(plan["config"]["max_call_retries"] == 1 and plan["config"]["max_iter"] == 2, "one_attempt_effective_prefix")
    # Actual frozen sources and resources are checked independently of the
    # runner verifier, including original per-case source trace files.
    frozen_inputs = {}
    for namespace in ("sources", "resources"):
        for path, expected_hash in runner.bindings(freeze[namespace]):
            resolved = runner.resolve(path)
            actual = file_hash(resolved)
            check(actual == expected_hash, f"frozen_{namespace}:{path}")
            frozen_inputs[str(resolved)] = actual
    grading_freeze_path = output / "grading_freeze.json"
    grading_freeze = json.loads(grading_freeze_path.read_text())
    check(grading_freeze["plan_sha256"] == plan_hash, "grading_freeze_plan")
    for path, expected_hash in runner.bindings(grading_freeze["sources"]):
        check(file_hash(runner.resolve(path)) == expected_hash, f"grading_source:{path}")
    protected = {}
    snapshot_path = ROOT / "research/results/T026/baseline_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text())
    for namespace in ("tracked_files", "original_untracked_files"):
        for name, spec in snapshot[namespace].items():
            path = ROOT / name
            check(path.exists() and path.stat().st_size == spec["bytes"] and file_hash(path) == spec["sha256"], f"old_protected:{name}")
            protected[name] = spec["sha256"]
    shared = set(snapshot["shared_overviews_excluded"])
    extra_manifests = {}
    for task in ("T026", "T027"):
        path = ROOT / f"research/results/{task}/artifact_manifest.json"
        manifest = json.loads(path.read_text())
        extra_manifests[str(path)] = file_hash(path)
        for name, spec in manifest["artifacts"].items():
            if name in shared:
                continue
            actual = ROOT / name
            check(actual.exists() and file_hash(actual) == spec["sha256"], f"prior_{task}:{name}")
            protected[name] = spec["sha256"]

    physical_rows = read_rows(output / "physical_requests.jsonl")
    starts, ends = {}, {}
    for event in physical_rows:
        target = starts if event["event"] == "start" else ends
        check(event["request_id"] not in target, "unique_physical_event:" + event["request_id"] + event["event"])
        target[event["request_id"]] = event
    check(starts.keys() == ends.keys(), "all_physical_settled")
    check(len(starts) <= plan["config"]["max_physical_calls"] == 512, "physical_512_hard_limit")
    payload_metadata, response_choices = {}, {}
    generation_tokens = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    wire_count = 0
    for request_id, end in ends.items():
        start = starts[request_id]
        check(end["outcome"] == "response_received", "known_physical_outcome:" + request_id)
        check(start["request_wire"] == end["request_wire"], "start_end_wire:" + request_id)
        request_body = runner.read_wire(end["request_wire"])
        response_body = runner.read_wire(end["response_wire"])
        wire_count += 2
        payload, response = json.loads(request_body), json.loads(response_body)
        check(hashlib.sha256(request_body).hexdigest() == end["request_sha256"], "actual_request_sha:" + request_id)
        check(payload["model"] == "docmemo-model" and payload["max_tokens"] == 16384, "actual_model_capacity:" + request_id)
        check(payload["seed"] == plan["config"]["seed_base"] + cases[end["sample_id"]]["dataset_index"], "actual_seed:" + request_id)
        check(payload["chat_template_kwargs"]["enable_thinking"] is False, "actual_thinking:" + request_id)
        stage = end["stage"]
        check(payload["temperature"] == (0.6 if stage == "retrieval" else 0.1), "actual_temperature:" + request_id)
        check(payload["top_p"] == (0.95 if stage == "retrieval" else 0.001), "actual_top_p:" + request_id)
        check(end["choices"] == response.get("choices") and end["usage"] == response.get("usage"), "response_raw_binding:" + request_id)
        image_specs = runner.image_specs(payload)
        check(image_specs == end["images"] and len(image_specs) == end["image_count"], "actual_image_binding:" + request_id)
        check(end["plan_sha256"] == plan_hash and start["plan_sha256"] == plan_hash, "physical_plan_binding:" + request_id)
        payload_metadata[request_id] = dict(seed=payload["seed"], images=image_specs,
                                            messages=payload["messages"] if stage == "retrieval" else None)
        response_choices[request_id] = response.get("choices") or []
        for field in generation_tokens:
            generation_tokens[field] += (response.get("usage") or {}).get(field, 0)

    results, logical, all_logical_ends = {}, {}, []
    result_file_hashes = {}
    for repetition in plan["config"]["repeats"]:
        for cell in ARMS:
            destination = runner.job_dir(output, cell, repetition)
            result_path = destination / "results.jsonl"
            if result_path.exists():
                result_file_hashes[str(result_path)] = file_hash(result_path)
            for result in read_rows(result_path):
                key = result["sample_id"], result["replica"], result["arm"]
                check(key in expected and key not in results, "unique_planned_result:" + str(key))
                results[key] = result
            events = read_rows(destination / "requests.jsonl")
            ls = {event["logical_id"]: event for event in events if event["event"] == "start"}
            le = {event["logical_id"]: event for event in events if event["event"] == "end"}
            check(len(ls) == sum(event["event"] == "start" for event in events) and len(le) == sum(event["event"] == "end" for event in events), f"logical_event_uniqueness:r{repetition}:{cell}")
            check(ls.keys() == le.keys(), f"logical_events_settled:r{repetition}:{cell}")
            for event in le.values():
                key = event["sample_id"], event["replica"], event["arm"]
                check(key in expected, "planned_logical_exposure:" + str(key))
                logical.setdefault(key, {})
                check(event["stage"] not in logical[key], "single_attempt_stage:" + str(key) + event["stage"])
                logical[key][event["stage"]] = event
                all_logical_ends.append(event)
    check(results.keys() == expected, "all320_unique_results")
    image_exposures = 0
    for key, result in results.items():
        sid, repetition, cell = key
        case = cases[sid]
        check(result["input"] == case["input"] and set(result["input"]) == {"doc_id", "question"}, "public_only_two_fields:" + str(key))
        check(result["plan_sha256"] == plan_hash, "result_plan:" + str(key))
        check(result["seed"] == plan["config"]["seed_base"] + case["dataset_index"], "result_seed:" + str(key))
        trace_path = Path(result["trace_path"])
        check(file_hash(trace_path) == result["trace_sha256"], "trace_sha:" + str(key))
        trace = json.loads(trace_path.read_text())
        exposures = logical.get(key, {})
        check(set(exposures) <= {"retrieval", "qa"} and "retrieval" in exposures, "traced_stages:" + str(key))
        check(result["logical_calls"] == len(exposures), "logical_count:" + str(key))
        check(result["physical_calls"] == sum(event["physical"] for event in exposures.values()), "physical_count:" + str(key))
        check(result["reused_calls"] == sum(event["reused"] for event in exposures.values()), "reuse_count:" + str(key))
        for event in exposures.values():
            request_id = event["physical_request_id"]
            check(request_id in ends, "reuse_physical_origin:" + str(key) + event["stage"])
            origin = ends[request_id]
            check(event["request_wire"] == origin["request_wire"] and event["response_wire"] == origin["response_wire"], "reuse_exact_wire:" + str(key) + event["stage"])
            check(event["request_sha256"] == origin["request_sha256"], "reuse_exact_payload:" + str(key) + event["stage"])
            check(event["sample_id"] == origin["sample_id"] and event["replica"] == origin["replica"] and event["stage"] == origin["stage"], "cache_scope_case_replica_stage:" + str(key) + event["stage"])
            cache_key = hashlib.sha256(runner.encoded(dict(plan=plan_hash, replica=repetition, sample=sid,
                                                         stage=event["stage"], endpoint=plan["config"]["endpoint"],
                                                         body_sha256=event["request_sha256"]))).hexdigest()
            check(cache_key == event["payload_cache_key"], "cache_key_exact_request:" + str(key) + event["stage"])
            cached = json.loads((output / "response_cache" / (cache_key + ".json")).read_text())
            check(cached["physical_request_id"] == request_id and cached["response_wire"] == origin["response_wire"], "cache_entry_origin:" + str(key) + event["stage"])
        s, c, p = runner.arm_values(cell)
        check(result["factors"] == dict(S=s, C=c, P=p), "factor_assignment:" + str(key))
        navigation = exposures["retrieval"]
        summary_path = Path(plan["config"]["summary_dirs_by_level"][str(s)]) / (case["input"]["doc_id"] + ".json")
        pages = json.loads(summary_path.read_text())["pages"]
        formatted = "".join(f"Page {page}: {pages[str(page)]['summary']}\n\n"
                            for page in sorted(case["candidate_pages_by_level"][str(c)])
                            if str(page) in pages and pages[str(page)].get("summary"))
        prompt = runner.resolve(plan["config"]["retrieval_prompt"]).read_text().format(PAGE_SUMMARIES=formatted, USER_QUERY=case["input"]["question"])
        check(payload_metadata[navigation["physical_request_id"]]["messages"] == [dict(role="user", content=prompt)], "actual_navigation_original_formatter:" + str(key))
        qa_event = exposures.get("qa")
        choices = response_choices[qa_event["physical_request_id"]] if qa_event else []
        finish = choices[0].get("finish_reason") if choices else None
        raw = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        parsed = extract_final(raw, finish_reason=finish)
        check(result["final_extraction"] == parsed and result["predicted_answer"] == parsed["answer"], "v2_exact_actual_qa_response:" + str(key))
        check(result["execution_status"] == ("success" if parsed["status"] == "success" else "failed"), "execution_status_from_v2:" + str(key))
        if qa_event:
            image_event = next(event for event in trace["trace"] if event["event"] == "qa_images")
            original = trace["retriever_messages"][-1]["content"]
            original = json.loads(original) if isinstance(original, str) else original
            selected = original["relevant_pages"]
            check(image_event["requested_pages"] == (selected[:9] if p else selected), "cap_selected_order:" + str(key))
            hashes = [image["sha256"] for image in payload_metadata[qa_event["physical_request_id"]]["images"]]
            check(hashes == image_event["image_sha256"], "actual_pdf_image_hashes:" + str(key))
            check(len(hashes) == len(result["pages_for_qa"]) and (not p or len(hashes) <= 9), "qa_pages_and_cap:" + str(key))
            image_exposures += len(hashes)
    for sid, case in cases.items():
        for repetition in case["replicas"]:
            for s, c in itertools.product((0, 1), repeat=2):
                low = logical[sid, repetition, f"s{s}c{c}p0"]["retrieval"]
                high = logical[sid, repetition, f"s{s}c{c}p1"]["retrieval"]
                check(low["request_sha256"] == high["request_sha256"] and low["physical_request_id"] == high["physical_request_id"], f"P_shared_navigation:{sid}:r{repetition}:s{s}c{c}")
        if 2 in case["replicas"]:
            for cell in ARMS:
                first, second = logical[sid, 1, cell]["retrieval"], logical[sid, 2, cell]["retrieval"]
                check(first["request_sha256"] == second["request_sha256"], "repeat_actual_identical_navigation:" + sid + cell)
                check(first["physical_request_id"] != second["physical_request_id"], "repeat_independent_generation:" + sid + cell)

    # Independent judge evidence validation. Reused historical labels must bind
    # to exact immutable raw records; current labels bind to actual journal text.
    scores_list = read_rows(output / "judgments.jsonl")
    scores = {}
    judge_events = read_rows(output / "judge_requests.jsonl")
    judge_starts = {event["request_id"]: event for event in judge_events if event["event"] == "request_start"}
    judge_ends = {event["request_id"]: event for event in judge_events if event["event"] == "request_end"}
    check(judge_starts.keys() == judge_ends.keys(), "judge_requests_settled")
    check(len(judge_starts) <= plan["config"]["new_judge_limit"] == 320, "judge_320_hard_limit")
    check(len(judge_starts) == sum(event["event"] == "request_start" for event in judge_events), "unique_judge_starts")
    check(len(judge_ends) == sum(event["event"] == "request_end" for event in judge_events), "unique_judge_ends")
    judge_by_label = {event["label"]: request_id for request_id, event in judge_starts.items()}
    check(len(judge_by_label) == len(judge_starts), "no_judge_retry_labels")
    judge_tokens = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    for request_id, start in judge_starts.items():
        end = judge_ends[request_id]
        check(start["payload_sha256"] == digest(start["payload"]), "judge_payload_sha:" + str(request_id))
        check(start["sdk_max_retries"] == 0, "judge_no_sdk_retry:" + str(request_id))
        payload = start["payload"]
        check(payload["model"] == "gpt-6-luna" and payload["max_tokens"] == 512 and payload["temperature"] == 0, "judge_actual_contract:" + str(request_id))
        check(end.get("success") is True, "judge_successful_response:" + str(request_id))
        for field in judge_tokens:
            judge_tokens[field] += (end["response"].get("usage") or {}).get(field, 0)
    for score in scores_list:
        key = score["sample_id"], score["replica"], score["arm"]
        check(key in expected and key not in scores, "unique_planned_score:" + str(key))
        scores[key] = score
        result, case = results[key], cases[key[0]]
        check(score["plan_sha256"] == plan_hash and score["predicted_answer"] == result["predicted_answer"], "score_generation_identity:" + str(key))
        fingerprint = digest(dict(sample_id=key[0], replica=key[1], arm=key[2], input=case["input"],
                                  analysis_input=case["analysis_input"], predicted_answer=result["predicted_answer"],
                                  execution_status=result["execution_status"], plan_sha256=plan_hash,
                                  trace_sha256=result["trace_sha256"], logical_physical_bindings=result["logical_physical_bindings"]))
        check(score["generation_fingerprint"] == fingerprint, "score_generation_fingerprint:" + str(key))
        check(score["input_sha256"] == digest(case["analysis_input"]), "score_private_GT_fingerprint:" + str(key))
        check(score["judge_model"] == "gpt-6-luna" and score["judge_max_tokens"] == 512 and score["judge_temperature"] == 0 and score["add_notanswerable"] is True, "score_judge_contract:" + str(key))
        check(score["unresolved_judge"] is False and type(score["score"]) in (int, float) and score["score"] in (0, 1), "resolved_binary_score:" + str(key))
        if score["execution_failure"]:
            check(result["execution_status"] == "failed" and score["score"] == 0 and score["raw_result"] is None,
                  "execution_zero_binding:" + str(key))
            check(score["judgment_source"]["kind"] == "execution_failure_zero", "execution_zero_source:" + str(key))
            continue
        raw = score["raw_result"]
        parsed = json.loads(raw["explanation"])
        check(type(parsed["binary_correctness"]) in (int, float) and parsed["binary_correctness"] == score["score"] == raw["score"], "original_judge_explanation_binary:" + str(key))
        gt = case["analysis_input"]
        check(raw["doc_id"] == gt["doc_id"] and raw["question"] == gt["question"] and raw["ground_truth"] == gt["answer"]
              and raw["evidence_pages"] == gt["evidence_pages"] and raw["predicted_answer"] == result["predicted_answer"], "raw_exact_GT_prediction:" + str(key))
        source = score["judgment_source"]
        if source["kind"] in ("new_judge", "completed_journal_replay"):
            request_id = source.get("request_id") or judge_by_label[source["label"]]
            start, end = judge_starts[request_id], judge_ends[request_id]
            choice = end["response"]["choices"][0]
            check(choice["finish_reason"] != "length" and choice["message"]["content"].strip() == raw["explanation"], "raw_bound_actual_judge_response:" + str(key))
            expected_prompt = (f"Question: {gt['question']}\nPredicted Answer: {result['predicted_answer']}\nGround Truth Answer: {gt['answer']}\n\n"
                               "Please evaluate if the predicted answer is correct compared to the ground truth.\n"
                               "Score the answer on:\nBinary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect\n\n"
                               'Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {"binary_correctness": 1}')
            check(start["payload"]["messages"] == [dict(role="user", content=expected_prompt)], "actual_judge_exact_question_answer_GT:" + str(key))
        elif source["kind"] == "T028_existing_same_case_answer":
            origins = [item for item in scores_list if item["generation_fingerprint"] == source["generation_fingerprint"]]
            check(len(origins) == 1 and origins[0]["sample_id"] == key[0] and origins[0]["predicted_answer"] == result["predicted_answer"]
                  and origins[0]["raw_result"] == raw and digest(raw) == source["raw_result_sha256"], "reused_current_raw_exact_origin:" + str(key))
        else:
            check(source["kind"] in ("T021_v2_exact_same_case_answer", "T023_exact_same_case_answer", "T024_exact_same_case_answer"), "known_historical_judgment_source:" + str(key))
            path = Path(source["path"])
            check(file_hash(path) == source["file_sha256"] and file_hash(source["results_path"]) == source["results_sha256"], "historical_judgment_files_immutable:" + str(key))
            original = read_rows(path)[source["line"] - 1]
            check(original["sample_id"] == key[0] and original["predicted_answer"] == result["predicted_answer"] and original["raw_result"] == raw
                  and digest(raw) == source["raw_result_sha256"], "historical_raw_exact_case_answer:" + str(key))
    check(scores.keys() == expected, "all320_scores_bound")

    metrics_path = output / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    check(metrics["plan_sha256"] == plan_hash and metrics["generated_logical_results"] == metrics["saved_judgments"] == metrics["resolved_binary_scores"] == 320, "metrics_final320")
    values = {key: score["score"] for key, score in scores.items()}
    vectors = coefficients()
    groups = {
        "primary_fixed_diagnostic": (list(cases), False),
        "historical_discordant_subset": ([sid for sid, case in cases.items() if case["historical_stratum"] in ("local_win", "local_loss")], False),
        "exploratory_population_weighted": (list(cases), True),
    }
    for stratum in sorted({case["historical_stratum"] for case in cases.values()}):
        groups["historical_stratum_" + stratum] = ([sid for sid, case in cases.items() if case["historical_stratum"] == stratum], False)
    independent_counts = {cell: sum(values[sid, 1, cell] for sid in cases) for cell in ARMS}
    independent_contrasts = {}
    for group_name, (ids, weighted) in groups.items():
        observed = metrics["views"][group_name]
        weights = {sid: float(cases[sid]["population_weight"]) if weighted else 1. for sid in ids}
        denominator = sum(weights.values())
        check(observed["expected_n"] == len(ids), "metrics_group_denominator:" + group_name)
        close(observed["weight_sum"], denominator, "metrics_group_weight:" + group_name)
        group_contrasts = {}
        for name, vector in vectors.items():
            contributions = {sid: sum(values[sid, 1, cell] * coefficient for cell, coefficient in vector.items()) for sid in ids}
            raw_net = sum(contributions.values())
            estimate = sum(weights[sid] * contribution for sid, contribution in contributions.items()) / denominator
            effect = observed["effects"][name]
            check(effect["complete"] is True and effect["known_cases"] == len(ids), "metrics_complete:" + group_name + name)
            close(effect["estimate"], estimate, "metrics_estimate:" + group_name + name)
            close(effect["effect_pp"], estimate * 100, "metrics_pp:" + group_name + name)
            close(effect["raw_correct_count_contrast"], raw_net, "metrics_raw_net:" + group_name + name)
            close(effect["weighted_correct_count_contrast"], estimate * denominator, "metrics_weighted_net:" + group_name + name)
            check(effect["raw_positive_cases"] == sum(value > 0 for value in contributions.values())
                  and effect["raw_negative_cases"] == sum(value < 0 for value in contributions.values())
                  and effect["raw_zero_cases"] == sum(value == 0 for value in contributions.values()), "metrics_sign_counts:" + group_name + name)
            check(effect["coefficients"] == {cell: float(vector.get(cell, 0)) for cell in ARMS}, "metrics_contrast_coefficients:" + group_name + name)
            group_contrasts[name] = dict(raw_net=raw_net, estimate=estimate)
        independent_contrasts[group_name] = group_contrasts
        anchored_sum = sum(group_contrasts[name]["estimate"] for name in group_contrasts if name.startswith("anchor_"))
        close(anchored_sum, group_contrasts["endpoint_local_minus_SD"]["estimate"], "seven_terms_sum111minus000:" + group_name)
    uncapped_net = sum(values[sid, 1, "s1c1p0"] - values[sid, 1, "s0c0p0"] for sid in cases)
    observed_effects = metrics["views"]["primary_fixed_diagnostic"]["effects"]
    close(uncapped_net / 36, sum(observed_effects[name]["estimate"] for name in ("anchor_S", "anchor_C", "anchor_SxC")), "110minus000_equals_metrics_S_C_SC")
    for field, count in generation_tokens.items():
        check(metrics["generation_cost"][field] == count, "metrics_physical_generation_tokens:" + field)
    check(metrics["generation_cost"]["physical_requests"] == len(starts) and metrics["generation_cost"]["settled_requests"] == len(ends), "metrics_physical_generation_count")
    check(metrics["judge_cost"]["physical_requests"] == len(judge_starts) and metrics["judge_cost"]["settled_requests"] == len(judge_ends), "metrics_physical_judge_count")
    check(sum(result["physical_calls"] for result in results.values()) == len(starts), "arm_costs_partition_physical_calls")
    for field, count in generation_tokens.items():
        check(sum(result[field] for result in results.values()) == count, "arm_costs_partition_physical_tokens:" + field)
    check(sum(result["logical_reading_pages"] for result in results.values()) == image_exposures, "logical_image_exposures_not_unique_cost")

    bindings = dict(plan_sha256=plan_hash, freeze_sha256=file_hash(freeze_path),
                    cohort_sha256=file_hash(output / "cohort.jsonl"), grading_freeze_sha256=file_hash(grading_freeze_path),
                    judgments_sha256=file_hash(output / "judgments.jsonl"), metrics_sha256=file_hash(metrics_path),
                    physical_requests_sha256=file_hash(output / "physical_requests.jsonl"),
                    judge_requests_sha256=file_hash(output / "judge_requests.jsonl"),
                    generation_complete_sha256=file_hash(output / "generation_complete.json"),
                    audit_source_sha256=file_hash(Path(__file__)), result_files=result_file_hashes,
                    T026_snapshot_sha256=file_hash(snapshot_path), prior_artifact_manifests=extra_manifests)
    proof = dict(version="T028_independent_final_audit_v1", created_utc=datetime.now(timezone.utc).isoformat(),
                 passed=True, assertions=len(checks), cases=36, primary_jobs=288, repetition_jobs=32,
                 generated_jobs=len(results), bound_judgments=len(scores), all_original_labels_retained=True,
                 independent_primary_correct_counts=independent_counts,
                 independent_primary_contrasts=independent_contrasts["primary_fixed_diagnostic"],
                 independent_110_minus000_net=uncapped_net, independent_110_minus000_delta=uncapped_net / 36,
                 protected_files=len(protected), original_protected_tracked=len(snapshot["tracked_files"]),
                 original_protected_untracked=len(snapshot["original_untracked_files"]), verified_gzip_wires=wire_count,
                 generation_cost=dict(physical_calls=len(starts), logical_exposures=len(all_logical_ends),
                                      reused_exposures=sum(event["reused"] for event in all_logical_ends),
                                      logical_image_exposures=image_exposures, **generation_tokens),
                 judge_cost=dict(physical_calls=len(judge_starts), logical_scored_jobs=len(scores), **judge_tokens),
                 no_API_calls_by_auditor=True, no_regrading=True, no_fixed_baseline_rerun=True,
                 confidence_intervals_scope="Point estimates, contrast coefficients, signs, counts and costs independently reproduced; bootstrap intervals are outside this auditor's independent recomputation scope.",
                 bindings=bindings, checks=checks)
    runner.save(output / "final_audit.json", proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check-ready", action="store_true")
    args = parser.parse_args()
    if args.check_ready:
        print(json.dumps(ready(args.output)))
        return
    proof = run(args.output)
    print(json.dumps({key: value for key, value in proof.items() if key not in ("checks", "bindings", "independent_primary_contrasts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
