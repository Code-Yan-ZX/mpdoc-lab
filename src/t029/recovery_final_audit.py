"""Independent terminal fresh-recovery audit; never calls generation or judging.

Run only after all frozen jobs and standing judgments finish. Completed physical
wires may be decoded incrementally by ``wire_audit_cache`` while generation is
running. The terminal audit hashes every compressed wire again, binds all actual
inputs and labels, and delegates independent factor reconstruction/statistical
replication to their separately identified audit sources. No old result changes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

from src.t029 import runner as r
from src.t029 import wire_audit_cache as wire_cache
from src.t021_revision.response import extract_final

ROOT, OUT = r.ROOT, r.ROOT / "research/results/T029_r2"
ORIGINAL_FINAL_AUDIT_SHA256 = "67fb88ec7543b0f70cf7f59ba4327fa43a6f0c870ff180e4b50b730ba3296d56"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def key(row):
    return row["sample_id"], int(row["replica"]), row["arm"]


def layout(plan, cases):
    expected = {(sid, int(replica), arm) for sid, case in cases.items()
                for replica, arms in case["replica_arms"].items() for arm in arms}
    directories = sorted({(replica, arm) for _, replica, arm in expected})
    return expected, directories


def settled(events, start_name, end_name):
    starts, ends = {}, {}
    for event in events:
        if event["event"] == start_name:
            target = starts
        elif event["event"] == end_name:
            target = ends
        else:
            raise AssertionError("Unexpected physical event: " + event["event"])
        if event["request_id"] in target:
            raise AssertionError("Duplicate physical event")
        target[event["request_id"]] = event
    return starts, ends


def readiness(output=OUT):
    """Readiness is not a failed scientific audit and performs no model call."""
    output = Path(output)
    try:
        plan = json.loads((output / "plan.json").read_text())
        ph = wire_cache.file_sha(output / "plan.json")
        cases = {case["sample_id"]: case for case in r.rows(output / "cohort.jsonl")}
        expected, directories = layout(plan, cases)
        sentinel_path = output / "generation_complete.json"
        if not sentinel_path.exists():
            return dict(ready=False, reason="generation_complete absent")
        sentinel = json.loads(sentinel_path.read_text())
        if not (sentinel.get("completed") is True and sentinel.get("plan_sha256") == ph
                and sentinel.get("expected_jobs") == len(expected) == plan["expected_jobs"]):
            return dict(ready=False, reason="generation_complete identity differs")
        watch_path = output / "cache_watch_state.json"
        if not watch_path.exists() or json.loads(watch_path.read_text()).get("stage") != "complete":
            return dict(ready=False, reason="incremental wire-cache watcher has not completed and released decoding")
        results = [row for replica, arm in directories
                   for row in r.rows(r.job_dir(output, arm, replica) / "results.jsonl")]
        if len(results) != len(expected) or {key(row) for row in results} != expected:
            return dict(ready=False, reason="generation results incomplete/duplicate", results=len(results))
        scores = r.rows(output / "judgments.jsonl")
        if len(scores) != len(expected) or {key(row) for row in scores} != expected:
            return dict(ready=False, reason="judgments incomplete/duplicate", scores=len(scores))
        unresolved = [key(row) for row in scores if row.get("unresolved_judge") or row.get("score") not in (0, 1)]
        if unresolved:
            return dict(ready=False, reason="unresolved standing judgments; no automatic retry", unresolved=unresolved)
        for filename, start_name, end_name in (("physical_requests.jsonl", "start", "end"),
                                               ("judge_requests.jsonl", "request_start", "request_end")):
            starts, ends = settled(r.rows(output / filename), start_name, end_name)
            if starts.keys() != ends.keys():
                return dict(ready=False, reason="physical requests unsettled", ledger=filename)
        metric_path = output / "metrics.json"
        if not metric_path.exists():
            return dict(ready=False, reason="final metrics absent")
        metrics = json.loads(metric_path.read_text())
        if not all(metrics.get(field) == len(expected) for field in ("generated_jobs", "scored_jobs", "resolved_scores")):
            return dict(ready=False, reason="metrics not final")
        stats_path = output / "independent_statistics.json"
        if not stats_path.exists():
            return dict(ready=False, reason="independent statistical reconstruction absent")
        stats = json.loads(stats_path.read_text())
        if not (stats.get("passed") is True and stats.get("plan_sha256") == ph
                and stats.get("metrics_sha256") == wire_cache.file_sha(metric_path)
                and stats.get("judgments_sha256") == wire_cache.file_sha(output / "judgments.jsonl")):
            return dict(ready=False, reason="independent statistical proof not bound to final artifacts")
        for gpu in (1, 2):
            path = output / f"runtime_completion_gpu{gpu}.json"
            if not path.exists() or json.loads(path.read_text()).get("live") is not False:
                return dict(ready=False, reason="owned GPU service release not yet recorded", gpu=gpu)
        return dict(ready=True, cases=len(cases), expected_jobs=len(expected), results=len(results), scores=len(scores))
    except (OSError, ValueError, KeyError, RuntimeError, AssertionError) as exc:
        return dict(ready=False, reason=str(exc))


class Audit:
    """Compact counters avoid multi-million-line success-label artifacts."""
    def __init__(self, output):
        self.output = Path(output)
        self.counts = Counter()
        self.started = time.monotonic()
        self.hashed = {}

    def check(self, condition, label):
        self.counts[label.split(":", 1)[0]] += 1
        if not condition:
            raise AssertionError(label)

    def close(self, left, right, label):
        self.check(left is right if left is None or right is None else
                   math.isclose(float(left), float(right), abs_tol=1e-10, rel_tol=1e-10), label)

    def file_hash(self, path):
        path = Path(path).resolve()
        if str(path) not in self.hashed:
            self.hashed[str(path)] = wire_cache.file_sha(path)
        return self.hashed[str(path)]

    def frozen(self, plan, freeze, ph):
        check, output = self.check, self.output
        check(freeze["plan_sha256"] == ph, "frozen_plan")
        fh = self.file_hash(output / "freeze.json")
        for name in ("preflight_runner_audit.json", "smoke_wire_audit.json", "smoke_actual_audit.json"):
            gate = json.loads((output / name).read_text())
            check(gate["passed"] is True and gate["plan_sha256"] == ph and gate["freeze_sha256"] == fh,
                  "preflight_smoke_same_frozen_identity:" + name)
        check(self.file_hash(output / "cohort.jsonl") == freeze["cohort_sha256"] == plan["cohort_sha256"], "frozen_cohort")
        for group in ("sources", "resources"):
            for name, expected in r.bindings(freeze[group]):
                check(self.file_hash(r.resolve(name)) == expected, "frozen_" + group + ":" + name)
        grading = json.loads((output / "grading_freeze.json").read_text())
        check(grading["plan_sha256"] == ph and grading["judge_requests_before_freeze"] == 0, "grading_freeze_before_first_judge")
        for name, expected in r.bindings(grading["sources"]):
            check(self.file_hash(r.resolve(name)) == expected, "frozen_grading_source:" + name)
        check(grading["expected_jobs"] == plan["expected_jobs"] and grading["judge"] == plan["config"]["judge"], "grading_contract")
        snapshot = json.loads((output / "baseline_snapshot.json").read_text())
        protected = {}
        for namespace in ("tracked_files", "original_untracked_files"):
            for name, expected in snapshot[namespace].items():
                check(self.file_hash(ROOT / name) == expected, "old_T029_snapshot:" + name)
                protected[name] = expected
        old_snapshot_path = ROOT / "research/results/T026/baseline_snapshot.json"
        old = json.loads(old_snapshot_path.read_text())
        for namespace in ("tracked_files", "original_untracked_files"):
            for name, spec in old[namespace].items():
                path = ROOT / name
                check(path.stat().st_size == spec["bytes"] and self.file_hash(path) == spec["sha256"], "old_T026_snapshot:" + name)
                protected[name] = spec["sha256"]
        for task in ("T026", "T027"):
            manifest = json.loads((ROOT / f"research/results/{task}/artifact_manifest.json").read_text())
            for name, spec in manifest["artifacts"].items():
                if name in old["shared_overviews_excluded"]:
                    continue
                check(self.file_hash(ROOT / name) == spec["sha256"], "old_" + task + "_manifest:" + name)
                protected[name] = spec["sha256"]
        return dict(files=len(protected), T029_tracked=len(snapshot["tracked_files"]),
                    T029_original_untracked=len(snapshot["original_untracked_files"]),
                    T026_tracked=len(old["tracked_files"]), T026_original_untracked=len(old["original_untracked_files"]),
                    T029_snapshot_sha256=self.file_hash(output / "baseline_snapshot.json"),
                    T026_snapshot_sha256=self.file_hash(old_snapshot_path))

    def parent_segment(self, plan):
        """Bind the entire excluded segment and debit its actual resource use."""
        check, output = self.check, self.output
        carry_path = Path(plan["recovery"]["carryover_path"])
        carry = json.loads(carry_path.read_text())
        check(self.file_hash(carry_path) == plan["recovery"]["carryover_sha256"], "recovery_carryover_frozen")
        parent = Path(carry["parent_output"])
        self.carryover = carry
        for field, name in (("parent_plan_sha256", "plan.json"), ("parent_freeze_sha256", "freeze.json"),
                            ("parent_physical_requests_sha256", "physical_requests.jsonl"), ("parent_judge_requests_sha256", "judge_requests.jsonl"),
                            ("parent_judgments_sha256", "judgments.jsonl"), ("parent_generation_abort_sha256", "generation_abort.json")):
            check(self.file_hash(parent / name) == carry[field], "interrupted_parent_immutable:" + name)
        original = json.loads((parent / "plan.json").read_text())
        check({k: v for k, v in plan.items() if k not in ("config", "recovery")} ==
              {k: v for k, v in original.items() if k != "config"}, "all_scientific_case_arm_analysis_definitions_unchanged")
        allowed = {"artifact_dir", "max_physical_calls", "new_judge_limit", "max_new_judge_requests", "single_gpu_seconds_by_gpu"}
        actual = {k for k in set(plan["config"]) | set(original["config"]) if plan["config"].get(k) != original["config"].get(k)}
        check(actual == allowed, "only_declared_recovery_paths_remaining_budgets_changed")
        starts, ends = settled(r.rows(parent / "physical_requests.jsonl"), "start", "end")
        jstarts, jends = settled(r.rows(parent / "judge_requests.jsonl"), "request_start", "request_end")
        check(starts.keys() == ends.keys() and jstarts.keys() == jends.keys(), "parent_no_unaccounted_inflight")
        check(len(starts) == carry["spent_gen"] == 525 and len(jstarts) == carry["spent_judge"] == 280, "parent_all_starts_debited_including_two_unknowns")
        check({rid for rid, event in ends.items() if event.get("outcome") == "unknown"} == set(carry["parent_connection_refused_request_ids"])
              and all("Connection refused" in ends[rid]["error"] for rid in carry["parent_connection_refused_request_ids"]), "parent_two_connect_refused_preserved_as_unknown")
        check({rid for rid, event in ends.items() if any(c.get("finish_reason") == "abort" for c in event.get("choices") or [])}
              == set(carry["parent_aborted_response_request_ids"]), "parent_three_abort_completions_excluded")
        check(len(r.rows(parent / "judgments.jsonl")) == carry["parent_resolved_scores"] == 928, "parent_928_scores_retained_and_excluded")
        check(carry["no_parent_generations_reused"] is True and carry["no_parent_judgments_reused"] is True, "parent_outcomes_not_analysis_inputs")
        preflight = json.loads((output / "preflight_runner_audit.json").read_text())
        manifest_path = output / "interrupted_parent_asset_manifest.json"
        check(self.file_hash(manifest_path) == preflight["parent_asset_manifest_sha256"], "parent_core_manifest_bound_to_preflight")
        manifest = json.loads(manifest_path.read_text())
        check(manifest["parent_plan_sha256"] == carry["parent_plan_sha256"] and manifest["terminal_results"] == 1007, "parent_manifest_identity_and_full1007")
        for name, expected in manifest["artifacts"].items():
            check(self.file_hash(name) == expected, "parent_original_absolute_asset_preserved:" + name)
        for gpu in ("1", "2"):
            spec = carry["parent_runtime_completions"][gpu]
            check(self.file_hash(spec["path"]) == spec["sha256"], "parent_GPU_accounting_immutable:" + gpu)
            completion = json.loads(Path(spec["path"]).read_text())
            check(completion["live"] is False and completion["cumulative_seconds"] == carry["gpu_seconds_by_gpu"][gpu], "parent_GPU_seconds_bound:" + gpu)
            check(carry["remaining_gpu_seconds_by_gpu"][gpu] == math.floor(carry["total_gpu_seconds_by_gpu"][gpu] - carry["gpu_seconds_by_gpu"][gpu])
                  == plan["config"]["single_gpu_seconds_by_gpu"][gpu], "new_per_GPU_allowance_debits_parent:" + gpu)
        def cost(first, last, judge=False):
            tokens = Counter(prompt_tokens=0, completion_tokens=0, total_tokens=0)
            missing_usage = []
            for row in last.values():
                usage = (row.get("response") or {}).get("usage") if judge else row.get("usage")
                if not usage:
                    missing_usage.append(row["request_id"])
                for field in tokens:
                    tokens[field] += (usage or {}).get(field, 0) or 0
            return dict(physical_calls=len(first), settled_events=len(last), usage_known_requests=len(last) - len(missing_usage),
                        usage_unreported_request_ids=missing_usage, token_totals_scope="Sum of reported model usage only", **tokens)
        self.parent_request_ids = set(starts)
        result = dict(parent_output=str(parent), excluded=True, terminal_results=1007, scores=928,
                      generation=cost(starts, ends), judge=cost(jstarts, jends, True),
                      gpu_seconds_by_gpu=carry["gpu_seconds_by_gpu"], unknown_requests=len(carry["parent_connection_refused_request_ids"]),
                      aborted_completions=len(carry["parent_aborted_response_request_ids"]),
                      asset_manifest_sha256=self.file_hash(manifest_path), carryover_sha256=self.file_hash(carry_path))
        self.parent_cost = result
        return result

    def runtime(self, plan, ph, physical_starts):
        from src.t029.runtime import proc
        output, check = self.output, self.check
        original = json.loads((ROOT / "research/results/T021/server.json").read_text())["command"]
        gpu_seconds = {}
        for gpu in (1, 2):
            record = json.loads((output / f"server_gpu{gpu}.json").read_text())
            sessions = r.rows(output / f"server_sessions_gpu{gpu}.jsonl")
            completion = json.loads((output / f"runtime_completion_gpu{gpu}.json").read_text())
            check(sessions and record == sessions[-1] == completion["session"], "runtime_final_session_binding:" + str(gpu))
            check(record["state"] == "released" and not record["residual_group_members"] and completion["live"] is False, "runtime_released:" + str(gpu))
            check(proc(record["pid"]) != record["child_identity"] and proc(record["wrapper_pid"]) != record["wrapper_identity"], "runtime_owned_processes_gone:" + str(gpu))
            total = sum(session["occupied_seconds"] for session in sessions)
            self.close(total, completion["cumulative_seconds"], "runtime_cumulative_accounting:" + str(gpu))
            check(total <= plan["config"]["single_gpu_seconds_by_gpu"][str(gpu)] + 45, "runtime_remaining_GPU_limit_with_shutdown_grace:" + str(gpu))
            check(total + self.carryover["gpu_seconds_by_gpu"][str(gpu)] <= self.carryover["total_gpu_seconds_by_gpu"][str(gpu)],
                  "old_plus_new_actual_GPU_occupancy_within48h:" + str(gpu))
            for session in sessions:
                command = list(original)
                command[command.index("--port") + 1] = str(8050 + gpu)
                check(session["command"] == command and session["CUDA_VISIBLE_DEVICES"] == str(gpu), "runtime_only_port_and_GPU_change:" + str(gpu))
                check(session["cumulative_limit_seconds"] == plan["config"]["single_gpu_seconds_by_gpu"][str(gpu)], "runtime_actual_remaining_per_GPU_limit:" + str(gpu))
                check(session["plan_sha256"] == ph and session["context"] == 131072 and session["max_tokens"] == 16384
                      and session["native_thinking"] is False, "runtime_common_model_configuration:" + str(gpu))
            for event in physical_starts.values():
                if event["gpu_id"] == gpu:
                    check(any(s["launched_unix"] <= event["unix"] <= s["stopped_unix"] for s in sessions), "request_within_owned_service_session:" + event["request_id"])
            gpu_seconds[str(gpu)] = total
            sentinel = json.loads((output / f"generation_complete_gpu{gpu}.json").read_text())
            expected_n = sum(len(arms) for case in plan["cases"] for rep, arms in case["replica_arms"].items()
                             if (3 - case["gpu_assignment"] if int(rep) == 2 else case["gpu_assignment"]) == gpu)
            check(sentinel["completed"] is True and sentinel["plan_sha256"] == ph and sentinel["expected_jobs"] == expected_n, "GPU_completion_denominator:" + str(gpu))
        combined = json.loads((output / "runtime_completion.json").read_text())
        check(combined["live"] is False, "both_owned_services_released")
        self.close(sum(gpu_seconds.values()), combined["cumulative_gpu_seconds"], "aggregate_GPU_seconds")
        return gpu_seconds

    def judge(self, plan, cases, results, expected, ph):
        from evaluation.evaluate_responses import normalize_pages
        output, check = self.output, self.check
        events = r.rows(output / "judge_requests.jsonl")
        starts, ends = settled(events, "request_start", "request_end")
        check(starts.keys() == ends.keys(), "judge_all_settled")
        check(len(starts) <= plan["config"]["new_judge_limit"] == 31720, "judge_physical_hard_budget")
        labels = {event["label"]: rid for rid, event in starts.items()}
        check(len(labels) == len(starts), "judge_no_hidden_retry_labels")
        tokens = Counter(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        for rid, start in starts.items():
            end, payload = ends[rid], start["payload"]
            check(start["payload_sha256"] == digest(payload) and start["sdk_max_retries"] == 0, "judge_actual_payload_and_no_retry:" + str(rid))
            check(payload["model"] == "gpt-6-luna" and payload["max_tokens"] == 512 and payload["temperature"] == 0,
                  "judge_actual_parameters:" + str(rid))
            check(end.get("success") is True, "judge_known_successful_response:" + str(rid))
            for field in tokens:
                tokens[field] += ((end.get("response") or {}).get("usage") or {}).get(field, 0) or 0
        score_rows = r.rows(output / "judgments.jsonl")
        scores = {}
        by_fp = {row["generation_fingerprint"]: row for row in score_rows}
        check(len(by_fp) == len(score_rows), "unique_score_generation_fingerprints")
        historical_rows = {}

        def prior_rows(path):
            path = str(Path(path))
            if path not in historical_rows:
                historical_rows[path] = r.rows(path)
            return historical_rows[path]

        used_requests = set()
        source_kinds = Counter()
        for score in score_rows:
            k = key(score)
            check(k in expected and k not in scores, "unique_planned_score:" + str(k))
            scores[k] = score
            result, case = results[k], cases[k[0]]
            gt = case["analysis_input"]
            fingerprint = digest(dict(sample_id=k[0], replica=k[1], arm=k[2], input=case["input"], analysis_input=gt,
                                      predicted_answer=result["predicted_answer"], execution_status=result["execution_status"],
                                      plan_sha256=ph, seed=result["seed"], gpu_id=result["gpu_id"], endpoint=result["endpoint"],
                                      trace_sha256=result["trace_sha256"], logical_physical_bindings=result["logical_physical_bindings"]))
            check(score["plan_sha256"] == ph and score["generation_fingerprint"] == fingerprint
                  and score["input_sha256"] == digest(gt), "score_complete_generation_GT_binding:" + str(k))
            check(score["predicted_answer"] == result["predicted_answer"] and score["execution_status"] == result["execution_status"], "score_prediction_execution_binding:" + str(k))
            check(score["evaluator_sha256"] == plan["config"]["evaluator_sha256"] and score["judge_model"] == "gpt-6-luna"
                  and score["judge_max_tokens"] == 512 and score["judge_temperature"] == 0 and score["add_notanswerable"] is True
                  and score["automatic_retry"] is False, "score_standing_contract:" + str(k))
            check(score["unresolved_judge"] is False and type(score["score"]) in (int, float) and score["score"] in (0, 1), "resolved_binary_score:" + str(k))
            source = score["judgment_source"]
            source_kinds[source["kind"]] += 1
            if score["execution_failure"]:
                check(result["execution_status"] == "failed" and score["score"] == 0 and score["raw_result"] is None
                      and source["kind"] == "execution_failure_zero", "execution_failure_zero_retained:" + str(k))
                continue
            raw = score["raw_result"]
            explanation = json.loads(raw["explanation"])
            check(result["execution_status"] == "success" and not score["judge_truncated"]
                  and type(explanation["binary_correctness"]) in (int, float)
                  and explanation["binary_correctness"] == score["score"] == raw["score"] == score["raw_judge_score"], "raw_judge_binary_evidence:" + str(k))
            check(raw["doc_id"] == gt["doc_id"] and raw["question"] == gt["question"] and raw["ground_truth"] == gt["answer"]
                  and normalize_pages(raw["evidence_pages"]) == normalize_pages(gt["evidence_pages"])
                  and raw["predicted_answer"] == result["predicted_answer"], "raw_exact_GT_order_and_duplicates_preserved:" + str(k))
            if source["kind"] in ("new_judge", "completed_journal_replay"):
                rid = source.get("request_id") or labels[source["label"]]
                used_requests.add(rid)
                start, end = starts[rid], ends[rid]
                choice = end["response"]["choices"][0]
                check(choice["finish_reason"] != "length" and choice["message"]["content"].strip() == raw["explanation"], "raw_from_actual_judge_response:" + str(k))
                prompt = (f"Question: {gt['question']}\nPredicted Answer: {result['predicted_answer']}\nGround Truth Answer: {gt['answer']}\n\n"
                          "Please evaluate if the predicted answer is correct compared to the ground truth.\n"
                          "Score the answer on:\nBinary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect\n\n"
                          'Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {"binary_correctness": 1}')
                check(start["payload"]["messages"] == [dict(role="user", content=prompt)], "actual_judge_only_final_exact_GT:" + str(k))
            elif source["kind"] == "T029_existing_same_case_answer":
                origin = by_fp[source["generation_fingerprint"]]
                check(origin["sample_id"] == k[0] and origin["predicted_answer"] == result["predicted_answer"]
                      and origin["raw_result"] == raw and digest(raw) == source["raw_result_sha256"], "raw_reuse_exact_current_origin:" + str(k))
            else:
                check(source["kind"] in ("T028_exact_same_case_answer", "T024_exact_same_case_answer", "T023_exact_same_case_answer", "T021_v2_exact_same_case_answer"), "known_historical_label_source:" + str(k))
                check(self.file_hash(source["path"]) == source["file_sha256"] and self.file_hash(source["results_path"]) == source["results_sha256"], "historical_label_source_files_immutable:" + str(k))
                origin = prior_rows(source["path"])[source["line"] - 1]
                check(origin["sample_id"] == k[0] and origin["predicted_answer"] == result["predicted_answer"]
                      and origin["raw_result"] == raw and digest(raw) == source["raw_result_sha256"]
                      and origin["generation_fingerprint"] == source["generation_fingerprint"], "raw_reuse_exact_historical_origin:" + str(k))
        check(scores.keys() == expected, "all_planned_scores_bound")
        check(used_requests == starts.keys(), "all_physical_judges_have_logical_origin")
        return scores, dict(physical_calls=len(starts), logical_scored_jobs=len(scores), judgment_sources=dict(source_kinds), **tokens)

    def run(self, workers=4):
        output, check = self.output, self.check
        ready = readiness(output)
        if not ready["ready"]:
            raise RuntimeError(json.dumps(ready))
        plan = json.loads((output / "plan.json").read_text())
        freeze = json.loads((output / "freeze.json").read_text())
        ph, fh = self.file_hash(output / "plan.json"), self.file_hash(output / "freeze.json")
        cases_list = r.rows(output / "cohort.jsonl")
        cases = {case["sample_id"]: case for case in cases_list}
        expected, directories = layout(plan, cases)
        check(plan["cases"] == cases_list and len(cases) == 1091 and len(plan["arms"]) == 29, "full_fixed1091_and29arms")
        check(len(expected) == plan["expected_jobs"] == 31831 and plan["expected_primary_jobs"] == 31639, "full31831_denominator")
        check(sum(2 in c["replicas"] for c in cases.values()) == 32 and sum(3 in c["replicas"] for c in cases.values()) == 16, "frozen_repeat_denominators")
        check(plan["config"]["seed_stride"] == 0 and plan["config"]["max_iter"] == 2
              and plan["config"]["max_call_retries"] == 1, "same_seed_single_attempt_effective_prefix")
        preserved = self.frozen(plan, freeze, ph)
        parent_summary = self.parent_segment(plan)
        index, cache_result = wire_cache.build(output, verify_all=True, workers=workers)
        physical = r.rows(output / "physical_requests.jsonl")
        starts, ends = settled(physical, "start", "end")
        check(starts.keys() == ends.keys() == index["entries"].keys(), "all_physical_wires_settled_and_independently_decoded")
        check(not (starts.keys() & self.parent_request_ids), "all_recovery_physical_generations_fresh")
        check(len(starts) <= plan["config"]["max_physical_calls"] == 39475, "generation_physical_hard_budget")
        budget = json.loads((output / "physical_budget.json").read_text())
        check(budget["plan_sha256"] == ph and budget["limit"] == 39475 and budget["reserved"] == len(starts), "durable_reservations_match_physical_calls")
        gpu_seconds = self.runtime(plan, ph, starts)

        @lru_cache(maxsize=512)
        def metadata(rid):
            entry = index["entries"][rid]
            value = json.loads(Path(entry["path"]).read_text())
            check(value["version"] == "T029_decoded_wire_v2" and value["decoder_sha256"] == index["decoder_sha256"]
                  and value["end_event_sha256"] == digest(ends[rid]), "decoded_metadata_source_identity:" + rid)
            check(value["choices_sha256"] == digest(ends[rid].get("choices")), "decoded_response_choices_binding:" + rid)
            return dict(value, choices=ends[rid].get("choices") or [], response_usage=ends[rid].get("usage"))

        tokens = Counter(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        physical_images = 0
        concurrency = defaultdict(list)
        for rid, end in ends.items():
            start, meta = starts[rid], metadata(rid)
            check(end["outcome"] == "response_received" and end["plan_sha256"] == start["plan_sha256"] == ph, "physical_determinate_plan_binding:" + rid)
            check(end["request_wire"]["sha256"] == end["request_sha256"] == meta["actual_request_sha256"], "actual_full_HTTP_bytes_hash:" + rid)
            check(Path(end["request_wire"]["path"]).parent == r.resolve(plan["config"]["artifact_dir"]) / "wire", "all_generation_fresh_T029_artifacts:" + rid)
            k = key(end)
            check(k in expected, "physical_planned_job:" + rid)
            case = cases[k[0]]
            gpu = 3 - case["gpu_assignment"] if k[1] == 2 else case["gpu_assignment"]
            endpoint = plan["config"]["endpoints_by_gpu"][str(gpu)]
            check(end["gpu_id"] == start["gpu_id"] == gpu and end["endpoint"] == endpoint
                  and meta["actual_url"] == endpoint + "/chat/completions", "physical_actual_assigned_GPU:" + rid)
            params = meta["sampling_payload"]
            check(params["seed"] == plan["config"]["seed_base"] + case["dataset_index"] and params["model"] == "docmemo-model"
                  and params["max_tokens"] == 16384 and params["chat_template_kwargs"]["enable_thinking"] is False,
                  "physical_actual_model_seed_thinking_budget:" + rid)
            stage = end["stage"]
            check(stage in ("retrieval", "qa") and params["temperature"] == (.6 if stage == "retrieval" else .1)
                  and params["top_p"] == (.95 if stage == "retrieval" else .001)
                  and not params.get("stream") and params.get("n", 1) == 1, "physical_original_stage_sampling:" + rid)
            check(end["image_count"] == len(meta["images"]) and (stage != "retrieval" or not meta["images"]), "physical_actual_image_count:" + rid)
            for field in tokens:
                tokens[field] += (end.get("usage") or {}).get(field, 0) or 0
            physical_images += end["image_count"]
            concurrency[gpu].extend([(start["unix"], 1), (end["unix"], -1)])
        peak = {}
        for gpu, events in concurrency.items():
            active, maximum = 0, 0
            for _, delta in sorted(events, key=lambda event: (event[0], event[1])):
                active += delta
                maximum = max(maximum, active)
                check(0 <= active <= 4, "physical_GPU_concurrency:" + str(gpu))
            check(active == 0, "physical_GPU_all_requests_finished:" + str(gpu))
            peak[str(gpu)] = maximum

        results, exposures, sample_windows = {}, {}, {}
        result_hashes = {}
        for replica, arm in directories:
            destination = r.job_dir(output, arm, replica)
            path = destination / "results.jsonl"
            result_hashes[str(path)] = self.file_hash(path)
            for result in r.rows(path):
                k = key(result)
                check(k in expected and k not in results, "unique_planned_generation:" + str(k))
                check(k[1:] == (replica, arm), "result_file_arm_replica:" + str(k))
                results[k] = result
            samples = r.rows(destination / "samples.jsonl")
            began, finished = {}, {}
            for event in samples:
                target = began if event["event"] == "start" else finished
                check(event["event"] in ("start", "end") and key(event) not in target, "sample_single_start_end:" + str(key(event)))
                target[key(event)] = event
            permitted = {k for k in expected if k[1:] == (replica, arm)}
            check(began.keys() == finished.keys() == permitted, "sample_journal_complete:" + str((replica, arm)))
            for k, event in began.items():
                sample_windows[k] = (event["unix"], finished[k]["unix"])
            events = r.rows(destination / "requests.jsonl")
            logical_starts, logical_ends = {}, {}
            for event in events:
                target = logical_starts if event["event"] == "start" else logical_ends
                check(event["event"] in ("start", "end") and event["logical_id"] not in target, "unique_logical_event:" + event["logical_id"])
                target[event["logical_id"]] = event
            check(logical_starts.keys() == logical_ends.keys(), "logical_settled:" + str((replica, arm)))
            for lid, event in logical_ends.items():
                k, stage = key(event), event["stage"]
                check(k in permitted and stage not in exposures.setdefault(k, {}), "logical_single_attempt_stage:" + str(k) + stage)
                check(logical_starts[lid]["request_sha256"] == event["request_sha256"], "logical_start_end_body_binding:" + lid)
                exposures[k][stage] = event
        check(results.keys() == expected, "all31831_results_unique_and_terminal")
        sample_concurrency = defaultdict(list)
        for case_index, case in enumerate(cases_list):
            sid = case["sample_id"]
            for replica in case["replicas"]:
                arms = case["replica_arms"][str(replica)]
                offset = (case_index + replica - 1) % len(arms)
                ordered = arms[offset:] + arms[:offset]
                actual = sorted(arms, key=lambda arm: sample_windows[sid, replica, arm][0])
                check(actual == ordered, "frozen_rotated_arm_order:" + str((sid, replica)))
                for previous, following in zip(actual, actual[1:]):
                    check(sample_windows[sid, replica, previous][1] <= sample_windows[sid, replica, following][0],
                          "same_case_arms_sequential:" + str((sid, replica)))
                gpu = 3 - case["gpu_assignment"] if replica == 2 else case["gpu_assignment"]
                for arm in arms:
                    lo, hi = sample_windows[sid, replica, arm]
                    sample_concurrency[gpu].extend([(lo, 1), (hi, -1)])
        for gpu, events in sample_concurrency.items():
            active = 0
            for _, delta in sorted(events, key=lambda event: (event[0], event[1])):
                active += delta
                check(0 <= active <= 4, "actual_GPU_worker_concurrency:" + str(gpu))
            check(active == 0, "actual_GPU_workers_terminal:" + str(gpu))
        from src.t029.full_factor_audit import FactorAuditor
        factor_auditor = FactorAuditor(output)
        physical_claims = Counter()
        logical_images = 0
        for k, result in results.items():
            sid, replica, arm = k
            case = cases[sid]
            gpu = 3 - case["gpu_assignment"] if replica == 2 else case["gpu_assignment"]
            endpoint = plan["config"]["endpoints_by_gpu"][str(gpu)]
            check(result["input"] == case["input"] and set(result["input"]) == {"doc_id", "question"}, "public_input_only_two_fields:" + str(k))
            check(result["plan_sha256"] == ph and result["seed"] == plan["config"]["seed_base"] + case["dataset_index"]
                  and result["gpu_id"] == gpu and result["endpoint"] == endpoint, "result_complete_execution_identity:" + str(k))
            check(self.file_hash(result["trace_path"]) == result["trace_sha256"], "trace_immutable:" + str(k))
            check(Path(result["trace_path"]).resolve() == (r.job_dir(output, arm, replica) / "traces" / (sid + ".json")).resolve(), "fresh_T029_trace_path:" + str(k))
            trace = json.loads(Path(result["trace_path"]).read_text())
            check(trace["input"] == case["input"] and trace["actual_online_encoder_executed"] is False
                  and trace["seed"] == result["seed"] and trace["factors"] == result["factors"], "trace_execution_identity_and_no_freshencoder:" + str(k))
            stages = exposures.get(k, {})
            check("retrieval" in stages and set(stages) <= {"retrieval", "qa"}, "single_effective_navigation_QA_prefix:" + str(k))
            check(result["logical_calls"] == len(stages) and result["physical_calls"] == sum(e["physical"] for e in stages.values())
                  and result["reused_calls"] == sum(e["reused"] for e in stages.values()), "result_cost_exposure_counts:" + str(k))
            physical_ids = []
            for stage, event in stages.items():
                rid = event["physical_request_id"]
                check(rid in ends, "logical_has_fresh_T029_physical_origin:" + str(k) + stage)
                origin, meta = ends[rid], metadata(rid)
                check(event["request_wire"] == origin["request_wire"] and event["response_wire"] == origin["response_wire"]
                      and event["request_sha256"] == origin["request_sha256"] and event["choices"] == origin["choices"]
                      and event["usage"] == origin["usage"], "reuse_exact_fullbody_and_actual_response:" + str(k) + stage)
                check(event["sample_id"] == origin["sample_id"] == sid and event["replica"] == origin["replica"] == replica
                      and event["gpu_id"] == origin["gpu_id"] == gpu and event["endpoint"] == origin["endpoint"] == endpoint
                      and event["stage"] == origin["stage"], "cache_isolated_case_replica_GPU_endpoint_stage:" + str(k) + stage)
                cache_key = digest(dict(plan=ph, replica=replica, sample=sid, gpu_id=gpu, stage=stage, endpoint=endpoint,
                                        body_sha256=event["request_sha256"]))
                check(cache_key == event["payload_cache_key"], "cache_exact_fullbody_key:" + str(k) + stage)
                cached = json.loads((output / "response_cache" / (cache_key + ".json")).read_text())
                check(cached["physical_request_id"] == rid and cached["request_wire"] == origin["request_wire"]
                      and cached["response_wire"] == origin["response_wire"] and cached["plan_sha256"] == ph, "cache_real_origin_binding:" + str(k) + stage)
                check(event["physical"] is not event["reused"] and event["outcome"] == "response_received", "logical_known_physical_or_reuse:" + str(k) + stage)
                if event["physical"]:
                    check(event["logical_id"] == origin["logical_id"] and origin["arm"] == arm, "physical_charge_at_actual_origin_arm:" + str(k) + stage)
                    physical_claims[rid] += 1
                    physical_ids.append(rid)
                lo, hi = sample_windows[k]
                check(lo <= event["unix"] <= hi, "logical_within_single_sample_execution:" + str(k) + stage)
                check(len(event["image_provenance"]) == len(meta["images"]) == event["image_count"], "actual_image_provenance_count:" + str(k) + stage)
                for provenance, image in zip(event["image_provenance"], meta["images"]):
                    check(provenance["canonical_png_sha256"] == image["png_sha256"]
                          and provenance["decoded_rgb_sha256"] == provenance["decodedRGBpixelhash"] == image["decoded_rgb_sha256"]
                          and provenance["width"] == image["width"] and provenance["height"] == image["height"]
                          and provenance["canonical_png_bytes"] == image["png_bytes"] and provenance["mode"] == "RGB",
                          "original_PNG_to_actual_canonical_pixels_chain:" + str(k) + stage)
            check(result["physical_request_ids"] == physical_ids, "result_physical_request_ids:" + str(k))
            expected_bindings = [dict(stage=stage, request_id=event["physical_request_id"], reused=event["reused"],
                                      request_sha256=event["request_sha256"]) for stage, event in stages.items()]
            check(result["logical_physical_bindings"] == trace["logical_physical_bindings"] == expected_bindings,
                  "result_and_trace_actual_logical_bindings:" + str(k))
            for field in tokens:
                check(result[field] == sum((e.get("usage") or {}).get(field, 0) or 0 for e in stages.values() if e["physical"]), "result_physical_token_partition:" + str(k) + field)
            check(result["logical_reading_pages"] == sum(e["image_count"] for e in stages.values()), "result_logical_reading_cost:" + str(k))
            check(result["physical_reading_pages"] == sum(e["image_count"] for e in stages.values() if e["physical"]), "result_physical_reading_cost:" + str(k))
            for field in ("prompt_tokens", "completion_tokens"):
                check(result["logical_" + field] == sum((e.get("usage") or {}).get(field, 0) or 0 for e in stages.values()), "result_logical_token_exposure:" + str(k) + field)
            check(result["stage_calls"] == dict(retrieval=1, qa=int("qa" in stages)), "one_attempt_per_recorded_stage:" + str(k))
            logical_images += result["logical_reading_pages"]
            qa = stages.get("qa")
            choices = metadata(qa["physical_request_id"])["choices"] if qa else []
            finish = choices[0].get("finish_reason") if choices else None
            raw = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
            parsed = extract_final(raw, finish_reason=finish)
            check(result["final_extraction"] == parsed and result["predicted_answer"] == parsed["answer"]
                  and trace["final_extraction"] == parsed, "v2_bound_verbatim_actual_QA_completion:" + str(k))
            check(result["execution_status"] == ("success" if parsed["status"] == "success" else "failed")
                  and result["final_finish_reason"] == finish, "v2_execution_failure_retained:" + str(k))
            if qa:
                images = [event for event in trace["trace"] if event["event"] == "qa_images"]
                check(len(images) == 1 and images[0]["image_sha256"] == [p["original_png_sha256"] for p in qa["image_provenance"]], "trace_renderer_original_hash_binding:" + str(k))
                check(len(result["pages_for_qa"]) == qa["image_count"], "actual_image_page_labels_count:" + str(k))
            factor_auditor.audit_job(case, result, trace, stages, metadata)
        check(physical_claims.keys() == starts.keys() and all(n == 1 for n in physical_claims.values()), "every_physical_call_charged_exactly_once")
        for sid, case in cases.items():
            for s in (0, 1):
                for c in (0, 1):
                    low, high = [exposures[sid, 1, f"s{s}c{c}p{p}"]["retrieval"] for p in (0, 1)]
                    check(low["request_sha256"] == high["request_sha256"] and low["physical_request_id"] == high["physical_request_id"], "P_shared_actual_navigation:" + sid + str((s, c)))
            for replica in case["replicas"]:
                if replica == 1:
                    continue
                for arm in case["replica_arms"][str(replica)]:
                    first, repeat = [exposures[sid, rep, arm]["retrieval"] for rep in (1, replica)]
                    check(first["request_sha256"] == repeat["request_sha256"] and first["physical_request_id"] != repeat["physical_request_id"], "repeat_same_actual_body_independent_physical_generation:" + str((sid, replica, arm)))
                    check(first["gpu_id"] != repeat["gpu_id"] if replica == 2 else first["gpu_id"] == repeat["gpu_id"], "repeat_frozen_card_assignment:" + str((sid, replica, arm)))
        factor_proof = factor_auditor.finish()
        check(factor_proof["passed"] is True and factor_proof["plan_sha256"] == ph and factor_proof["freeze_sha256"] == fh
              and factor_proof["expected_logical_jobs"] == factor_proof["checked_logical_jobs"] == len(expected)
              and not factor_proof["errors"] and factor_proof["source_sha256"] == self.file_hash(ROOT / "src/t029/full_factor_audit.py"),
              "all_actual_factor_inputs_independently_reconstructed")
        scores, judge_cost = self.judge(plan, cases, results, expected, ph)
        for score in scores.values():
            source_path = score["judgment_source"].get("path")
            check(not source_path or not Path(source_path).resolve().is_relative_to(Path(self.carryover["parent_output"]).resolve()),
                  "no_interrupted_parent_judgments_reused:" + str(key(score)))
        metrics = json.loads((output / "metrics.json").read_text())
        check(metrics["plan_sha256"] == ph and metrics["generated_jobs"] == metrics["scored_jobs"] == metrics["resolved_scores"] == len(expected), "metrics_final_denominator")
        counts = {arm: sum(scores[sid, 1, arm]["score"] for sid in cases) for arm in plan["arms"]}
        effects = metrics["views"]["full1091"]["effects"]
        for arm, count in counts.items():
            self.close(count, effects["accuracy:" + arm]["raw_net"], "independent_main_correct_count:" + arm)
            self.close(count / 1091, effects["accuracy:" + arm]["estimate"], "independent_main_accuracy:" + arm)
        pairs = {}
        for name, (positive, negative) in dict(plan["analysis"]["primary_pairs"], **plan["analysis"]["secondary_pairs"]).items():
            delta = [scores[sid, 1, positive]["score"] - scores[sid, 1, negative]["score"] for sid in cases]
            pairs[name] = dict(net=sum(delta), wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta), ties=sum(d == 0 for d in delta))
            observed = effects["pair:" + name]
            self.close(sum(delta), observed["raw_net"], "independent_main_pair_net:" + name)
            self.close(sum(delta) / 1091, observed["estimate"], "independent_main_pair_estimate:" + name)
            check(observed["positive_cases"] == pairs[name]["wins"] and observed["negative_cases"] == pairs[name]["losses"], "independent_main_pair_win_loss:" + name)
        for stage, cost in (("generation", dict(physical_calls=len(starts), **tokens)), ("judge", judge_cost)):
            observed = metrics["costs"][stage]
            check(observed["physical_requests"] == observed["settled_requests"] == cost["physical_calls"] and not observed["unknown_request_ids"], "metrics_actual_physical_count:" + stage)
            for field in tokens:
                check(observed[field] == cost[field], "metrics_actual_physical_tokens:" + stage + field)
        check(sum(row["physical_calls"] for row in results.values()) == len(starts), "logical_results_partition_physical_cost")
        for field in tokens:
            check(sum(row[field] for row in results.values()) == tokens[field], "logical_results_partition_physical_tokens:" + field)
        stats_path = output / "independent_statistics.json"
        stats = json.loads(stats_path.read_text())
        check(stats["passed"] is True and stats["plan_sha256"] == ph and stats["metrics_sha256"] == self.file_hash(output / "metrics.json")
              and stats["judgments_sha256"] == self.file_hash(output / "judgments.jsonl")
              and stats["source_sha256"] == self.file_hash(ROOT / "src/t029/independent_statistics.py"), "independent_statistics_bound_to_final_data_and_source")
        check(metrics["historical_fixed"]["correct_counts"] == {"sd": 628, "sdp": 664, "docmemo": 644}, "old_fixed_counts_preserved")
        bindings = {name.removesuffix(".json").removesuffix(".jsonl") + "_sha256": self.file_hash(output / name)
                    for name in ("plan.json", "freeze.json", "cohort.jsonl", "grading_freeze.json", "judgments.jsonl", "metrics.json",
                                 "physical_requests.jsonl", "judge_requests.jsonl", "generation_complete.json", "wire_audit_cache_index.json", "independent_statistics.json")}
        bindings["cache_watch_state_sha256"] = self.file_hash(output / "cache_watch_state.json")
        for name in ("preflight_runner_audit.json", "smoke_wire_audit.json", "smoke_actual_audit.json"):
            bindings[name.removesuffix(".json") + "_sha256"] = self.file_hash(output / name)
        bindings.update(result_files=result_hashes, audit_source_sha256=self.file_hash(__file__),
                        wire_decoder_sha256=self.file_hash(wire_cache.__file__),
                        factor_source_sha256=self.file_hash(ROOT / "src/t029/full_factor_audit.py"),
                        factor_audit_sha256=self.file_hash(output / "factor_audit.json"))
        total_cost = dict(version="T029_all_attempts_actual_cost_v1", parent=parent_summary,
                          recovery_generation=dict(physical_calls=len(starts), **tokens), recovery_judge=judge_cost,
                          generation=dict(physical_calls=parent_summary["generation"]["physical_calls"] + len(starts),
                                          hard_limit=self.carryover["total_gen_limit"],
                                          **{field: parent_summary["generation"][field] + tokens[field] for field in tokens}),
                          judge=dict(physical_calls=parent_summary["judge"]["physical_calls"] + judge_cost["physical_calls"],
                                     hard_limit=self.carryover["total_judge_limit"],
                                     **{field: parent_summary["judge"][field] + judge_cost[field] for field in tokens}),
                          gpu_seconds_by_gpu={gpu: parent_summary["gpu_seconds_by_gpu"][gpu] + value for gpu, value in gpu_seconds.items()},
                          interpretation="All interrupted and fresh attempts count toward resource use; only fresh recovery outputs enter method-effect estimates.")
        check(total_cost["generation"]["physical_calls"] <= self.carryover["total_gen_limit"] == 40000, "old_plus_new_generation_calls_within40000")
        check(total_cost["judge"]["physical_calls"] <= self.carryover["total_judge_limit"] == 32000, "old_plus_new_judge_calls_within32000")
        r.save(output / "total_cost.json", total_cost)
        bindings["carryover_sha256"] = self.file_hash(output / "carryover.json")
        bindings["interrupted_parent_asset_manifest_sha256"] = self.file_hash(output / "interrupted_parent_asset_manifest.json")
        bindings["total_cost_sha256"] = self.file_hash(output / "total_cost.json")
        proof = dict(version="T029_fresh_recovery_independent_terminal_audit_v1", passed=True, plan_sha256=ph, freeze_sha256=fh,
                     created_utc=datetime.now(timezone.utc).isoformat(), assertions=sum(self.counts.values()),
                     assertion_namespaces=dict(self.counts), errors=[], cases=1091, primary_jobs=31639, repetition_jobs=192,
                     generated_jobs=len(results), bound_judgments=len(scores), protected_assets=preserved,
                     independent_primary_correct_counts=counts, independent_primary_and_secondary_pairs=pairs,
                     generation_cost=dict(physical_calls=len(starts), logical_exposures=sum(len(stages) for stages in exposures.values()),
                                          reused_exposures=sum(row["reused_calls"] for row in results.values()),
                                          physical_image_exposures=physical_images, logical_image_exposures=logical_images, **tokens),
                     judge_cost=judge_cost, gpu_seconds=gpu_seconds, peak_physical_requests_by_gpu=peak,
                     interrupted_parent=parent_summary, total_cost=total_cost,
                     verified_gzip_wires=2 * len(starts), incremental_wire_audit=cache_result,
                     factor_audit=factor_proof, independent_statistics_sha256=self.file_hash(stats_path),
                     scope=dict(actual_full_wire_and_RGB_pixels="All completed physical T029 requests; every logical reuse bound to its exact case/replica/GPU/full-body origin.",
                                factor_inputs="Every planned logical job: independently reconstructed navigation/QA texts, parameters, page labels/order.",
                                independent_original_PDF_image_rerender="Real smoke4cases/116jobs plus fixed fact-review examples; not all1091 PDFs/jobs rerendered independently.",
                                statistical_recomputation=stats["scope"],
                                labels="Existing gpt-6-luna raw verdicts and documented execution-zero overlays only; no new judging.",
                                candidate_provenance="C0 frozen original SD first candidates, except mmlb-0561 explicitly reconstructed from original DocMemo first score vector after the old SD failed before exposing candidates; no fresh encoder.",
                                evidence_pages="Standing normalize_pages int conversion preserves sequence and duplicate labels; no sorting/deduplication."),
                     no_API_calls_by_auditor=True, no_regrading=True, old_fixed_results_preserved=True,
                     new_contemporaneous_controls=True,
                     elapsed_seconds=time.monotonic() - self.started, bindings=bindings)
        r.save(output / "final_audit.json", proof)
        return proof


def component_preflight(output):
    """Exercise terminal label validation on a stable, read-only score prefix.

    This is explicitly a component test, not full-plan readiness or a result
    claim. Appended rows do not alter the captured prefix; no producer is paused.
    """
    from evaluation.evaluate_responses import normalize_pages
    output = Path(output)
    plan = json.loads((output / "plan.json").read_text())
    ph = wire_cache.file_sha(output / "plan.json")
    cases = {case["sample_id"]: case for case in plan["cases"]}
    score_rows = r.rows(output / "judgments.jsonl")
    r.require(score_rows, "No actual score prefix for terminal-label component test")
    expected = {key(row) for row in score_rows}
    events = r.rows(output / "judge_requests.jsonl")
    labels = {event["label"]: event["request_id"] for event in events if event["event"] == "request_start"}
    used = {source.get("request_id") or labels[source["label"]] for row in score_rows
            if (source := row["judgment_source"])["kind"] in ("new_judge", "completed_journal_replay")}
    _, directories = layout(plan, cases)
    results = {key(row): row for replica, arm in directories
               for row in r.rows(r.job_dir(output, arm, replica) / "results.jsonl") if key(row) in expected}
    with tempfile.TemporaryDirectory(prefix="t029_final_audit_label_probe_") as temporary:
        target = Path(temporary)
        (target / "judgments.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in score_rows))
        (target / "judge_requests.jsonl").write_text("".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events if event["request_id"] in used))
        auditor = Audit(target)
        scores, cost = auditor.judge(plan, cases, results, expected, ph)
        for pages in ([1, 1], [22, 23, 24, 25, 16, 27, 28, 29], [6, 6, 6, 6, 6, 6]):
            auditor.check(normalize_pages(pages) == tuple(pages), "standing_page_order_duplicate_preflight")
        proof = dict(passed=True, plan_sha256=ph, audit_source_sha256=auditor.file_hash(__file__),
                     created_utc=datetime.now(timezone.utc).isoformat(), bound_scores=len(scores), physical_judge_calls=cost["physical_calls"],
                     assertions=sum(auditor.counts.values()), assertion_namespaces=dict(auditor.counts),
                     score_prefix_records_digest=digest(score_rows), score_prefix_length=len(score_rows),
                     scope="Terminal-label validator component against a read-only partial score prefix; not full experiment completeness.",
                     standing_page_normalization="int only; original order and duplicate labels retained",
                     new_API_calls=0, new_judge_calls=0)
    r.save(output / "final_audit_component_preflight.json", proof)
    return proof


def carryover_preflight(output):
    """Test recovery debit/preservation checks before any fresh model call."""
    output = Path(output)
    plan = json.loads((output / "plan.json").read_text())
    auditor = Audit(output)
    auditor.check(auditor.file_hash(ROOT / "src/t029/final_audit.py") == ORIGINAL_FINAL_AUDIT_SHA256,
                  "original_terminal_auditor_source_preserved")
    parent = auditor.parent_segment(plan)
    proof = dict(passed=True, version="T029_recovery_final_audit_carryover_component_v1",
                 created_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=auditor.file_hash(output / "plan.json"),
                 source_sha256=auditor.file_hash(__file__), original_auditor_source_sha256=ORIGINAL_FINAL_AUDIT_SHA256,
                 assertions=sum(auditor.counts.values()), assertion_namespaces=dict(auditor.counts), parent=parent,
                 scope="Recovery carryover/cumulative-budget component; full fresh generation and judging are not yet audited.",
                 no_API_calls=True, no_new_judge_calls=True)
    r.save(output / "recovery_final_component_preflight.json", proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check-ready", action="store_true")
    parser.add_argument("--component-preflight", action="store_true")
    parser.add_argument("--carryover-preflight", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4)
    args = parser.parse_args()
    if args.check_ready:
        print(json.dumps(readiness(args.output)))
        return
    if args.component_preflight:
        print(json.dumps(component_preflight(args.output)))
        return
    if args.carryover_preflight:
        proof = carryover_preflight(args.output)
        print(json.dumps({k: proof[k] for k in ("passed", "plan_sha256", "source_sha256", "assertions", "parent")}))
        return
    state = readiness(args.output)
    if not state["ready"]:
        print(json.dumps(state))
        raise SystemExit(2)
    auditor = Audit(args.output)
    try:
        result = auditor.run(args.workers)
    except BaseException as exc:
        r.save(args.output / "final_audit_failure.json", dict(passed=False, created_utc=datetime.now(timezone.utc).isoformat(),
                reason=str(exc), error_type=type(exc).__name__, assertion_namespaces=dict(auditor.counts),
                no_API_calls_by_auditor=True, source_sha256=wire_cache.file_sha(__file__)))
        raise
    print(json.dumps({name: result[name] for name in ("passed", "plan_sha256", "freeze_sha256", "assertions", "generated_jobs", "bound_judgments", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
