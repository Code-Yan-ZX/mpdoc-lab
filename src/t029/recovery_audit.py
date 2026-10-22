"""CPU-only pre-outcome budget proof for a completely fresh T029 recovery.

Navigation full HTTP bodies are reconstructed from the already frozen public
resources, without reading any answer label or generated text. The QA request
bound is deliberately one per planned arm. A conservative judge bound only uses
the guaranteed native/commonC0 same-input pair for exact-ranked candidate lists.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from src.t029 import runner as r
from src.t029.smoke_actual_audit import Auditor, arm_factors
from src.t029.wire_audit_cache import file_sha

OUT = r.ROOT / "research/results/T029_r2"
PARENT = r.OUT


def budget_proof(output=OUT, parent=PARENT):
    output, parent = Path(output), Path(parent)
    original = json.loads((parent / "plan.json").read_text())
    plan_path = output / "plan.json"
    has_recovery_plan = plan_path.exists()
    plan_bytes = plan_path.read_bytes() if has_recovery_plan else None
    plan = json.loads(plan_bytes) if has_recovery_plan else original
    r.require(plan["cases"] == original["cases"] and plan["arms"] == original["arms"], "Recovery changed fixed cases/arms")
    for field in ("model", "max_tokens", "seed_base", "seed_stride", "max_iter", "max_call_retries",
                  "summary_dirs_by_level", "candidate_cache_paths_by_level", "retrieval_prompt", "qa_prompt", "judge"):
        r.require(plan["config"][field] == original["config"][field], "Recovery scientific input differs: " + field)
    events = r.rows(parent / "physical_requests.jsonl")
    gen_starts = {row["request_id"]: row for row in events if row["event"] == "start"}
    gen_ends = {row["request_id"]: row for row in events if row["event"] == "end"}
    r.require(gen_starts.keys() == gen_ends.keys(), "Interrupted physical starts are not all accounted for")
    judges = r.rows(parent / "judge_requests.jsonl")
    judge_starts = {row["request_id"]: row for row in judges if row["event"] == "request_start"}
    judge_ends = {row["request_id"]: row for row in judges if row["event"] == "request_end"}
    r.require(judge_starts.keys() == judge_ends.keys(), "Interrupted judge starts are not all accounted for")
    r.require(len(gen_starts) == 525 and len(judge_starts) == 280, "Interrupted cost changed")
    gen_remaining = original["config"]["max_physical_calls"] - len(gen_starts)
    judge_remaining = original["config"]["new_judge_limit"] - len(judge_starts)
    if has_recovery_plan:
        r.require(plan["config"]["max_physical_calls"] == gen_remaining and plan["config"]["new_judge_limit"] == judge_remaining,
                  "Recovery budget does not debit all interrupted physical starts")
    independent = Auditor(parent)
    nav_primary = nav_repeats = primary_jobs = repeat_jobs = 0
    alias_cases = []
    case_rows = []
    navigation_histogram = Counter()
    for case in plan["cases"]:
        sid, public = case["sample_id"], case["input"]
        by_family = {}
        request_hash = {}
        for arm in plan["arms"]:
            f = arm_factors(arm)
            family = f["S"], f["C"], f["N"]
            if family not in by_family:
                _, _, prompt, _ = independent.navigation(public, case, f)
                payload = independent.parameters(plan["config"]["seed_base"] + case["dataset_index"], "retrieval", f)
                payload["messages"] = [dict(role="user", content=prompt)]
                by_family[family] = r.sha(r.encoded(payload))
            request_hash[arm] = by_family[family]
        r.require(request_hash["docmemo_native"] == request_hash["c0n1o1q1"], "Native/commonC0 navigation differs: " + sid)
        per_replica = {}
        for replica, arms in case["replica_arms"].items():
            n = len({request_hash[arm] for arm in arms})
            per_replica[replica] = dict(logical_jobs=len(arms), unique_navigation_bodies=n, QA_upper=len(arms), physical_generation_upper=n + len(arms))
            if int(replica) == 1:
                nav_primary += n
                primary_jobs += len(arms)
                navigation_histogram[n] += 1
            else:
                nav_repeats += n
                repeat_jobs += len(arms)
        if case["candidate_pages_by_level"]["0"] == case["docmemo_candidate_pages"]:
            common, native = arm_factors("c0n1o1q1"), arm_factors("docmemo_native")
            r.require({k: v for k, v in common.items() if k != "C"} == {k: v for k, v in native.items() if k != "C"},
                      "Guaranteed judge-alias factors differ")
            alias_cases.append(sid)
        case_rows.append(dict(sample_id=sid, replica_bounds=per_replica, guaranteed_native_commonC0_QA_alias=sid in alias_cases))
    r.require(primary_jobs == 31639 and repeat_jobs == 192 and len(alias_cases) == 1061, "Fixed job/alias cardinality differs")
    generation_upper = primary_jobs + repeat_jobs + nav_primary + nav_repeats
    judge_upper = primary_jobs + repeat_jobs - len(alias_cases)
    r.require(generation_upper <= gen_remaining and judge_upper <= judge_remaining, "Remaining cumulative budget insufficient for strict static bound")
    bindings = dict(parent_plan_sha256=file_sha(parent / "plan.json"), parent_freeze_sha256=file_sha(parent / "freeze.json"),
                    parent_physical_requests_sha256=file_sha(parent / "physical_requests.jsonl"),
                    parent_judge_requests_sha256=file_sha(parent / "judge_requests.jsonl"),
                    source_sha256=file_sha(__file__), independent_constructor_source_sha256=file_sha(r.ROOT / "src/t029/smoke_actual_audit.py"),
                    bridge_source_sha256=file_sha(r.ROOT / "src/t029/bridge.py"), grader_source_sha256=file_sha(r.ROOT / "src/t029/grade.py"))
    for name in ("bridge_source_sha256", "grader_source_sha256"):
        r.require(bindings[name], "Missing executable binding")
    proof = dict(version="T029_fresh_recovery_pre_outcome_budget_proof_v1", passed=True,
                 created_utc=datetime.now(timezone.utc).isoformat(), parent_output=str(parent.resolve()),
                 recovery_output=str(output.resolve()), plan_sha256=r.sha(plan_bytes) if has_recovery_plan else None,
                 cases=1091, primary_jobs=primary_jobs, repetition_jobs=repeat_jobs,
                 generation=dict(primary_unique_navigation_bodies=nav_primary, repeat_unique_navigation_bodies=nav_repeats,
                                 primary_navigation_class_histogram=dict(navigation_histogram),
                                 all_QA_upper=primary_jobs + repeat_jobs, new_physical_upper=generation_upper,
                                 interrupted_physical_starts=len(gen_starts), remaining_hard_limit=gen_remaining,
                                 cumulative_physical_upper=len(gen_starts) + generation_upper, cumulative_hard_limit=40000),
                 judge=dict(guaranteed_same_case_answer_pairs=len(alias_cases), new_physical_upper=judge_upper,
                            interrupted_physical_starts=len(judge_starts), remaining_hard_limit=judge_remaining,
                            cumulative_physical_upper=len(judge_starts) + judge_upper, cumulative_hard_limit=32000),
                 judge_alias_argument=[
                     "1061 cases have exactly the same ranked C0 and original DocMemo candidate lists, with identical frozen summaries/memory/score vectors.",
                     "Native and c0n1o1q1 have identical N/O/T/I/A/cap settings and exact normalized navigation HTTP bodies, hence share the one actual navigation result.",
                     "For any such navigation result, both arms construct identical selected pages, reader text/images/prompt and normalized QA HTTP body, or both have the same known input construction failure.",
                     "The frozen response cache shares that QA completion within the same case/replica/GPU; the frozen grader groups equal case/final/status jobs and sends at most one judge request, or zero for execution failures.",
                     "No historical verdict reuse, no interrupted-attempt verdict reuse, and no repetition agreement is assumed by this upper bound."],
                 generated_text_or_accuracy_labels_used=False, new_API_calls=0, new_judge_calls=0,
                 guaranteed_alias_case_ids=alias_cases, case_bounds=case_rows, bindings=bindings)
    if has_recovery_plan:
        r.require(plan_path.read_bytes() == plan_bytes, "Recovery plan changed during budget proof")
    r.save(output / "recovery_budget_proof.json", proof)
    return proof


def preflight(output=OUT):
    """Freeze-independent full input/parent-preservation check before smoke."""
    output = Path(output)
    plan_path, freeze_path = output / "plan.json", output / "freeze.json"
    plan, freeze = json.loads(plan_path.read_text()), json.loads(freeze_path.read_text())
    ph, fh = file_sha(plan_path), file_sha(freeze_path)
    checks = Counter()

    def check(condition, label):
        r.require(condition, label)
        checks[label.split(":", 1)[0]] += 1

    check(freeze["plan_sha256"] == ph and freeze["cohort_sha256"] == file_sha(output / "cohort.jsonl"), "new_plan_cohort_freeze")
    carry_path = r.resolve(plan["recovery"]["carryover_path"])
    carry = json.loads(carry_path.read_text())
    check(file_sha(carry_path) == plan["recovery"]["carryover_sha256"], "carryover_bound")
    parent = Path(carry["parent_output"])
    original = json.loads((parent / "plan.json").read_text())
    old_freeze = json.loads((parent / "freeze.json").read_text())
    check({k: v for k, v in plan.items() if k not in ("config", "recovery")} ==
          {k: v for k, v in original.items() if k != "config"}, "all_case_arm_seed_analysis_definitions_identical")
    allowed = {"artifact_dir", "max_physical_calls", "new_judge_limit", "max_new_judge_requests", "single_gpu_seconds_by_gpu"}
    differences = {k for k in set(plan["config"]) | set(original["config"]) if plan["config"].get(k) != original["config"].get(k)}
    check(differences == allowed, "only_declared_path_and_remaining_budget_config_changes")
    for field, filename in (("parent_plan_sha256", "plan.json"), ("parent_freeze_sha256", "freeze.json"),
                            ("parent_physical_requests_sha256", "physical_requests.jsonl"), ("parent_judge_requests_sha256", "judge_requests.jsonl"),
                            ("parent_judgments_sha256", "judgments.jsonl"), ("parent_generation_abort_sha256", "generation_abort.json")):
        check(file_sha(parent / filename) == carry[field], "parent_immutable_binding:" + filename)
    for group in ("sources", "resources"):
        for name, expected in r.bindings(freeze[group]):
            check(file_sha(r.resolve(name)) == expected, "all_frozen_" + group + ":" + name)
    for name, expected in r.bindings(old_freeze["sources"]):
        check(freeze["sources"][name] == expected, "all_original_30_generation_sources_unchanged:" + name)
    check(len(freeze["sources"]) == 33 and len(freeze["resources"]) == 2738, "recovery_freeze_cardinality")
    # The mature verifier checks contracts without rehashing each document a
    # second time; every resource was independently hashed immediately above.
    verified, verified_hash, cases = r.verify(output, document="", ledger=False)
    check(verified_hash == ph and verified == plan and len(cases) == 1091, "mature_runner_verifier_passed")
    check(plan["expected_jobs"] == 31831 and plan["expected_primary_jobs"] == 31639 and len(plan["arms"]) == 29, "exact_full_recovery_grid")
    check(carry["spent_gen"] == 525 and carry["spent_judge"] == 280 and carry["remaining_gen"] == 39475
          and carry["remaining_judge"] == 31720 and carry["no_parent_generations_reused"] is True
          and carry["no_parent_judgments_reused"] is True, "cumulative_call_budget_and_parent_exclusion")
    for gpu in (1, 2):
        import math
        completion_spec = carry["parent_runtime_completions"][str(gpu)]
        check(file_sha(completion_spec["path"]) == completion_spec["sha256"], "parent_runtime_completion_immutable:" + str(gpu))
        completion = json.loads(Path(completion_spec["path"]).read_text())
        check(completion["live"] is False and completion["cumulative_seconds"] == carry["gpu_seconds_by_gpu"][str(gpu)], "parent_GPU_released_and_accounted:" + str(gpu))
        remaining = math.floor(carry["total_gpu_seconds_by_gpu"][str(gpu)] - carry["gpu_seconds_by_gpu"][str(gpu)])
        check(remaining == carry["remaining_gpu_seconds_by_gpu"][str(gpu)] == plan["config"]["single_gpu_seconds_by_gpu"][str(gpu)], "remaining_per_GPU_hard_limit:" + str(gpu))
    check(not r.rows(output / "physical_requests.jsonl") and not r.rows(output / "judge_requests.jsonl"), "zero_recovery_model_and_judge_requests")
    check(not any((output / "arms").glob("r*/*/results.jsonl")), "zero_recovery_generations")
    check(Path(plan["config"]["artifact_dir"]).resolve() != Path(original["config"]["artifact_dir"]).resolve(), "separate_generation_wire_namespace")
    budget = budget_proof(output, parent)
    check(budget["passed"] and budget["plan_sha256"] == ph, "strict_pre_outcome_call_upper_bounds")
    protected = {}
    terminal_n = 0
    for directory in (parent / "arms").glob("r*/*"):
        for name in ("results.jsonl", "requests.jsonl", "samples.jsonl"):
            path = directory / name
            if path.exists():
                protected[str(path)] = file_sha(path)
        for result in r.rows(directory / "results.jsonl"):
            path = Path(result["trace_path"])
            check(file_sha(path) == result["trace_sha256"], "parent_terminal_trace_unchanged:" + result["job_id"])
            protected[str(path)] = result["trace_sha256"]
            terminal_n += 1
    check(terminal_n == carry["parent_terminal_results"] == 1007, "all_interrupted_results_retained_at_original_paths")
    for event in r.rows(parent / "physical_requests.jsonl"):
        if event["event"] != "end":
            continue
        for field in ("request_wire", "response_wire"):
            if field in event:
                spec = event[field]
                check(file_sha(spec["path"]) == spec["stored_sha256"], "parent_gzip_retained:" + spec["path"])
                protected[spec["path"]] = spec["stored_sha256"]
    manifest = dict(version="T029_interrupted_parent_core_assets_v1", parent_output=str(parent),
                    parent_plan_sha256=carry["parent_plan_sha256"], artifacts=protected, terminal_results=terminal_n)
    r.save(output / "interrupted_parent_asset_manifest.json", manifest)
    proof = dict(version="T029_fresh_recovery_independent_preflight_v1", passed=True, plan_sha256=ph, freeze_sha256=fh,
                 carryover_sha256=file_sha(carry_path), created_utc=datetime.now(timezone.utc).isoformat(),
                 assertions=sum(checks.values()), assertion_namespaces=dict(checks), errors=[],
                 cases=1091, arms=29, expected_jobs=31831, primary_jobs=31639, repetition_jobs=192,
                 all_original_generation_sources_unchanged=True, old_fixed_results_preserved=True,
                 all_parent_generations_and_judgments_excluded=True, new_contemporaneous_controls=True,
                 original_absolute_parent_trace_paths_preserved=True, parent_core_artifacts=len(protected),
                 parent_asset_manifest_sha256=file_sha(output / "interrupted_parent_asset_manifest.json"),
                 budget_proof_sha256=file_sha(output / "recovery_budget_proof.json"), generation_upper=budget["generation"], judge_upper=budget["judge"],
                 full_body_alias_proof_scope="Unchanged generation code and public resources; static navigation full-body reconstruction for all1091cases, plus the previously verified actual client7-pair full-body alias oracle.",
                 source_sha256=file_sha(__file__), no_API_calls=True, no_new_judge_calls=True)
    r.save(output / "preflight_runner_audit.json", proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        proof = preflight(args.output)
        print(json.dumps({key: proof[key] for key in ("passed", "plan_sha256", "freeze_sha256", "assertions", "expected_jobs")}))
        return
    proof = budget_proof(args.output, args.parent)
    print(json.dumps({key: proof[key] for key in ("passed", "plan_sha256", "generation", "judge")}))


if __name__ == "__main__":
    main()
