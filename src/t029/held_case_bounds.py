"""Predeclared CPU partial identification after a held-case judge service stop.

--check-source and --self-test never open actual judgments or outcome metrics.
Only explicit --run with a separately committed source/input freeze can read
actual labels. Unknowns are shared binary variables in memory, never verdicts.
No client is constructed and no canonical/phase/judgment file is ever written.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import stat
import subprocess

from src.t029 import analyze, grade

ROOT = grade.ROOT
GENERATION_ROOT = ROOT / "research/results/T029_r2"
FINAL = GENERATION_ROOT / "judging_final"
OLD_PENDING = GENERATION_ROOT / "judging_pending"
EFFECTIVE_POINTER = GENERATION_ROOT / "judge_effective_view.json"
OUT = GENERATION_ROOT / "held_case_bounds"
PROTOCOL = ROOT / "research/protocols/T029_held_case_identification_bounds.md"
REGISTRY = GENERATION_ROOT / "judge_incident_2.json"
PDF_ANOMALIES = ROOT / "research/results/T022/provenance/pdf_resource_audit.json"
SID = "mmlb-0095"
ORIGINAL_IDS = (3783, 3784, 3787)
SOURCE_REVISION = "unprepared_bounds_effective_stage_v3"
REQUIRED_NEW_SOURCES = tuple(ROOT / "src/t029" / name for name in
    ("held_case_bounds.py", "held_case_bounds_audit.py", "held_case_bounds_finish.py"))
VIEW_NAMES = ("full1091", "exclude_known_pdf_anomalies", "gpu_1", "gpu_2", "answerable", "NA")


def need(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return grade.digest(value)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            value.update(chunk)
    return value.hexdigest()


def snapshot(path):
    with Path(path).open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        data = handle.read()
    need(not data or data.endswith(b"\n"), "Incomplete sealed JSONL: " + str(path))
    lines = data.splitlines(keepends=True)
    return data, lines, [json.loads(raw) for raw in lines]


def journal(rows):
    starts, ends, labels = {}, {}, set()
    for row in rows:
        target = starts if row["event"] == "request_start" else ends if row["event"] == "request_end" else None
        need(target is not None and row["request_id"] not in target, "Unknown/duplicate physical judge event")
        target[row["request_id"]] = row
        if row["event"] == "request_start":
            need(row["label"] not in labels, "Duplicate physical judge label")
            labels.add(row["label"])
    need(starts.keys() == ends.keys() == set(range(1, len(starts) + 1)), "All actual requests must be settled and continuous")
    need(all(row["label"] == starts[rid]["label"] for rid, row in ends.items()), "Judge start/end label mismatch")
    return starts, ends


def registered_groups():
    """Allowed pre-outcome metadata: original three payloads and their members."""
    registry = json.loads(REGISTRY.read_text())
    groups = []
    for index, entry in enumerate(registry["new_failure_groups"], 1):
        members = [tuple(grade.result_key(row)) for row in entry["aliases"]]
        need(entry["failed_request_id"] == ORIGINAL_IDS[index - 1] and len(members) == (4, 6, 2)[index - 1], "Registered shared-group layout changed")
        need(all(key[0] == SID and key[1] == 1 for key in members), "Only the registered held rep1 groups may be shared")
        groups.append(dict(name="z" + str(index), failed_request_id=entry["failed_request_id"],
            payload_sha256=entry["original_payload_sha256"], member_keys=members))
    need(len(groups) == 3 and len({key for group in groups for key in group["member_keys"]}) == 12, "Shared groups overlap or are incomplete")
    return groups


def structural_coefficients(plan, groups):
    vectors, metadata, cubes, identities = analyze.contrasts(plan)
    need(len(vectors) == 133, "Frozen133 contrast contract changed")
    arms = plan["arms"]
    coefficients = {name: {group["name"]: sum(vector[arms.index(key[2])] for key in group["member_keys"]) for group in groups}
                    for name, vector in vectors.items()}
    return vectors, metadata, cubes, identities, coefficients


def source_contract():
    """No actual score, result, ledger, or metrics file is opened here."""
    plan = json.loads((GENERATION_ROOT / "plan.json").read_text())
    groups = registered_groups()
    vectors, metadata, cubes, identities, coefficients = structural_coefficients(plan, groups)
    grading = json.loads((GENERATION_ROOT / "grading_freeze.json").read_text())
    analyze_path = str(Path(analyze.__file__).resolve())
    grade_sources = {str((Path(path) if Path(path).is_absolute() else ROOT / path).resolve()): expected for path, expected in grading["sources"].items()}
    need(sha(analyze_path) == grade_sources[analyze_path] and grade_sources[str(PDF_ANOMALIES)] == sha(PDF_ANOMALIES), "Frozen statistics/PDF sensitivity source changed")
    need(plan["analysis"]["bootstrap_repetitions"] == 20000 and plan["analysis"]["bootstrap_seed"] == 20261029, "Frozen bootstrap parameters changed")
    zero = [name for name, weights in coefficients.items() if all(value == 0 for value in weights.values())]
    need(len(zero) == 84, "Predeclared84 shared-coefficient cancellations changed")
    bindings = {str(path.resolve()): sha(path) if path.is_file() else None for path in (*REQUIRED_NEW_SOURCES, PROTOCOL,
        Path(analyze.__file__), Path(grade.__file__), grade.EVALUATOR)}
    return dict(version="T029_bounds_source_contract_v1", source_structure_passed=True, plan_sha256=sha(GENERATION_ROOT / "plan.json"),
        protocol_sha256=sha(PROTOCOL), registry_sha256=sha(REGISTRY), pdf_anomalies_sha256=sha(PDF_ANOMALIES), sources=bindings, contrast_count=133,
        shared_groups=[dict(group, member_keys=[list(key) for key in group["member_keys"]]) for group in groups],
        group_coefficients=coefficients, zero_group_coefficient_terms=zero,
        primary_worst_point_width_pp={"pair:" + name: sum(abs(value) for value in coefficients["pair:" + name].values()) / 1091 * 100
                                      for name in plan["analysis"]["primary_pairs"]},
        views=list(VIEW_NAMES), source_revision=SOURCE_REVISION, final_parent_selection="Explicit root effective-view pointer, frozen at final preparation.",
        effective_pointer_path=str(EFFECTIVE_POINTER), stopped_pending_ancestor=str(OLD_PENDING), ancestor_failure_classification="Derived from sealed recursive stage proof and actual full-prefix ledger.",
        subgroup_contrast_scope="Full/PDF views133; GPU/answerability views use the original accuracy/pair subset.",
        bootstrap_repetitions=20000, bootstrap_seed=20261029, actual_scores_opened=False, actual_results_opened=False,
        actual_ledger_opened=False, actual_statistics_run=False, new_API_calls=0, separate_committed_inputs_freeze_required=True)


def assignments(groups):
    free = [group["name"] for group in groups if group["actual_known_score"] is None]
    fixed = {group["name"]: group["actual_known_score"] for group in groups if group["actual_known_score"] is not None}
    return [dict(fixed, **dict(zip(free, values))) for values in itertools.product((0, 1), repeat=len(free))]


def view_specs(plan, cases, bad_ids):
    ids = list(cases)
    specs = {"full1091": ids, "exclude_known_pdf_anomalies": [sid for sid in ids if sid not in set(bad_ids)]}
    for gpu in (1, 2):
        specs["gpu_" + str(gpu)] = [sid for sid in ids if cases[sid]["gpu_assignment"] == gpu]
    for label in ("answerable", "NA"):
        specs[label] = [sid for sid in ids if (grade.analysis_case(cases[sid])["input"]["answer"] == "Not answerable") == (label == "NA")]
    return specs


def history_reconciliation(plan, values):
    """Descriptive exact identities, conditional on one joint completion."""
    cases = plan["cases"]
    arms = dict(sd="s0c0p0", sdp="s1c1p1", docmemo="docmemo_native")
    old = {name: sum(case["historical_scores"][name] for case in cases) for name in arms}
    new = {name: sum(values[case["sample_id"], 1, arm] for case in cases) for name, arm in arms.items()}
    residual = {name: old[name] - new[name] for name in arms}
    output = dict(hypothetical=True, old_fixed_counts=old, conditional_new_endpoint_counts=new, old_minus_new_residuals=residual, comparisons={})
    vectors, _, _, _ = analyze.contrasts(plan)
    totals = lambda name: sum(values[case["sample_id"], 1, arm] * weight for case in cases for arm, weight in zip(plan["arms"], vectors[name]) if weight)
    anchor = {name: totals("SCP:anchor:" + name) for name in ("S", "C", "SC")}
    cap = totals("pair:cap_given_local")
    work = sum(values[case["sample_id"], 1, "s1c1p0"] for case in cases)
    output["module_bridge"] = dict(SCP_anchor_nets=anchor, cap_given_local_net=cap,
        conditional_work_minus_SD=work - new["sd"], conditional_work_minus_DocMemo=work - new["docmemo"],
        reconstructed_old36=sum(anchor.values()) + cap + residual["sdp"] - residual["sd"],
        reconstructed_old20=work - new["docmemo"] + cap + residual["sdp"] - residual["docmemo"])
    need(output["module_bridge"]["reconstructed_old36"] == 36 and output["module_bridge"]["reconstructed_old20"] == 20,
         "Scenario-specific module/cap/residual bridge does not reproduce original36/20")
    direction = lambda value: "win" if value > 0 else "loss" if value < 0 else "tie"
    for label, other, expected in (("old36", "sd", 36), ("old20", "docmemo", 20)):
        net = new["sdp"] - new[other]
        reconstructed = net + residual["sdp"] - residual[other]
        need(reconstructed == old["sdp"] - old[other] == expected, "Old/new exact reconciliation identity failed")
        transitions = Counter((direction(case["historical_scores"]["sdp"] - case["historical_scores"][other]),
                               direction(values[case["sample_id"], 1, arms["sdp"]] - values[case["sample_id"], 1, arms[other]])) for case in cases)
        output["comparisons"][label] = dict(old_net=expected, conditional_new_net=net, residual_sdp=residual["sdp"], residual_other=residual[other],
            reconstructed_old_net=reconstructed, identity="old_net = conditional_new_net + old_minus_new_sdp - old_minus_new_other",
            transition_counts={old_label: {new_label: transitions[old_label, new_label] for new_label in ("win", "loss", "tie")} for old_label in ("win", "loss", "tie")})
    return output


def scenario_analysis(plan, cases, actual_values, groups, bad_ids, repetitions=None, seed=None, include_history=True):
    """No score rows: only in-memory values and explicitly hypothetical aggregates."""
    arms = plan["arms"]
    vectors, metadata, cubes, identities = analyze.contrasts(plan)
    primary = ["pair:" + name for name in plan["analysis"]["primary_pairs"]]
    specs = view_specs(plan, cases, bad_ids)
    reps = repetitions if repetitions is not None else plan["analysis"]["bootstrap_repetitions"]
    rng_seed = seed if seed is not None else plan["analysis"]["bootstrap_seed"]
    membership = {tuple(key): group["name"] for group in groups for key in group["member_keys"]}
    need(len(membership) == 12, "Exactly twelve shared rep1 members are required")
    scenarios = []
    for assignment in assignments(groups):
        values = dict(actual_values)
        for key, group in membership.items():
            if key in values:
                need(values[key] == assignment[group], "Actual group label conflicts with shared completion")
            values[key] = assignment[group]
        record = dict(scenario_id="_".join(name + str(assignment[name]) for name in sorted(assignment)), hypothetical=True,
            assignments=assignment, views={})
        for name, ids in specs.items():
            chosen = vectors if name in ("full1091", "exclude_known_pdf_anomalies") else {key: vector for key, vector in vectors.items() if key.startswith(("pair:", "accuracy:"))}
            record["views"][name] = analyze.analyze_view(ids, cases, values, arms, chosen, reps, rng_seed, primary)
        if include_history:
            record["historical_reconciliation"] = history_reconciliation(plan, values)
        scenarios.append(record)
    need(1 <= len(scenarios) <= 8, "At most eight joint shared-variable scenarios are allowed")
    envelopes = {}
    for view_name, ids in specs.items():
        effects = {}
        names = scenarios[0]["views"][view_name]["effects"]
        for name in names:
            vector = vectors[name]
            structural_weights = {group["name"]: sum(vector[arms.index(tuple(key)[2])] for key in group["member_keys"] if tuple(key)[0] in ids) for group in groups}
            group_weights = {group["name"]: structural_weights[group["name"]] for group in groups if group["actual_known_score"] is None}
            known = sum(actual_values[sid, 1, arm] * weight for sid in ids for arm, weight in zip(arms, vector)
                        if weight and (sid, 1, arm) not in membership)
            known += sum(structural_weights[group["name"]] * group["actual_known_score"] for group in groups if group["actual_known_score"] is not None)
            formula = [known + sum(group_weights[group] * scenario["assignments"][group] for group in group_weights) for scenario in scenarios]
            rows = [scenario["views"][view_name]["effects"][name] for scenario in scenarios]
            need(all(row["complete"] is True and abs(row["raw_net"] - value) < 1e-9 for row, value in zip(rows, formula)), "Independent shared-group K/B point formula mismatch")
            intervals = [row["document_cluster_bootstrap95"] for row in rows]
            effect = dict(coefficients=dict(zip(arms, vector)), known_contribution_net=known, group_coefficients=group_weights,
                structural_all_group_coefficients=structural_weights,
                point_bounds_net=[min(formula), max(formula)], point_bounds_estimate=[min(formula) / len(ids), max(formula) / len(ids)] if ids else None,
                point_bounds_pp=[min(formula) / len(ids) * 100, max(formula) / len(ids) * 100] if ids else None,
                bootstrap95_envelope=[min(interval[0] for interval in intervals), max(interval[1] for interval in intervals)] if ids else None,
                scenario_extreme_ids=dict(minimum=[s["scenario_id"] for s, value in zip(scenarios, formula) if value == min(formula)],
                                          maximum=[s["scenario_id"] for s, value in zip(scenarios, formula) if value == max(formula)]))
            if name in primary:
                ci = [row["document_cluster_bootstrap97_5"] for row in rows]
                worst = max(row["holm_adjusted_mcnemar_p"] for row in rows)
                positive = all(interval[0] > 0 for interval in ci)
                effect.update(primary97_5_envelope=[min(interval[0] for interval in ci), max(interval[1] for interval in ci)],
                    robust_holm_adjusted_p=worst, all_scenario_lower97_5_positive=positive, robust_primary_support=positive and worst < .05)
            effects[name] = effect
        template = scenarios[0]["views"][view_name]
        envelopes[view_name] = dict(expected_n=len(ids), document_clusters=template["document_clusters"], case_ids=ids,
            bootstrap_repetitions=reps, bootstrap_seed=rng_seed, effects=effects)
    return scenarios, envelopes, dict(contrasts_metadata=metadata, cubes=cubes, decomposition_identities=identities)


def validate_freeze(path):
    """Validate committed tools and caller-sealed data before outcome reads."""
    need(path is not None and path.is_file(), "Explicit existing bounds_inputs_freeze.json is required for real statistics")
    freeze = json.loads(path.read_text())
    need(freeze["version"] == "T029_held_case_bounds_inputs_freeze_v1", "Unknown identification inputs freeze")
    need(freeze["plan_sha256"] == sha(GENERATION_ROOT / "plan.json") and freeze["protocol_sha256"] == sha(PROTOCOL), "Bounds plan/protocol binding changed")
    required = (*REQUIRED_NEW_SOURCES, PROTOCOL, Path(analyze.__file__), Path(grade.__file__), grade.EVALUATOR)
    for source in required:
        need(str(source.resolve()) in freeze["sources"] and sha(source) == freeze["sources"][str(source.resolve())], "Required bounds source not frozen: " + str(source))
    for source, expected in freeze["sources"].items():
        need(sha(source) == expected, "Frozen source changed: " + source)
    commit = freeze["git_commit"]
    need(re.fullmatch(r"[0-9a-f]{40,64}", commit) is not None, "A committed source revision is required")
    for source in (*REQUIRED_NEW_SOURCES, PROTOCOL, Path(analyze.__file__)):
        relative = source.resolve().relative_to(ROOT)
        blob = subprocess.run(["git", "show", str(commit) + ":" + str(relative)], cwd=ROOT, check=True, capture_output=True).stdout
        need(hashlib.sha256(blob).hexdigest() == sha(source), "Bounds source/protocol was not committed before statistics: " + str(source))
    final_supplement = json.loads((FINAL / "supplement_freeze.json").read_text())
    for source, expected in final_supplement["sources"].items():
        need(freeze["sources"].get(source) == expected, "All pre-final source bindings must be inherited")
    for source in (*REQUIRED_NEW_SOURCES, PROTOCOL):
        need(final_supplement["sources"].get(str(source.resolve())) == sha(source), "Bounds tool/protocol must already be frozen before final judge attempts")
    need(freeze["final_supplement_sha256"] == sha(FINAL / "supplement_freeze.json"), "Final supplement binding changed")
    required_inputs = {FINAL / name for name in ("judgments.jsonl", "judge_requests.jsonl", "incident.json", "supplement_freeze.json", "links_manifest.json", "finalize_preflight.json")}
    required_inputs |= {GENERATION_ROOT / name for name in ("generation_complete.json", "physical_requests.jsonl", "cache_watch_state.json", "wire_audit_cache_progress.json",
        "wire_audit_cache_index.json", "runtime_completion_gpu1.json", "runtime_completion_gpu2.json", "runtime_completion.json", "carryover.json",
        "plan.json", "freeze.json", "grading_freeze.json", "cohort.jsonl")}
    required_inputs.update(Path(source) for source in final_supplement["sealed_parent_artifacts"])
    required_inputs.update(Path(source) for source in final_supplement["generation_results"])
    required_inputs.add(Path(final_supplement["known_error_evidence"]["raw_body_path"]))
    required_inputs.add(PDF_ANOMALIES)
    required_inputs.add(REGISTRY)
    required_inputs.add(EFFECTIVE_POINTER)
    required_inputs.update(FINAL / name for name in ("transport_recovery_complete.json", "grading_progress.json") if (FINAL / name).is_file())
    states = [FINAL / name for name in ("recovery_state.json", "grading_driver_state.json") if (FINAL / name).is_file()]
    need(states, "A stopped final judge state must be sealed")
    required_inputs.update(states)
    for source in required_inputs:
        need(str(source.resolve()) in freeze["inputs"], "Required actual input not sealed: " + str(source))
    for source, expected in freeze["inputs"].items():
        need(sha(source) == expected, "Actual sealed input changed: " + source)
    need(not any(str((FINAL / name).resolve()) in freeze["inputs"] for name in ("wire_audit_cache_index.json", "wire_audit_cache_progress.json")),
         "Seal real root cache, not the final auditor's mutable private snapshots")
    return freeze


def expected_judge_payload(case, prediction):
    """Capture the original evaluator's kwargs on CPU; no response is invented."""
    from evaluation.evaluate_responses import evaluate_response
    captured = []
    class Capture:
        def create(self, **kwargs):
            captured.append(kwargs)
            raise RuntimeError("CPU-only payload capture; no API or verdict")
    sample = grade.analysis_case(case)["input"]
    with redirect_stdout(io.StringIO()):
        evaluate_response(Capture(), grade.JUDGE["model"], prediction, sample["answer"], sample["question"], 512, 0.)
    need(len(captured) == 1, "Original evaluator must create exactly one standing payload")
    return captured[0]


def private_failure_evidence(end, freeze):
    """Only hashes/metadata are returned; private HTTP bodies are never printed."""
    evidence = end.get("error_evidence")
    need(isinstance(evidence, dict), "New failed request lacks the frozen capturing-journal evidence record")
    if evidence.get("available") is True:
        path = Path(evidence["raw_body_path"])
        need(evidence.get("complete") is True and path.is_file() and sha(path) == evidence["sha256"]
             and path.stat().st_size == evidence["bytes"] and stat.S_IMODE(path.stat().st_mode) == 0o600
             and stat.S_IMODE(path.parent.stat().st_mode) == 0o700, "New private HTTP error evidence changed or is not private")
        need(freeze["inputs"].get(str(path.resolve())) == evidence["sha256"], "New raw error evidence must be in the actual inputs freeze")
    else:
        need(evidence.get("complete") is False and evidence.get("HTTP_response_present") in (True, False), "Unknown error-evidence availability")
    return evidence


def replay_raw(start, end, case, prediction):
    """Validate an actual stored response through the unchanged evaluator."""
    from evaluation.evaluate_responses import normalize_pages, process_item
    sample = grade.analysis_case(case)["input"]
    exact = {(sample["doc_id"], sample["question"], normalize_pages(sample["evidence_pages"])): sample}
    by_question = {(sample["doc_id"], sample["question"]): [sample]}
    if end.get("success") is not True:
        return None
    try:
        wrapper = grade.ReplayWrapper(start, end)
        with redirect_stdout(io.StringIO()):
            raw = process_item(dict(input=sample, final_answer=prediction, processed_response=prediction), wrapper,
                grade.JUDGE["model"], exact, by_question, 512, 0., True)
        candidate = dict(raw_result=raw, execution_status="success", execution_failure=False, unresolved_judge=False,
            judge_truncated=wrapper.truncated, judge_model=grade.JUDGE["model"], judge_max_tokens=512, judge_temperature=0,
            add_notanswerable=True, evaluator_sha256=grade.EVALUATOR_SHA256, sample_id=SID, predicted_answer=prediction,
            score=raw.get("score") if raw else None, raw_judge_score=raw.get("score") if raw else None)
        return raw if grade.valid_raw(candidate, grade.analysis_case(case), prediction) else None
    except Exception:
        return None


def service_failure(start, end, case, prediction):
    """Failure reason is service/format status, never the value of a verdict."""
    if end.get("success") is True:
        return replay_raw(start, end, case, prediction) is None
    status = end.get("status_code")
    return (type(status) is int and 400 <= status <= 599) or end.get("error_type") in ("APITimeoutError", "APIConnectionError", "APIResponseValidationError")


def actual_inputs(freeze):
    """Only --run calls this; it refuses any unregistered missing-label scope."""
    from src.t029 import judge_finalize as finalizer
    from src.t029 import judge_finalize_audit as final_audit
    need(finalizer.readiness()["ready"], "Full generation/cache/release and closed-pending gates are mandatory")
    contract = final_audit.metadata(FINAL)
    incident, supplement = contract["incident"], contract["supplement"]
    ancestor = final_audit.closed_ancestors(contract)
    need(incident["budget"]["conservative_full_segment_bound"] == ancestor["conservative_full_segment_bound"]
         and incident["budget"]["whole_experiment_bound"] == ancestor["whole_experiment_bound"], "Dynamic frozen parent budget differs")
    preflight = json.loads((FINAL / "finalize_preflight.json").read_text())
    need(preflight["passed"] is True and preflight["prepared"] is True and preflight["plan_sha256"] == incident["plan_sha256"]
         and preflight["incident_sha256"] == sha(FINAL / "incident.json") and preflight["supplement_freeze_sha256"] == sha(FINAL / "supplement_freeze.json")
         and preflight["source_sha256"] == sha(finalizer.__file__) and preflight["additional_API_calls_by_check"] == 0,
         "Final original-item preflight must have passed under the same freeze")
    need(not (FINAL / "metrics.json").exists() and (not (FINAL / "final_audit.json").exists()
         or json.loads((FINAL / "final_audit.json").read_text()).get("passed") is not True),
         "Normal all-valid analysis/audit must remain unpassed; this is a separate partial supplement")
    ledger_data, ledger_lines, ledger_rows = snapshot(FINAL / "judge_requests.jsonl")
    starts, ends = journal(ledger_rows)
    need(len(starts) <= min(31720, incident["budget"]["conservative_full_segment_bound"], incident["parent_journal"]["starts"] + 7)
         and ledger_data.startswith(Path(incident["parent_journal"]["path"]).read_bytes()), "All attempts and budget must be preserved")
    stopped = []
    for name in ("recovery_state.json", "grading_driver_state.json"):
        path = FINAL / name
        if path.exists() and json.loads(path.read_text()).get("stage") == "stopped_requires_inspection":
            stopped.append(str(path))
    need(stopped, "Bounds require an actual stopped final attempt, not an automatic fallback")
    plan = json.loads((GENERATION_ROOT / "plan.json").read_text())
    cases = {case["sample_id"]: case for case in plan["cases"]}
    case = cases[SID]
    m = incident["parent_journal"]["starts"]
    requests = incident["recovery_requests"]
    need([group["failed_request_id"] for group in requests] == list(ORIGINAL_IDS)
         and [group["recovery_request_id"] for group in requests] == list(range(m + 1, m + 4)), "Original shared-request scope changed")
    allowed = {group["recovery_label"]: group["affected_scores"][0]["original_score"]["predicted_answer"] for group in requests}
    allowed.update({row["ordinary_label"]: row["predicted_answer"] for row in incident["r3_generations"]})
    failures, attempted, error_evidence = [], [], {}
    freeze_unix = datetime.fromisoformat(supplement["created_utc"]).timestamp()
    for rid, start in starts.items():
        if rid <= m:
            continue
        need(start["label"] in allowed and start["sdk_max_retries"] == 0 and start["payload_sha256"] == digest(start["payload"])
             and start["unix"] >= freeze_unix and ends[rid]["unix"] >= start["unix"], "Unregistered final request or request before freeze")
        need(start["payload"] == expected_judge_payload(case, allowed[start["label"]]), "Final judge payload differs from unchanged original evaluator")
        attempted.append(rid)
        if ends[rid].get("success") is not True:
            error_evidence[str(rid)] = private_failure_evidence(ends[rid], freeze)
        if service_failure(start, ends[rid], case, allowed[start["label"]]):
            failures.append(rid)
        else:
            need(ends[rid].get("success") is True, "Unexpected operational error is not the predeclared service trigger")
    need(failures and attempted, "No actual permitted final service/format failure: normal completion remains required")
    # An operational stop cannot be used to conceal any unrelated failed call.
    known_failures = ancestor["failed_request_ids"]
    unusable_success = ancestor["unusable_success_request_ids"]
    need({rid for rid, end in ends.items() if end.get("success") is not True and rid <= m} == set(known_failures), "Ancestor failure set changed")
    need(incident["known_failed_request_ids"] == known_failures and incident["known_unusable_HTTP_success_request_ids"] == unusable_success and 5226 in unusable_success
         and ends[5226].get("success") is True and ends[5226]["response"]["choices"][0]["finish_reason"] == "length"
         and incident["known_truncated_response_usage"] == ends[5226]["response"]["usage"],
         "Keep the earlier1045 truncated response and reported usage separate from held0095 unknowns")
    first_bad = None
    for group in requests:
        rid = group["recovery_request_id"]
        if rid not in starts:
            continue
        need(first_bad is None and starts[rid]["payload"] == group["payload"] and starts[rid]["label"] == group["recovery_label"], "Sequential original-payload recovery violated")
        need(rid == m + 1 or (rid - 1 in ends and starts[rid]["unix"] >= ends[rid - 1]["unix"]), "Manual recoveries must validate sequentially")
        if service_failure(starts[rid], ends[rid], case, allowed[group["recovery_label"]]):
            first_bad = rid
    if any(rid > m + 3 for rid in attempted):
        need(all(group["recovery_request_id"] in starts and replay_raw(starts[group["recovery_request_id"]], ends[group["recovery_request_id"]], case,
            group["affected_scores"][0]["original_score"]["predicted_answer"]) is not None for group in requests), "r3 judging began before three valid actual recoveries")
        need(all(starts[rid]["unix"] >= ends[m + 3]["unix"] for rid in attempted if rid > m + 3), "r3 requests preceded the three original recoveries")
    data, lines, scores = snapshot(FINAL / "judgments.jsonl")
    need(31827 <= len(scores) <= 31831, "Unexpected final actual-score stream size")
    restored = (FINAL / "transport_recovery_complete.json").is_file()
    group_lines = {entry["line"] for group in requests for entry in group["affected_scores"]}
    need(len(group_lines) == 12 and group_lines == {line for line, _, _ in ancestor["nulls"]}, "Original twelve-null whitelist changed")
    for line, raw in enumerate(ancestor["parent_lines"], 1):
        if line not in group_lines or not restored:
            need(lines[line - 1] == raw, "One of31815 real valid labels changed")
    if restored:
        completion = json.loads((FINAL / "transport_recovery_complete.json").read_text())
        need(completion["completed"] is True and completion["resolved_logical_scores"] == 12 and completion["actual_recovery_requests"] == 3
             and completion["recovery_request_ids"] == list(range(m + 1, m + 4)) and completion["original_failed_request_ids"] == list(ORIGINAL_IDS)
             and completion["incident_sha256"] == sha(FINAL / "incident.json") and completion["supplement_freeze_sha256"] == sha(FINAL / "supplement_freeze.json")
             and completion["initial_resolved_view_sha256"] == hashlib.sha256(b"".join(lines[:31827])).hexdigest()
             and completion["recovery_ledger_sha256"] == hashlib.sha256(b"".join(raw for raw, row in zip(ledger_lines, ledger_rows) if row["request_id"] <= m + 3)).hexdigest()
             and completion["all31815_parent_valid_lines_preserved"] is True and completion["original_files_modified"] is False
             and completion["SDK_automatic_retries"] == 0, "Final actual overlay lacks its exact completion provenance")
        for group in requests:
            rid = group["recovery_request_id"]
            need(rid in starts, "Actual overlay missing one of its three physical requests")
            raw = replay_raw(starts[rid], ends[rid], case, group["affected_scores"][0]["original_score"]["predicted_answer"])
            need(raw is not None, "Canonical recovered aliases lack an actual valid response")
            for entry in group["affected_scores"]:
                before, after = ancestor["parent_rows"][entry["line"] - 1], scores[entry["line"] - 1]
                final_audit.prior_audit.overlay(group, before, after, entry, FINAL, sha(FINAL / "incident.json"), need)
                need(after["raw_result"] == raw, "Canonical recovered raw differs from the actual stored judge response")
    else:
        need(len(scores) == 31827 and set(attempted) <= set(range(m + 1, m + 4)), "First-grade r3 requires the completed original twelve-alias overlay")
    args = grade.parser().parse_args(["check", "--plan", str(FINAL / "plan.json"), "--scores", str(FINAL / "judgments.jsonl"), "--judge-requests", str(FINAL / "judge_requests.jsonl")])
    results = grade.indexed_results(args, cases, incident["plan_sha256"])
    expected = grade.planned_keys(cases)
    need(results.keys() == expected and len(results) == 31831, "All31831 original generations required")
    values, by_key, actual_unknown = {}, {}, []
    for row in scores:
        key = grade.validate_score(row, cases, results, incident["plan_sha256"])
        need(key not in by_key, "Duplicate actual judgment key")
        by_key[key] = row
        if row.get("unresolved_judge"):
            need(key[0] == SID, "Unregistered non0095 unresolved label: inspect instead of bounds")
            actual_unknown.append(key)
        else:
            values[key] = int(row["score"])
    missing = expected - by_key.keys()
    r3_keys = {tuple(row["key"]) for row in incident["r3_generations"]}
    need(len(r3_keys) == 4 and {grade.result_key(row) for row in scores[31827:]} <= r3_keys, "Appended actual scores are restricted to the frozen four r3 keys")
    need(missing <= r3_keys and all(key[0] == SID for key in missing), "Unregistered missing actual-score scope")
    need(actual_unknown or missing, "All actual labels are valid: use the unchanged normal analysis path")
    # Newly appended r3 verdicts keep the original exact-answer reuse / raw
    # journal binding; a top-level binary field by itself is never evidence.
    label_ids = {start["label"]: rid for rid, start in starts.items()}
    old_exact = None
    source_cache = {}
    for row in scores[31827:]:
        key = grade.result_key(row)
        source = row["judgment_source"]
        kind = source["kind"]
        if row.get("execution_failure"):
            need(source == dict(kind="execution_failure_zero", physical_request=False), "r3 execution-zero binding differs")
        elif kind in ("new_judge", "completed_journal_replay"):
            need(Path(source["path"]).resolve() == (FINAL / "judge_requests.jsonl").resolve(), "New r3 verdict references another journal")
            rid = source.get("request_id") or label_ids[source["label"]]
            label = next(entry["ordinary_label"] for entry in incident["r3_generations"] if tuple(entry["key"]) == key)
            need(rid > m + 3 and starts[rid]["label"] == label, "r3 actual response is outside its first-time frozen scope")
            raw = replay_raw(starts[rid], ends[rid], case, row["predicted_answer"])
            need((raw is None) == row["unresolved_judge"], "Actual r3 response validity differs from its unknown flag")
            if raw is not None:
                need(row["raw_result"] == raw, "Actual r3 raw differs from its physical response")
        elif kind == "T029_existing_same_case_answer":
            path = Path(source["path"]).resolve()
            chain_views = [Path(root).resolve() for root in ancestor["chain_views"]] + [FINAL]
            allowed_scores = {(root / "judgments.jsonl").resolve() for root in chain_views}
            allowed_scores |= {(root / "resolved_working_scores.jsonl").resolve() for root in chain_views if (root / "resolved_working_scores.jsonl").is_file()}
            need(path in allowed_scores and str(path) in freeze["inputs"], "r3 exact-answer origin must be an explicitly sealed ancestor working/canonical stream")
            if path not in source_cache:
                _, _, origins = snapshot(path)
                source_cache[path] = {origin["generation_fingerprint"]: origin for origin in origins}
            origin = source_cache[path].get(source["generation_fingerprint"])
            need(origin is not None and grade.result_key(origin) != key and origin["sample_id"] == SID
                 and origin["predicted_answer"] == row["predicted_answer"] and origin["raw_result"] == row["raw_result"]
                 and digest(origin["raw_result"]) == source["raw_result_sha256"]
                 and grade.valid_raw(origin, grade.analysis_case(case), row["predicted_answer"]), "r3 exact-answer raw reuse differs")
            grade.validate_score(origin, cases, results, incident["plan_sha256"])
        else:
            if old_exact is None:
                old_exact = grade.prior_judgments({SID: case})
            origin = old_exact.get((SID, row["predicted_answer"]))
            need(origin is not None and source == origin[1] and row["raw_result"] == origin[0]["raw_result"]
                 and grade.valid_raw(origin[0], grade.analysis_case(case), row["predicted_answer"]), "Unknown r3 historical exact-answer source")
    groups = []
    for index, group in enumerate(requests, 1):
        known, provenance = set(), []
        for entry in group["affected_scores"]:
            key = tuple(entry["key"])
            need(key in by_key and key[0] == SID and key[1] == 1, "Shared rep1 member missing")
            need(by_key[key]["generation_fingerprint"] == entry["generation_fingerprint"], "Shared member generation changed")
            if key in values:
                known.add(values[key])
                provenance.append(dict(kind="actual_canonical_verdict", key=list(key), generation_fingerprint=entry["generation_fingerprint"],
                    raw_result_sha256=digest(by_key[key]["raw_result"]), score=values[key]))
        rid = group["recovery_request_id"]
        if rid in starts:
            raw = replay_raw(starts[rid], ends[rid], case, group["affected_scores"][0]["original_score"]["predicted_answer"])
            if raw is not None:
                known.add(int(raw["score"]))
                provenance.append(dict(kind="actual_journal_response_even_if_not_overlaid", request_id=rid, journal_path=str(FINAL / "judge_requests.jsonl"),
                    payload_sha256=starts[rid]["payload_sha256"], raw_result_sha256=digest(raw), response_sha256=digest(ends[rid]["response"]), score=raw["score"]))
        need(len(known) <= 1, "Conflicting real labels inside one exact shared group")
        known_score = next(iter(known)) if known else None
        groups.append(dict(name="z" + str(index), failed_request_id=group["failed_request_id"], recovery_request_id=rid, payload_sha256=group["payload_sha256"],
            members=group["affected_scores"], member_keys=[tuple(entry["key"]) for entry in group["affected_scores"]],
            actual_known_score=known_score, actual_known_provenance=provenance))
    registered = registered_groups()
    need(all(group["failed_request_id"] == old["failed_request_id"] and group["payload_sha256"] == old["payload_sha256"]
             and set(group["member_keys"]) == set(old["member_keys"]) for group, old in zip(groups, registered)), "Exact groups differ from predeclared membership")
    group_keys = {key for group in groups for key in group["member_keys"]}
    need({key for key in actual_unknown if key[1] == 1} <= group_keys, "Unregistered rep1 unknown variable")
    need(all((sid, 1, arm) in values or (sid, 1, arm) in group_keys for sid in cases for arm in plan["arms"]), "Nonheld rep1 label is unknown")
    for group in groups:
        if group["actual_known_score"] is not None:
            for key in group["member_keys"]:
                need(key not in values or values[key] == group["actual_known_score"], "Actual/shared label conflict")
                values[key] = group["actual_known_score"]
    trigger = dict(service_failure_request_ids=failures, attempted_final_request_ids=attempted, stopped_states=stopped,
        known_ancestor_failures=known_failures, known_ancestor_unusable_HTTP_success_ids=unusable_success,
        known_ancestor_truncated_response_usage=incident["known_truncated_response_usage"],
        actual_unresolved_keys=[list(key) for key in actual_unknown], actual_missing_keys=[list(key) for key in sorted(missing)],
        original_valid_rows_byte_preserved=31815, generated_jobs=31831, actual_judgment_rows=len(scores), full_case_denominator=1091,
        service_failure_only_not_outcome_selection=True, normal_allvalid_gate_passed=False, new_failure_error_evidence=error_evidence,
        actual_twelve_alias_overlay_completed=restored)
    r3 = dict(status="incomplete_actual_repeat_judgments" if missing or any(key in actual_unknown for key in r3_keys) else "actual_r3_labels_resolved",
        known_keys=[list(key) for key in sorted(r3_keys & values.keys())], unresolved_keys=[list(key) for key in sorted(r3_keys & set(actual_unknown))],
        missing_keys=[list(key) for key in sorted(r3_keys & missing)], hypothetical_rep1_completions_not_applied_to_r3=True)
    return plan, cases, values, groups, trigger, r3, starts, ends


def self_test():
    """Synthetic outcomes only; no actual score/result/ledger file is opened."""
    plan = json.loads((GENERATION_ROOT / "plan.json").read_text())
    registered = registered_groups()
    original = next(case for case in plan["cases"] if case["sample_id"] == SID)
    cases = {}
    for i in range(8):
        sid = SID if i == 0 else "synthetic-" + str(i)
        case = dict(original, sample_id=sid, gpu_assignment=1 + i % 2,
                    input=dict(original["input"], doc_id="synthetic-doc-" + str(i // 2)),
                    analysis_input=dict(original["analysis_input"], answer="Not answerable" if i % 3 == 0 else "synthetic"))
        cases[sid] = case
    groups = [dict(group, actual_known_score=None) for group in registered]
    unknown = {key for group in groups for key in group["member_keys"]}
    synthetic = {(sid, 1, arm): float((i + j) % 2) for i, sid in enumerate(cases) for j, arm in enumerate(plan["arms"]) if (sid, 1, arm) not in unknown}
    scenarios, views, _ = scenario_analysis(plan, cases, synthetic, groups, [], repetitions=127, seed=731, include_history=False)
    need(len(scenarios) == 8 and len(views["full1091"]["effects"]) == 133, "Synthetic joint enumeration failed")
    for view in views.values():
        for effect in view["effects"].values():
            if all(weight == 0 for weight in effect["group_coefficients"].values()):
                need(effect["point_bounds_net"][0] == effect["point_bounds_net"][1], "Shared cancellation widened incorrectly")
    fixed = [dict(group, actual_known_score=1 if group["name"] == "z1" else None) for group in groups]
    need(len(assignments(fixed)) == 4 and all(item["z1"] == 1 for item in assignments(fixed)), "Actual known group was not fixed")
    fixtures = []
    for known_count in (1, 2, 3):
        selected = [dict(group, actual_known_score=int(index % 2) if index < known_count else None) for index, group in enumerate(groups)]
        conditional, bounds, _ = scenario_analysis(plan, cases, synthetic, selected, [], repetitions=31, seed=731, include_history=False)
        need(len(conditional) == 2 ** (3 - known_count), "Partial actual recoveries changed feasible mask count")
        for view_name, view in bounds.items():
            for name, effect in view["effects"].items():
                need(set(effect["group_coefficients"]) == {group["name"] for group in selected if group["actual_known_score"] is None}, "K/B double-counts an actual known group")
                rows = [item["views"][view_name]["effects"][name] for item in conditional]
                need(effect["bootstrap95_envelope"] == [min(row["document_cluster_bootstrap95"][0] for row in rows),
                     max(row["document_cluster_bootstrap95"][1] for row in rows)], "Conditional envelope selected a completion")
        fixtures.append(dict(actual_known_groups=known_count, scenario_count=len(conditional)))
    _, excluded, _ = scenario_analysis(plan, cases, synthetic, groups, [SID], repetitions=31, seed=731, include_history=False)
    need(all(effect["point_bounds_net"][0] == effect["point_bounds_net"][1]
         and all(weight == 0 for weight in effect["structural_all_group_coefficients"].values())
         for effect in excluded["exclude_known_pdf_anomalies"]["effects"].values()), "Excluded held case must contribute no shared uncertainty")
    conflict = dict(synthetic)
    conflict[tuple(groups[0]["member_keys"][0])] = 0
    try:
        scenario_analysis(plan, cases, conflict, fixed, [], repetitions=3, seed=731, include_history=False)
    except ValueError:
        pass
    else:
        raise ValueError("A hypothetical completion overwrote a conflicting actual group label")
    try:
        validate_freeze(None)
    except ValueError:
        pass
    else:
        raise ValueError("Actual labels were reachable without an explicit inputs freeze")
    return dict(passed=True, synthetic_only=True, actual_scores_opened=False, actual_statistics_run=False, scenarios=8,
        contrasts=133, shared_formula_and_envelopes=True, fixed_group_fixture=fixtures, excluded_held_case_fixture=True,
        actual_label_conflict_refused=True, missing_actual_input_seal_refused=True, self_test_repetitions=127, new_API_calls=0)


def run(freeze_path):
    freeze = validate_freeze(freeze_path)
    need(not (OUT / "identification_bounds.json").exists() and not (OUT / "hypothetical_scenarios.json").exists(), "Do not overwrite unknown bounds products")
    plan, cases, values, groups, trigger, r3, starts, ends = actual_inputs(freeze)
    bad, anomaly = analyze.anomalous_ids(cases)
    scenarios, views, metadata = scenario_analysis(plan, cases, values, groups, bad)
    OUT.mkdir(parents=True, exist_ok=True)
    common = dict(plan_sha256=freeze["plan_sha256"], protocol_sha256=sha(PROTOCOL), bounds_inputs_freeze_sha256=sha(freeze_path), source_sha256=sha(__file__),
        source_revision=SOURCE_REVISION,
        actual_standing_judgments_complete=False, normal_final_audit_passed=False, new_API_calls=0, new_score_rows_created=0,
        canonical_nulls_modified=False, hypothetical_values_applied=False)
    scenario_document = dict(version="T029_explicit_hypothetical_joint_completions_v1", created_utc=now(), **common,
        status="hypothetical_aggregates_not_judge_verdicts", scenario_count=len(scenarios), scenarios=scenarios)
    costs = dict(generation=analyze.cost(GENERATION_ROOT / "physical_requests.jsonl", "start", "end"),
                 judge=analyze.cost(FINAL / "judge_requests.jsonl", "request_start", "request_end"))
    parent = json.loads((GENERATION_ROOT / "carryover.json").read_text())
    costs["judge"]["parent_excluded_segment_requests"] = parent["spent_judge"]
    costs["judge"]["whole_experiment_requests"] = costs["judge"]["physical_requests"] + parent["spent_judge"]
    costs["generation"]["parent_excluded_segment_requests"] = parent["spent_gen"]
    costs["generation"]["whole_experiment_requests"] = costs["generation"]["physical_requests"] + parent["spent_gen"]
    costs["judge"]["usage_unreported_request_ids"] = [rid for rid, end in ends.items() if not isinstance((end.get("response") or {}).get("usage"), dict)]
    costs["scope"] = "New R2 segment reported usage plus cumulative physical request counts. The independent partial_total_cost.json is required for reported token/cost totals including the excluded parent segment and GPU history. Unreported failed-call usage is unknown, not zero."
    need(costs["judge"]["whole_experiment_requests"] <= 32000 and costs["judge"]["physical_requests"] <= 31720
         and costs["generation"]["whole_experiment_requests"] <= 40000 and costs["generation"]["physical_requests"] <= 39475,
         "All attempts must remain inside unchanged cumulative budgets")
    # Rehash every frozen datum after computation; never silently bind live logs.
    for path, expected in freeze["inputs"].items():
        need(sha(path) == expected, "Actual input changed during identification statistics")
    grade.atomic_save(OUT / "hypothetical_scenarios.json", scenario_document)
    output = dict(version="T029_held_case_partial_identification_v1", created_utc=now(), **common,
        status="generation_complete_partial_judge_labels_unresolved_identification_bounds_complete", trigger=trigger,
        groups=groups, unknown_variables=[group["name"] for group in groups if group["actual_known_score"] is None],
        feasible_scenarios=[dict(scenario_id=row["scenario_id"], hypothetical=True, assignments=row["assignments"]) for row in scenarios],
        scenario_count=len(scenarios), views=views, r3_actual_status=r3, costs=costs, pdf_anomaly_sensitivity=anomaly,
        scenario_artifact_sha256=sha(OUT / "hypothetical_scenarios.json"), sources=freeze["sources"], inputs=freeze["inputs"],
        frozen_analysis_metadata=metadata, bootstrap_repetitions=20000, bootstrap_seed=20261029,
        interpretation="No completion is selected as a formal point estimate. Shared-variable point ranges and scenario CI envelopes retain all1091 cases; normal allvalid judging and terminal audit remain incomplete.",
        limitations=["Percentile document bootstrap coverage remains approximate.", "Question-level exact McNemar retains within-document dependence limitations; Holm does not remove them.",
            "Subgroup views retain the original exploratory scope.", "Old/new residuals are descriptive, not unique module attribution.", "Unknown r3 labels are not filled by rep1 hypothetical values."])
    grade.atomic_save(OUT / "identification_bounds.json", output)
    return dict(output=str(OUT / "identification_bounds.json"), sha256=sha(OUT / "identification_bounds.json"), scenario_count=len(scenarios),
                normal_allvalid_complete=False, new_API_calls=0, new_score_rows_created=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check-source", action="store_true")
    choice.add_argument("--self-test", action="store_true")
    choice.add_argument("--run", action="store_true")
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.check_source:
        result = source_contract()
    elif args.self_test:
        result = self_test()
    else:
        need(args.freeze is not None and args.freeze.resolve().parent == OUT.resolve(), "Real inputs freeze must be explicit and live in the independent bounds directory")
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / ".bounds.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = run(args.freeze)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
