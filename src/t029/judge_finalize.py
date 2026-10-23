"""Prepare a closed-generation final view for the held original mmlb-0095.

No existing verdict is rejudged. Three original payload groups may each be
submitted once, sequentially; failure/invalid output stops before the next.
After their twelve null aliases resolve, the original grader may first-grade
only the four missing r3 keys, using its unchanged exact-raw reuse rules.
Analysis is reachable only after all 31831 frozen jobs have valid bound scores.
prepare/check instantiate no API client; every real request requires --run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from types import SimpleNamespace

from src.t029 import grade
from src.t029 import judge_transport_recovery as v1
from src.t029 import judge_recovery_v2 as v2

ROOT = grade.ROOT
GENERATION_ROOT = ROOT / "research/results/T029_r2"
OLD_PENDING = GENERATION_ROOT / "judging_pending"
EFFECTIVE_POINTER = GENERATION_ROOT / "judge_effective_view.json"
OUT = GENERATION_ROOT / "judging_final"
PROTOCOL = ROOT / "research/protocols/T029_final_held_case_completion.md"
HELD_CASE = "mmlb-0095"
ORIGINAL_FAILURES = (3783, 3784, 3787)
SOURCE_REVISION = "unprepared_final_effective_stage_v3"
REQUIRED_HELPERS = tuple(ROOT / "src/t029" / name for name in ("judge_finalize_audit.py", "judge_finalize_finish.py",
    "held_case_bounds.py", "held_case_bounds_audit.py", "held_case_bounds_finish.py"))
BOUNDS_PROTOCOL = ROOT / "research/protocols/T029_held_case_identification_bounds.md"
PARENT_FILES = ("incident.json", "supplement_freeze.json", "links_manifest.json", "pending_case.json", "selected_cases.json",
                "stage_preflight.json", "merge_receipt.json", "grading_progress.json",
                "grading_driver_state.json", "unresolved_working_scores.jsonl", "unresolved_working_state.json",
                "resolved_working_scores.jsonl", "original_working_scores.jsonl", "transport_recovery_complete.json", "judgments.jsonl", "judge_requests.jsonl")
PARENT_LOCKS = {".judge_stage.lock", "resolved_working_scores.lock", "judgments.lock"}
now, require, sha = v1.now, v1.require, v1.sha
read_bytes, rows_from, write_bytes, json_bytes, journal = v1.read_bytes, v1.rows_from, v1.write_bytes, v1.json_bytes, v1.journal


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def effective_parent(required=True):
    """Validate explicit parent metadata only; never infer a latest directory."""
    if not EFFECTIVE_POINTER.is_file():
        require(not required, "Root must explicitly create the effective-view pointer after actual prepared approval")
        return None
    raw = EFFECTIVE_POINTER.read_bytes()
    value = json.loads(raw)
    require(isinstance(value, dict) and set(value) == {"kind", "stage_id", "output", "incident_sha256", "supplement_sha256"}
            and isinstance(value["output"], str) and Path(value["output"]).is_absolute(),
            "Effective pointer must have exactly the five registered fields and an absolute output path")
    parent = Path(value["output"]).resolve()
    require(value["kind"] == "stage" and type(value["stage_id"]) is int and value["stage_id"] > 0
            and parent.parent == GENERATION_ROOT and re.fullmatch(r"judging_stage_[0-9]{2,}", parent.name)
            and parent.name == "judging_stage_" + format(value["stage_id"], "02d"), "Explicit effective parent identity differs")
    incident, supplement = (read_json(parent / name) for name in ("incident.json", "supplement_freeze.json"))
    require(sha(parent / "incident.json") == value["incident_sha256"] and sha(parent / "supplement_freeze.json") == value["supplement_sha256"]
            and incident["stage_id"] == supplement["stage_id"] == value["stage_id"]
            and Path(incident["view_output"]).resolve() == parent, "Explicit parent pointer does not bind the actual stage contract")
    return dict(output=parent, pointer=value, path=EFFECTIVE_POINTER, sha256=hashlib.sha256(raw).hexdigest())


def arguments(mode="check", workers=4, api_key_file=None, base_url=None):
    return v1.arguments(OUT, mode, workers, False, api_key_file, base_url)


def readiness(context=None):
    """Counts and infrastructure gates only; no accuracy or score estimates."""
    ph = sha(GENERATION_ROOT / "plan.json")
    try:
        context = context or effective_parent(False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(ready=False, conditions=dict(explicit_effective_parent=False), plan_sha256=ph,
                    pointer_error_type=type(exc).__name__, API_calls=0, accuracy_read=False)
    if context is None:
        return dict(ready=False, conditions=dict(explicit_effective_parent=False), plan_sha256=ph,
                    parent_requires_inspection=False, API_calls=0, accuracy_read=False)
    PARENT = context["output"]
    parent = read_json(PARENT / "grading_driver_state.json")
    recovery = read_json(PARENT / "transport_recovery_complete.json")
    merge = read_json(PARENT / "merge_receipt.json")
    generation = read_json(GENERATION_ROOT / "generation_complete.json")
    cache = read_json(GENERATION_ROOT / "cache_watch_state.json")
    decoded = read_json(GENERATION_ROOT / "wire_audit_cache_progress.json")
    parent_incident = read_json(PARENT / "incident.json")
    conditions = dict(explicit_effective_parent=sha(EFFECTIVE_POINTER) == context["sha256"],
        pending_closed=parent.get("stage") == "awaiting_manual_0095_recovery" and parent.get("plan_sha256") == ph,
        pending_explicit_recoveries_closed=recovery.get("completed") is True
            and recovery.get("actual_recovery_requests") == len(parent_incident.get("recovery_requests", []))
            and recovery.get("stage_id") == context["pointer"]["stage_id"]
            and recovery.get("all0095_rows_untouched") is True,
        selected_counts_closed=merge.get("selected_resolved_jobs") == 31798 and merge.get("working_resolved_rows") == 31815
            and merge.get("canonical_rows") == 31827 and merge.get("canonical_pending_null_rows") == 12 and merge.get("canonical_ungraded_rows") == 4,
        all_generation_closed=generation.get("completed") is True and generation.get("expected_jobs") == 31831 and generation.get("plan_sha256") == ph,
        no_generation_abort=not (GENERATION_ROOT / "generation_abort.json").exists(),
        cache_closed=cache.get("stage") == "complete" and decoded.get("in_flight") == 0
            and isinstance(decoded.get("unknown_outcomes"), list) and decoded["unknown_outcomes"] == []
            and decoded.get("cached_requests") == decoded.get("completed_physical") and decoded.get("plan_sha256") == ph,
        both_GPUs_released=all(read_json(GENERATION_ROOT / f"runtime_completion_gpu{gpu}.json").get("live") is False for gpu in (1, 2))
            and read_json(GENERATION_ROOT / "runtime_completion.json").get("live") is False)
    return dict(ready=all(conditions.values()), conditions=conditions, plan_sha256=ph, effective_parent=context["pointer"],
                parent_requires_inspection=parent.get("stage") == "stopped_requires_inspection", API_calls=0, accuracy_read=False)


def generation_snapshot(plan, cases, ph):
    args = v1.arguments(GENERATION_ROOT)
    expected = grade.planned_keys(cases)
    found, bindings = {}, {}
    for path in grade.result_paths(args, cases):
        raw = read_bytes(path)
        bindings[str(path)] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), rows=len(rows_from(raw)))
        for line, data in enumerate(raw.splitlines(keepends=True), 1):
            row = json.loads(data)
            key = grade.validate_result(row, cases, expected, ph, trace=False)
            require(key not in found, "Duplicate closed generation key")
            found[key] = (row, dict(path=str(path), line=line, line_sha256=hashlib.sha256(data).hexdigest()))
    require(found.keys() == expected and len(found) == 31831, "All31831 unique frozen generations must exist")
    return found, bindings


def closed_generation_ledger():
    """Independently settle the real physical generation ledger once at seal."""
    path = GENERATION_ROOT / "physical_requests.jsonl"
    checksum, size, starts, ends = hashlib.sha256(), 0, set(), set()
    with path.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        for raw in handle:
            require(raw.endswith(b"\n"), "Incomplete physical generation ledger")
            checksum.update(raw)
            size += len(raw)
            row = json.loads(raw)
            require(row["event"] in ("start", "end"), "Unknown physical generation event")
            target = starts if row["event"] == "start" else ends
            require(row["request_id"] not in target, "Duplicate physical generation event")
            target.add(row["request_id"])
            if row["event"] == "end":
                require(row.get("outcome") == "response_received", "Unknown generation outcome cannot enter final judging")
    require(starts == ends and len(starts) <= 39475, "All physical generations must be settled within the unchanged budget")
    return dict(path=str(path), sha256=checksum.hexdigest(), bytes=size, starts=len(starts), ends=len(ends))


def prepare(protocol, extra_sources=()):
    require(not OUT.exists(), "Final view already exists; never silently revise its freeze")
    require(protocol is not None and protocol.resolve() == PROTOCOL.resolve() and protocol.is_file(), "Explicit existing final original-item protocol is required")
    requested = {Path(path).resolve() for path in extra_sources}
    require((set(REQUIRED_HELPERS) | {BOUNDS_PROTOCOL}) <= requested and all(path.is_file() for path in requested),
            "Freeze the latest six final/bounds sources and registered bounds protocol before final judging")
    context = effective_parent()
    PARENT = context["output"]
    ready = readiness(context)
    require(ready["ready"], "Final preparation gates closed: " + json.dumps(ready["conditions"]))
    from src.t029 import judge_stage_audit as stage_audit
    stage_closed = stage_audit.verify_contract(output=PARENT, mode="complete")
    generation_ledger = closed_generation_ledger()
    plan, ph, cases = grade.load_plan(v1.arguments(GENERATION_ROOT))
    parent_supplement = read_json(PARENT / "supplement_freeze.json")
    for path, expected in {**parent_supplement["sources"], **parent_supplement["sealed_parent_artifacts"]}.items():
        require(sha(path) == expected, "Ancestor frozen source/artifact changed: " + path)
    canonical, working, ledger = (read_bytes(PARENT / name) for name in ("judgments.jsonl", "resolved_working_scores.jsonl", "judge_requests.jsonl"))
    lines = canonical.splitlines(keepends=True)
    parent_scores, parent_working = rows_from(canonical), rows_from(working)
    starts, ends = journal(ledger)
    require(starts.keys() == ends.keys() == set(range(1, max(starts) + 1)), "Parent physical judges must all be settled and contiguous")
    known_failures = sorted(rid for rid, end in ends.items() if end.get("success") is not True)
    omitted = stage_closed["source_summary"]["omitted_unusable_request_ids"]
    unusable_success = sorted(set(omitted) - set(known_failures))
    manual_extra_ids = sorted(rid for rid, start in starts.items() if ":manual_" in start["label"])
    bound = 30770 + len(manual_extra_ids) + 3
    require(bound == stage_closed["incident"]["budget"]["conservative_full_segment_bound"] <= 31720
            and bound + 280 <= 32000, "All explicit manual extras and the reserved original0095 attempts must fit the unchanged budget")
    require(stage_closed["canonical_bytes"] == canonical and stage_closed["work_bytes"] == working and stage_closed["ledger_bytes"] == ledger,
            "Frozen independent recursive stage proof must bind the actual final parent streams")
    count = len(starts)
    require(count + 7 <= min(31720, bound), "Reserve at most3 manual plus4 first-time requests within the unchanged hard limit and proved full-segment bound")
    nulls = [(line, row, raw) for line, (row, raw) in enumerate(zip(parent_scores, lines), 1) if row.get("unresolved_judge")]
    valid = [(row, raw) for row, raw in zip(parent_scores, lines) if not row.get("unresolved_judge")]
    require(len(parent_scores) == 31827 and len(valid) == len(parent_working) == 31815 and len(nulls) == 12, "Closed parent resolution counts differ")
    require(len({grade.result_key(row) for row in parent_scores}) == 31827 and len({grade.result_key(row) for row in parent_working}) == 31815, "Duplicate sealed parent score key")
    valid_bytes = {grade.result_key(row): raw for row, raw in valid}
    require({grade.result_key(row): raw for row, raw in zip(parent_working, working.splitlines(keepends=True))} == valid_bytes, "Canonical and working valid verdict lines differ")
    require(all(row["sample_id"] == HELD_CASE and row["score"] is None for _, row, _ in nulls), "Only the twelve registered original nulls may be resolved")
    generation, result_bindings = generation_snapshot(plan, cases, ph)
    results = {key: row for key, (row, _) in generation.items()}
    expected = grade.planned_keys(cases)
    ungraded = expected - {grade.result_key(row) for row in parent_scores}
    require(len(ungraded) == 4 and all(key[0] == HELD_CASE and key[1] == 3 for key in ungraded), "Only the four original held r3 keys may be ungraded")
    for row in parent_scores:
        grade.validate_score(row, cases, results, ph)
    r3 = []
    for key in sorted(ungraded):
        row, source = generation[key]
        grade.validate_result(row, cases, expected, ph, trace=True)
        r3.append(dict(key=list(key), generation_fingerprint=grade.fingerprint(row, cases[HELD_CASE]), predicted_answer=row["predicted_answer"],
            execution_status=row["execution_status"], generation_source=source, trace_path=row["trace_path"], trace_sha256=row["trace_sha256"],
            ordinary_label=f"T029:{ph}:{HELD_CASE}:{grade.digest(dict(prediction=row['predicted_answer']))}"))
    recoveries = []
    for offset, (old_id, aliases) in enumerate(zip(ORIGINAL_FAILURES, (4, 6, 2)), 1):
        start, end = starts[old_id], ends[old_id]
        payload = start["payload"]
        require(end.get("success") is False and end.get("status_code") == 400 and start["payload_sha256"] == grade.digest(payload), "Original HTTP400 payload binding differs")
        require(start["sdk_max_retries"] == 0 and payload["model"] == "gpt-6-luna" and payload["max_tokens"] == 512 and payload["temperature"] == 0, "Original standing judge parameters differ")
        matching = [(line, row, raw) for line, row, raw in nulls if row["judgment_source"]["label"] == start["label"]]
        require(len(matching) == aliases, "Original exact-answer alias mapping differs")
        recoveries.append(dict(failed_request_id=old_id, recovery_request_id=count + offset, original_label=start["label"],
            recovery_label=start["label"] + ":manual_final_original_item:1", payload=payload, payload_sha256=start["payload_sha256"],
            original_start=start, original_end=end, affected_scores=[dict(line=line, line_sha256=hashlib.sha256(raw).hexdigest(), key=list(grade.result_key(row)),
                generation_fingerprint=row["generation_fingerprint"], original_score=row) for line, row, raw in matching]))
    require(sum(len(group["affected_scores"]) for group in recoveries) == 12, "All original nulls must have exactly one declared request group")
    OUT.mkdir()
    (OUT / "logs").mkdir()
    links = []
    for name in v1.LINKS:
        target = GENERATION_ROOT / name
        relative = os.path.relpath(target, OUT)
        (OUT / name).symlink_to(relative, target_is_directory=name in ("arms", "response_cache", "fact_tool_sources"))
        links.append(dict(name=name, relative_target=relative, absolute_target=str(target)))
    snapshots = {}
    for name in v1.OWNED_CACHE_SNAPSHOTS:
        raw = (GENERATION_ROOT / name).read_bytes()
        write_bytes(OUT / name, raw)
        snapshots[name] = dict(original_path=str(GENERATION_ROOT / name), initial_sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), mutable_private_snapshot=True)
    grade.atomic_save(OUT / "links_manifest.json", dict(generation_root=str(GENERATION_ROOT), parent_output=str(PARENT), view_output=str(OUT), links=links,
        owned_snapshots=snapshots, own_outputs=["judgments.jsonl", "judge_requests.jsonl", "grading_manifest.json", "grading_progress.json", "grading_driver_state.json",
            "metrics.json", "per_case_contributions.csv", "independent_statistics.json", "final_audit.json", "logs", *v1.OWNED_CACHE_SNAPSHOTS]))
    write_bytes(OUT / "judgments.jsonl", canonical)
    write_bytes(OUT / "judge_requests.jsonl", ledger)
    evidence = read_json(PARENT / "incident.json")["sealed_error_evidence"]
    require(sha(evidence["raw_body_path"]) == evidence["sha256"] and Path(evidence["raw_body_path"]).stat().st_size == evidence["bytes"]
            and stat.S_IMODE(Path(evidence["raw_body_path"]).stat().st_mode) == 0o600, "Prior private HTTP evidence changed")
    incident = dict(version="T029_final_original_held_case_contract_v1", created_utc=now(), generation_root=str(GENERATION_ROOT), parent_output=str(PARENT), view_output=str(OUT),
        plan_sha256=ph, protocol=dict(path=str(protocol.resolve()), sha256=sha(protocol)), source_revision=SOURCE_REVISION,
        stopped_pending_ancestor=str(OLD_PENDING), parent_kind="stage", parent_stage_id=context["pointer"]["stage_id"],
        effective_view_pointer=dict(path=str(EFFECTIVE_POINTER), sha256=context["sha256"], value=context["pointer"]),
        parent_scores=dict(path=str(PARENT / "judgments.jsonl"), sha256=hashlib.sha256(canonical).hexdigest(), bytes=len(canonical), rows=31827, valid=31815, unresolved=12),
        parent_working=dict(path=str(PARENT / "resolved_working_scores.jsonl"), sha256=hashlib.sha256(working).hexdigest(), bytes=len(working), rows=31815),
        parent_journal=dict(path=str(PARENT / "judge_requests.jsonl"), sha256=hashlib.sha256(ledger).hexdigest(), bytes=len(ledger), starts=count, ends=count, failed_ids=known_failures),
        recovery_requests=recoveries, r3_generations=r3, known_error_evidence=evidence, readiness_gates=ready,
        known_failed_request_ids=known_failures, known_unusable_HTTP_success_request_ids=unusable_success, projection_omit=sorted(omitted),
        usage_unreported_request_ids=stage_closed["cost"]["usage_unreported_request_ids"], manual_extra_request_ids=manual_extra_ids,
        known_truncated_response_usage=read_json(PARENT / "incident.json")["known_truncated_response_usage"],
        policy=dict(all31815_valid_lines_byte_preserved=True, replace_only_12_registered_nulls=True, first_grade_only_4_registered_r3_keys=True,
            original_question_GT_prediction_payload_unchanged=True, manual_attempts_per_group=1, sequential_validate_before_next_request=True,
            first_recovery_failure_stops_remaining=True, ordinary_four_key_batch_uses_original_settle_then_stop_semantics=True,
            timeout_seconds=600, sdk_max_retries=0, no_automatic_retry=True, no_generation_rerun=True,
            no_analysis_until_all31831_valid_and_settled=True, root_future_start_required=True),
        budget=dict(new_segment_physical_limit=31720, parent_segment_spent=280, total_physical_limit=32000,
                    conservative_full_segment_bound=bound, whole_experiment_bound=bound + 280, no_limit_increase=True),
        error_artifact_directory=str(Path(plan["config"]["artifact_dir"]) / "judge_final_http_errors"), additional_API_calls_at_prepare=0)
    grade.atomic_save(OUT / "incident.json", incident)
    sources = dict(parent_supplement["sources"])
    sources.update({str(path.resolve()): sha(path) for path in (Path(__file__), protocol, *requested)})
    sealed = dict(parent_supplement["sealed_parent_artifacts"])
    sealed.update({str(PARENT / name): sha(PARENT / name) for name in PARENT_FILES})
    sealed.update({str(path.resolve()): sha(path) for path in PARENT.rglob("*")
                   if path.is_file() and not path.is_symlink() and path.name not in PARENT_LOCKS})
    require(sha(EFFECTIVE_POINTER) == context["sha256"], "Effective parent changed during final preparation")
    sealed[str(EFFECTIVE_POINTER)] = context["sha256"]
    supplement = dict(version="T029_final_original_held_case_supplement_freeze_v1", created_utc=now(), plan_sha256=ph,
        sources=sources, sealed_parent_artifacts=sealed, prior_supplement_sha256=sha(PARENT / "supplement_freeze.json"),
        original_bindings={name: sha(GENERATION_ROOT / name) for name in ("plan.json", "freeze.json", "cohort.jsonl", "grading_freeze.json")},
        generation_root=str(GENERATION_ROOT), parent_output=str(PARENT), view_output=str(OUT), incident_sha256=sha(OUT / "incident.json"), links_manifest_sha256=sha(OUT / "links_manifest.json"),
        generation_results=result_bindings, generation_ledger_binding=generation_ledger,
        r3_generation_fingerprints={": ".join(map(str, row["key"])): row["generation_fingerprint"] for row in r3},
        sealed_mechanism_bindings={name: sha(GENERATION_ROOT / name) for name in v1.SEALED_MECHANISM}, known_error_evidence=evidence,
        evaluator_sha256=grade.EVALUATOR_SHA256, judge=grade.JUDGE, readiness_gates=ready,
        additional_API_calls_before_supplement_freeze=0, all_existing_scientific_sources_unchanged=True, source_revision=SOURCE_REVISION,
        known_failed_request_ids=known_failures, known_unusable_HTTP_success_request_ids=unusable_success, known_truncated_response_usage=incident["known_truncated_response_usage"],
        effective_view_pointer=incident["effective_view_pointer"], parent_kind="stage", parent_stage_id=context["pointer"]["stage_id"],
        projection_omit=sorted(omitted), usage_unreported_request_ids=incident["usage_unreported_request_ids"], manual_extra_request_ids=manual_extra_ids)
    grade.atomic_save(OUT / "supplement_freeze.json", supplement)
    return check()


def check():
    if not OUT.exists():
        return dict(prepared=False, readiness=readiness(), API_client_constructed=False, additional_API_calls_by_check=0)
    incident, supplement = (read_json(OUT / name) for name in ("incident.json", "supplement_freeze.json"))
    context = effective_parent()
    PARENT = context["output"]
    require(incident["effective_view_pointer"] == supplement["effective_view_pointer"]
            == dict(path=str(EFFECTIVE_POINTER), sha256=context["sha256"], value=context["pointer"]), "Final sealed effective pointer changed")
    require(readiness(context)["ready"], "Closed generation/cache/GPU/parent gates must remain valid")
    require(Path(incident["generation_root"]) == GENERATION_ROOT and Path(incident["parent_output"]) == PARENT and Path(incident["view_output"]) == OUT, "Final sibling view identity differs")
    for name, expected in {**supplement["sources"], **supplement["sealed_parent_artifacts"]}.items():
        require(sha(name) == expected, "Ancestor or final frozen source/artifact changed: " + name)
    for name, expected in supplement["original_bindings"].items():
        require(sha(GENERATION_ROOT / name) == sha(OUT / name) == expected, "Original source/plan freeze differs")
    require(sha(OUT / "incident.json") == supplement["incident_sha256"] and sha(OUT / "links_manifest.json") == supplement["links_manifest_sha256"], "Final scope contract changed")
    require(supplement["additional_API_calls_before_supplement_freeze"] == 0 and sha(grade.EVALUATOR) == supplement["evaluator_sha256"], "Final freeze/evaluator differs")
    for name, expected in supplement["generation_results"].items():
        require(sha(name) == expected["sha256"] and Path(name).stat().st_size == expected["bytes"], "Closed generation result bytes changed")
    generation_ledger = supplement["generation_ledger_binding"]
    require(sha(generation_ledger["path"]) == generation_ledger["sha256"] and Path(generation_ledger["path"]).stat().st_size == generation_ledger["bytes"], "Closed physical generation ledger changed")
    for name, expected in supplement["sealed_mechanism_bindings"].items():
        require(sha(GENERATION_ROOT / name) == sha(OUT / name) == expected, "Locked facts changed")
    evidence = supplement["known_error_evidence"]
    require(sha(evidence["raw_body_path"]) == evidence["sha256"] and stat.S_IMODE(Path(evidence["raw_body_path"]).stat().st_mode) == 0o600, "Private diagnostic evidence changed")
    links = read_json(OUT / "links_manifest.json")
    for link in links["links"]:
        path = OUT / link["name"]
        require(path.is_symlink() and os.readlink(path) == link["relative_target"] and path.resolve() == (GENERATION_ROOT / link["name"]).resolve(), "Final generation link differs")
    for name in links["own_outputs"]:
        require(not (OUT / name).is_symlink() and (OUT / name).resolve().is_relative_to(OUT), "Final owned output escapes its view")
    parent_scores = read_bytes(PARENT / "judgments.jsonl")
    parent_lines = parent_scores.splitlines(keepends=True)
    current = read_bytes(OUT / "judgments.jsonl")
    current_lines = current.splitlines(keepends=True)
    require(len(current_lines) >= 31827, "Final canonical prefix missing")
    restored = (OUT / "transport_recovery_complete.json").exists()
    affected = {entry["line"]: (group, entry) for group in incident["recovery_requests"] for entry in group["affected_scores"]}
    require(len(affected) == 12, "Exactly twelve registered null rows are eligible")
    for line, old in enumerate(parent_lines, 1):
        if not restored or line not in affected:
            require(current_lines[line - 1] == old, "Existing parent verdict bytes changed: " + str(line))
        else:
            group, entry = affected[line]
            row = json.loads(current_lines[line - 1])
            require(list(grade.result_key(row)) == entry["key"] and row["generation_fingerprint"] == entry["generation_fingerprint"]
                    and row["unresolved_judge"] is False and row["score"] in (0, 1) and row["judgment_source"]["label"] == group["recovery_label"], "Final recovery alias identity differs")
    parent_ledger, ledger = read_bytes(PARENT / "judge_requests.jsonl"), read_bytes(OUT / "judge_requests.jsonl")
    require(ledger.startswith(parent_ledger), "All ancestor physical requests must remain the exact byte prefix")
    starts, ends = journal(ledger)
    require(starts.keys() == ends.keys() == set(range(1, max(starts) + 1)) and len(starts) <= 31720, "Unsettled final request/identity/budget: inspect without retry")
    require({rid for rid, end in ends.items() if not end.get("success")} == set(incident["parent_journal"]["failed_ids"]), "New final HTTP/transport failure: stop without retry")
    require(incident["source_revision"] == supplement["source_revision"] == SOURCE_REVISION
            and incident["known_failed_request_ids"] == supplement["known_failed_request_ids"] == incident["parent_journal"]["failed_ids"]
            and incident["known_unusable_HTTP_success_request_ids"] == supplement["known_unusable_HTTP_success_request_ids"]
            and 5226 in incident["known_unusable_HTTP_success_request_ids"]
            and incident["known_truncated_response_usage"] == supplement["known_truncated_response_usage"] == ends[5226]["response"]["usage"]
            and ends[5226].get("success") is True and ends[5226]["response"]["choices"][0]["finish_reason"] == "length",
            "The old truncated HTTP success must remain separate from failed calls and retain its known usage")
    m = incident["parent_journal"]["starts"]
    parent_manual = sorted(rid for rid, start in starts.items() if rid <= m and ":manual_" in start["label"])
    parent_unknown_usage = sorted(rid for rid, end in ends.items() if rid <= m and not isinstance((end.get("response") or {}).get("usage"), dict))
    require(incident["manual_extra_request_ids"] == supplement["manual_extra_request_ids"] == parent_manual
            and incident["usage_unreported_request_ids"] == supplement["usage_unreported_request_ids"] == parent_unknown_usage
            and incident["projection_omit"] == supplement["projection_omit"] == sorted(set(incident["known_failed_request_ids"]) | set(incident["known_unusable_HTTP_success_request_ids"]))
            and incident["budget"]["conservative_full_segment_bound"] == 30770 + len(parent_manual) + 3
            and incident["budget"]["whole_experiment_bound"] == incident["budget"]["conservative_full_segment_bound"] + 280,
            "Dynamic failed/unusable/usage/manual request accounting differs from the actual closed parent")
    group_by_label = {group["recovery_label"]: group for group in incident["recovery_requests"]}
    r3_labels = {row["ordinary_label"] for row in incident["r3_generations"]}
    for rid, start in starts.items():
        if rid <= m:
            continue
        if start["label"] in group_by_label:
            group = group_by_label[start["label"]]
            require(rid == group["recovery_request_id"] and start["payload"] == group["payload"] and start["payload_sha256"] == group["payload_sha256"] and start["sdk_max_retries"] == 0, "Actual original-payload recovery differs")
        else:
            require(restored and start["label"] in r3_labels and rid > m + 3, "New API request is outside the four held first-time labels")
    if restored:
        completion = read_json(OUT / "transport_recovery_complete.json")
        require(completion["completed"] is True and completion["incident_sha256"] == sha(OUT / "incident.json")
                and completion["supplement_freeze_sha256"] == sha(OUT / "supplement_freeze.json")
                and hashlib.sha256(b"".join(current_lines[:31827])).hexdigest() == completion["initial_resolved_view_sha256"], "Final recovered prefix/completion differs")
        require(all(group["recovery_request_id"] in starts for group in incident["recovery_requests"]), "Recovered rows lack physical requests")
    else:
        require(set(starts) - set(range(1, m + 1)) <= {group["recovery_request_id"] for group in incident["recovery_requests"]}, "Ordinary judging began before all twelve nulls resolved")
    engine = grade.Engine(arguments())
    require(len(engine.selected()) == len(engine.expected) == 31831, "Final selection must retain the full1091 benchmark")
    r3_keys = {tuple(row["key"]) for row in incident["r3_generations"]}
    parent_keys = {grade.result_key(row) for row in rows_from(parent_scores)}
    require(set(engine.scores) - parent_keys <= r3_keys, "New verdict outside the four original r3 keys")
    if restored:
        require(not any(row.get("unresolved_judge") for row in engine.scores.values()), "Final verdict invalid/unknown; stop without retry")
    else:
        require(engine.scores.keys() == parent_keys, "Do not first-grade/reuse the four r3 rows before all twelve null aliases resolve")
    complete = engine.scores.keys() == engine.expected and all(row.get("unresolved_judge") is False and type(row.get("score")) in (int, float) and row["score"] in (0, 1) for row in engine.scores.values())
    proof = dict(version="T029_final_original_case_preflight_v1", created_utc=now(), passed=True, prepared=True, plan_sha256=engine.ph,
        incident_sha256=sha(OUT / "incident.json"), supplement_freeze_sha256=sha(OUT / "supplement_freeze.json"), source_sha256=sha(__file__),
        parent_valid_rows_preserved=31815, original_null_aliases=12, original_r3_first_time_keys=4, parent_physical_requests=m,
        current_physical_requests=len(starts), recovery_complete=restored, logical_scores=len(engine.scores), all31831_valid=complete,
        full_case_denominator=1091, full_job_denominator=31831, frozen_engine_check=engine.execute(),
        API_client_constructed=False, additional_API_calls_by_check=0, overall_accuracy_read=False)
    grade.atomic_save(OUT / "finalize_preflight.json", proof)
    return proof


class FinalJournal(v2.ErrorCapturingJournal):
    def __init__(self, path, limit, artifact_directory, incident, mode):
        super().__init__(path, limit, artifact_directory)
        self.incident, self.mode = incident, mode

    def request(self, client, label, kwargs):
        if self.mode == "recovery":
            groups = {group["recovery_label"]: group for group in self.incident["recovery_requests"]}
            require(label in groups, "Only the three frozen original-payload groups may be recovered")
            group = groups[label]
            require(self.count + 1 == group["recovery_request_id"] and kwargs == group["payload"] and grade.digest(kwargs) == group["payload_sha256"], "Original-payload/rid recovery scope differs before allocation")
        else:
            allowed = {row["ordinary_label"] for row in self.incident["r3_generations"]}
            require(self.mode == "r3_first_time" and label in allowed and label.split(":")[2] == HELD_CASE,
                    "Only the four original held r3 first-time answers may create ordinary requests")
        return super().request(client, label, kwargs)


def recovery_rows(incident, starts, ends):
    from evaluation.evaluate_responses import normalize_pages, process_item
    plan, ph, cases = grade.load_plan(arguments())
    results = grade.indexed_results(arguments(), cases, ph)
    exact, by_question = {}, defaultdict(list)
    for case in cases.values():
        private = grade.analysis_case(case)["input"]
        exact[private["doc_id"], private["question"], normalize_pages(private["evidence_pages"])] = private
        by_question[private["doc_id"], private["question"]].append(private)
    replacements = {}
    for group in incident["recovery_requests"]:
        rid = group["recovery_request_id"]
        wrapper = grade.ReplayWrapper(starts[rid], ends[rid])
        original = group["affected_scores"][0]["original_score"]
        prediction = original["predicted_answer"]
        raw = process_item(dict(input=grade.analysis_case(cases[HELD_CASE])["input"], final_answer=prediction, processed_response=prediction),
            wrapper, grade.JUDGE["model"], exact, by_question, 512, 0., True)
        shared = dict(incident_sha256=sha(OUT / "incident.json"), failed_request_id=group["failed_request_id"], recovery_request_id=rid,
            original_label=group["original_label"], payload_sha256=group["payload_sha256"], manual_single_attempt=True)
        for entry in group["affected_scores"]:
            row = dict(entry["original_score"])
            row.update(raw_result=raw, score=raw.get("score") if raw else None, raw_judge_score=raw.get("score") if raw else None,
                unresolved_judge=False, judge_truncated=wrapper.truncated, utc=now(), automatic_retry=False,
                judgment_source=dict(kind="new_judge", label=group["recovery_label"], path=str(OUT / "judge_requests.jsonl"), transport_recovery=shared),
                transport_recovery=dict(**shared, original_score_line=entry["line"], original_score_line_sha256=entry["line_sha256"]))
            require(grade.valid_raw(row, grade.analysis_case(cases[HELD_CASE]), prediction), "Original-item recovery invalid/truncated; stop before remaining/repeat requests")
            grade.validate_score(row, cases, results, ph)
            replacements[entry["line"]] = row
    return replacements


def recover(enabled, api_key_file, base_url):
    proof = check()
    require(proof.get("prepared"), "Final view is not prepared under closed gates")
    if not enabled or proof["recovery_complete"]:
        return dict(**proof, run_enabled=enabled, additional_API_calls_this_invocation=0)
    require(base_url == v2.BASE_URL, "Retain original standing judge endpoint")
    incident = read_json(OUT / "incident.json")
    PARENT = Path(incident["parent_output"])
    ledger = FinalJournal(OUT / "judge_requests.jsonl", 31720, incident["error_artifact_directory"], incident, "recovery")
    client, sent = None, 0
    try:
        for group in incident["recovery_requests"]:
            rid = group["recovery_request_id"]
            if rid not in ledger.starts:
                if client is None:
                    import httpx
                    from openai import OpenAI
                    v2.quiet_HTTP_library_logs()
                    client = OpenAI(api_key=api_key_file.read_text().strip(), base_url=base_url, max_retries=0, timeout=600,
                        http_client=httpx.Client(trust_env=False, follow_redirects=False))
                ledger.request(client, group["recovery_label"], group["payload"])
                sent += 1
            require(rid in ledger.ends and ledger.ends[rid].get("success") is True, "Original-item recovery failed/unknown; do not send another")
            recovery_rows(dict(incident, recovery_requests=[group]), ledger.starts, ledger.ends)
        replacements = recovery_rows(incident, ledger.starts, ledger.ends)
        require(len(replacements) == 12, "Exactly twelve original null aliases must resolve")
        parent = read_bytes(PARENT / "judgments.jsonl").splitlines(keepends=True)
        write_bytes(OUT / "judgments.jsonl", b"".join(json_bytes(replacements[line]) if line in replacements else raw for line, raw in enumerate(parent, 1)))
        grade.atomic_save(OUT / "transport_recovery_complete.json", dict(completed=True, created_utc=now(), plan_sha256=incident["plan_sha256"],
            incident_sha256=sha(OUT / "incident.json"), supplement_freeze_sha256=sha(OUT / "supplement_freeze.json"),
            recovery_request_ids=[group["recovery_request_id"] for group in incident["recovery_requests"]], original_failed_request_ids=list(ORIGINAL_FAILURES),
            resolved_logical_scores=12, actual_recovery_requests=3,
            initial_resolved_view_sha256=sha(OUT / "judgments.jsonl"), recovery_ledger_sha256=sha(OUT / "judge_requests.jsonl"),
            all31815_parent_valid_lines_preserved=True, original_files_modified=False, SDK_automatic_retries=0))
        return dict(**check(), run_enabled=True, additional_API_calls_this_invocation=sent)
    except BaseException as exc:
        grade.atomic_save(OUT / "recovery_state.json", dict(stage="stopped_requires_inspection", updated_utc=now(), error_type=type(exc).__name__,
            no_automatic_retry=True, message="Inspect private error evidence and complete logs; do not send remaining/repeat requests."))
        raise
    finally:
        if client is not None:
            client.close()


class FinalEngine(v2.CapturingEngine):
    def __init__(self, args):
        require(args.plan.parent == OUT and args.scores == OUT / "judgments.jsonl" and args.judge_requests == OUT / "judge_requests.jsonl", "Final engine writes only its private final view")
        grade.Engine.__init__(self, args)
        require(self.selected() == self.expected and len(self.expected) == 31831, "Final grader must select all1091 cases")
        incident = read_json(OUT / "incident.json")
        r3_keys = {tuple(row["key"]) for row in incident["r3_generations"]}
        require(not any(row.get("unresolved_judge") for row in self.scores.values()) and self.expected - self.scores.keys() <= r3_keys
                and self.ready() <= r3_keys, "Only the four original r3 first-time keys may remain")
        self.journal = FinalJournal(args.judge_requests, self.plan["config"]["new_judge_limit"], incident["error_artifact_directory"], incident, "r3_first_time")
        import openai
        import httpx
        v2.quiet_HTTP_library_logs()


def run(enabled, workers, api_key_file, base_url):
    proof = check()
    require(proof.get("prepared"), "Final view is not prepared")
    if not enabled:
        return dict(**proof, run_enabled=False)
    require(proof["recovery_complete"] and base_url == v2.BASE_URL, "Resolve original twelve aliases under the same judge before first-grading four r3 keys")
    state = dict(pid=os.getpid(), started_utc=now(), plan_sha256=proof["plan_sha256"], supplement_freeze_sha256=proof["supplement_freeze_sha256"],
                 automatic_retry=False, full_cases=1091, full_jobs=31831, original_valid_rows_preserved=31815)
    def status(stage, **extra):
        state.update(stage=stage, updated_utc=now(), **extra)
        grade.atomic_save(OUT / "grading_driver_state.json", state)
    try:
        if not proof["all31831_valid"]:
            status("grade_four_original_r3_keys")
            FinalEngine(arguments("grade", workers, api_key_file, base_url)).execute()
        final = check()
        require(final["all31831_valid"] and readiness()["ready"], "All31831 unique valid scores and closed infrastructure are required before analysis")
        grade.atomic_save(OUT / "grading_progress.json", dict(utc=now(), pid=os.getpid(), expected=31831, generated=31831, scored=31831,
            physical_judge_requests=final["current_physical_requests"], unresolved=0, state="complete",
            scope="All standing judgments are complete; independent audit/review/report completion remains separate."))
        status("analyze_final", bound_scores=31831, physical_judge_requests=final["current_physical_requests"])
        from src.t029 import analyze
        metrics = analyze.analyze(SimpleNamespace(plan=OUT / "plan.json", results=None, scores=OUT / "judgments.jsonl",
                                                 judge_requests=OUT / "judge_requests.jsonl", output=OUT / "metrics.json"))
        status("complete", resolved_scores=metrics["resolved_scores"], metrics_sha256=sha(OUT / "metrics.json"),
               research_completion="Independent final audit, fact/causal review and final report remain required.")
        return state
    except BaseException as exc:
        status("stopped_requires_inspection", error_type=type(exc).__name__, message="Preserve unknowns and private evidence; no automatic retry.")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "recover", "run"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--extra-source", type=Path, action="append", default=[])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--base-url", default=v2.BASE_URL)
    args = parser.parse_args()
    require(args.workers > 0 and (not args.run or args.mode in ("recover", "run")), "Only explicit real-request modes accept --run")
    if args.mode == "prepare":
        result = prepare(args.protocol, args.extra_source)
    elif args.mode == "check" and not OUT.exists():
        result = check()
    else:
        with (OUT / ".finalize.lock").open("a") as lock, (OUT / "judgments.lock").open("a") as score_lock:
            for held in (lock, score_lock):
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == "check":
                result = check()
            elif args.mode == "recover":
                result = recover(args.run, args.api_key_file, args.base_url)
            else:
                result = run(args.run, args.workers, args.api_key_file, args.base_url)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
