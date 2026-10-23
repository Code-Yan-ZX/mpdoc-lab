"""Explicit one-call recovery of a registered truncated pending judge response.

The old pending view is immutable. This sibling owns complete working and
canonical streams, including every unresolved row. Only the original1045
payload may be recovered once; ordinary continuation excludes all0095 keys.
prepare/check never construct a client. No entry point computes statistics.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path

from src.t029 import grade
from src.t029 import judge_transport_recovery as v1
from src.t029 import judge_recovery_v2 as v2
from src.t029 import judge_pending as prior

ROOT = grade.ROOT
GENERATION_ROOT = ROOT / "research/results/T029_r2"
PARENT = GENERATION_ROOT / "judging_pending"
OUT = GENERATION_ROOT / "judging_pending_resume"
PROTOCOL = ROOT / "research/protocols/T029_pending_truncated_judge_recovery.md"
REGISTRATION = GENERATION_ROOT / "judge_pending_resume_incident.json"
WORKING = "resolved_working_scores.jsonl"
ORIGINAL_WORKING = "original_working_scores.jsonl"
REQUIRED_AUDIT = ROOT / "src/t029/judge_pending_resume_audit.py"
TARGET = ("mmlb-1045", 1, "c1n0o0q1")
OLD_ID, NEW_ID = 5226, 5232
KNOWN_FAILURES = (3410, 3411, 3783, 3784, 3787, 3789)
now, require, sha = v1.now, v1.require, v1.sha
read_bytes, rows_from, write_bytes, journal = v1.read_bytes, v1.rows_from, v1.write_bytes, v1.journal
selection = prior.selection


def read_json(path):
    return json.loads(Path(path).read_text())


def arguments(mode="check", workers=4, watch=False, api_key_file=None, base_url=None):
    args = v1.arguments(OUT, mode, workers, watch, api_key_file, base_url)
    args.scores = OUT / WORKING
    args.sample_ids = selection(read_json(OUT / "plan.json"))[0]
    return args


def line_digest(raw):
    return hashlib.sha256(raw).hexdigest()


def valid_row(row):
    return row.get("unresolved_judge") is False and type(row.get("score")) in (int, float) and row["score"] in (0, 1)


def derive_canonical(base, working):
    """Keep the old11890 prefix and every later working row, including nulls."""
    old_keys = {grade.result_key(row) for row in rows_from(base)}
    extra = [raw for raw in working.splitlines(keepends=True) if grade.result_key(json.loads(raw)) not in old_keys]
    return base + b"".join(extra)


def inspected_parent():
    registration = read_json(REGISTRATION)
    require(Path(registration["parent_output"]) == PARENT and Path(registration["planned_resume_output"]) == OUT,
            "Only the registered sibling pending resume is authorized")
    require(registration["physical_requests_settled"] == 5231 and registration["unusable_response_request_id"] == OLD_ID,
            "Registered original physical identity differs")
    for path, spec in registration["sealed_parent_files"].items():
        require(Path(path).is_relative_to(PARENT) and not Path(path).is_symlink() and sha(path) == spec["sha256"]
                and Path(path).stat().st_size == spec["bytes"], "Stopped parent bytes changed: " + path)
    canonical, working, ledger = (read_bytes(PARENT / name) for name in ("judgments.jsonl", WORKING, "judge_requests.jsonl"))
    lines, rows = working.splitlines(keepends=True), rows_from(working)
    parent_rows = rows_from(canonical)
    starts, ends = journal(ledger)
    require(starts.keys() == ends.keys() == set(range(1, 5232)), "The original5231 physical requests must all be settled")
    require({rid for rid, end in ends.items() if end.get("success") is not True} == set(KNOWN_FAILURES), "Original HTTP/transport failures changed")
    require(len(rows) == 16228 and sum(valid_row(row) for row in rows) == 16227
            and len(parent_rows) == 11890 and sum(valid_row(row) for row in parent_rows) == 11878,
            "Registered working/canonical resolution counts differ")
    require(line_digest(working) == registration["working"]["sha256"] and line_digest(canonical) == registration["canonical"]["sha256"],
            "Registered parent streams changed")
    pending = [(i, row, raw) for i, (row, raw) in enumerate(zip(rows, lines), 1) if not valid_row(row)]
    require(len(pending) == 1 and grade.result_key(pending[0][1]) == TARGET and pending[0][1]["score"] is None,
            "The sole new unresolved group is not the registered1045 key")
    line, row, raw = pending[0]
    frozen = registration["new_unresolved"]
    require(frozen["line"] == line and frozen["line_sha256"] == line_digest(raw) and tuple(frozen["key"]) == TARGET
            and frozen["original_judgment"] == row and frozen["generation_fingerprint"] == row["generation_fingerprint"],
            "Registered original null row differs")
    start, end = starts[OLD_ID], ends[OLD_ID]
    response, payload = end["response"], start["payload"]
    choice, usage = response["choices"][0], response["usage"]
    require(start == frozen["original_start"] and end == frozen["original_end"] and start["sdk_max_retries"] == 0
            and start["payload_sha256"] == grade.digest(payload) and payload["model"] == "gpt-6-luna"
            and payload["max_tokens"] == 512 and payload["temperature"] == 0,
            "Original request/payload identity differs")
    require(end.get("success") is True and choice["finish_reason"] == "length" and choice["message"]["content"] == ""
            and usage["prompt_tokens"] == 573 and usage["completion_tokens"] == 512 and usage["total_tokens"] == 1085
            and usage["completion_tokens_details"]["reasoning_tokens"] == 512 and row["judge_truncated"] is True,
            "The actual registered response is not the recorded empty truncated response")
    require(read_json(PARENT / "grading_driver_state.json")["stage"] == "stopped_requires_inspection",
            "Seal a stopped original pending process before preparing a new view")
    initial = read_bytes(GENERATION_ROOT / "judging_recovery_v2/judgments.jsonl")
    valid_initial = b"".join(raw for row, raw in zip(rows_from(initial), initial.splitlines(keepends=True)) if valid_row(row))
    require(canonical == initial and len(rows_from(valid_initial)) == 11878 and working.startswith(valid_initial),
            "Original0095 canonical/working valid prefixes changed")
    derived = derive_canonical(canonical, working)
    require(len(rows_from(derived)) == 16240 and sum(not valid_row(row) for row in rows_from(derived)) == 13,
            "Initial canonical must retain all13 actual unresolved rows")
    target_line = next(i for i, entry in enumerate(rows_from(derived), 1) if grade.result_key(entry) == TARGET)
    group = dict(failed_request_id=OLD_ID, recovery_request_id=NEW_ID, original_label=start["label"],
        recovery_label=start["label"] + ":manual_pending_truncation_recovery:1", payload=payload, payload_sha256=start["payload_sha256"],
        original_start=start, original_end=end, affected_scores=[dict(line=line, canonical_line=target_line,
            line_sha256=line_digest(raw), key=list(TARGET), generation_fingerprint=row["generation_fingerprint"], original_score=row)])
    return registration, canonical, working, ledger, derived, group


def prepare(protocol, extra_sources=()):
    require(not OUT.exists(), "Resume view already exists; never replace a prior freeze")
    require(protocol is not None and protocol.resolve() == PROTOCOL.resolve() and protocol.is_file(), "Explicit registered protocol is required")
    require(all(Path(path).is_file() for path in extra_sources), "Every supplemental review/helper source must exist")
    require(REQUIRED_AUDIT in {Path(path).resolve() for path in extra_sources}, "Freeze the existing independent resume auditor before preparing")
    require(not any(Path(path).name.startswith(("judge_finalize", "held_case_bounds")) for path in extra_sources),
            "Unprepared final/bounds tools need a separate later freeze and must remain revisable")
    plan, ph, cases = grade.load_plan(v1.arguments(GENERATION_ROOT))
    ids, expected, selected = selection(plan)
    registration, canonical, working, ledger, derived, group = inspected_parent()
    parent_supplement = read_json(PARENT / "supplement_freeze.json")
    for path, wanted in {**parent_supplement["sources"], **parent_supplement["sealed_parent_artifacts"]}.items():
        require(sha(path) == wanted, "Ancestor source/artifact changed: " + path)
    # Validate bindings, without computing aggregate accuracy or rejudging.
    results = grade.indexed_results(v1.arguments(GENERATION_ROOT), cases, ph)
    for row in rows_from(working) + rows_from(canonical):
        grade.validate_score(row, cases, results, ph)
    OUT.mkdir()
    (OUT / "logs").mkdir()
    links = []
    for name in v1.LINKS:
        target = GENERATION_ROOT / name
        relative = os.path.relpath(target, OUT)
        (OUT / name).symlink_to(relative, target_is_directory=name in ("arms", "response_cache", "fact_tool_sources"))
        links.append(dict(name=name, relative_target=relative, absolute_target=str(target), policy="Read-only direct real R2 generation link."))
    snapshots = {}
    for name in v1.OWNED_CACHE_SNAPSHOTS:
        raw = (GENERATION_ROOT / name).read_bytes()
        require(json.loads(raw)["plan_sha256"] == ph, "Root cache snapshot plan differs")
        write_bytes(OUT / name, raw)
        snapshots[name] = dict(original_path=str(GENERATION_ROOT / name), initial_sha256=line_digest(raw), bytes=len(raw), mutable_private_snapshot=True)
    own = ["judgments.jsonl", WORKING, ORIGINAL_WORKING, "judge_requests.jsonl", "pending_case.json", "selected_cases.json",
        "grading_manifest.json", "grading_progress.json", "grading_driver_state.json", "unresolved_working_scores.jsonl",
        "unresolved_working_state.json", "recovery_state.json", "transport_recovery_complete.json", "merge_receipt.json", "logs", *v1.OWNED_CACHE_SNAPSHOTS]
    grade.atomic_save(OUT / "links_manifest.json", dict(version="T029_pending_resume_links_v1", generation_root=str(GENERATION_ROOT),
        parent_output=str(PARENT), view_output=str(OUT), links=links, owned_snapshots=snapshots, own_outputs=own))
    for name, raw in (("judgments.jsonl", derived), (WORKING, working), (ORIGINAL_WORKING, working), ("judge_requests.jsonl", ledger)):
        write_bytes(OUT / name, raw)
    for name in ("pending_case.json", "selected_cases.json"):
        write_bytes(OUT / name, (PARENT / name).read_bytes())
    incident = dict(version="T029_pending_resume_single_truncation_contract_v1", created_utc=now(), plan_sha256=ph,
        generation_root=str(GENERATION_ROOT), parent_output=str(PARENT), view_output=str(OUT),
        root_registration=dict(path=str(REGISTRATION), sha256=sha(REGISTRATION)), protocol=dict(path=str(PROTOCOL), sha256=sha(PROTOCOL)),
        parent_canonical=dict(path=str(PARENT / "judgments.jsonl"), sha256=line_digest(canonical), bytes=len(canonical), rows=11890, valid=11878, unresolved=12),
        parent_working=dict(path=str(PARENT / WORKING), sha256=line_digest(working), bytes=len(working), rows=16228, valid=16227, unresolved=1),
        parent_journal=dict(path=str(PARENT / "judge_requests.jsonl"), sha256=line_digest(ledger), bytes=len(ledger), starts=5231, ends=5231),
        initial_derived_canonical=dict(sha256=line_digest(derived), bytes=len(derived), rows=16240, valid=16227, unresolved=13),
        recovery_requests=[group], known_failed_request_ids=list(KNOWN_FAILURES), known_unusable_HTTP_success_request_ids=[OLD_ID],
        known_truncated_response_usage=group["original_end"]["response"]["usage"],
        sealed_error_evidence=parent_supplement["sealed_error_evidence"],
        policy=dict(one_explicit_original_payload_recovery=True, manually_inspected=True, timeout_seconds=600, sdk_max_retries=0,
            no_0095_API=True, no_automatic_retry=True, no_analyze_or_statistics=True, no_full_completion_claim=True,
            preserve_all16227_valid_working_lines_byte_for_byte=True, preserve_all12_0095_nulls_byte_for_byte=True,
            preserve_complete_original_working_snapshot=True, stop_on_recovery_failure_or_invalid=True,
            ordinary_batch_settles_then_stops_on_new_unresolved=True, original_question_GT_prediction_payload_unchanged=True),
        selected_cases=1090, selected_jobs=31798, blocked_case=prior.BLOCKED_CASE, blocked_jobs=33,
        expected_selected_completion=dict(selected_resolved=31798, working_resolved=31815, canonical_rows=31827,
            canonical_nulls=12, canonical_ungraded=4, stage="awaiting_manual_0095_recovery", analysis_allowed=False, study_complete=False),
        budget=dict(new_segment_physical_limit=31720, parent_segment_spent=280, total_physical_limit=32000,
            conservative_full_segment_bound=30777, whole_experiment_bound=31057, recovery_requests_at_most=1, no_limit_increase=True),
        error_artifact_directory=str(Path(plan["config"]["artifact_dir"]) / "judge_pending_resume_http_errors"), additional_API_calls_at_prepare=0)
    grade.atomic_save(OUT / "incident.json", incident)
    sources = dict(parent_supplement["sources"])
    sources.update({str(Path(path).resolve()): sha(path) for path in (Path(__file__), PROTOCOL, REGISTRATION, *map(Path, extra_sources))})
    sealed = dict(parent_supplement["sealed_parent_artifacts"])
    sealed.update({path: spec["sha256"] for path, spec in registration["sealed_parent_files"].items()})
    supplement = dict(version="T029_pending_resume_supplement_freeze_v1", created_utc=now(), plan_sha256=ph,
        generation_root=str(GENERATION_ROOT), parent_output=str(PARENT), view_output=str(OUT), sources=sources, sealed_parent_artifacts=sealed,
        original_bindings={name: sha(GENERATION_ROOT / name) for name in ("plan.json", "freeze.json", "cohort.jsonl", "grading_freeze.json")},
        prior_supplement_sha256=sha(PARENT / "supplement_freeze.json"), incident_sha256=sha(OUT / "incident.json"), links_manifest_sha256=sha(OUT / "links_manifest.json"),
        pending_case_sha256=sha(OUT / "pending_case.json"), selected_cases_sha256=sha(OUT / "selected_cases.json"),
        sealed_error_evidence=parent_supplement["sealed_error_evidence"],
        sealed_mechanism_bindings=parent_supplement["sealed_mechanism_bindings"], original_working_sha256=line_digest(working),
        initial_canonical_sha256=line_digest(derived), parent_initial_valid_working_rows=11878, additional_API_calls_before_supplement_freeze=0,
        no_generation_contract_change=True, no_analysis_denominator_change=True)
    grade.atomic_save(OUT / "supplement_freeze.json", supplement)
    return check()


def working_snapshot(sync=False):
    """No filtering: preserve newly unresolved rows and their canonical aliases."""
    data = read_bytes(OUT / WORKING)
    rows, lines = rows_from(data), data.splitlines(keepends=True)
    unresolved = [(row, raw) for row, raw in zip(rows, lines) if not valid_row(row)]
    write_bytes(OUT / "unresolved_working_scores.jsonl", b"".join(raw for _, raw in unresolved))
    starts, ends = journal(read_bytes(OUT / "judge_requests.jsonl"))
    state = dict(created_utc=now(), unresolved_keys=[list(grade.result_key(row)) for row, _ in unresolved], unresolved_score_rows=len(unresolved),
        physical_in_flight=sorted(starts.keys() - ends.keys()), newly_failed_request_ids=[rid for rid, end in ends.items() if rid > 5231 and end.get("success") is not True],
        known_parent_failed_request_ids=list(KNOWN_FAILURES), known_truncated_HTTP_success_request_ids=[OLD_ID],
        source_working_sha256=line_digest(data), no_forced_zero=True, no_automatic_retry=True)
    grade.atomic_save(OUT / "unresolved_working_state.json", state)
    if sync:
        desired = derive_canonical(read_bytes(PARENT / "judgments.jsonl"), data)
        if read_bytes(OUT / "judgments.jsonl") != desired:
            write_bytes(OUT / "judgments.jsonl", desired)
    return data, rows, state


def replacement(incident, starts, ends):
    with redirect_stdout(io.StringIO()):
        replacements = v1.recovery_rows(OUT, incident, starts, ends)
    require(len(replacements) == 1, "One physical recovery may replace exactly one registered null")
    return next(iter(replacements.values()))


def check():
    if not OUT.exists():
        return dict(prepared=False, API_client_constructed=False, additional_API_calls_by_check=0, source_sha256=sha(__file__))
    incident, supplement = (read_json(OUT / name) for name in ("incident.json", "supplement_freeze.json"))
    require(Path(incident["generation_root"]) == GENERATION_ROOT and Path(incident["parent_output"]) == PARENT and Path(incident["view_output"]) == OUT,
            "Resume view directory identity differs")
    for path, wanted in {**supplement["sources"], **supplement["sealed_parent_artifacts"]}.items():
        require(sha(path) == wanted, "Sealed source or parent file changed: " + path)
    for name, wanted in supplement["original_bindings"].items():
        require(sha(GENERATION_ROOT / name) == sha(OUT / name) == wanted, "Generation/grading contract differs")
    require(prior.error_evidence(read_json(prior.REGISTRATION)) == supplement["sealed_error_evidence"] == incident["sealed_error_evidence"],
            "The earlier private339-byte HTTP evidence must remain unchanged")
    for name, field in (("incident.json", "incident_sha256"), ("links_manifest.json", "links_manifest_sha256"),
                        ("pending_case.json", "pending_case_sha256"), ("selected_cases.json", "selected_cases_sha256")):
        require(sha(OUT / name) == supplement[field], "Frozen resume scope changed: " + name)
    require(supplement["additional_API_calls_before_supplement_freeze"] == 0 and incident["additional_API_calls_at_prepare"] == 0,
            "Freeze must precede new physical requests")
    links = read_json(OUT / "links_manifest.json")
    for link in links["links"]:
        path = OUT / link["name"]
        require(path.is_symlink() and os.readlink(path) == link["relative_target"] and path.resolve() == (GENERATION_ROOT / link["name"]).resolve(), "Direct generation link differs")
    for name in links["own_outputs"]:
        require(not (OUT / name).is_symlink() and (OUT / name).resolve().is_relative_to(OUT), "Owned resume output escapes its directory")
    require(not any((OUT / name).exists() for name in ("metrics.json", "independent_statistics.json", "final_audit.json", "per_case_contributions.csv")),
            "Pending continuation cannot create statistics or declare full completion")
    original = read_bytes(OUT / ORIGINAL_WORKING)
    parent_working = read_bytes(PARENT / WORKING)
    require(original == parent_working and line_digest(original) == supplement["original_working_sha256"], "Original full16228 working bytes changed")
    ledger = read_bytes(OUT / "judge_requests.jsonl")
    require(ledger.startswith(read_bytes(PARENT / "judge_requests.jsonl")), "All5231 parent request events must remain an exact prefix")
    starts, ends = journal(ledger)
    require(starts.keys() == ends.keys() == set(range(1, max(starts) + 1)) and len(starts) <= min(31720, 30777), "Unsettled physical request or exceeded unchanged budget")
    require({rid for rid, end in ends.items() if end.get("success") is not True} == set(KNOWN_FAILURES), "New physical failure: inspect; never automatically retry")
    group = incident["recovery_requests"][0]
    require(len(incident["recovery_requests"]) == 1 and group["failed_request_id"] == OLD_ID and group["recovery_request_id"] == NEW_ID
            and starts[OLD_ID] == group["original_start"] and ends[OLD_ID] == group["original_end"], "Original truncated response/group binding differs")
    restored = (OUT / "transport_recovery_complete.json").is_file()
    if NEW_ID in starts:
        request = starts[NEW_ID]
        require(request["label"] == group["recovery_label"] and request["payload"] == group["payload"]
                and request["payload_sha256"] == group["payload_sha256"] and request["sdk_max_retries"] == 0
                and request["unix"] >= datetime.fromisoformat(supplement["created_utc"]).timestamp(), "Recovery request is not the one authorized samepayload call")
        actual_replacement = replacement(incident, starts, ends)
    else:
        actual_replacement = None
    data, rows, state = working_snapshot()
    old_lines, lines = original.splitlines(keepends=True), data.splitlines(keepends=True)
    require(len(lines) >= 16228, "Original working prefix was truncated")
    affected = group["affected_scores"][0]
    for line, raw in enumerate(old_lines, 1):
        if not restored or line != affected["line"]:
            require(lines[line - 1] == raw, "One of16227 existing valid verdict rows changed")
    if restored:
        require(actual_replacement is not None and valid_row(rows[affected["line"] - 1]), "Recovered row lacks its actual valid physical response")
        current = rows[affected["line"] - 1]
        require({key: value for key, value in current.items() if key != "utc"} == {key: value for key, value in actual_replacement.items() if key != "utc"},
                "Recovered actual raw/lineage differs from original evaluator replay")
        completion = read_json(OUT / "transport_recovery_complete.json")
        require(completion["completed"] is True and completion["actual_recovery_requests"] == 1 and completion["recovery_request_ids"] == [NEW_ID]
                and completion["original_unusable_request_ids"] == [OLD_ID] and completion["resolved_logical_scores"] == 1
                and completion["incident_sha256"] == sha(OUT / "incident.json") and completion["supplement_freeze_sha256"] == sha(OUT / "supplement_freeze.json")
                and completion["initial_resolved_working_sha256"] == line_digest(b"".join(lines[:16228]))
                and completion["initial_resolved_canonical_sha256"] == line_digest(derive_canonical(read_bytes(PARENT / "judgments.jsonl"), b"".join(lines[:16228])))
                and completion["recovery_ledger_sha256"] == line_digest(b"".join(raw for raw in ledger.splitlines(keepends=True) if json.loads(raw)["request_id"] <= NEW_ID))
                and completion["all16227_valid_working_lines_preserved"] is True and completion["original_files_modified"] is False
                and completion["all0095_rows_untouched"] is True and completion["SDK_automatic_retries"] == 0,
                "Recovery completion/prefix binding differs")
        require(not state["unresolved_keys"], "New working unknown outcome: inspect sidecars; no automatic recovery")
    else:
        require(data == original and state["unresolved_keys"] == [list(TARGET)] and len(starts) <= NEW_ID,
                "Only the registered1045 null is permitted before the explicit recovery completes")
    ids, expected, selected = selection(read_json(OUT / "plan.json"))
    for rid, request in starts.items():
        if rid <= NEW_ID:
            continue
        parts = request["label"].split(":")
        require(restored and len(parts) == 4 and parts[:2] == ["T029", incident["plan_sha256"]] and parts[2] in ids
                and request["sdk_max_retries"] == 0 and request["payload_sha256"] == grade.digest(request["payload"])
                and request["unix"] >= ends[NEW_ID]["unix"], "An ordinary new request is outside the original non0095 selection")
        choice = ends[rid]["response"]["choices"][0]
        decoded = json.loads(choice["message"]["content"].strip())
        value = decoded.get("binary_correctness") if isinstance(decoded, dict) else None
        require(choice["finish_reason"] != "length" and type(value) in (int, float) and value in (0, 1),
                "New ordinary response is truncated/invalid; stop and retain the complete ledger")
    require(read_bytes(OUT / "judgments.jsonl") == derive_canonical(read_bytes(PARENT / "judgments.jsonl"), data),
            "Canonical must retain every working row and original0095 null prefix")
    engine = grade.Engine(arguments())
    require(engine.selected() == selected and len(engine.args.sample_ids) == 1090, "Inherited selected scope differs")
    require(len(engine.scores) == len(rows) and all(key[0] != prior.BLOCKED_CASE for key in set(engine.scores) - {grade.result_key(row) for row in rows_from(original)}),
            "New0095 verdicts or duplicate working keys are forbidden")
    canonical = rows_from(read_bytes(OUT / "judgments.jsonl"))
    for name, wanted in supplement["sealed_mechanism_bindings"].items():
        require(sha(GENERATION_ROOT / name) == wanted, "Locked original fact evidence changed")
    proof = dict(version="T029_pending_resume_preflight_v1", created_utc=now(), prepared=True, passed=True, plan_sha256=engine.ph,
        incident_sha256=sha(OUT / "incident.json"), supplement_freeze_sha256=sha(OUT / "supplement_freeze.json"), source_sha256=sha(__file__),
        recovery_complete=restored, selected_cases=1090, selected_expected_jobs=31798, selected_resolved_jobs=sum(key in selected and valid_row(row) for key, row in engine.scores.items()),
        working_rows=len(rows), canonical_rows=len(canonical), canonical_null_rows=sum(not valid_row(row) for row in canonical),
        selected_complete=selected <= engine.scores.keys() and not state["unresolved_keys"], original_valid_working_lines_preserved=16227,
        full_case_denominator=1091, full_expected_jobs=31831, physical_requests=len(starts), HTTP_success_truncated_request_id=OLD_ID,
        study_complete=False, analysis_allowed=False, frozen_engine_check=engine.execute(), API_client_constructed=False, additional_API_calls_by_check=0)
    grade.atomic_save(OUT / "pending_preflight.json", proof)
    return proof


class ResumeJournal(prior.ScopedJournal):
    def __init__(self, path, limit, artifact_directory, allowed_ids, ph, group, mode):
        super().__init__(path, limit, artifact_directory, allowed_ids, ph)
        self.group, self.mode = group, mode

    def request(self, client, label, kwargs):
        if self.mode == "single_recovery":
            require(self.count + 1 == NEW_ID and label == self.group["recovery_label"] and kwargs == self.group["payload"]
                    and grade.digest(kwargs) == self.group["payload_sha256"], "Reject any undeclared recovery before request allocation")
            return v2.ErrorCapturingJournal.request(self, client, label, kwargs)
        require(self.mode == "ordinary" and self.count >= NEW_ID, "Ordinary grading cannot precede the single explicit recovery")
        return super().request(client, label, kwargs)


def recover(enabled, api_key_file, base_url):
    proof = check()
    require(proof.get("prepared"), "Prepare and independently freeze the explicit resume view first")
    if not enabled or proof["recovery_complete"]:
        return dict(**proof, run_enabled=enabled, additional_API_calls_this_invocation=0)
    require(base_url == v2.BASE_URL, "Standing endpoint must remain unchanged")
    incident = read_json(OUT / "incident.json")
    group = incident["recovery_requests"][0]
    ids = selection(read_json(OUT / "plan.json"))[0]
    ledger = ResumeJournal(OUT / "judge_requests.jsonl", 31720, incident["error_artifact_directory"], ids, proof["plan_sha256"], group, "single_recovery")
    client, sent = None, 0
    try:
        if NEW_ID not in ledger.starts:
            import httpx
            from openai import OpenAI
            v2.quiet_HTTP_library_logs()
            client = OpenAI(api_key=api_key_file.read_text().strip(), base_url=base_url, max_retries=0, timeout=600,
                http_client=httpx.Client(trust_env=False, follow_redirects=False))
            ledger.request(client, group["recovery_label"], group["payload"])
            sent = 1
        require(NEW_ID in ledger.ends and ledger.ends[NEW_ID].get("success") is True, "Recovery failed; stop without another request")
        row = replacement(incident, ledger.starts, ledger.ends)
        original = read_bytes(OUT / ORIGINAL_WORKING).splitlines(keepends=True)
        line = group["affected_scores"][0]["line"]
        write_bytes(OUT / WORKING, b"".join(v1.json_bytes(row) if index == line else raw for index, raw in enumerate(original, 1)))
        working_snapshot(sync=True)
        grade.atomic_save(OUT / "transport_recovery_complete.json", dict(completed=True, created_utc=now(), plan_sha256=proof["plan_sha256"],
            incident_sha256=sha(OUT / "incident.json"), supplement_freeze_sha256=sha(OUT / "supplement_freeze.json"), recovery_request_ids=[NEW_ID],
            original_unusable_request_ids=[OLD_ID], resolved_logical_scores=1, actual_recovery_requests=1,
            initial_resolved_working_sha256=sha(OUT / WORKING), initial_resolved_canonical_sha256=sha(OUT / "judgments.jsonl"),
            recovery_ledger_sha256=sha(OUT / "judge_requests.jsonl"), all16227_valid_working_lines_preserved=True, original_files_modified=False,
            all0095_rows_untouched=True, SDK_automatic_retries=0))
        return dict(**check(), run_enabled=True, additional_API_calls_this_invocation=sent)
    except BaseException as exc:
        _, _, unresolved = working_snapshot(sync=True)
        grade.atomic_save(OUT / "recovery_state.json", dict(stage="stopped_requires_inspection", updated_utc=now(), error_type=type(exc).__name__,
            unresolved=unresolved, no_automatic_retry=True, no_0095_API=True, no_continuation_after_failed_recovery=True))
        raise
    finally:
        if client is not None:
            client.close()


class ResumeEngine(v2.CapturingEngine):
    """Only directory/scope initialization changes; scientific methods inherit."""
    def __init__(self, args):
        require(args.plan.parent == OUT and args.scores == OUT / WORKING and args.judge_requests == OUT / "judge_requests.jsonl", "Resume engine owns only its private directory")
        grade.Engine.__init__(self, args)
        ids, expected, selected = selection(self.plan)
        require(args.sample_ids == ids and self.selected() == selected and not any(not valid_row(row) for row in self.scores.values()), "Resume selection or valid-row gate differs")
        incident = read_json(OUT / "incident.json")
        self.journal = ResumeJournal(args.judge_requests, self.plan["config"]["new_judge_limit"], incident["error_artifact_directory"],
            ids, self.ph, incident["recovery_requests"][0], "ordinary")
        import openai
        import httpx
        v2.quiet_HTTP_library_logs()


def merge_selected():
    proof = check()
    require(proof["recovery_complete"] and proof["selected_complete"] and proof["selected_resolved_jobs"] == 31798
            and proof["working_rows"] == 31815 and proof["canonical_rows"] == 31827 and proof["canonical_null_rows"] == 12,
            "All original1090 selected cases must resolve before the awaiting stage")
    receipt = dict(created_utc=now(), stage="awaiting_manual_0095_recovery", plan_sha256=proof["plan_sha256"], selected_expected_jobs=31798,
        selected_resolved_jobs=31798, working_resolved_rows=31815, canonical_rows=31827, canonical_pending_null_rows=12, canonical_ungraded_rows=4,
        original_0095_valid_rows_preserved=17, original_0095_null_rows_preserved=12, no_0095_new_verdicts=True,
        canonical_sha256=sha(OUT / "judgments.jsonl"), working_sha256=sha(OUT / WORKING), ledger_sha256=sha(OUT / "judge_requests.jsonl"),
        supplement_freeze_sha256=proof["supplement_freeze_sha256"], study_complete=False, analysis_allowed=False, no_API_calls_by_merge=True)
    grade.atomic_save(OUT / "merge_receipt.json", receipt)
    grade.atomic_save(OUT / "grading_progress.json", dict(receipt, expected_full_jobs=31831, final_benchmark_cases=1091, state="awaiting_manual_0095_recovery"))
    return receipt


def run(enabled, workers, api_key_file, base_url):
    proof = check()
    require(proof.get("prepared"), "Prepare and freeze the sibling resume view first")
    if not enabled:
        return dict(**proof, run_enabled=False)
    require(proof["recovery_complete"] and base_url == v2.BASE_URL, "Resolve the single original1045 group under the unchanged endpoint before continuation")
    state = dict(pid=os.getpid(), started_utc=now(), plan_sha256=proof["plan_sha256"], supplement_freeze_sha256=proof["supplement_freeze_sha256"],
        selected_case_count=1090, selected_expected_jobs=31798, full_case_count=1091, full_expected_jobs=31831,
        no_0095_API=True, no_automatic_retry=True, study_complete=False, analysis_allowed=False)
    def status(stage, **extra):
        state.update(stage=stage, updated_utc=now(), **extra)
        grade.atomic_save(OUT / "grading_driver_state.json", state)
    try:
        if not proof["selected_complete"]:
            status("grade_selected_1090")
            grade.atomic_save(OUT / "grading_scope.json", dict(state, working_scores=str(OUT / WORKING), internal_grader_progress_scope="Selected31798 only; seventeen excluded0095 valid rows retained. No full completion claim."))
            ResumeEngine(arguments("grade", workers, True, api_key_file, base_url)).execute()
        working_snapshot(sync=True)
        merge_selected()
        status("awaiting_manual_0095_recovery", selected_resolved_jobs=31798, working_rows=31815, canonical_rows=31827,
            canonical_null_rows=12, canonical_ungraded_rows=4, merge_receipt_sha256=sha(OUT / "merge_receipt.json"))
        return state
    except BaseException as exc:
        try:
            _, _, unresolved = working_snapshot(sync=True)
        except BaseException as capture_exc:
            unresolved = dict(sidecar_capture_error_type=type(capture_exc).__name__, inspect_all_original_logs=True)
        status("stopped_requires_inspection", error_type=type(exc).__name__, unresolved=unresolved,
            message="Preserve all working/canonical nulls and actual requests; no automatic retry or0095 judging.")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "recover", "run", "merge"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--extra-source", type=Path, action="append", default=[])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--base-url", default=v2.BASE_URL)
    args = parser.parse_args()
    require(args.workers > 0 and (not args.run or args.mode in ("recover", "run")), "Only separately authorized recover/run --run can send real requests")
    if args.mode == "prepare":
        result = prepare(args.protocol, args.extra_source)
    elif args.mode == "check" and not OUT.exists():
        result = check()
    else:
        require(OUT.is_dir(), "Prepare the independent view before any recovery or continuation")
        with (OUT / ".pending_resume.lock").open("a") as lock, (OUT / "resolved_working_scores.lock").open("a") as working_lock, (OUT / "judgments.lock").open("a") as canonical_lock:
            for held in (lock, working_lock, canonical_lock):
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == "check":
                result = check()
            elif args.mode == "recover":
                result = recover(args.run, args.api_key_file, args.base_url)
            elif args.mode == "merge":
                result = merge_selected()
            else:
                result = run(args.run, args.workers, args.api_key_file, args.base_url)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
