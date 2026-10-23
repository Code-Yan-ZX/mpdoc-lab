"""Continue first judging of 1090 cases while mmlb-0095 remains unresolved.

No question, answer, verdict, generation contract or frozen source is edited.
The canonical log retains its complete parent prefix, including twelve nulls.
The inherited grader sees a separate working log initially containing only
11878 resolved parent rows. This wrapper never analyzes results or declares
the full study complete. prepare/check are CPU-only; real judging needs --run.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat

from src.t029 import grade
from src.t029 import judge_transport_recovery as v1
from src.t029 import judge_recovery_v2 as v2

ROOT = grade.ROOT
GENERATION_ROOT = ROOT / "research/results/T029_r2"
PARENT = GENERATION_ROOT / "judging_recovery_v2"
OUT = GENERATION_ROOT / "judging_pending"
REGISTRATION = GENERATION_ROOT / "judge_pending_incident.json"
PROTOCOL = ROOT / "research/protocols/T029_pending_one_case_judging.md"
BLOCKED_CASE = "mmlb-0095"
KNOWN_FAILURES = (3410, 3411, 3783, 3784, 3787, 3789)
PARENT_FILES = ("incident.json", "supplement_freeze.json", "links_manifest.json", "transport_recovery_preflight.json",
                "diagnostic_state.json", "judgments.jsonl", "judge_requests.jsonl")
WORKING = "resolved_working_scores.jsonl"
now, require, sha = v1.now, v1.require, v1.sha
read_bytes, rows_from, write_bytes, journal = v1.read_bytes, v1.rows_from, v1.write_bytes, v1.journal


def selection(plan):
    ids = [case["sample_id"] for case in plan["cases"] if case["sample_id"] != BLOCKED_CASE]
    expected = {(case["sample_id"], int(rep), arm) for case in plan["cases"] for rep, arms in case["replica_arms"].items() for arm in arms}
    selected = {key for key in expected if key[0] != BLOCKED_CASE}
    require(len(ids) == 1090 and len(expected) == 31831 and len(selected) == 31798, "Frozen selected/full denominators differ")
    return ids, expected, selected


def arguments(mode="check", workers=4, watch=False, api_key_file=None, base_url=None):
    args = v1.arguments(OUT, mode, workers, watch, api_key_file, base_url)
    plan = json.loads((OUT / "plan.json").read_text())
    args.scores = OUT / WORKING
    args.sample_ids = selection(plan)[0]
    return args


def error_evidence(registration):
    spec = registration["known_new_response_error"]["raw_error_evidence"]
    path = Path(spec["raw_body_path"])
    require(spec["available"] is True and spec["complete"] is True and path.stat().st_size == spec["bytes"] == 339
            and sha(path) == spec["sha256"] and stat.S_IMODE(path.stat().st_mode) == 0o600, "Sealed private HTTP evidence differs")
    return dict(spec, file_mode="0600", copy_or_print_raw_body=False)


def inspected_parent():
    registration = json.loads(REGISTRATION.read_text())
    require(Path(registration["generation_root"]) == GENERATION_ROOT and Path(registration["sealed_parent"]) == PARENT, "Registered parent/generation root differs")
    score_spec, journal_spec = registration["parent_scores"], registration["parent_journal"]
    data, ledger = read_bytes(PARENT / "judgments.jsonl"), read_bytes(PARENT / "judge_requests.jsonl")
    require(hashlib.sha256(data).hexdigest() == score_spec["sha256"] and len(data) == score_spec["bytes"], "Registered parent score bytes changed")
    require(hashlib.sha256(ledger).hexdigest() == journal_spec["sha256"] and len(ledger) == journal_spec["bytes"], "Registered parent journal bytes changed")
    rows, raw_lines = rows_from(data), data.splitlines(keepends=True)
    starts, ends = journal(ledger)
    require(starts.keys() == ends.keys() == set(range(1, 3790)), "Registered 3789 requests must all be settled")
    require({rid for rid, end in ends.items() if not end.get("success")} == set(KNOWN_FAILURES), "Registered six failed attempts differ")
    valid = [(row, line) for row, line in zip(rows, raw_lines) if row.get("unresolved_judge") is False and type(row.get("score")) in (int, float) and row["score"] in (0, 1)]
    nulls = [(i + 1, row, line) for i, (row, line) in enumerate(zip(rows, raw_lines)) if row.get("unresolved_judge")]
    require(len(rows) == 11890 and len(valid) == 11878 and len(nulls) == 12 and len(valid) + len(nulls) == len(rows), "Registered score resolution counts differ")
    require(all(row["sample_id"] == BLOCKED_CASE and row["score"] is None for _, row, _ in nulls), "Only the twelve fixed 0095 null rows may remain pending")
    require(sum(row["sample_id"] == BLOCKED_CASE for row, _ in valid) == 17, "Existing seventeen valid 0095 rows differ")
    evidence = error_evidence(registration)
    require(ends[3789]["error_evidence"] == registration["known_new_response_error"]["raw_error_evidence"], "Captured diagnostic evidence binding differs")
    require(registration["diagnostic_requests_sent"] == [3789] and registration["diagnostic_requests_not_sent"] == [3790, 3791], "Unsent diagnostic proposals differ")
    return registration, data, ledger, valid, nulls, evidence


def prepare(extra_sources=()):
    require(not OUT.exists(), "Pending view already exists; no silent replacement")
    require(all(Path(path).is_file() for path in extra_sources), "All supplemental sources must exist before preparation")
    plan, ph, cases = grade.load_plan(v1.arguments(GENERATION_ROOT))
    ids, expected, selected = selection(plan)
    registration, scores, ledger, valid, nulls, evidence = inspected_parent()
    parent_supplement = json.loads((PARENT / "supplement_freeze.json").read_text())
    require(sha(PARENT / "supplement_freeze.json") == registration["parent_supplement_sha256"], "Previous supplemental freeze differs")
    for path, wanted in {**parent_supplement["sources"], **parent_supplement["sealed_parent_artifacts"]}.items():
        require(sha(path) == wanted, "Previous immutable source/artifact changed: " + path)
    blocked_keys = expected - selected
    existing_keys = {grade.result_key(row) for row in rows_from(scores)}
    valid_blocked = [dict(key=list(grade.result_key(row)), generation_fingerprint=row["generation_fingerprint"], line_sha256=hashlib.sha256(line).hexdigest()) for row, line in valid if row["sample_id"] == BLOCKED_CASE]
    pending = dict(version="T029_fixed_pending_case_v1", sample_id=BLOCKED_CASE, planned_jobs=33, existing_valid_jobs=17,
        existing_valid=valid_blocked, currently_null_jobs=12,
        null_rows=[dict(canonical_line=line_number, line_sha256=hashlib.sha256(raw).hexdigest(), key=list(grade.result_key(row)),
                        generation_fingerprint=row["generation_fingerprint"], original_score=row) for line_number, row, raw in nulls],
        ungraded_jobs=4, ungraded_keys=[list(key) for key in sorted(blocked_keys - existing_keys)], all_blocked_keys=[list(key) for key in sorted(blocked_keys)],
        all_33_excluded_from_this_grading_phase=True, final_benchmark_denominator=1091, no_forced_zero=True, no_API_for_this_case=True)
    require(len(blocked_keys) == 33 and len(pending["ungraded_keys"]) == 4, "Blocked case replica layout differs")
    OUT.mkdir()
    (OUT / "logs").mkdir()
    links = []
    for name in v1.LINKS:
        target = GENERATION_ROOT / name
        relative = os.path.relpath(target, OUT)
        (OUT / name).symlink_to(relative, target_is_directory=name in ("arms", "response_cache", "fact_tool_sources"))
        links.append(dict(name=name, relative_target=relative, absolute_target=str(target), policy="Read-only link directly to the real R2 generation root."))
    snapshots = {}
    for name in v1.OWNED_CACHE_SNAPSHOTS:
        raw = (GENERATION_ROOT / name).read_bytes()
        require(json.loads(raw)["plan_sha256"] == ph, "Private cache snapshot plan differs")
        write_bytes(OUT / name, raw)
        snapshots[name] = dict(original_path=str(GENERATION_ROOT / name), initial_sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), mutable_private_snapshot=True)
    grade.atomic_save(OUT / "links_manifest.json", dict(version="T029_judging_pending_links_v1", generation_root=str(GENERATION_ROOT), parent_output=str(PARENT),
        view_output=str(OUT), links=links, owned_snapshots=snapshots,
        own_outputs=["judgments.jsonl", WORKING, "judge_requests.jsonl", "grading_manifest.json", "grading_progress.json", "grading_driver_state.json",
                     "unresolved_working_scores.jsonl", "unresolved_working_state.json", "merge_receipt.json", "logs", *v1.OWNED_CACHE_SNAPSHOTS]))
    write_bytes(OUT / "judgments.jsonl", scores)
    working = b"".join(raw for _, raw in valid)
    write_bytes(OUT / WORKING, working)
    write_bytes(OUT / "judge_requests.jsonl", ledger)
    grade.atomic_save(OUT / "pending_case.json", pending)
    grade.atomic_save(OUT / "selected_cases.json", dict(sample_ids=ids, selected_case_count=1090, selected_jobs=31798, full_cases=1091, full_jobs=31831))
    incident = dict(version="T029_pending_one_case_execution_contract_v1", created_utc=now(), generation_root=str(GENERATION_ROOT), parent_output=str(PARENT),
        view_output=str(OUT), plan_sha256=ph, root_registration=dict(path=str(REGISTRATION), sha256=sha(REGISTRATION)),
        parent_scores=registration["parent_scores"], parent_journal=registration["parent_journal"], known_failed_request_ids=list(KNOWN_FAILURES),
        sealed_error_evidence=evidence, blocked_case=BLOCKED_CASE, blocked_jobs=33, selected_cases=1090, selected_jobs=31798,
        initial_working=dict(path=str(OUT / WORKING), rows=11878, bytes=len(working), sha256=hashlib.sha256(working).hexdigest()),
        expected_selected_completion=dict(selected_resolved=31798, working_resolved=31815, canonical_rows=31827, canonical_nulls=12,
                                           canonical_ungraded=4, final_analysis_allowed=False, study_complete=False),
        closed_diagnostic_proposals=dict(parent_view=str(PARENT), actually_sent=[3789], cancelled_without_call=[3790, 3791],
            next_ordinary_request_id=3790, interpretation="Unsent proposals were never physical requests. New ordinary requests reuse the next continuous IDs with non0095 labels; no 0095 recovery is authorized."),
        policy=dict(no_0095_API=True, sample_ids_fixed=True, no_analyze_or_statistics=True, no_full_completion_claim=True,
            timeout_seconds=600, sdk_max_retries=0, inherited_batch_semantics=True, stop_on_new_unresolved=True,
            preserve_parent_canonical_prefix_byte_for_byte=True, preserve_all_parent_valid_working_lines_byte_for_byte=True,
            stage_after_selected_completion="awaiting_manual_0095_recovery", initial_0095_valid_rows=17, initial_0095_null_rows=12, initial_0095_ungraded_rows=4),
        budget=dict(new_segment_physical_limit=31720, already_spent=3789, remaining_before_pending=27931,
                    parent_segment_spent=280, whole_experiment_limit=32000, no_limit_increase=True),
        error_artifact_directory=str(Path(plan["config"]["artifact_dir"]) / "judge_pending_http_errors"), additional_API_calls_at_prepare=0)
    grade.atomic_save(OUT / "incident.json", incident)
    sources = dict(parent_supplement["sources"])
    sources.update({str(Path(path).resolve()): sha(path) for path in (Path(__file__), PROTOCOL, REGISTRATION, *map(Path, extra_sources))})
    sealed = dict(parent_supplement["sealed_parent_artifacts"])
    sealed.update({str(PARENT / name): sha(PARENT / name) for name in PARENT_FILES})
    supplement = dict(version="T029_pending_one_case_supplement_freeze_v1", created_utc=now(), plan_sha256=ph,
        generation_root=str(GENERATION_ROOT), parent_output=str(PARENT), view_output=str(OUT), sources=sources, sealed_parent_artifacts=sealed,
        original_bindings={name: sha(GENERATION_ROOT / name) for name in ("plan.json", "freeze.json", "cohort.jsonl", "grading_freeze.json")},
        prior_supplement_sha256=sha(PARENT / "supplement_freeze.json"), incident_sha256=sha(OUT / "incident.json"), links_manifest_sha256=sha(OUT / "links_manifest.json"),
        pending_case_sha256=sha(OUT / "pending_case.json"), selected_cases_sha256=sha(OUT / "selected_cases.json"), sealed_error_evidence=evidence,
        sealed_mechanism_bindings={name: sha(GENERATION_ROOT / name) for name in v1.SEALED_MECHANISM},
        canonical_parent_prefix_sha256=hashlib.sha256(scores).hexdigest(), initial_working_prefix_sha256=hashlib.sha256(working).hexdigest(),
        initial_working_prefix_bytes=len(working), additional_API_calls_before_supplement_freeze=0,
        no_generation_contract_change=True, no_analysis_denominator_change=True)
    grade.atomic_save(OUT / "supplement_freeze.json", supplement)
    return check()


def working_snapshot():
    """Keep newly unresolved ordinary rows visible rather than discarding them."""
    data = read_bytes(OUT / WORKING)
    lines = data.splitlines(keepends=True)
    rows = rows_from(data)
    unresolved = [(row, raw) for row, raw in zip(rows, lines) if row.get("unresolved_judge") or type(row.get("score")) not in (int, float) or row.get("score") not in (0, 1)]
    write_bytes(OUT / "unresolved_working_scores.jsonl", b"".join(raw for _, raw in unresolved))
    starts, ends = journal(read_bytes(OUT / "judge_requests.jsonl"))
    state = dict(created_utc=now(), unresolved_keys=[list(grade.result_key(row)) for row, _ in unresolved],
        unresolved_score_rows=len(unresolved), physical_in_flight=sorted(starts.keys() - ends.keys()),
        newly_failed_request_ids=[rid for rid, row in ends.items() if rid > 3789 and not row.get("success")],
        known_parent_failed_request_ids=list(KNOWN_FAILURES), source_working_sha256=hashlib.sha256(data).hexdigest(),
        no_forced_zero=True, no_automatic_retry=True)
    grade.atomic_save(OUT / "unresolved_working_state.json", state)
    return data, rows, state


def check():
    incident, supplement = (json.loads((OUT / name).read_text()) for name in ("incident.json", "supplement_freeze.json"))
    require(Path(incident["generation_root"]) == GENERATION_ROOT and Path(incident["parent_output"]) == PARENT and Path(incident["view_output"]) == OUT, "Pending sibling view identity differs")
    for name, wanted in {**supplement["sources"], **supplement["sealed_parent_artifacts"]}.items():
        require(sha(name) == wanted, "Sealed source or previous output changed: " + name)
    for name, wanted in supplement["original_bindings"].items():
        require(sha(GENERATION_ROOT / name) == sha(OUT / name) == wanted, "Original generation/grading binding differs")
    for name, field in (("incident.json", "incident_sha256"), ("links_manifest.json", "links_manifest_sha256"), ("pending_case.json", "pending_case_sha256"), ("selected_cases.json", "selected_cases_sha256")):
        require(sha(OUT / name) == supplement[field], "Pending scope contract differs: " + name)
    require(supplement["additional_API_calls_before_supplement_freeze"] == 0, "Pending supplement must precede its new API calls")
    registration = json.loads(REGISTRATION.read_text())
    require(error_evidence(registration) == supplement["sealed_error_evidence"], "Prior private diagnostic evidence changed")
    for name, wanted in supplement["sealed_mechanism_bindings"].items():
        require(sha(GENERATION_ROOT / name) == sha(OUT / name) == wanted, "Sealed facts changed")
    links = json.loads((OUT / "links_manifest.json").read_text())
    for link in links["links"]:
        path = OUT / link["name"]
        require(path.is_symlink() and os.readlink(path) == link["relative_target"] and path.resolve() == (GENERATION_ROOT / link["name"]).resolve(), "Generation read-only link differs")
    for name in links["own_outputs"]:
        require(not (OUT / name).is_symlink() and (OUT / name).resolve().is_relative_to(OUT), "Owned pending output escapes the view")
    require(not any((OUT / name).exists() for name in ("metrics.json", "independent_statistics.json", "final_audit.json", "per_case_contributions.csv")), "This pending phase must not create scientific statistics or a full final audit")
    parent_scores, parent_ledger = read_bytes(PARENT / "judgments.jsonl"), read_bytes(PARENT / "judge_requests.jsonl")
    canonical, active_ledger = read_bytes(OUT / "judgments.jsonl"), read_bytes(OUT / "judge_requests.jsonl")
    require(canonical.startswith(parent_scores) and active_ledger.startswith(parent_ledger), "Complete canonical/physical parent prefixes must remain byte-identical")
    data, rows, state = working_snapshot()
    require(hashlib.sha256(data[:supplement["initial_working_prefix_bytes"]]).hexdigest() == supplement["initial_working_prefix_sha256"], "Initial 11878 working verdict bytes changed")
    require(not state["unresolved_keys"] and not state["physical_in_flight"] and not state["newly_failed_request_ids"], "New ordinary judging is unresolved; inspect sidecars, no automatic retry")
    engine = grade.Engine(arguments())
    ids, expected, selected = selection(engine.plan)
    require(engine.selected() == selected and len(engine.args.sample_ids) == 1090 and BLOCKED_CASE not in engine.args.sample_ids, "Inherited grader selection differs")
    starts, ends = journal(active_ledger)
    require(starts.keys() == ends.keys() == set(range(1, max(starts) + 1)) and len(starts) <= 31720, "Continuous physical ledger/budget differs")
    for rid, start in starts.items():
        if rid > 3789:
            parts = start["label"].split(":")
            require(len(parts) == 4 and parts[:2] == ["T029", engine.ph] and parts[2] in ids, "A new request was not ordinary selected-case grading")
    initial = {grade.result_key(row) for row in rows_from(parent_scores)}
    canonical_rows = rows_from(canonical)
    canonical_keys = [grade.result_key(row) for row in canonical_rows]
    require(len(set(canonical_keys)) == len(canonical_keys) and set(canonical_keys) <= expected, "Canonical keys duplicate or leave frozen plan")
    require(all(key[0] != BLOCKED_CASE for key in set(engine.scores) - initial), "New 0095 working verdicts are forbidden in this phase")
    selected_scored = selected & engine.scores.keys()
    proof = dict(version="T029_pending_one_case_preflight_v1", created_utc=now(), passed=True, plan_sha256=engine.ph,
        supplement_freeze_sha256=sha(OUT / "supplement_freeze.json"), incident_sha256=sha(OUT / "incident.json"), source_sha256=sha(__file__),
        selected_cases=1090, selected_expected_jobs=31798, selected_resolved_jobs=len(selected_scored), working_rows=len(rows),
        canonical_rows=len(canonical_rows), canonical_null_rows=sum(bool(row.get("unresolved_judge")) for row in canonical_rows),
        fixed_pending_case_jobs=33, fixed_pending_case_valid=17, fixed_pending_case_null=12, fixed_pending_case_ungraded=4,
        selected_complete=selected <= engine.scores.keys(), study_complete=False, analysis_allowed=False,
        physical_requests=len(starts), known_failed_parent_requests=6, original_parent_files_preserved=True,
        frozen_engine_check=engine.execute(), API_client_constructed=False, additional_API_calls_by_check=0)
    grade.atomic_save(OUT / "pending_preflight.json", proof)
    return proof


class ScopedJournal(v2.ErrorCapturingJournal):
    """Reject 0095 or noncanonical labels before reserving any physical call."""
    def __init__(self, path, limit, artifact_directory, selected_ids, plan_sha256):
        super().__init__(path, limit, artifact_directory)
        self.selected_ids, self.plan_sha256 = set(selected_ids), plan_sha256

    def request(self, client, label, kwargs):
        parts = label.split(":")
        require(len(parts) == 4 and parts[:2] == ["T029", self.plan_sha256]
                and parts[2] != BLOCKED_CASE and parts[2] in self.selected_ids, "0095/nonselected/nonordinary API request forbidden before allocation")
        return super().request(client, label, kwargs)


class PendingEngine(v2.CapturingEngine):
    """Explicit new-directory initialization; inherited scientific methods intact."""
    def __init__(self, args):
        require(args.plan.parent == OUT and args.scores == OUT / WORKING and args.judge_requests == OUT / "judge_requests.jsonl", "Pending engine may own only its private grading outputs")
        # Skip only the frozen v2 initializer's old-OUT guard. Initialize the
        # same original engine, then install its scope/evidence journal adapter.
        grade.Engine.__init__(self, args)
        ids, expected, selected = selection(self.plan)
        require(args.sample_ids == ids and self.selected() == selected, "Fixed non0095 selection changed")
        incident = json.loads((OUT / "incident.json").read_text())
        self.journal = ScopedJournal(args.judge_requests, self.plan["config"]["new_judge_limit"],
                                     incident["error_artifact_directory"], ids, self.ph)
        import openai
        import httpx
        v2.quiet_HTTP_library_logs()


def merge_selected():
    """Append only new valid keys; the twelve original nulls remain untouched."""
    proof = check()
    require(proof["selected_complete"] and proof["selected_resolved_jobs"] == 31798 and proof["working_rows"] == 31815, "Finish all selected jobs before canonical append")
    parent = read_bytes(PARENT / "judgments.jsonl")
    initial_keys = {grade.result_key(row) for row in rows_from(parent)}
    working = read_bytes(OUT / WORKING).splitlines(keepends=True)
    extra = [raw for raw in working if grade.result_key(json.loads(raw)) not in initial_keys]
    require(len(extra) == 19937, "Canonical append must contain exactly the new selected rows")
    desired = parent + b"".join(extra)
    current = read_bytes(OUT / "judgments.jsonl")
    require(current == parent or current == desired, "Canonical log has an unexpected derived tail")
    if current != desired:
        write_bytes(OUT / "judgments.jsonl", desired)
    rows = rows_from(desired)
    require(len(rows) == 31827 and sum(bool(row.get("unresolved_judge")) for row in rows) == 12, "Pending canonical denominator differs")
    receipt = dict(created_utc=now(), stage="awaiting_manual_0095_recovery", plan_sha256=proof["plan_sha256"],
        selected_expected_jobs=31798, selected_resolved_jobs=31798, working_resolved_rows=31815, canonical_rows=31827,
        canonical_pending_null_rows=12, canonical_ungraded_rows=4, original_parent_prefix_preserved=True,
        original_0095_valid_rows_preserved=17, original_0095_null_rows_preserved=12, no_0095_new_verdicts=True,
        canonical_sha256=hashlib.sha256(desired).hexdigest(), working_sha256=sha(OUT / WORKING), ledger_sha256=sha(OUT / "judge_requests.jsonl"),
        supplement_freeze_sha256=proof["supplement_freeze_sha256"], study_complete=False, analysis_allowed=False, no_API_calls_by_merge=True)
    grade.atomic_save(OUT / "merge_receipt.json", receipt)
    grade.atomic_save(OUT / "grading_progress.json", dict(receipt, expected_full_jobs=31831, final_benchmark_cases=1091,
        state="awaiting_manual_0095_recovery", interpretation="The inherited grader's selected-subset completion is not full-benchmark completion."))
    return receipt


def run(enabled, workers, api_key_file, base_url):
    proof = check()
    if not enabled:
        return dict(**proof, run_enabled=False)
    require(base_url == v2.BASE_URL, "Retain original API endpoint")
    state = dict(pid=os.getpid(), started_utc=now(), plan_sha256=proof["plan_sha256"], supplement_freeze_sha256=proof["supplement_freeze_sha256"],
        selected_case_count=1090, selected_expected_jobs=31798, full_case_count=1091, full_expected_jobs=31831,
        no_0095_API=True, no_automatic_retry=True, study_complete=False, analysis_allowed=False)
    def status(stage, **extra):
        state.update(stage=stage, updated_utc=now(), **extra)
        grade.atomic_save(OUT / "grading_driver_state.json", state)
    try:
        if not proof["selected_complete"]:
            status("grade_selected_1090")
            grade.atomic_save(OUT / "grading_scope.json", dict(state, working_scores=str(OUT / WORKING),
                internal_grader_progress_scope="Selected31798 only; scored includes the seventeen preserved excluded-case valid rows. No full completion interpretation is permitted."))
            PendingEngine(arguments("grade", workers, True, api_key_file, base_url)).execute()
        receipt = merge_selected()
        status("awaiting_manual_0095_recovery", selected_resolved_jobs=31798, working_rows=31815, canonical_rows=31827,
               canonical_null_rows=12, canonical_ungraded_rows=4, merge_receipt_sha256=sha(OUT / "merge_receipt.json"))
        return state
    except BaseException as exc:
        try:
            _, _, unresolved = working_snapshot()
        except BaseException as capture_exc:
            unresolved = dict(sidecar_capture_error_type=type(capture_exc).__name__, inspect_complete_raw_logs=True)
        status("stopped_requires_inspection", error_type=type(exc).__name__, unresolved=unresolved,
               message="Inspect preserved working/canonical logs and evidence; no automatic retry or 0095 request.")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "run", "merge"))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--extra-source", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--base-url", default=v2.BASE_URL)
    args = parser.parse_args()
    require(args.workers > 0 and (not args.run or args.mode == "run"), "Only run --run enables real selected-case judging")
    if args.mode == "prepare":
        result = prepare(args.extra_source)
    else:
        with (OUT / ".pending.lock").open("a") as lock, (OUT / "resolved_working_scores.lock").open("a") as working_lock, (OUT / "judgments.lock").open("a") as canonical_lock:
            for held in (lock, working_lock, canonical_lock):
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == "check":
                result = check()
            elif args.mode == "merge":
                result = merge_selected()
            else:
                result = run(args.run, args.workers, args.api_key_file, args.base_url)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
