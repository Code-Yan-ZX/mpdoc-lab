"""Explicit single transport recovery for two inspected T029_r2 judge timeouts.

prepare/check never construct an API client. recover/continue require --run.
The frozen grader/evaluator and all original generation/scoring files stay
unchanged. A separately frozen, linked output view owns its two judging logs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import uuid

from src.t029 import grade

ROOT = grade.ROOT
PARENT = ROOT / "research/results/T029_r2"
FAILED_IDS = (3410, 3411)
NEW_IDS = (3415, 3416)
TRANSPORT_TIMEOUT_SECONDS = 600
BASE_URL = "https://llm-api.net/v1"
SEALED_MECHANISM = ("mechanism_selection.json", "mechanism_fact_audit.json", "root_fact_replay_receipt.json",
                    "mechanism_review.json", "fact_reviews.jsonl")
OWNED_CACHE_SNAPSHOTS = ("wire_audit_cache_index.json", "wire_audit_cache_progress.json")
LINKS = (
    "plan.json", "cohort.jsonl", "freeze.json", "grading_freeze.json", "arms",
    "physical_requests.jsonl", "physical_budget.json", "response_cache",
    "baseline_snapshot.json", "carryover.json", "interrupted_parent_asset_manifest.json",
    "preflight_runner_audit.json", "smoke_wire_audit.json", "smoke_actual_audit.json",
    "full_factor_smoke_preflight.json", "grading_preflight.json", "recovery_budget_proof.json",
    "cache_watch_state.json",
    "generation_complete.json", "generation_complete_gpu1.json", "generation_complete_gpu2.json",
    "generation_abort.json", "runtime_completion.json", "runtime_completion_gpu1.json",
    "runtime_completion_gpu2.json", "server_gpu1.json", "server_gpu2.json",
    "server_sessions_gpu1.jsonl", "server_sessions_gpu2.jsonl",
    "mechanism_review_spec.json", "mechanism_selection.json", "mechanism_packet_manifest.json",
    "mechanism_review.json", "fact_reviews.jsonl", "fact_tool_sources", "mechanism_fact_audit.json", "root_fact_replay_receipt.json",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            value.update(chunk)
    return value.hexdigest()


def read_bytes(path):
    with Path(path).open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        data = handle.read()
    require(not data or data.endswith(b"\n"), "Incomplete locked JSONL: " + str(path))
    return data


def rows_from(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def write_bytes(path, data):
    path = Path(path)
    require(not path.is_symlink(), "Refuse to replace a linked original: " + str(path))
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def journal(data):
    starts, ends, labels = {}, {}, set()
    for row in rows_from(data):
        rid = row["request_id"]
        require(type(rid) is int, "Judge request ID must be an integer")
        if row["event"] == "request_start":
            require(rid not in starts and row["label"] not in labels, "Duplicate physical judge identity")
            starts[rid] = row
            labels.add(row["label"])
        elif row["event"] == "request_end":
            require(rid not in ends, "Duplicate physical judge completion")
            ends[rid] = row
        else:
            raise ValueError("Unknown judge journal event")
    require(ends.keys() <= starts.keys(), "Orphan judge completion")
    for rid, end in ends.items():
        require(end["label"] == starts[rid]["label"], "Judge start/end label mismatch")
    return starts, ends


def arguments(view, mode="check", workers=4, watch=False, api_key_file=None, base_url=None):
    words = [mode, "--plan", str(view / "plan.json"), "--scores", str(view / "judgments.jsonl"),
             "--judge-requests", str(view / "judge_requests.jsonl"), "--workers", str(workers)]
    if watch:
        words.append("--watch")
    if api_key_file:
        words.extend(["--api-key-file", str(api_key_file)])
    if base_url:
        words.extend(["--base-url", base_url])
    return grade.parser().parse_args(words)


def origin(parent):
    scores_data, ledger_data = read_bytes(parent / "judgments.jsonl"), read_bytes(parent / "judge_requests.jsonl")
    score_lines = scores_data.splitlines(keepends=True)
    require(all(line.strip() for line in score_lines), "Unexpected blank original score line")
    scores = rows_from(scores_data)
    starts, ends = journal(ledger_data)
    require(len(starts) == len(ends) == 3414 and starts.keys() == ends.keys(), "Original 3414 requests must all be settled")
    require(set(starts) == set(range(1, 3415)), "Original request IDs are not the complete expected prefix")
    require({rid for rid, end in ends.items() if not end.get("success")} == set(FAILED_IDS), "Unexpected original transport failure set")
    unresolved = [(i + 1, row) for i, row in enumerate(scores) if row.get("unresolved_judge")]
    require(len(scores) == 10817 and len(unresolved) == 11, "Inspected original score counts changed")
    require(all(row["score"] is None and row["sample_id"] == "mmlb-0719" and row["execution_status"] == "success" for _, row in unresolved), "Unresolved set changed")
    require(all(row["score"] in (0, 1) and row["unresolved_judge"] is False for row in scores if not row.get("unresolved_judge")), "Invalid original resolved score")
    failure_records = []
    for failed_id, new_id in zip(FAILED_IDS, NEW_IDS):
        start, end = starts[failed_id], ends[failed_id]
        require(end.get("error_type") == "APITimeoutError" and end.get("status_code") is None and not end.get("response"), "Failure is not the inspected no-response timeout")
        payload = start["payload"]
        require(start["sdk_max_retries"] == 0 and start["payload_sha256"] == grade.digest(payload), "Original payload identity/retry policy changed")
        require(payload["model"] == "gpt-6-luna" and payload["temperature"] == 0 and payload["max_tokens"] == 512, "Original judge parameters changed")
        matching = [(line, row) for line, row in unresolved if row["judgment_source"]["label"] == start["label"]]
        require(len(matching) == (5 if failed_id == 3410 else 6), "Inspected alias group changed")
        failure_records.append(dict(failed_request_id=failed_id, recovery_request_id=new_id,
            original_label=start["label"], recovery_label=start["label"] + ":manual_transport_recovery:1",
            payload=payload, payload_sha256=start["payload_sha256"], original_start=start, original_end=end,
            affected_scores=[dict(line=line, line_sha256=hashlib.sha256(score_lines[line - 1]).hexdigest(),
                                 key=list(grade.result_key(row)), generation_fingerprint=row["generation_fingerprint"],
                                 original_score=row) for line, row in matching]))
    require(sum(len(record["affected_scores"]) for record in failure_records) == 11, "Timeout/score mapping is incomplete")
    return scores_data, ledger_data, failure_records


def prepare(parent, view, extra_sources=()):
    require(parent == PARENT.resolve() and view == parent / "judging_recovery", "Only the inspected R2 judging recovery view is supported")
    require(not view.exists(), "Recovery view already exists; use check, never silently prepare again")
    args = arguments(parent)
    plan, ph, _ = grade.load_plan(args)
    scores_data, ledger_data, failures = origin(parent)
    require(all(Path(path).is_file() for path in extra_sources), "All additional CPU sources must exist before prepare")
    require(all((parent / name).is_file() for name in SEALED_MECHANISM + OWNED_CACHE_SNAPSHOTS), "Required sealed facts/cache snapshots are absent")
    view.mkdir()
    (view / "logs").mkdir()
    links = []
    for name in LINKS:
        target = parent / name
        relative = os.path.relpath(target, view)
        (view / name).symlink_to(relative, target_is_directory=name in ("arms", "response_cache", "fact_tool_sources"))
        links.append(dict(name=name, relative_target=relative, absolute_target=str(target),
                          exists_at_prepare=target.exists(), policy="Read-only original-generation/input/diagnostic link; grading owns separate output files."))
    owned_snapshots = {}
    for name in OWNED_CACHE_SNAPSHOTS:
        data = (parent / name).read_bytes()
        require(json.loads(data)["plan_sha256"] == ph, "Original cache snapshot plan differs")
        write_bytes(view / name, data)
        owned_snapshots[name] = dict(original_path=str(parent / name), initial_sha256=hashlib.sha256(data).hexdigest(),
            initial_bytes=len(data), policy="Independent mutable cache snapshot; final decoder may atomically update the view copy without changing the original.")
    grade.atomic_save(view / "links_manifest.json", dict(version="T029_judging_recovery_links_v1", parent_output=str(parent),
        view_output=str(view), links=links, owned_snapshots=owned_snapshots,
        own_outputs=["judgments.jsonl", "judge_requests.jsonl", "grading_manifest.json",
        "grading_progress.json", "grading_driver_state.json", "metrics.json", "independent_statistics.json", "final_audit.json", "logs", *OWNED_CACHE_SNAPSHOTS]))
    write_bytes(view / "judgments.jsonl", scores_data)
    write_bytes(view / "judge_requests.jsonl", ledger_data)
    incident = dict(version="T029_inspected_judge_transport_incident_v1", created_utc=now(), parent_output=str(parent), view_output=str(view),
        plan_sha256=ph, original_freeze_sha256=sha(parent / "freeze.json"), original_grading_freeze_sha256=sha(parent / "grading_freeze.json"),
        original_scores=dict(path=str(parent / "judgments.jsonl"), sha256=hashlib.sha256(scores_data).hexdigest(), bytes=len(scores_data),
                             rows=10817, resolved_rows=10806, unresolved_rows=11),
        original_journal=dict(path=str(parent / "judge_requests.jsonl"), sha256=hashlib.sha256(ledger_data).hexdigest(), bytes=len(ledger_data),
                              starts=3414, ends=3414, events=len(rows_from(ledger_data)), failed_request_ids=list(FAILED_IDS)),
        recovery_requests=failures, original_evaluator_sha256=grade.EVALUATOR_SHA256, judge=grade.JUDGE,
        policy=dict(manually_inspected=True, allowed_recoveries_per_failed_request=1, sdk_max_retries=0,
                    original_transport_timeout_seconds=120, transport_timeout_seconds=TRANSPORT_TIMEOUT_SECONDS,
                    transport_timeout_change_scope="Both explicitly permitted recovery requests and subsequent judge transport waits only; no generation timeout/budget or judge payload changes.",
                    preserve_all_original_files=True, preserve_resolved_score_lines_byte_for_byte=True, replace_only_11_nulls_in_view=True,
                    stop_on_any_transport_or_invalid_response=True, no_automatic_retry=True, no_generation_rerun=True,
                    valid_response_selection="Accept the first valid new verdict regardless of its binary outcome; never request another verdict."),
        budget=dict(new_segment_physical_limit=plan["config"]["new_judge_limit"], original_requests_already_spent=3414,
                    recovery_requests_at_most=2, preincident_full_segment_bound=30770, full_segment_bound_with_two_recoveries=30772,
                    parent_segment_spent=280, total_physical_limit=32000, whole_experiment_bound=31052),
        additional_API_calls_at_prepare=0)
    grade.atomic_save(view / "incident.json", incident)
    original_bindings = {name: sha(parent / name) for name in ("plan.json", "freeze.json", "cohort.jsonl", "grading_freeze.json")}
    supplement = dict(version="T029_manual_transport_recovery_supplement_freeze_v1", created_utc=now(), plan_sha256=ph,
        original_bindings=original_bindings, original_generation_and_grading_freezes_unchanged=True,
        incident_sha256=sha(view / "incident.json"), links_manifest_sha256=sha(view / "links_manifest.json"),
        original_scores_sha256=incident["original_scores"]["sha256"], original_journal_sha256=incident["original_journal"]["sha256"],
        sources={str(path.resolve()): sha(path) for path in (Path(__file__), *map(Path, extra_sources))},
        sealed_mechanism_bindings={name: sha(parent / name) for name in SEALED_MECHANISM},
        transport=dict(original_timeout_seconds=120, timeout_seconds=TRANSPORT_TIMEOUT_SECONDS, sdk_max_retries=0, base_url=BASE_URL,
                       base_engine_source=str(Path(grade.__file__).resolve()), base_engine_sha256=sha(grade.__file__),
                       explicit_override="TransportEngine.execute copies the frozen engine loop and reuses all core grading methods; only client waiting time and disclosed manifest metadata differ."),
        additional_API_calls_before_supplement_freeze=0,
        expected_recovery_request_ids=list(NEW_IDS), expected_original_failed_request_ids=list(FAILED_IDS))
    grade.atomic_save(view / "supplement_freeze.json", supplement)
    require(sha(parent / "judgments.jsonl") == incident["original_scores"]["sha256"]
            and sha(parent / "judge_requests.jsonl") == incident["original_journal"]["sha256"], "Original judge files changed during prepare")
    return check(view)


def check(view):
    incident = json.loads((view / "incident.json").read_text())
    supplement = json.loads((view / "supplement_freeze.json").read_text())
    parent = Path(incident["parent_output"])
    require(view == Path(incident["view_output"]) == parent / "judging_recovery", "Recovery output identity mismatch")
    require(sha(view / "incident.json") == supplement["incident_sha256"]
            and sha(view / "links_manifest.json") == supplement["links_manifest_sha256"], "Recovery incident/link freeze differs")
    require(supplement["additional_API_calls_before_supplement_freeze"] == 0, "Supplement must precede new API calls")
    for name, expected in supplement["sources"].items():
        require(sha(name) == expected, "Recovery helper source changed: " + name)
    require(supplement["transport"]["timeout_seconds"] == TRANSPORT_TIMEOUT_SECONDS == incident["policy"]["transport_timeout_seconds"], "Transport waiting-time supplement differs")
    require(sha(supplement["transport"]["base_engine_source"]) == supplement["transport"]["base_engine_sha256"], "Frozen base engine changed")
    for name, expected in supplement["sealed_mechanism_bindings"].items():
        require(sha(parent / name) == sha(view / name) == expected, "Sealed mechanism evidence changed: " + name)
    for name, expected in supplement["original_bindings"].items():
        require(sha(parent / name) == expected and sha(view / name) == expected, "Original frozen binding changed: " + name)
    for field in ("original_scores", "original_journal"):
        spec = incident[field]
        require(sha(spec["path"]) == spec["sha256"] and Path(spec["path"]).stat().st_size == spec["bytes"], "Original journal/score bytes changed: " + field)
    links = json.loads((view / "links_manifest.json").read_text())
    for link in links["links"]:
        require((view / link["name"]).is_symlink() and os.readlink(view / link["name"]) == link["relative_target"], "Declared relative symlink differs: " + link["name"])
    for name in links["own_outputs"]:
        require(not (view / name).is_symlink() and (view / name).resolve().is_relative_to(view), "Owned grading output escapes to an original: " + name)
    require(set(links["owned_snapshots"]) == set(OWNED_CACHE_SNAPSHOTS), "Independent cache ownership manifest differs")
    for name in OWNED_CACHE_SNAPSHOTS:
        require((view / name).is_file() and not (view / name).is_symlink()
                and json.loads((view / name).read_text())["plan_sha256"] == incident["plan_sha256"], "Independent cache snapshot is linked/misbound: " + name)
    require(not (view / "judgments.jsonl").is_symlink() and not (view / "judge_requests.jsonl").is_symlink(), "Judge outputs cannot link to originals")
    original_scores = read_bytes(parent / "judgments.jsonl")
    original_ledger = read_bytes(parent / "judge_requests.jsonl")
    active_ledger = read_bytes(view / "judge_requests.jsonl")
    require(active_ledger[:len(original_ledger)] == original_ledger, "Active ledger lost original byte prefix")
    starts, ends = journal(active_ledger)
    require(starts.keys() == ends.keys(), "Judge request lacks a response/end record; inspect, never retry")
    require(set(starts) == set(range(1, max(starts) + 1)) and len(starts) <= 31720, "Continued judge IDs/budget differ")
    resolved = (view / "transport_recovery_complete.json").exists()
    expected_changed = {score["line"]: (failure, score) for failure in incident["recovery_requests"] for score in failure["affected_scores"]}
    active_lines, original_lines = read_bytes(view / "judgments.jsonl").splitlines(keepends=True), original_scores.splitlines(keepends=True)
    require(len(active_lines) >= len(original_lines), "Derived score prefix is incomplete")
    if resolved:
        completion = json.loads((view / "transport_recovery_complete.json").read_text())
        require(completion["completed"] is True and completion["incident_sha256"] == sha(view / "incident.json")
                and completion["supplement_freeze_sha256"] == sha(view / "supplement_freeze.json")
                and completion["recovery_request_ids"] == list(NEW_IDS) and completion["resolved_logical_scores"] == 11,
                "Recovery completion marker differs")
        require(hashlib.sha256(b"".join(active_lines[:len(original_lines)])).hexdigest() == completion["initial_resolved_view_sha256"],
                "Original resolved view prefix changed after recovery")
    for line, original_line in enumerate(original_lines, 1):
        if not resolved or line not in expected_changed:
            require(active_lines[line - 1] == original_line, "Unchanged original score line was modified: " + str(line))
        else:
            failure, score = expected_changed[line]
            row = json.loads(active_lines[line - 1])
            require(list(grade.result_key(row)) == score["key"] and row["generation_fingerprint"] == score["generation_fingerprint"], "Resolved overlay generation identity changed")
            require(row["unresolved_judge"] is False and row["score"] in (0, 1) and row["judgment_source"]["kind"] == "new_judge"
                    and row["judgment_source"]["label"] == failure["recovery_label"], "Resolved overlay source changed")
            require(row["transport_recovery"]["original_score_line"] == line
                    and row["transport_recovery"]["original_score_line_sha256"] == score["line_sha256"]
                    and row["transport_recovery"]["failed_request_id"] == failure["failed_request_id"]
                    and row["transport_recovery"]["recovery_request_id"] == failure["recovery_request_id"]
                    and row["transport_recovery"]["incident_sha256"] == sha(view / "incident.json"), "Resolved overlay original-null lineage differs")
    for failure in incident["recovery_requests"]:
        rid = failure["recovery_request_id"]
        if rid in starts:
            start, end = starts[rid], ends[rid]
            require(start["label"] == failure["recovery_label"] and start["payload"] == failure["payload"]
                    and start["payload_sha256"] == failure["payload_sha256"] and start["sdk_max_retries"] == 0, "Recovery actual payload/label differs")
            require(end.get("success") is True, "Recovery itself failed; inspect, no further retry")
        elif resolved:
            raise ValueError("Resolved overlay is missing its recovery request")
    if not resolved:
        require(set(starts) - set(range(1, 3415)) <= set(NEW_IDS), "Continuation started before explicit recovery resolved")
    engine = grade.Engine(arguments(view))
    binding = engine.execute()
    proof = dict(version="T029_judge_transport_recovery_preflight_v1", created_utc=now(), passed=True,
        plan_sha256=incident["plan_sha256"], original_freeze_sha256=incident["original_freeze_sha256"],
        original_grading_freeze_sha256=incident["original_grading_freeze_sha256"], supplement_freeze_sha256=sha(view / "supplement_freeze.json"),
        incident_sha256=sha(view / "incident.json"), links_manifest_sha256=sha(view / "links_manifest.json"), source_sha256=sha(__file__),
        original_score_bytes_preserved=True, original_journal_bytes_preserved=True,
        active_journal_original_byte_prefix=True, unchanged_resolved_score_rows=10806, replaced_null_rows=11 if resolved else 0,
        physical_requests=len(starts), recovery_physical_requests=sum(rid in starts for rid in NEW_IDS),
        recovery_complete=resolved, unresolved_active_scores=sum(bool(row.get("unresolved_judge")) for row in engine.scores.values()),
        frozen_engine_check=binding, additional_API_calls_by_check=0, API_client_constructed=False)
    grade.atomic_save(view / "transport_recovery_preflight.json", proof)
    return proof


def recovery_rows(view, incident, starts, ends):
    from evaluation.evaluate_responses import normalize_pages, process_item
    args = arguments(view)
    plan, ph, cases = grade.load_plan(args)
    results = grade.indexed_results(args, cases, ph)
    exact, by_question = {}, defaultdict(list)
    for case in cases.values():
        private = grade.analysis_case(case)["input"]
        exact[private["doc_id"], private["question"], normalize_pages(private["evidence_pages"])] = private
        by_question[private["doc_id"], private["question"]].append(private)
    replacements = {}
    incident_sha = sha(view / "incident.json")
    for failure in incident["recovery_requests"]:
        rid = failure["recovery_request_id"]
        wrapper = grade.ReplayWrapper(starts[rid], ends[rid])
        original = failure["affected_scores"][0]["original_score"]
        sid, prediction = original["sample_id"], original["predicted_answer"]
        raw = process_item(dict(input=grade.analysis_case(cases[sid])["input"], final_answer=prediction, processed_response=prediction),
                           wrapper, grade.JUDGE["model"], exact, by_question, 512, 0., True)
        shared = dict(incident_sha256=incident_sha, failed_request_id=failure["failed_request_id"], recovery_request_id=rid,
                      original_label=failure["original_label"], payload_sha256=failure["payload_sha256"], manual_single_attempt=True)
        for affected in failure["affected_scores"]:
            row = dict(affected["original_score"])
            row.update(raw_result=raw, raw_judge_score=raw.get("score") if raw else None, score=raw.get("score") if raw else None,
                       unresolved_judge=False, judge_truncated=wrapper.truncated, utc=now(), automatic_retry=False,
                       judgment_source=dict(kind="new_judge", label=failure["recovery_label"], path=str(view / "judge_requests.jsonl"), transport_recovery=shared),
                       transport_recovery=dict(**shared, original_score_line=affected["line"], original_score_line_sha256=affected["line_sha256"]))
            require(grade.valid_raw(row, grade.analysis_case(cases[sid]), prediction), "Recovery response is invalid/truncated; inspect, never request another")
            grade.validate_score(row, cases, results, ph)
            replacements[affected["line"]] = row
    return replacements


def recover(view, run, api_key_file, base_url):
    proof = check(view)
    if not run or proof["recovery_complete"]:
        return dict(**proof, run_enabled=run, additional_API_calls_this_invocation=0)
    incident = json.loads((view / "incident.json").read_text())
    require(base_url == BASE_URL, "Transport recovery must retain the original API endpoint")
    ledger = grade.BudgetJournal(view / "judge_requests.jsonl", 31720)
    import httpx
    from openai import OpenAI
    client = None
    sent = 0
    try:
        for failure in incident["recovery_requests"]:
            rid = failure["recovery_request_id"]
            if rid not in ledger.starts:
                require(ledger.count + 1 == rid, "Unexpected recovery request allocation; stop before HTTP")
                if client is None:
                    client = OpenAI(api_key=api_key_file.read_text().strip(), base_url=base_url, max_retries=0, timeout=TRANSPORT_TIMEOUT_SECONDS,
                                    http_client=httpx.Client(trust_env=False, follow_redirects=False))
                ledger.request(client, failure["recovery_label"], failure["payload"])
                sent += 1
            require(rid in ledger.ends and ledger.ends[rid].get("success") is True, "Recovery has unknown/failed response; no further retry")
            # Validate the first reply before allowing the second physical call.
            partial_incident = dict(incident, recovery_requests=[failure])
            recovery_rows(view, partial_incident, ledger.starts, ledger.ends)
        replacements = recovery_rows(view, incident, ledger.starts, ledger.ends)
        require(len(replacements) == 11, "Recovery overlay is not exactly the original 11 null rows")
        original = read_bytes(Path(incident["original_scores"]["path"])).splitlines(keepends=True)
        write_bytes(view / "judgments.jsonl", b"".join(json_bytes(replacements[line]) if line in replacements else data
                                                     for line, data in enumerate(original, 1)))
        grade.atomic_save(view / "transport_recovery_complete.json", dict(completed=True, created_utc=now(),
            plan_sha256=incident["plan_sha256"], incident_sha256=sha(view / "incident.json"), supplement_freeze_sha256=sha(view / "supplement_freeze.json"),
            recovery_request_ids=list(NEW_IDS), original_failed_request_ids=list(FAILED_IDS), resolved_logical_scores=11,
            initial_resolved_view_sha256=sha(view / "judgments.jsonl"), recovery_ledger_sha256=sha(view / "judge_requests.jsonl"),
            actual_recovery_requests=2, SDK_automatic_retries=0, original_timeout_usage_unreported=list(FAILED_IDS),
            original_files_modified=False, extra_calls_within_existing_31720_budget=True))
        return dict(**check(view), run_enabled=True, additional_API_calls_this_invocation=sent)
    finally:
        if client is not None:
            client.close()


class TransportEngine(grade.Engine):
    """Explicit frozen-loop adapter: judge transport waits 600s, payload unchanged.

    No module/client monkeypatch is used. All scoring, caching, ledger, budget,
    exact-input validation and stop-on-unresolved methods are inherited.
    """
    def execute(self):
        if self.args.mode == "check":
            return super().execute()
        if any(row.get("unresolved_judge") for row in self.scores.values()):
            raise RuntimeError("Existing unresolved judge outcome; inspect, no retry")
        view = self.args.plan.parent
        gf = view / "grading_freeze.json"
        require(gf.exists(), "Grading/stat source freeze required before real judge")
        manifest = dict(version="T029_standing_judge_v1", plan_sha256=self.ph, grading_freeze_sha256=sha(gf),
            judge=grade.JUDGE, evaluator_sha256=grade.EVALUATOR_SHA256, new_physical_limit=self.journal.limit,
            automatic_retries=0, probe=grade.verified_probe(),
            io_policy="single persistent engine; locked incremental tail; one startup journal scan",
            transport_timeout_seconds=TRANSPORT_TIMEOUT_SECONDS,
            transport_recovery_supplement_sha256=sha(view / "supplement_freeze.json"),
            transport_adapter_source_sha256=sha(__file__), frozen_base_engine_sha256=sha(grade.__file__))
        mp = view / "grading_manifest.json"
        if mp.exists() and json.loads(mp.read_text()) != manifest:
            raise ValueError("Grading manifest differs")
        grade.atomic_save(mp, manifest)
        import httpx
        from openai import OpenAI
        self.client = OpenAI(api_key=self.args.api_key_file.read_text().strip(), base_url=self.args.base_url,
            max_retries=0, timeout=TRANSPORT_TIMEOUT_SECONDS,
            http_client=httpx.Client(trust_env=False, follow_redirects=False))
        try:
            while True:
                self.refresh()
                ready = self.ready()
                if ready:
                    self.run_batch(ready)
                progress = dict(utc=now(), pid=os.getpid(), expected=len(self.selected()), generated=len(self.results),
                    scored=len(self.scores), physical_judge_requests=self.journal.count,
                    unresolved=sum(bool(row.get("unresolved_judge")) for row in self.scores.values()),
                    state="complete" if self.selected() <= self.scores.keys() else "watching")
                grade.atomic_save(view / "grading_progress.json", progress)
                print(json.dumps(progress), flush=True)
                if self.selected() <= self.scores.keys():
                    return progress
                if not self.args.watch:
                    raise RuntimeError("Requested generations incomplete; use --watch to wait without rerunning")
                time.sleep(self.args.poll_seconds)
        finally:
            self.client.close()


def continuation(view, run, workers, api_key_file, base_url):
    proof = check(view)
    if not run:
        return dict(**proof, run_enabled=False, additional_API_calls_this_invocation=0)
    require(proof["recovery_complete"] and proof["unresolved_active_scores"] == 0, "Two explicit recovery replies must resolve all original nulls before continuation")
    require(base_url == BASE_URL, "Continuation must retain the original API endpoint")
    state_path = view / "grading_driver_state.json"
    state = dict(pid=os.getpid(), started_utc=now(), plan_sha256=proof["plan_sha256"],
                 supplement_freeze_sha256=proof["supplement_freeze_sha256"], automatic_retry=False, scores=str(view / "judgments.jsonl"),
                 judge_requests=str(view / "judge_requests.jsonl"), original_outputs_unchanged=True)
    def status(stage, **extra):
        state.update(stage=stage, updated_utc=now(), **extra)
        grade.atomic_save(state_path, state)
    try:
        status("grade_watch")
        result = TransportEngine(arguments(view, "grade", workers, True, api_key_file, base_url)).execute()
        status("analyze_final", grader_result=result)
        from src.t029 import analyze
        stats_args = SimpleNamespace(plan=view / "plan.json", results=None, scores=view / "judgments.jsonl",
                                     judge_requests=view / "judge_requests.jsonl", output=view / "metrics.json")
        metrics = analyze.analyze(stats_args)
        status("complete", resolved_scores=metrics["resolved_scores"], metrics_sha256=sha(view / "metrics.json"))
        return state
    except BaseException as exc:
        status("stopped_requires_inspection", error_type=type(exc).__name__, error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "recover", "continue"))
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--view", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--extra-source", type=Path, action="append", default=[], help="Additional audit/coordinator sources to bind before any recovery API")
    args = parser.parse_args()
    require(args.workers >= 1, "workers must be positive")
    parent = args.parent.resolve()
    # resolve() only traverses existing ancestors; the judging view itself is never a link.
    view = (args.view or parent / "judging_recovery").resolve()
    require(parent == PARENT.resolve() and view == parent / "judging_recovery", "Only the inspected R2 recovery location is allowed")
    require(not args.run or args.mode in ("recover", "continue"), "--run is only valid for explicit API-enabled modes")
    if args.mode == "prepare":
        result = prepare(parent, view, args.extra_source)
    else:
        with (view / ".transport_recovery.lock").open("a") as lock, (view / "judgments.lock").open("a") as score_lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(score_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == "check":
                result = check(view)
            elif args.mode == "recover":
                result = recover(view, args.run, args.api_key_file, args.base_url)
            else:
                result = continuation(view, args.run, args.workers, args.api_key_file, args.base_url)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
