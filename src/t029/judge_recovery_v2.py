"""Seal the first judge continuation and inspect three HTTP400 groups once.

This independent sibling view preserves every previous successful verdict and
all prior physical attempts. prepare/check never instantiate an API client.
recover/continue require --run. Sequential diagnostics stop at the first
transport/HTTP/parse failure; ordinary grading settles its current frozen
run_batch before stopping on unresolved verdicts, without starting another.
HTTP error bodies are written only to private artifact files, never printed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import stat
import time
from types import SimpleNamespace

from src.t029 import grade
from src.t029 import judge_transport_recovery as v1

ROOT = grade.ROOT
GENERATION_ROOT = ROOT / "research/results/T029_r2"
PARENT = GENERATION_ROOT / "judging_recovery"
OUT = GENERATION_ROOT / "judging_recovery_v2"
FAILED_IDS = (3783, 3784, 3787)
RECOVERY_IDS = (3789, 3790, 3791)
ALL_PREVIOUS_FAILURES = (3410, 3411, *FAILED_IDS)
PARENT_CONTRACT_FILES = (
    "incident.json", "supplement_freeze.json", "links_manifest.json", "transport_recovery_complete.json",
    "transport_recovery_preflight.json", "grading_manifest.json", "grading_progress.json", "grading_driver_state.json",
)
BASE_URL = "https://llm-api.net/v1"
TRANSPORT_TIMEOUT_SECONDS = 600
now, require, sha = v1.now, v1.require, v1.sha
read_bytes, rows_from, write_bytes, json_bytes, journal = v1.read_bytes, v1.rows_from, v1.write_bytes, v1.json_bytes, v1.journal


def quiet_HTTP_library_logs():
    """Bodies belong only in private artifacts, even with OPENAI_LOG=debug."""
    prefixes = ("openai", "httpx", "httpx2", "httpcore", "httpcore2")
    for name in (*prefixes, *list(logging.root.manager.loggerDict)):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            logger = logging.getLogger(name)
            logger.setLevel(logging.CRITICAL + 1)
            logger.disabled = True


def arguments(view, mode="check", workers=4, watch=False, api_key_file=None, base_url=None):
    return v1.arguments(view, mode, workers, watch, api_key_file, base_url)


def inspected_parent():
    scores_data, ledger_data = read_bytes(PARENT / "judgments.jsonl"), read_bytes(PARENT / "judge_requests.jsonl")
    scores, lines = rows_from(scores_data), scores_data.splitlines(keepends=True)
    require(all(line.strip() for line in lines), "Blank sealed parent score line")
    starts, ends = journal(ledger_data)
    require(len(starts) == len(ends) == 3788 and starts.keys() == ends.keys() == set(range(1, 3789)), "Inspected 3788 requests must all be settled")
    require({rid for rid, end in ends.items() if not end.get("success")} == set(ALL_PREVIOUS_FAILURES), "Sealed parent failure set differs")
    unresolved = [(i + 1, row) for i, row in enumerate(scores) if row.get("unresolved_judge")]
    require(len(scores) == 11890 and len(unresolved) == 12, "Inspected parent score denominator differs")
    require(all(row["score"] is None and row["sample_id"] == "mmlb-0095" and row["execution_status"] == "success" for _, row in unresolved), "Unexpected unresolved parent group")
    require(all(row["score"] in (0, 1) and row["unresolved_judge"] is False for row in scores if not row.get("unresolved_judge")), "Invalid resolved parent score")
    completion = json.loads((PARENT / "transport_recovery_complete.json").read_text())
    require(completion["completed"] is True and completion["recovery_request_ids"] == [3415, 3416], "First recovery completion differs")
    require(hashlib.sha256(b"".join(lines[:10817])).hexdigest() == completion["initial_resolved_view_sha256"], "First recovered 10817-row prefix changed")
    previous_ledger = b"".join(line for line in ledger_data.splitlines(keepends=True) if json.loads(line)["request_id"] <= 3416)
    require(ledger_data.startswith(previous_ledger) and hashlib.sha256(previous_ledger).hexdigest() == completion["recovery_ledger_sha256"], "First recovered physical prefix changed")
    records = []
    for failed_id, recovered_id, aliases in zip(FAILED_IDS, RECOVERY_IDS, (4, 6, 2)):
        start, end = starts[failed_id], ends[failed_id]
        require(end.get("error_type") == "BadRequestError" and end.get("status_code") == 400 and not end.get("response"), "Failure is not the inspected body-unrecorded HTTP400")
        require("error_evidence" not in end, "Original HTTP400 unexpectedly has evidence; inspect before changing protocol")
        payload = start["payload"]
        require(start["sdk_max_retries"] == 0 and start["payload_sha256"] == grade.digest(payload), "Original payload identity/retry differs")
        require(payload["model"] == "gpt-6-luna" and payload["temperature"] == 0 and payload["max_tokens"] == 512, "Standing judge parameters differ")
        matching = [(line, row) for line, row in unresolved if row["judgment_source"]["label"] == start["label"]]
        require(len(matching) == aliases, "Inspected exact-answer alias count differs")
        records.append(dict(failed_request_id=failed_id, recovery_request_id=recovered_id,
            original_label=start["label"], recovery_label=start["label"] + ":manual_http_diagnostic:1",
            original_start=start, original_end=end, payload=payload, payload_sha256=start["payload_sha256"],
            affected_scores=[dict(line=line, line_sha256=hashlib.sha256(lines[line - 1]).hexdigest(),
                key=list(grade.result_key(row)), generation_fingerprint=row["generation_fingerprint"], original_score=row) for line, row in matching]))
    require(sum(len(group["affected_scores"]) for group in records) == 12, "HTTP400 group mapping is incomplete")
    return scores_data, ledger_data, records


def prepare(extra_sources=()):
    require(not OUT.exists(), "Second recovery view already exists; no silent replacement")
    require(all(Path(path).is_file() for path in extra_sources), "Additional sources/protocols must exist before freeze")
    plan, ph, _ = grade.load_plan(arguments(GENERATION_ROOT))
    scores_data, ledger_data, failures = inspected_parent()
    old_incident = json.loads((PARENT / "incident.json").read_text())
    old_supplement = json.loads((PARENT / "supplement_freeze.json").read_text())
    for name, expected in old_supplement["sources"].items():
        require(sha(name) == expected, "Previous frozen source changed: " + name)
    require(sha(PARENT / "incident.json") == old_supplement["incident_sha256"], "Previous incident binding differs")
    for field in ("original_scores", "original_journal"):
        spec = old_incident[field]
        require(sha(spec["path"]) == spec["sha256"], "Original R2 sealed judgment file changed")
    OUT.mkdir()
    (OUT / "logs").mkdir()
    links = []
    for name in v1.LINKS:
        target = GENERATION_ROOT / name
        relative = os.path.relpath(target, OUT)
        (OUT / name).symlink_to(relative, target_is_directory=name in ("arms", "response_cache", "fact_tool_sources"))
        links.append(dict(name=name, relative_target=relative, absolute_target=str(target),
                          exists_at_prepare=target.exists(), policy="Read-only link directly to the real R2 generation root, never through a judging view."))
    owned_snapshots = {}
    for name in v1.OWNED_CACHE_SNAPSHOTS:
        data = (GENERATION_ROOT / name).read_bytes()
        require(json.loads(data)["plan_sha256"] == ph, "Generation cache snapshot plan differs")
        write_bytes(OUT / name, data)
        owned_snapshots[name] = dict(original_path=str(GENERATION_ROOT / name), initial_sha256=hashlib.sha256(data).hexdigest(),
            initial_bytes=len(data), policy="Independent mutable snapshot; final decoder may refresh/update only this view copy.")
    grade.atomic_save(OUT / "links_manifest.json", dict(version="T029_judging_recovery_v2_links_v1", generation_root=str(GENERATION_ROOT),
        parent_output=str(PARENT), view_output=str(OUT), links=links, owned_snapshots=owned_snapshots,
        own_outputs=["judgments.jsonl", "judge_requests.jsonl", "grading_manifest.json", "grading_progress.json", "grading_driver_state.json",
                     "metrics.json", "independent_statistics.json", "final_audit.json", "logs", *v1.OWNED_CACHE_SNAPSHOTS]))
    write_bytes(OUT / "judgments.jsonl", scores_data)
    write_bytes(OUT / "judge_requests.jsonl", ledger_data)
    prior = dict(artifacts={name: dict(path=str(PARENT / name), sha256=sha(PARENT / name)) for name in PARENT_CONTRACT_FILES},
        root_original_scores=old_incident["original_scores"], root_original_journal=old_incident["original_journal"],
        failed_request_ids=[3410, 3411], recovery_request_ids=[3415, 3416], resolved_alias_rows=11, resolved_prefix_rows=10817,
        resolved_prefix_sha256=json.loads((PARENT / "transport_recovery_complete.json").read_text())["initial_resolved_view_sha256"])
    error_directory = Path(plan["config"]["artifact_dir"]) / "judge_recovery_v2_http_errors"
    incident = dict(version="T029_inspected_judge_HTTP400_incident_v2", created_utc=now(), generation_root=str(GENERATION_ROOT),
        parent_output=str(PARENT), view_output=str(OUT), plan_sha256=ph, original_freeze_sha256=sha(GENERATION_ROOT / "freeze.json"),
        original_grading_freeze_sha256=sha(GENERATION_ROOT / "grading_freeze.json"),
        original_scores=dict(path=str(PARENT / "judgments.jsonl"), sha256=hashlib.sha256(scores_data).hexdigest(), bytes=len(scores_data), rows=11890, resolved_rows=11878, unresolved_rows=12),
        original_journal=dict(path=str(PARENT / "judge_requests.jsonl"), sha256=hashlib.sha256(ledger_data).hexdigest(), bytes=len(ledger_data), starts=3788, ends=3788,
                              events=len(rows_from(ledger_data)), failed_request_ids=list(ALL_PREVIOUS_FAILURES)),
        prior_recovery=prior, recovery_requests=failures, original_evaluator_sha256=grade.EVALUATOR_SHA256, judge=grade.JUDGE,
        policy=dict(manually_inspected=True, allowed_recoveries_per_failed_request=1, sdk_max_retries=0, transport_timeout_seconds=600,
            stop_on_first_HTTP_transport_or_invalid_response=True, diagnostic_scope="Only the three sequential, individually validated explicit diagnostic requests.",
            do_not_send_remaining_whitelist_after_failure=True,
            normal_continuation_batch="Inherit frozen run_batch: all already-submitted groups in the current batch settle, then any unresolved outcome stops before another batch. No cancellation or automatic retry is introduced.",
            no_automatic_retry=True, no_generation_rerun=True, preserve_all_original_files=True,
            preserve_resolved_score_lines_byte_for_byte=True, preserve_first_recovery_alias_rows=11,
            replace_only_12_nulls_in_view=True, HTTP400_reason="Not recorded in the original ledger; not inferred from historical failures.",
            valid_response_selection="Accept the first valid new verdict regardless of binary outcome; never seek a preferred label."),
        error_capture=dict(artifact_directory=str(error_directory), directory_mode="0700", file_mode="0600", representation="httpx_response.content",
            raw_body_policy="Seal full SDK-exposed HTTP entity bytes without truncation in private artifacts; ledger/stdout contain only class/status/path/hash/length/completeness.",
            never_serialize=["request.headers", "response.headers", "str(exception)", "exception.body", "API key"],
            HTTP_library_debug_logging_disabled=True),
        budget=dict(new_segment_physical_limit=31720, original_requests_already_spent=3788, recovery_requests_at_most=3,
                    preincident_full_segment_bound=30772, full_segment_bound_with_recoveries=30775,
                    parent_segment_spent=280, total_physical_limit=32000, whole_experiment_bound=31055), additional_API_calls_at_prepare=0)
    grade.atomic_save(OUT / "incident.json", incident)
    sources = dict(old_supplement["sources"])
    sources.update({str(Path(path).resolve()): sha(path) for path in (Path(__file__), *map(Path, extra_sources))})
    supplement = dict(version="T029_manual_HTTP400_recovery_supplement_freeze_v2", created_utc=now(), plan_sha256=ph,
        generation_root=str(GENERATION_ROOT), parent_output=str(PARENT), view_output=str(OUT),
        original_bindings={name: sha(GENERATION_ROOT / name) for name in ("plan.json", "freeze.json", "cohort.jsonl", "grading_freeze.json")},
        incident_sha256=sha(OUT / "incident.json"), links_manifest_sha256=sha(OUT / "links_manifest.json"),
        original_scores_sha256=incident["original_scores"]["sha256"], original_journal_sha256=incident["original_journal"]["sha256"],
        sealed_parent_artifacts={str(PARENT / name): sha(PARENT / name) for name in (*PARENT_CONTRACT_FILES, "judgments.jsonl", "judge_requests.jsonl")},
        prior_supplement_sha256=sha(PARENT / "supplement_freeze.json"), sources=sources,
        sealed_mechanism_bindings={name: sha(GENERATION_ROOT / name) for name in v1.SEALED_MECHANISM},
        transport=dict(timeout_seconds=600, sdk_max_retries=0, base_url=BASE_URL,
            shared_transport_loop_source=str(Path(v1.__file__).resolve()), shared_transport_loop_sha256=sha(v1.__file__),
            journal_override="ErrorCapturingJournal reproduces the frozen allocation/request/end behavior and adds only private HTTP error evidence in the exception branch."),
        expected_original_failed_request_ids=list(FAILED_IDS), expected_recovery_request_ids=list(RECOVERY_IDS),
        additional_API_calls_before_supplement_freeze=0, original_generation_and_grading_freezes_unchanged=True)
    grade.atomic_save(OUT / "supplement_freeze.json", supplement)
    return check()


def check():
    incident, supplement = (json.loads((OUT / name).read_text()) for name in ("incident.json", "supplement_freeze.json"))
    require(Path(incident["generation_root"]) == GENERATION_ROOT and Path(incident["parent_output"]) == PARENT
            and Path(incident["view_output"]) == OUT, "Independent sibling view identity differs")
    require(sha(OUT / "incident.json") == supplement["incident_sha256"] and sha(OUT / "links_manifest.json") == supplement["links_manifest_sha256"], "V2 incident/links freeze differs")
    require(supplement["additional_API_calls_before_supplement_freeze"] == 0, "Supplement must precede new requests")
    for name, expected in {**supplement["sources"], **supplement["sealed_parent_artifacts"]}.items():
        require(sha(name) == expected, "Previous or new sealed source/artifact changed: " + name)
    for name, expected in supplement["original_bindings"].items():
        require(sha(GENERATION_ROOT / name) == sha(OUT / name) == expected, "Original generation/scoring freeze differs: " + name)
    for spec in (incident["original_scores"], incident["original_journal"], incident["prior_recovery"]["root_original_scores"], incident["prior_recovery"]["root_original_journal"]):
        require(sha(spec["path"]) == spec["sha256"] and Path(spec["path"]).stat().st_size == spec["bytes"], "Previous score/journal bytes changed")
    for name, expected in supplement["sealed_mechanism_bindings"].items():
        require(sha(GENERATION_ROOT / name) == sha(OUT / name) == expected, "Sealed fact chain changed: " + name)
    links = json.loads((OUT / "links_manifest.json").read_text())
    for link in links["links"]:
        path = OUT / link["name"]
        require(path.is_symlink() and os.readlink(path) == link["relative_target"]
                and path.resolve() == (GENERATION_ROOT / link["name"]).resolve(), "Generation link is not direct to the real R2 root")
    for name in links["own_outputs"]:
        require(not (OUT / name).is_symlink() and (OUT / name).resolve().is_relative_to(OUT), "Owned output escapes the new view")
    for name in v1.OWNED_CACHE_SNAPSHOTS:
        require((OUT / name).is_file() and json.loads((OUT / name).read_text())["plan_sha256"] == incident["plan_sha256"], "Private cache snapshot identity differs")
    parent_scores, parent_ledger = read_bytes(PARENT / "judgments.jsonl"), read_bytes(PARENT / "judge_requests.jsonl")
    current_ledger = read_bytes(OUT / "judge_requests.jsonl")
    require(current_ledger.startswith(parent_ledger), "Complete sealed 3788-request prefix was not retained")
    starts, ends = journal(current_ledger)
    require(starts.keys() == ends.keys() == set(range(1, max(starts) + 1)) and len(starts) <= 31720, "Unsettled request/identity/budget requires inspection; no retry")
    current_lines, old_lines = read_bytes(OUT / "judgments.jsonl").splitlines(keepends=True), parent_scores.splitlines(keepends=True)
    require(len(current_lines) >= 11890, "Active score prefix is incomplete")
    restored = (OUT / "transport_recovery_complete.json").exists()
    affected = {entry["line"]: (group, entry) for group in incident["recovery_requests"] for entry in group["affected_scores"]}
    require(len(affected) == 12, "Exactly 12 original nulls must be declared")
    for line, old in enumerate(old_lines, 1):
        if not restored or line not in affected:
            require(current_lines[line - 1] == old, "A preserved parent score line changed: " + str(line))
        else:
            group, entry = affected[line]
            row = json.loads(current_lines[line - 1])
            require(list(grade.result_key(row)) == entry["key"] and row["generation_fingerprint"] == entry["generation_fingerprint"]
                    and row["score"] in (0, 1) and row["unresolved_judge"] is False,
                    "Recovered score key/fingerprint/resolution differs")
            require(row["judgment_source"]["kind"] == "new_judge" and row["judgment_source"]["label"] == group["recovery_label"]
                    and row["transport_recovery"]["original_score_line_sha256"] == entry["line_sha256"], "HTTP diagnostic source lineage differs")
    require(hashlib.sha256(b"".join(current_lines[:10817])).hexdigest() == incident["prior_recovery"]["resolved_prefix_sha256"], "First recovery's complete score prefix changed")
    for group in incident["recovery_requests"]:
        rid = group["recovery_request_id"]
        if rid in starts:
            start, end = starts[rid], ends[rid]
            require(start["label"] == group["recovery_label"] and start["payload"] == group["payload"]
                    and start["payload_sha256"] == group["payload_sha256"] and start["sdk_max_retries"] == 0, "Diagnostic actual payload/label differs")
            require(end.get("success") is True, "Diagnostic itself failed; inspect private evidence; never send remaining/repeat requests")
        elif restored:
            raise ValueError("Resolved diagnostic is missing its physical request")
    if not restored:
        require(set(starts) - set(range(1, 3789)) <= set(RECOVERY_IDS), "Continuation started before all three diagnostics were valid")
    else:
        completion = json.loads((OUT / "transport_recovery_complete.json").read_text())
        require(completion["completed"] is True and completion["incident_sha256"] == sha(OUT / "incident.json")
                and completion["supplement_freeze_sha256"] == sha(OUT / "supplement_freeze.json")
                and completion["recovery_request_ids"] == list(RECOVERY_IDS)
                and hashlib.sha256(b"".join(current_lines[:11890])).hexdigest() == completion["initial_resolved_view_sha256"], "Second recovery completion/prefix differs")
    engine = grade.Engine(arguments(OUT))
    proof = dict(version="T029_judge_HTTP400_recovery_v2_preflight_v1", created_utc=now(), passed=True,
        plan_sha256=incident["plan_sha256"], incident_sha256=sha(OUT / "incident.json"), supplement_freeze_sha256=sha(OUT / "supplement_freeze.json"),
        links_manifest_sha256=sha(OUT / "links_manifest.json"), source_sha256=sha(__file__), physical_requests=len(starts),
        diagnostic_physical_requests=sum(rid in starts for rid in RECOVERY_IDS), recovery_complete=restored,
        original_valid_parent_rows_preserved=11878, first_recovery_prefix_rows_preserved=10817,
        unresolved_active_scores=sum(bool(row.get("unresolved_judge")) for row in engine.scores.values()),
        frozen_engine_check=engine.execute(), API_client_constructed=False, additional_API_calls_by_check=0)
    grade.atomic_save(OUT / "transport_recovery_preflight.json", proof)
    return proof


class ErrorCapturingJournal(grade.BudgetJournal):
    """Same physical request semantics; HTTP exception bodies gain private proof."""
    def __init__(self, path, limit, artifact_directory):
        super().__init__(path, limit)
        self.artifact_directory = Path(artifact_directory)

    def capture_error(self, exc, rid):
        response = getattr(exc, "response", None)
        if response is None:
            return dict(HTTP_response_present=False, available=False, complete=False)
        try:
            try:
                data = response.content
            except Exception:
                data = response.read()
            require(isinstance(data, bytes), "HTTP error body is not bytes")
            directory = self.artifact_directory
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            require(stat.S_IMODE(directory.stat().st_mode) & 0o077 == 0, "Private HTTP evidence directory permissions are unsafe")
            path = directory / ("request_" + str(rid) + ".body.bin")
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            return dict(HTTP_response_present=True, available=True, complete=True, raw_body_path=str(path),
                        sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), representation="httpx_response.content")
        except Exception as capture_exc:
            return dict(HTTP_response_present=True, available=False, complete=False, capture_error_type=type(capture_exc).__name__)

    def request(self, client, label, kwargs):
        with self.lock:
            if self.count >= self.limit:
                raise RuntimeError("Physical judge budget exhausted")
            self.count += 1
            rid = self.count
            start = dict(event="request_start", request_id=rid, label=label, unix=time.time(), payload=kwargs,
                         payload_sha256=grade.digest(kwargs), sdk_max_retries=0)
            grade.append(self.path, start)
            self.starts[rid] = start
        began = time.monotonic()
        try:
            response = client.chat.completions.create(**kwargs)
            body = dict(success=True, response=response.model_dump(mode="json"))
        except Exception as exc:
            body = dict(success=False, error_type=type(exc).__name__, status_code=getattr(exc, "status_code", None),
                        error_evidence=self.capture_error(exc, rid))
        end = dict(event="request_end", request_id=rid, label=label, unix=time.time(), seconds=time.monotonic() - began, **body)
        grade.append(self.path, end)
        with self.lock:
            self.ends[rid] = end
        if not body["success"]:
            raise RuntimeError("Judge request failed; private evidence recorded; inspect before any further request")
        return response


def recovery_rows(incident, starts, ends):
    from evaluation.evaluate_responses import normalize_pages, process_item
    args = arguments(OUT)
    plan, ph, cases = grade.load_plan(args)
    results = grade.indexed_results(args, cases, ph)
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
        sid, prediction = original["sample_id"], original["predicted_answer"]
        raw = process_item(dict(input=grade.analysis_case(cases[sid])["input"], final_answer=prediction, processed_response=prediction),
                           wrapper, grade.JUDGE["model"], exact, by_question, 512, 0., True)
        shared = dict(incident_sha256=sha(OUT / "incident.json"), failed_request_id=group["failed_request_id"],
                      recovery_request_id=rid, original_label=group["original_label"], payload_sha256=group["payload_sha256"], manual_single_attempt=True)
        for entry in group["affected_scores"]:
            row = dict(entry["original_score"])
            row.update(raw_result=raw, raw_judge_score=raw.get("score") if raw else None, score=raw.get("score") if raw else None,
                unresolved_judge=False, judge_truncated=wrapper.truncated, utc=now(), automatic_retry=False,
                judgment_source=dict(kind="new_judge", label=group["recovery_label"], path=str(OUT / "judge_requests.jsonl"), transport_recovery=shared),
                transport_recovery=dict(**shared, original_score_line=entry["line"], original_score_line_sha256=entry["line_sha256"]))
            require(grade.valid_raw(row, grade.analysis_case(cases[sid]), prediction), "Diagnostic response invalid/truncated; inspect, never send remaining/repeat requests")
            grade.validate_score(row, cases, results, ph)
            replacements[entry["line"]] = row
    return replacements


def recover(run, api_key_file, base_url):
    proof = check()
    if not run or proof["recovery_complete"]:
        return dict(**proof, run_enabled=run, additional_API_calls_this_invocation=0)
    require(base_url == BASE_URL, "Retain the original API endpoint")
    incident = json.loads((OUT / "incident.json").read_text())
    ledger = ErrorCapturingJournal(OUT / "judge_requests.jsonl", 31720, incident["error_capture"]["artifact_directory"])
    client, sent = None, 0
    try:
        for group in incident["recovery_requests"]:
            rid = group["recovery_request_id"]
            if rid not in ledger.starts:
                require(ledger.count + 1 == rid, "Unexpected diagnostic allocation; stop before HTTP")
                if client is None:
                    import httpx
                    from openai import OpenAI
                    quiet_HTTP_library_logs()
                    client = OpenAI(api_key=api_key_file.read_text().strip(), base_url=base_url, max_retries=0,
                        timeout=600, http_client=httpx.Client(trust_env=False, follow_redirects=False))
                ledger.request(client, group["recovery_label"], group["payload"])
                sent += 1
            require(rid in ledger.ends and ledger.ends[rid].get("success") is True, "Diagnostic failed/unknown; no remaining request or retry")
            recovery_rows(dict(incident, recovery_requests=[group]), ledger.starts, ledger.ends)
        replacements = recovery_rows(incident, ledger.starts, ledger.ends)
        require(len(replacements) == 12, "Diagnostic overlay must replace exactly the 12 original nulls")
        lines = read_bytes(PARENT / "judgments.jsonl").splitlines(keepends=True)
        write_bytes(OUT / "judgments.jsonl", b"".join(json_bytes(replacements[line]) if line in replacements else data for line, data in enumerate(lines, 1)))
        grade.atomic_save(OUT / "transport_recovery_complete.json", dict(completed=True, created_utc=now(),
            plan_sha256=incident["plan_sha256"], incident_sha256=sha(OUT / "incident.json"), supplement_freeze_sha256=sha(OUT / "supplement_freeze.json"),
            original_failed_request_ids=list(FAILED_IDS), recovery_request_ids=list(RECOVERY_IDS), actual_recovery_requests=3,
            resolved_logical_scores=12, initial_resolved_view_sha256=sha(OUT / "judgments.jsonl"), recovery_ledger_sha256=sha(OUT / "judge_requests.jsonl"),
            prior_recovery_preserved=True, parent_valid_rows_preserved=11878, first_recovery_alias_rows_preserved=11,
            SDK_automatic_retries=0, original_files_modified=False, extra_calls_within_existing_31720_budget=True))
        return dict(**check(), run_enabled=True, additional_API_calls_this_invocation=sent)
    except BaseException as exc:
        grade.atomic_save(OUT / "diagnostic_state.json", dict(stage="stopped_requires_inspection", updated_utc=now(),
            error_type=type(exc).__name__, additional_successful_API_calls_this_invocation=sent,
            no_automatic_retry=True, message="Inspect the full ledger and private error-evidence hashes; do not send remaining/repeat requests."))
        raise
    finally:
        if client is not None:
            client.close()


class CapturingEngine(v1.TransportEngine):
    """Reuse the frozen 600s transport loop; replace only its journal adapter."""
    def __init__(self, args):
        super().__init__(args)
        require(args.plan.parent == OUT, "Capturing engine must write only the second sibling view")
        incident = json.loads((OUT / "incident.json").read_text())
        self.journal = ErrorCapturingJournal(args.judge_requests, self.plan["config"]["new_judge_limit"], incident["error_capture"]["artifact_directory"])
        # Importing SDK modules constructs no client and ensures its optional
        # debug-logging setup cannot override this private-evidence policy later.
        import openai
        import httpx
        quiet_HTTP_library_logs()


def continuation(run, workers, api_key_file, base_url):
    proof = check()
    if not run:
        return dict(**proof, run_enabled=False, additional_API_calls_this_invocation=0)
    require(base_url == BASE_URL, "Retain the original API endpoint")
    require(proof["recovery_complete"] and proof["unresolved_active_scores"] == 0, "Three valid explicit diagnostic replies are required before normal continuation")
    grade.atomic_save(OUT / "error_capture_manifest.json", dict(source_sha256=sha(__file__), inherited_transport_source_sha256=sha(v1.__file__),
        supplement_freeze_sha256=sha(OUT / "supplement_freeze.json"), timeout_seconds=600, sdk_max_retries=0,
        journal="ErrorCapturingJournal", change_scope="HTTP exception evidence only; all allocation, request payloads, evaluator/cache/scoring/budget/stop rules remain unchanged."))
    state = dict(pid=os.getpid(), started_utc=now(), plan_sha256=proof["plan_sha256"], supplement_freeze_sha256=proof["supplement_freeze_sha256"],
                 scores=str(OUT / "judgments.jsonl"), judge_requests=str(OUT / "judge_requests.jsonl"), original_outputs_unchanged=True, automatic_retry=False)
    def status(stage, **extra):
        state.update(stage=stage, updated_utc=now(), **extra)
        grade.atomic_save(OUT / "grading_driver_state.json", state)
    try:
        status("grade_watch")
        result = CapturingEngine(arguments(OUT, "grade", workers, True, api_key_file, base_url)).execute()
        status("analyze_final", grader_result=result)
        from src.t029 import analyze
        metrics = analyze.analyze(SimpleNamespace(plan=OUT / "plan.json", results=None, scores=OUT / "judgments.jsonl",
                                                 judge_requests=OUT / "judge_requests.jsonl", output=OUT / "metrics.json"))
        status("complete", resolved_scores=metrics["resolved_scores"], metrics_sha256=sha(OUT / "metrics.json"))
        return state
    except BaseException as exc:
        status("stopped_requires_inspection", error_type=type(exc).__name__, message="Inspect ledger/private evidence; no automatic retry.")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "recover", "continue"))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--extra-source", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--base-url", default=BASE_URL)
    args = parser.parse_args()
    require(args.workers > 0, "workers must be positive")
    require(not args.run or args.mode in ("recover", "continue"), "--run only enables explicit real-request modes")
    if args.mode == "prepare":
        result = prepare(args.extra_source)
    else:
        with (OUT / ".transport_recovery.lock").open("a") as lock, (OUT / "judgments.lock").open("a") as score_lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(score_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == "check":
                result = check()
            elif args.mode == "recover":
                result = recover(args.run, args.api_key_file, args.base_url)
            else:
                result = continuation(args.run, args.workers, args.api_key_file, args.base_url)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
