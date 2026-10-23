"""Explicit, reusable manual stages for inspected ordinary judge failures.

Every stage needs a new root registration, separate output, zero-API freeze,
and independent prepared-view approval. Registered ordinary payloads receive
at most one sequential manual attempt. No stage is created or retried by the
grader. All0095 keys stay excluded; the original grading methods are inherited.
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
import re
import stat

from src.t029 import grade
from src.t029 import judge_transport_recovery as v1
from src.t029 import judge_recovery_v2 as v2
from src.t029 import judge_pending as scope
from src.t029 import judge_pending_resume as resume

ROOT = grade.ROOT
GENERATION_ROOT = ROOT / "research/results/T029_r2"
DEFAULT_OUTPUT = GENERATION_ROOT / "judging_stage_01"
BASE = GENERATION_ROOT / "judging_recovery_v2/judgments.jsonl"
AUDIT = ROOT / "src/t029/judge_stage_audit.py"
PROTOCOL = ROOT / "research/protocols/T029_explicit_judge_stages.md"
WORKING, ORIGINAL_WORKING = resume.WORKING, resume.ORIGINAL_WORKING
LOCK_NAMES = {".pending.lock", ".pending_resume.lock", ".judge_stage.lock", "judgments.lock", "resolved_working_scores.lock"}
now, need, sha = v1.now, v1.require, v1.sha
read_bytes, rows_from, write_bytes, journal = v1.read_bytes, v1.rows_from, v1.write_bytes, v1.journal
valid, derive = resume.valid_row, resume.derive_canonical


def read_json(path):
    return json.loads(Path(path).read_text())


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def paths(output, registration):
    output, registration = Path(output).resolve(), Path(registration).resolve()
    need(output.parent == GENERATION_ROOT and re.fullmatch(r"judging_stage_[0-9]{2,}", output.name), "Use an explicitly named sibling stage output")
    need(registration.is_file() and registration.is_relative_to(GENERATION_ROOT), "Explicit root-checked registration under real R2 is required")
    return output, registration


def arguments(output, mode="check", workers=8, watch=False, api_key_file=None, base_url=None):
    args = v1.arguments(output, mode, workers, watch, api_key_file, base_url)
    args.scores = output / WORKING
    args.sample_ids = scope.selection(read_json(output / "plan.json"))[0]
    return args


def expected_payload(case, prediction):
    """Capture unchanged evaluator kwargs without a client or invented verdict."""
    from evaluation.evaluate_responses import evaluate_response
    captured = []
    class Capture:
        def create(self, **kwargs):
            captured.append(kwargs)
            raise RuntimeError("CPU-only original payload capture")
    sample = grade.analysis_case(case)["input"]
    with redirect_stdout(io.StringIO()):
        evaluate_response(Capture(), grade.JUDGE["model"], prediction, sample["answer"], sample["question"], 512, 0.)
    need(len(captured) == 1, "Original evaluator must construct exactly one payload")
    return captured[0]


def original_groups(registration):
    # Root registrations may use the descriptive name; the frozen stage output
    # always exposes the established recovery_requests/affected_scores schema.
    return registration.get("recovery_groups", registration.get("recovery_requests", registration.get("new_unresolved_groups")))


def fresh_ordinary_label(label, starts, ph, case_ids):
    parts = label.split(":")
    need(len(parts) == 4 and parts[:2] == ["T029", ph] and parts[2] in case_ids and parts[2] != scope.BLOCKED_CASE,
         "Only original four-part ordinary non0095 labels may be manually recovered")
    need(not any(other["label"].startswith(label + ":manual_") for other in starts.values()),
         "An original label already given a manual attempt cannot be registered by another stage")
    return parts


def usable_stored_response(end):
    """Original binary-format/truncation validity, never correctness selection."""
    if end.get("success") is not True:
        return False
    try:
        choice = end["response"]["choices"][0]
        decoded = json.loads(choice["message"]["content"].strip())
        value = decoded.get("binary_correctness") if isinstance(decoded, dict) else None
        return choice["finish_reason"] != "length" and type(value) in (int, float) and value in (0, 1)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        return False


def private_evidence_bindings(ends):
    bindings = {}
    for end in ends.values():
        evidence = end.get("error_evidence") or {}
        if evidence.get("available") is True:
            path = Path(evidence["raw_body_path"]).resolve()
            need(evidence.get("complete") is True and path.stat().st_size == evidence["bytes"] and sha(path) == evidence["sha256"]
                 and stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700,
                 "Available private HTTP error evidence must retain exact bytes and private permissions")
            bindings[str(path)] = evidence["sha256"]
    return bindings


def inspect_parent(registration_path, output):
    output, registration_path = paths(output, registration_path)
    reg = read_json(registration_path)
    need(reg["version"] == "T029_manual_judge_stage_incident_v1", "Use an explicitly registered generic ordinary-stage incident")
    parent = Path(reg["parent_output"]).resolve()
    planned = reg.get("planned_output", reg.get("planned_resume_output", reg.get("planned_stage_output", reg.get("view_output"))))
    need(Path(planned).resolve() == output and parent.parent == GENERATION_ROOT and parent != output, "Registered sibling identities differ")
    kind = "resume" if parent == GENERATION_ROOT / "judging_pending_resume" else "stage"
    need(kind == "resume" or re.fullmatch(r"judging_stage_[0-9]{2,}", parent.name), "Only the known resume or another explicit stage can be a parent")
    need(reg.get("parent_kind", kind) == kind, "Registered parent kind differs")
    stage_id = reg["stage_id"]
    stage_tag = str(stage_id)
    expected_stage_id = 1 if kind == "resume" else read_json(parent / "incident.json")["stage_id"] + 1
    need(type(stage_id) is int and stage_id == expected_stage_id and output.name == "judging_stage_" + format(stage_id, "02d"),
         "Stage IDs must follow the explicitly registered parent chain in sibling stage_NN directories")
    sealed = reg["sealed_parent_files"]
    actual = {str(path.resolve()) for path in parent.rglob("*") if path.is_file() and not path.is_symlink() and path.name not in LOCK_NAMES}
    need(set(sealed) == actual, "Register every stopped parent regular file except runtime lock files")
    for path, spec in sealed.items():
        need(sha(path) == spec["sha256"] and Path(path).stat().st_size == spec["bytes"], "Stopped parent byte identity changed: " + path)
    canonical, working, ledger = (read_bytes(parent / name) for name in ("judgments.jsonl", WORKING, "judge_requests.jsonl"))
    starts, ends = journal(ledger)
    need(starts.keys() == ends.keys() == set(range(1, len(starts) + 1)), "Every original physical request must be settled")
    workers = reg.get("workers", 8)
    need(reg.get("generation_root", str(GENERATION_ROOT)) == str(GENERATION_ROOT)
         and reg.get("new_API_calls_at_declaration", 0) == 0 and type(workers) is int and workers > 0,
         "Registered unchanged root/zero-API/explicit worker scope differs")
    for key, raw, filename in (("parent_working", working, WORKING), ("parent_canonical", canonical, "judgments.jsonl"), ("parent_journal", ledger, "judge_requests.jsonl")):
        spec = reg[key]
        need(Path(spec["path"]).resolve() == (parent / filename).resolve() and spec["sha256"] == checksum(raw)
             and spec["bytes"] == len(raw), "Registered parent stream identity differs: " + key)
    need(sorted(reg["known_failed_request_ids"]) == sorted(rid for rid, end in ends.items() if end.get("success") is not True),
         "Registered unsuccessful physical request set differs")
    need(read_json(parent / "grading_driver_state.json")["stage"] == "stopped_requires_inspection", "Only an inspected naturally stopped parent may be staged")
    parent_supp = read_json(parent / "supplement_freeze.json")
    for path, expected in {**parent_supp["sources"], **parent_supp["sealed_parent_artifacts"]}.items():
        need(sha(path) == expected, "Ancestor source/evidence changed: " + path)
    base = read_bytes(BASE)
    need(len(rows_from(base)) == 11890 and canonical == derive(base, working), "Canonical must be the original11890 base plus the entire working tail")
    if "canonical_base" in reg:
        spec = reg["canonical_base"]
        need(Path(spec["path"]).resolve() == BASE.resolve() and spec["sha256"] == checksum(base), "Registered canonical base differs")
    rows, lines = rows_from(working), working.splitlines(keepends=True)
    need(len({grade.result_key(row) for row in rows}) == len(rows), "Original working keys duplicate")
    nulls = {i: (row, raw) for i, (row, raw) in enumerate(zip(rows, lines), 1) if not valid(row)}
    need(nulls and all(row["sample_id"] != scope.BLOCKED_CASE and row.get("unresolved_judge") is True and row["score"] is None for row, _ in nulls.values()),
         "This ordinary-stage tool cannot recover0095 or force an unknown score")
    ph = sha(GENERATION_ROOT / "plan.json")
    plan = read_json(GENERATION_ROOT / "plan.json")
    cases = {case["sample_id"]: case for case in plan["cases"]}
    canonical_index = {grade.result_key(row): i for i, row in enumerate(rows_from(canonical), 1)}
    groups, covered, seen = [], set(), set()
    registered = original_groups(reg)
    need(isinstance(registered, list) and registered, "Explicit inspected original request groups are required")
    for offset, record in enumerate(registered, 1):
        rid = record.get("original_request_id", record.get("failed_request_id"))
        need(type(rid) is int and rid in starts and rid not in seen, "Original request identities must be unique")
        seen.add(rid)
        start, end = starts[rid], ends[rid]
        label, payload = start["label"], start["payload"]
        parts = fresh_ordinary_label(label, starts, ph, cases)
        need(start == record["original_start"] and end == record["original_end"] and start["sdk_max_retries"] == 0
             and start["payload_sha256"] == grade.digest(payload), "Original physical event/payload binding differs")
        need(not usable_stored_response(end), "An already valid stored ordinary verdict cannot be rejudged; inspect the registered null instead")
        need(record.get("original_label", label) == label, "Registered original label differs")
        need(record.get("payload_sha256", start["payload_sha256"]) == start["payload_sha256"], "Registered payload hash differs")
        aliases = record.get("aliases", record.get("affected_scores"))
        need(isinstance(aliases, list) and aliases, "Every registered physical request needs all null aliases")
        matching = {i for i, (row, _) in nulls.items() if row["judgment_source"].get("label") == label}
        affected = []
        for entry in aliases:
            line = entry.get("working_line", entry.get("line"))
            need(line in matching and line not in covered and line > 11878, "Only registered new ordinary-null working lines are eligible")
            covered.add(line)
            row, raw = nulls[line]
            original = entry.get("original_score", entry.get("original_judgment"))
            need(original == row and tuple(entry["key"]) == grade.result_key(row) and entry["line_sha256"] == checksum(raw)
                 and entry["generation_fingerprint"] == row["generation_fingerprint"], "Original null alias bytes/fingerprint differ")
            need(row["sample_id"] == parts[2] and grade.digest(dict(prediction=row["predicted_answer"])) == parts[3]
                 and expected_payload(cases[parts[2]], row["predicted_answer"]) == payload, "Original case/GT/final-answer evaluator payload differs")
            affected.append(dict(line=line, canonical_line=canonical_index[grade.result_key(row)], line_sha256=checksum(raw),
                key=list(grade.result_key(row)), generation_fingerprint=row["generation_fingerprint"], original_score=row))
        need({entry["line"] for entry in affected} == matching, "Registered physical group must include every exact-answer null alias")
        groups.append(dict(failed_request_id=rid, recovery_request_id=len(starts) + offset, original_label=label,
            recovery_label=label + ":manual_stage_recovery:" + stage_tag + ":1", payload=payload, payload_sha256=start["payload_sha256"],
            original_start=start, original_end=end, affected_scores=affected))
    need(covered == set(nulls), "Every parent working unknown must be explicitly registered; none may be filtered out")
    manual_count = sum(":manual_" in start["label"] for start in starts.values())
    if "prior_extra_judge_request_ids" in reg:
        need(reg["prior_extra_judge_request_ids"] == [rid for rid, start in starts.items() if ":manual_" in start["label"]],
             "All prior successful and failed manual calls must remain in the budget")
    bound = 30770 + manual_count + len(groups) + 3
    budget = reg["budget"]
    declared = budget.get("conservative_full_new_bound", budget.get("conservative_full_segment_bound", budget.get("strictbound")))
    need(declared == bound and bound + 280 <= 32000 and bound <= 31720 and len(starts) + len(groups) <= 31720,
         "Explicit stage bound must include all previous manual calls, this stage and three reserved0095 calls")
    need(reg.get("planned_new_manual_request_ids", list(range(len(starts) + 1, len(starts) + len(groups) + 1))) == [group["recovery_request_id"] for group in groups],
         "Registered fresh manual request IDs differ")
    usage_unknown = sorted(rid for rid, end in ends.items() if not isinstance((end.get("response") or {}).get("usage"), dict))
    return dict(registration=reg, registration_path=registration_path, output=output, parent=parent, parent_kind=kind, stage_id=stage_id,
        canonical=canonical, working=working, ledger=ledger, base=base, rows=rows, lines=lines, starts=starts, ends=ends, nulls=nulls,
        groups=groups, parent_supplement=parent_supp, bound=bound, usage_unknown=usage_unknown, plan=plan, cases=cases, ph=ph,
        private_evidence=private_evidence_bindings(ends))


def prepare(registration, output, protocol, extra_sources=()):
    output, registration = paths(output, registration)
    need(not output.exists(), "Stage output already exists; no overwrite or implicit next stage")
    need(protocol is not None and protocol.is_file() and protocol.resolve() == PROTOCOL.resolve(), "Explicit existing generic-stage protocol is required")
    requested = {Path(path).resolve() for path in extra_sources}
    need(AUDIT in requested and all(path.is_file() for path in requested), "Freeze the existing independent generic stage auditor before preparation")
    need(not any(path.name.startswith(("judge_finalize", "held_case_bounds")) for path in requested), "Keep unprepared final/bounds tools outside the live judging-stage source chain")
    data = inspect_parent(registration, output)
    parent, old = data["parent"], data["parent_supplement"]
    _, ph, cases = grade.load_plan(v1.arguments(GENERATION_ROOT))
    results = grade.indexed_results(v1.arguments(GENERATION_ROOT), cases, ph)
    for row in data["rows"] + rows_from(data["canonical"]):
        grade.validate_score(row, cases, results, ph)
    output.mkdir()
    (output / "logs").mkdir()
    links = []
    for name in v1.LINKS:
        target = GENERATION_ROOT / name
        relative = os.path.relpath(target, output)
        (output / name).symlink_to(relative, target_is_directory=name in ("arms", "response_cache", "fact_tool_sources"))
        links.append(dict(name=name, relative_target=relative, absolute_target=str(target)))
    snapshots = {}
    for name in v1.OWNED_CACHE_SNAPSHOTS:
        raw = (GENERATION_ROOT / name).read_bytes()
        need(json.loads(raw)["plan_sha256"] == ph, "Owned cache snapshot must belong to the same frozen generation plan")
        write_bytes(output / name, raw)
        snapshots[name] = dict(original_path=str(GENERATION_ROOT / name), initial_sha256=checksum(raw), bytes=len(raw), mutable_private_snapshot=True)
    own = ["judgments.jsonl", WORKING, ORIGINAL_WORKING, "judge_requests.jsonl", "pending_case.json", "selected_cases.json", "logs",
        "grading_manifest.json", "grading_progress.json", "grading_driver_state.json", "unresolved_working_scores.jsonl", "unresolved_working_state.json",
        "recovery_state.json", "transport_recovery_complete.json", "merge_receipt.json", *v1.OWNED_CACHE_SNAPSHOTS]
    grade.atomic_save(output / "links_manifest.json", dict(generation_root=str(GENERATION_ROOT), parent_output=str(parent), view_output=str(output),
        links=links, owned_snapshots=snapshots, own_outputs=own))
    for name, raw in (("judgments.jsonl", data["canonical"]), (WORKING, data["working"]), (ORIGINAL_WORKING, data["working"]), ("judge_requests.jsonl", data["ledger"])):
        write_bytes(output / name, raw)
    for name in ("pending_case.json", "selected_cases.json"):
        write_bytes(output / name, (parent / name).read_bytes())
    unusable = old.get("known_unusable_HTTP_success_request_ids", [5226])
    unusable = data["registration"].get("known_unusable_HTTP_success_request_ids", data["registration"].get("known_unusable_HTTP_success_ids", unusable))
    unusable = sorted(set(unusable) | {group["failed_request_id"] for group in data["groups"] if group["original_end"].get("success") is True})
    incident = dict(version="T029_explicit_manual_judge_stage_contract_v1", created_utc=now(), generation_root=str(GENERATION_ROOT),
        parent_output=str(parent), view_output=str(output), parent_kind=data["parent_kind"], stage_id=data["stage_id"], plan_sha256=ph,
        root_registration=dict(path=str(registration), sha256=sha(registration)), protocol=dict(path=str(protocol.resolve()), sha256=sha(protocol)),
        canonical_base=dict(path=str(BASE), sha256=checksum(data["base"]), bytes=len(data["base"]), rows=11890),
        parent_scores=dict(path=str(parent / "judgments.jsonl"), sha256=checksum(data["canonical"]), bytes=len(data["canonical"]), rows=len(rows_from(data["canonical"]))),
        parent_working=dict(path=str(parent / WORKING), sha256=checksum(data["working"]), bytes=len(data["working"]), rows=len(data["rows"]),
            valid=sum(valid(row) for row in data["rows"]), unresolved=len(data["nulls"])),
        parent_journal=dict(path=str(parent / "judge_requests.jsonl"), sha256=checksum(data["ledger"]), bytes=len(data["ledger"]), starts=len(data["starts"]), ends=len(data["ends"])),
        recovery_requests=data["groups"], known_failed_request_ids=sorted(rid for rid, end in data["ends"].items() if end.get("success") is not True),
        known_unusable_HTTP_success_request_ids=unusable, known_truncated_response_usage=data["ends"][5226]["response"]["usage"],
        known_unusable_responses={str(rid): dict(success=True, usage=(data["ends"][rid].get("response") or {}).get("usage")) for rid in unusable},
        usage_unreported_request_ids=data["usage_unknown"], sealed_error_evidence=old["sealed_error_evidence"],
        ordinary_judge_workers=data["registration"].get("workers", 8), transport_timeout_seconds=600, sdk_max_retries=0,
        policy=dict(no_0095_API=True, no_automatic_retry=True, no_analyze_or_statistics=True, no_full_completion_claim=True,
            recover_only_registered_ordinary_groups_once=True, never_reregister_a_manual_attempt=True, sequential_validate_before_next_request=True,
            ordinary_batch_settles_then_stops_on_new_unresolved=True, preserve_all_parent_valid_lines_byte_for_byte=True,
            preserve_all_parent_unknown_originals=True, canonical_rederived_from_fixed_base_and_complete_working=True),
        budget=dict(new_segment_physical_limit=31720, parent_segment_spent=280, total_physical_limit=32000,
            conservative_full_segment_bound=data["bound"], whole_experiment_bound=data["bound"] + 280, no_limit_increase=True),
        error_artifact_directory=str(Path(data["plan"]["config"]["artifact_dir"]) / (str(data["stage_id"]) + "_judge_http_errors")), additional_API_calls_at_prepare=0)
    grade.atomic_save(output / "incident.json", incident)
    sources = dict(old["sources"])
    sources.update({str(path.resolve()): sha(path) for path in (Path(__file__), protocol, registration, *requested)})
    sealed = dict(old["sealed_parent_artifacts"])
    sealed.update({path: spec["sha256"] for path, spec in data["registration"]["sealed_parent_files"].items()})
    sealed.update(data["private_evidence"])
    supplement = dict(version="T029_explicit_manual_judge_stage_supplement_v1", created_utc=now(), plan_sha256=ph,
        generation_root=str(GENERATION_ROOT), parent_output=str(parent), view_output=str(output), stage_id=data["stage_id"], parent_kind=data["parent_kind"],
        sources=sources, sealed_parent_artifacts=sealed, prior_supplement_sha256=sha(parent / "supplement_freeze.json"),
        original_bindings={name: sha(GENERATION_ROOT / name) for name in ("plan.json", "freeze.json", "cohort.jsonl", "grading_freeze.json")},
        incident_sha256=sha(output / "incident.json"), links_manifest_sha256=sha(output / "links_manifest.json"),
        pending_case_sha256=sha(output / "pending_case.json"), selected_cases_sha256=sha(output / "selected_cases.json"),
        original_working_sha256=checksum(data["working"]), sealed_mechanism_bindings=old["sealed_mechanism_bindings"],
        sealed_error_evidence=old["sealed_error_evidence"], known_failed_request_ids=incident["known_failed_request_ids"],
        known_unusable_HTTP_success_request_ids=unusable, known_truncated_response_usage=incident["known_truncated_response_usage"],
        usage_unreported_request_ids=data["usage_unknown"], ordinary_judge_workers=incident["ordinary_judge_workers"], additional_API_calls_before_supplement_freeze=0)
    grade.atomic_save(output / "supplement_freeze.json", supplement)
    return check(registration, output)


def working_snapshot(output, sync=False):
    incident = read_json(output / "incident.json")
    data = read_bytes(output / WORKING)
    rows, lines = rows_from(data), data.splitlines(keepends=True)
    unknown = [(row, raw) for row, raw in zip(rows, lines) if not valid(row)]
    write_bytes(output / "unresolved_working_scores.jsonl", b"".join(raw for _, raw in unknown))
    starts, ends = journal(read_bytes(output / "judge_requests.jsonl"))
    state = dict(created_utc=now(), unresolved_keys=[list(grade.result_key(row)) for row, _ in unknown], unresolved_score_rows=len(unknown),
        physical_in_flight=sorted(starts.keys() - ends.keys()), source_working_sha256=checksum(data), no_forced_zero=True, no_automatic_retry=True,
        new_failed_request_ids=[rid for rid, end in ends.items() if rid > incident["parent_journal"]["starts"] and end.get("success") is not True])
    grade.atomic_save(output / "unresolved_working_state.json", state)
    if sync:
        desired = derive(read_bytes(Path(incident["canonical_base"]["path"])), data)
        if read_bytes(output / "judgments.jsonl") != desired:
            write_bytes(output / "judgments.jsonl", desired)
    return data, rows, state


def replay_rows(output, incident, starts, ends, groups=None):
    with redirect_stdout(io.StringIO()):
        return v1.recovery_rows(output, dict(incident, recovery_requests=groups or incident["recovery_requests"]), starts, ends)


def check(registration, output):
    output, registration = paths(output, registration)
    if not output.exists():
        return dict(prepared=False, API_client_constructed=False, additional_API_calls_by_check=0, source_sha256=sha(__file__))
    incident, supp = (read_json(output / name) for name in ("incident.json", "supplement_freeze.json"))
    need(Path(incident["view_output"]) == output and incident["root_registration"] == dict(path=str(registration), sha256=sha(registration)), "Stage registration/output differs")
    for path, expected in {**supp["sources"], **supp["sealed_parent_artifacts"]}.items():
        need(sha(path) == expected, "Frozen source or closed parent changed: " + path)
    for name, field in (("incident.json", "incident_sha256"), ("links_manifest.json", "links_manifest_sha256"), ("pending_case.json", "pending_case_sha256"), ("selected_cases.json", "selected_cases_sha256")):
        need(sha(output / name) == supp[field], "Frozen stage contract changed: " + name)
    for name, expected in supp["original_bindings"].items():
        need(sha(GENERATION_ROOT / name) == sha(output / name) == expected, "Original generation/grading contract changed")
    need(scope.error_evidence(read_json(scope.REGISTRATION)) == supp["sealed_error_evidence"] == incident["sealed_error_evidence"], "Original private0095 HTTP evidence changed")
    need(supp["additional_API_calls_before_supplement_freeze"] == incident["additional_API_calls_at_prepare"] == 0, "Stage freeze must precede its API calls")
    links = read_json(output / "links_manifest.json")
    for item in links["links"]:
        path = output / item["name"]
        need(path.is_symlink() and os.readlink(path) == item["relative_target"] and path.resolve() == (GENERATION_ROOT / item["name"]).resolve(), "Generation link differs")
    for name in links["own_outputs"]:
        need(not (output / name).is_symlink() and (output / name).resolve().is_relative_to(output), "Owned output escapes its stage")
    need(not any((output / name).exists() for name in ("metrics.json", "independent_statistics.json", "final_audit.json", "per_case_contributions.csv")), "Ordinary stages never create statistics or full completion")
    original = read_bytes(output / ORIGINAL_WORKING)
    need(checksum(original) == supp["original_working_sha256"] == incident["parent_working"]["sha256"], "Permanent complete original working snapshot changed")
    ledger = read_bytes(output / "judge_requests.jsonl")
    parent = Path(incident["parent_output"])
    need(ledger.startswith(read_bytes(parent / "judge_requests.jsonl")), "Every physical ancestor event must remain the byte prefix")
    starts, ends = journal(ledger)
    m, groups = incident["parent_journal"]["starts"], incident["recovery_requests"]
    need(starts.keys() == ends.keys() == set(range(1, len(starts) + 1)) and len(starts) <= min(31720, incident["budget"]["conservative_full_segment_bound"]), "All requests must be settled within the unchanged budget")
    private_evidence_bindings(ends)
    need({rid for rid, end in ends.items() if end.get("success") is not True} == set(incident["known_failed_request_ids"]), "New failed request: inspect and stop; no retry")
    need(checksum(read_bytes(BASE)) == incident["canonical_base"]["sha256"], "Original canonical base changed")
    restored = (output / "transport_recovery_complete.json").is_file()
    replacements, stopped = {}, False
    freeze_unix = datetime.fromisoformat(supp["created_utc"]).timestamp()
    for index, group in enumerate(groups, 1):
        rid = group["recovery_request_id"]
        need(rid == m + index, "Manual requests must use the continuous registered IDs")
        if rid not in starts:
            stopped = True
            continue
        need(not stopped and starts[rid]["label"] == group["recovery_label"] and starts[rid]["payload"] == group["payload"]
             and starts[rid]["payload_sha256"] == group["payload_sha256"] and starts[rid]["sdk_max_retries"] == 0
             and starts[rid]["unix"] >= freeze_unix and (index == 1 or starts[rid]["unix"] >= ends[rid - 1]["unix"]), "Manual recovery is not the exact sequential once-only frozen request")
        replacements.update(replay_rows(output, incident, starts, ends, [group]))
    working, rows, state = working_snapshot(output)
    old_lines, lines = original.splitlines(keepends=True), working.splitlines(keepends=True)
    need(len(lines) >= len(old_lines), "Original working prefix cannot be truncated")
    affected = {entry["line"] for group in groups for entry in group["affected_scores"]}
    for line, raw in enumerate(old_lines, 1):
        if not restored or line not in affected:
            need(lines[line - 1] == raw, "An existing parent verdict or original pending row changed")
        else:
            need(line in replacements and {k: v for k, v in rows[line - 1].items() if k != "utc"} == {k: v for k, v in replacements[line].items() if k != "utc"}, "Recovered row differs from the actual stored evaluator response")
    if restored:
        completion = read_json(output / "transport_recovery_complete.json")
        need(len(replacements) == len(affected) and completion["completed"] is True and completion["actual_recovery_requests"] == len(groups)
             and completion["recovery_request_ids"] == list(range(m + 1, m + len(groups) + 1)) and completion["resolved_logical_scores"] == len(affected)
             and completion["incident_sha256"] == sha(output / "incident.json") and completion["supplement_freeze_sha256"] == sha(output / "supplement_freeze.json")
             and completion["initial_resolved_working_sha256"] == checksum(b"".join(lines[:len(old_lines)]))
             and completion["initial_resolved_canonical_sha256"] == checksum(derive(read_bytes(BASE), b"".join(lines[:len(old_lines)])))
             and completion["recovery_ledger_sha256"] == checksum(b"".join(raw for raw in ledger.splitlines(keepends=True) if json.loads(raw)["request_id"] <= m + len(groups))), "Stage recovery completion differs")
        need(not state["unresolved_keys"], "New ordinary unknowns require inspection and a separately registered future stage")
    else:
        need(working == original and len(starts) <= m + len(groups), "Ordinary continuation cannot precede complete single-attempt recovery")
    ids, expected, selected = scope.selection(read_json(output / "plan.json"))
    for rid, start in starts.items():
        if rid <= m + len(groups):
            continue
        parts = start["label"].split(":")
        need(restored and len(parts) == 4 and parts[:2] == ["T029", incident["plan_sha256"]] and parts[2] in ids
             and start["sdk_max_retries"] == 0 and start["payload_sha256"] == grade.digest(start["payload"]), "New request is outside selected ordinary judging")
        choice = ends[rid]["response"]["choices"][0]
        decoded = json.loads(choice["message"]["content"].strip())
        value = decoded.get("binary_correctness") if isinstance(decoded, dict) else None
        need(choice["finish_reason"] != "length" and type(value) in (int, float) and value in (0, 1), "New ordinary response is unusable; stop without another request")
    need(read_bytes(output / "judgments.jsonl") == derive(read_bytes(BASE), working), "Canonical must cover all actual working rows, including previously existing null positions")
    engine = grade.Engine(arguments(output))
    need(engine.selected() == selected and len(engine.scores) == len(rows), "Selected scope or unique working keys differ")
    old_keys = {grade.result_key(row) for row in rows_from(original)}
    need(all(key[0] != scope.BLOCKED_CASE for key in engine.scores.keys() - old_keys), "This stage cannot add any0095 verdict")
    canonical_rows = rows_from(read_bytes(output / "judgments.jsonl"))
    proof = dict(version="T029_manual_judge_stage_preflight_v1", created_utc=now(), passed=True, prepared=True, plan_sha256=engine.ph, stage_id=incident["stage_id"],
        incident_sha256=sha(output / "incident.json"), supplement_freeze_sha256=sha(output / "supplement_freeze.json"), source_sha256=sha(__file__),
        recovery_complete=restored, physical_requests=len(starts), working_rows=len(rows), canonical_rows=len(canonical_rows), canonical_null_rows=sum(not valid(row) for row in canonical_rows),
        selected_expected_jobs=31798, selected_resolved_jobs=sum(key in selected and valid(row) for key, row in engine.scores.items()),
        selected_complete=selected <= engine.scores.keys() and not state["unresolved_keys"], frozen_engine_check=engine.execute(),
        study_complete=False, analysis_allowed=False, API_client_constructed=False, additional_API_calls_by_check=0)
    grade.atomic_save(output / "stage_preflight.json", proof)
    return proof


class StageJournal(scope.ScopedJournal):
    def __init__(self, path, limit, artifact_directory, ids, ph, incident, mode):
        super().__init__(path, limit, artifact_directory, ids, ph)
        self.incident, self.mode = incident, mode

    def request(self, client, label, kwargs):
        if self.mode == "recovery":
            groups = {group["recovery_label"]: group for group in self.incident["recovery_requests"]}
            need(label in groups, "Only explicitly registered original ordinary groups may be recovered")
            group = groups[label]
            need(self.count + 1 == group["recovery_request_id"] and kwargs == group["payload"] and grade.digest(kwargs) == group["payload_sha256"], "Reject undeclared recovery before allocation")
            return v2.ErrorCapturingJournal.request(self, client, label, kwargs)
        need(self.mode == "ordinary" and self.count >= self.incident["parent_journal"]["starts"] + len(self.incident["recovery_requests"]), "Ordinary grading cannot precede full explicit recovery")
        return super().request(client, label, kwargs)


def recover(registration, output, enabled, api_key_file, base_url):
    proof = check(registration, output)
    need(proof.get("prepared"), "Prepare and freeze the independent stage first")
    if not enabled or proof["recovery_complete"]:
        return dict(**proof, run_enabled=enabled, additional_API_calls_this_invocation=0)
    need(base_url == v2.BASE_URL, "Standing judge endpoint stays unchanged")
    incident = read_json(output / "incident.json")
    ids = scope.selection(read_json(output / "plan.json"))[0]
    ledger = StageJournal(output / "judge_requests.jsonl", 31720, incident["error_artifact_directory"], ids, proof["plan_sha256"], incident, "recovery")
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
            need(rid in ledger.ends and ledger.ends[rid].get("success") is True, "Manual recovery failed; stop before any remaining request")
            replay_rows(output, incident, ledger.starts, ledger.ends, [group])
        replacements = replay_rows(output, incident, ledger.starts, ledger.ends)
        original = read_bytes(output / ORIGINAL_WORKING).splitlines(keepends=True)
        write_bytes(output / WORKING, b"".join(v1.json_bytes(replacements[line]) if line in replacements else raw for line, raw in enumerate(original, 1)))
        working_snapshot(output, sync=True)
        grade.atomic_save(output / "transport_recovery_complete.json", dict(completed=True, created_utc=now(), plan_sha256=proof["plan_sha256"], stage_id=incident["stage_id"],
            incident_sha256=sha(output / "incident.json"), supplement_freeze_sha256=sha(output / "supplement_freeze.json"),
            recovery_request_ids=[group["recovery_request_id"] for group in incident["recovery_requests"]],
            original_unusable_request_ids=[group["failed_request_id"] for group in incident["recovery_requests"]],
            actual_recovery_requests=len(incident["recovery_requests"]), resolved_logical_scores=len(replacements),
            initial_resolved_working_sha256=sha(output / WORKING), initial_resolved_canonical_sha256=sha(output / "judgments.jsonl"), recovery_ledger_sha256=sha(output / "judge_requests.jsonl"),
            all_parent_valid_lines_preserved=True, all0095_rows_untouched=True, original_files_modified=False, SDK_automatic_retries=0))
        return dict(**check(registration, output), run_enabled=True, additional_API_calls_this_invocation=sent)
    except BaseException as exc:
        _, _, unknown = working_snapshot(output, sync=True)
        grade.atomic_save(output / "recovery_state.json", dict(stage="stopped_requires_inspection", updated_utc=now(), error_type=type(exc).__name__,
            unresolved=unknown, no_automatic_retry=True, no_remaining_manual_or_ordinary_calls=True))
        raise
    finally:
        if client is not None:
            client.close()


class StageEngine(v2.CapturingEngine):
    def __init__(self, args):
        output = args.plan.parent.resolve()
        need(output.parent == GENERATION_ROOT and args.scores == output / WORKING and args.judge_requests == output / "judge_requests.jsonl", "Stage engine owns only explicit sibling outputs")
        grade.Engine.__init__(self, args)
        ids, expected, selected = scope.selection(self.plan)
        need(args.sample_ids == ids and self.selected() == selected and all(valid(row) for row in self.scores.values()), "Only valid original non0095 selected judging may continue")
        incident = read_json(output / "incident.json")
        self.journal = StageJournal(args.judge_requests, self.plan["config"]["new_judge_limit"], incident["error_artifact_directory"], ids, self.ph, incident, "ordinary")
        import openai
        import httpx
        v2.quiet_HTTP_library_logs()


def merge_selected(registration, output):
    proof = check(registration, output)
    need(proof["recovery_complete"] and proof["selected_complete"] and proof["selected_resolved_jobs"] == 31798
         and proof["working_rows"] == 31815 and proof["canonical_rows"] == 31827 and proof["canonical_null_rows"] == 12, "Finish every original selected job before the awaiting stage")
    receipt = dict(created_utc=now(), stage="awaiting_manual_0095_recovery", plan_sha256=proof["plan_sha256"], selected_expected_jobs=31798,
        selected_resolved_jobs=31798, working_resolved_rows=31815, canonical_rows=31827, canonical_pending_null_rows=12, canonical_ungraded_rows=4,
        original_0095_valid_rows_preserved=17, original_0095_null_rows_preserved=12, no_0095_new_verdicts=True,
        canonical_sha256=sha(output / "judgments.jsonl"), working_sha256=sha(output / WORKING), ledger_sha256=sha(output / "judge_requests.jsonl"),
        supplement_freeze_sha256=proof["supplement_freeze_sha256"], study_complete=False, analysis_allowed=False)
    grade.atomic_save(output / "merge_receipt.json", receipt)
    grade.atomic_save(output / "grading_progress.json", dict(receipt, expected_full_jobs=31831, final_benchmark_cases=1091, state="awaiting_manual_0095_recovery"))
    return receipt


def run(registration, output, enabled, workers, api_key_file, base_url):
    proof = check(registration, output)
    need(proof.get("prepared"), "Prepare/freeze/independently check an explicit stage before starting")
    if not enabled:
        return dict(**proof, run_enabled=False)
    incident = read_json(output / "incident.json")
    need(proof["recovery_complete"] and workers == incident["ordinary_judge_workers"] and base_url == v2.BASE_URL, "Explicit recovery/registered-worker continuation gate differs")
    state = dict(pid=os.getpid(), started_utc=now(), plan_sha256=proof["plan_sha256"], supplement_freeze_sha256=proof["supplement_freeze_sha256"],
        selected_case_count=1090, selected_expected_jobs=31798, full_case_count=1091, full_expected_jobs=31831, ordinary_judge_workers=workers,
        no_0095_API=True, no_automatic_retry=True, study_complete=False, analysis_allowed=False)
    def status(stage, **extra):
        state.update(stage=stage, updated_utc=now(), **extra)
        grade.atomic_save(output / "grading_driver_state.json", state)
    try:
        if not proof["selected_complete"]:
            status("grade_selected_1090")
            grade.atomic_save(output / "grading_scope.json", dict(state, working_scores=str(output / WORKING), internal_grader_progress_scope="Selected31798 only; full study incomplete."))
            StageEngine(arguments(output, "grade", workers, True, api_key_file, base_url)).execute()
        working_snapshot(output, sync=True)
        merge_selected(registration, output)
        status("awaiting_manual_0095_recovery", selected_resolved_jobs=31798, working_rows=31815, canonical_rows=31827, canonical_null_rows=12,
            canonical_ungraded_rows=4, merge_receipt_sha256=sha(output / "merge_receipt.json"))
        return state
    except BaseException as exc:
        try:
            _, _, unknown = working_snapshot(output, sync=True)
        except BaseException as capture_exc:
            unknown = dict(sidecar_capture_error_type=type(capture_exc).__name__, inspect_full_original_logs=True)
        status("stopped_requires_inspection", error_type=type(exc).__name__, unresolved=unknown, message="Preserve all unknowns; no automatic retry, new stage, or0095 request.")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "recover", "run", "merge"))
    parser.add_argument("--incident", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--extra-source", type=Path, action="append", default=[])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--base-url", default=v2.BASE_URL)
    args = parser.parse_args()
    output, registration = paths(args.output, args.incident)
    need(args.workers > 0 and (not args.run or args.mode in ("recover", "run")), "Real requests require the explicit matching --run mode")
    if args.mode == "prepare":
        result = prepare(registration, output, args.protocol, args.extra_source)
    elif args.mode == "check" and not output.exists():
        result = check(registration, output)
    else:
        need(output.is_dir(), "No implicit stage preparation")
        with (output / ".judge_stage.lock").open("a") as lock, (output / "resolved_working_scores.lock").open("a") as work_lock, (output / "judgments.lock").open("a") as canonical_lock:
            for held in (lock, work_lock, canonical_lock):
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == "check":
                result = check(registration, output)
            elif args.mode == "recover":
                result = recover(registration, output, args.run, args.api_key_file, args.base_url)
            elif args.mode == "merge":
                result = merge_selected(registration, output)
            else:
                result = run(registration, output, args.run, args.workers, args.api_key_file, args.base_url)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
