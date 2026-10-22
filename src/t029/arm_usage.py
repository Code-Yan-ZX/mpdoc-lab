"""Describe actual T029_r2 per-arm logical usage and unique physical cost.

No client is instantiated, no correctness is judged, and no generation setting
is changed. Formal output requires every frozen generation/score and final
metrics. Explicit partial development output is confined to the artifact tree.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics

from src.t029 import runner as r

OUT = r.ROOT / "research/results/T029_r2"
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
STAGES = ("retrieval", "qa")


def digest(value):
    return r.sha(r.encoded(value))


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            value.update(chunk)
    return value.hexdigest()


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(n=0, total=0, mean=None, median=None, p90=None, minimum=None, maximum=None)
    position = (len(values) - 1) * .9
    left, right = math.floor(position), math.ceil(position)
    return dict(n=len(values), total=sum(values), mean=statistics.mean(values), median=statistics.median(values),
                p90=values[left] + (values[right] - values[left]) * (position - left),
                minimum=values[0], maximum=values[-1])


def label(value):
    return "<none>" if value is None else str(value)


def error_type(value):
    if not value:
        return "<none>"
    for line in reversed(str(value).splitlines()):
        match = re.match(r"^([A-Za-z_][\w.]*(?:Error|Exception|Failure|Interrupt|Violation|Unknown)|StopIteration|SystemExit)(?::|$)", line)
        if match:
            return match[1]
    return "UnclassifiedRecordedError"


def key(row):
    return row["sample_id"], int(row["replica"]), row["arm"]


def reported_usage(row):
    usage = row.get("usage") or (row.get("response") or {}).get("usage")
    return usage if isinstance(usage, dict) else None


def physical_cost(starts, ends):
    usage = [reported_usage(row) for row in ends.values()]
    usage = [value for value in usage if value is not None]
    return dict(physical_requests=len(starts), settled_requests=len(ends),
                unknown_request_ids=sorted(starts.keys() - ends.keys()), orphan_end_ids=sorted(ends.keys() - starts.keys()),
                failed_request_ids=[rid for rid, row in ends.items() if row.get("success") is False or row.get("outcome") == "unknown"],
                usage_known_requests=len(usage), **{field: sum(value.get(field, 0) or 0 for value in usage) for field in TOKEN_FIELDS},
                image_exposures=sum(row.get("image_count", 0) or 0 for row in ends.values()),
                by_stage=dict(Counter(row.get("stage", "judge") for row in starts.values())))


class Summary:
    def __init__(self, output, allow_partial=False):
        self.output, self.allow_partial = Path(output).resolve(), allow_partial
        self.snapshots = {}
        self.checks = Counter()

    def check(self, condition, message):
        self.checks[message.split(":", 1)[0]] += 1
        if not condition:
            raise AssertionError(message)

    def rows(self, path):
        """Capture a locked append-only prefix and its byte identity."""
        path = Path(path)
        if not path.exists():
            self.snapshots[str(path)] = dict(exists=False, rows=0, bytes=0, sha256=None)
            return []
        parsed, checksum, byte_count = [], hashlib.sha256(), 0
        with path.open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH)
            for raw in handle:
                self.check(raw.endswith(b"\n"), "complete_locked_JSONL_line:" + str(path))
                checksum.update(raw)
                byte_count += len(raw)
                if raw.strip():
                    parsed.append(json.loads(raw))
        self.snapshots[str(path)] = dict(exists=True, rows=len(parsed), bytes=byte_count, sha256=checksum.hexdigest())
        return parsed

    def journal(self, path, start, end, identity):
        starts, ends = {}, {}
        for row in self.rows(path):
            self.check(row["event"] in (start, end), "known_journal_event:" + str(path))
            target = starts if row["event"] == start else ends
            self.check(row[identity] not in target, "unique_journal_event:" + str(path))
            target[row[identity]] = row
        self.check(ends.keys() <= starts.keys(), "no_orphan_journal_ends:" + str(path))
        return starts, ends

    def input_activation(self, plan, cases, results, logical):
        """Describe actual replica1 requests along every frozen simple edge."""
        cubes, edge_count = {}, 0
        for cube_name, cube in plan["cubes"].items():
            factors, cells = cube["factors"], cube["cells"]
            edges = {}
            for changed, factor in enumerate(factors):
                other_positions = [i for i in range(len(factors)) if i != changed]
                for values in itertools.product((0, 1), repeat=len(other_positions)):
                    bits = [0] * len(factors)
                    for position, value in zip(other_positions, values):
                        bits[position] = value
                    low_cell = "".join(map(str, bits))
                    bits[changed] = 1
                    high_cell = "".join(map(str, bits))
                    low_arm, high_arm = cells[low_cell], cells[high_cell]
                    background = {factors[i]: value for i, value in zip(other_positions, values)}
                    edge_id = factor + "|" + ",".join(name + str(value) for name, value in background.items())
                    nav, presence, qa, pages, images, path = (Counter() for _ in range(6))
                    comparisons = []
                    for sid in sorted(cases):
                        left_key, right_key = (sid, 1, low_arm), (sid, 1, high_arm)
                        if left_key not in results or right_key not in results:
                            continue
                        left_result, right_result = results[left_key], results[right_key]
                        self.check(all(left_result[field] == right_result[field] for field in ("sample_id", "replica", "seed", "gpu_id", "endpoint")),
                                   "activation_same_case_replica_seed_GPU:" + cube_name + edge_id + sid)
                        left, right = logical[left_key], logical[right_key]
                        left_nav, right_nav = left["retrieval"], right["retrieval"]
                        nav_same = left_nav["request_sha256"] == right_nav["request_sha256"]
                        self.check(nav_same == (left_nav["physical_request_id"] == right_nav["physical_request_id"]),
                                   "activation_navigation_body_alias_equivalence:" + cube_name + edge_id + sid)
                        nav["same" if nav_same else "different"] += 1
                        left_qa, right_qa = left.get("qa"), right.get("qa")
                        presence_key = "both" if left_qa and right_qa else "left_only" if left_qa else "right_only" if right_qa else "neither"
                        presence[presence_key] += 1
                        comparison = dict(sample_id=sid, nav_request_sha256=[left_nav["request_sha256"], right_nav["request_sha256"]],
                                          nav_physical_request_ids=[left_nav["physical_request_id"], right_nav["physical_request_id"]],
                                          QA_presence=presence_key)
                        if left_qa and right_qa:
                            qa_same = left_qa["request_sha256"] == right_qa["request_sha256"]
                            self.check(qa_same == (left_qa["physical_request_id"] == right_qa["physical_request_id"]),
                                       "activation_QA_body_alias_equivalence:" + cube_name + edge_id + sid)
                            qa["same" if qa_same else "different"] += 1
                            pages["same" if left_result["pages_for_qa"] == right_result["pages_for_qa"] else "different"] += 1
                            images["same" if left_qa["image_count"] == right_qa["image_count"] else "different"] += 1
                            if nav_same and qa_same:
                                path["same_navigation_and_QA_payload"] += 1
                            comparison.update(QA_request_sha256=[left_qa["request_sha256"], right_qa["request_sha256"]],
                                              QA_physical_request_ids=[left_qa["physical_request_id"], right_qa["physical_request_id"]],
                                              QA_page_sequences=[left_result["pages_for_qa"], right_result["pages_for_qa"]],
                                              QA_image_counts=[left_qa["image_count"], right_qa["image_count"]])
                        elif not left_qa and not right_qa and nav_same:
                            path["same_navigation_both_without_QA"] += 1
                        comparisons.append(comparison)
                    observed = len(comparisons)
                    self.check(sum(nav.values()) == sum(presence.values()) == observed
                               and sum(qa.values()) == sum(pages.values()) == sum(images.values()) == presence["both"],
                               "activation_pair_denominators:" + cube_name + edge_id)
                    if not self.allow_partial:
                        self.check(observed == len(cases), "activation_full1091_edge:" + cube_name + edge_id)
                    edges[edge_id] = dict(factor=factor, background=background, left_cell=low_cell, right_cell=high_cell,
                        left_arm=low_arm, right_arm=high_arm, expected_pairs=len(cases), observed_complete_pairs=observed,
                        unobserved_pairs=len(cases) - observed,
                        navigation_payload={name: nav[name] for name in ("same", "different")},
                        QA_request_presence={name: presence[name] for name in ("both", "left_only", "right_only", "neither")},
                        QA_payload_when_both={name: qa[name] for name in ("same", "different")},
                        QA_page_sequence_when_both={name: pages[name] for name in ("same", "different")},
                        QA_image_count_when_both={name: images[name] for name in ("same", "different")},
                        same_navigation_and_QA_payload=path["same_navigation_and_QA_payload"],
                        same_navigation_both_without_QA=path["same_navigation_both_without_QA"],
                        comparison_records_sha256=digest(comparisons))
                    edge_count += 1
            cubes[cube_name] = dict(factors=factors, edges=edges)
        self.check(edge_count == 56, "all_three_cubes_56_simple_edges")
        return dict(replica=1, expected_pairs_per_edge=len(cases), simple_edges=edge_count, cubes=cubes,
            interpretation="Counts describe actual input activation, not correctness or universal module usefulness. Identical normalized full HTTP bodies must share a physical request within the same case/replica/GPU/stage. Both-without-QA is reported separately from identical QA input; pending jobs are excluded rather than treated as no-QA.",
            QA_sequence_semantics="Ordered page labels and image exposure counts preserve duplicates. Payload comparison includes parameters, text, and canonical PNG bytes, not just messages.")

    def run(self):
        output, check = self.output, self.check
        plan_bytes = (output / "plan.json").read_bytes()
        plan, ph = json.loads(plan_bytes), r.sha(plan_bytes)
        freeze = json.loads((output / "freeze.json").read_text())
        check(freeze["plan_sha256"] == ph, "plan_freeze_identity")
        cohort = self.rows(output / "cohort.jsonl")
        check(cohort == plan["cases"] and self.snapshots[str(output / "cohort.jsonl")]["sha256"] == freeze["cohort_sha256"], "cohort_identity")
        cases = {case["sample_id"]: case for case in cohort}
        expected = {(sid, int(rep), arm) for sid, case in cases.items() for rep, arms in case["replica_arms"].items() for arm in arms}
        directories = sorted({(rep, arm) for _, rep, arm in expected})
        check(len(cases) == 1091 and len(expected) == plan["expected_jobs"] == 31831, "frozen_full_denominator")
        results = {}
        for rep, arm in directories:
            for row in self.rows(r.job_dir(output, arm, rep) / "results.jsonl"):
                k = key(row)
                check(k in expected and k not in results and k[1:] == (rep, arm), "unique_planned_result:" + str(k))
                check(row["plan_sha256"] == ph and row["input"] == cases[k[0]]["input"], "result_plan_public_identity:" + str(k))
                check(row["seed"] == r.seed_for(plan["config"], cases[k[0]], rep)
                      and row["gpu_id"] == r.assigned_gpu(cases[k[0]], rep)
                      and row["endpoint"] == r.endpoint_for(plan["config"], cases[k[0]], rep), "result_frozen_execution_assignment:" + str(k))
                results[k] = row
        score_keys, unresolved, deferred_scores = set(), [], 0
        for score in self.rows(output / "judgments.jsonl"):
            k = key(score)
            check(k in expected and k not in score_keys and score["plan_sha256"] == ph, "unique_planned_score_identity:" + str(k))
            score_keys.add(k)
            if score.get("unresolved_judge") or type(score.get("score")) not in (int, float) or score.get("score") not in (0, 1):
                unresolved.append(k)
            if k not in results:
                check(self.allow_partial, "score_generation_present_in_snapshot:" + str(k))
                deferred_scores += 1
                continue
            row, case = results[k], cases[k[0]]
            fingerprint = digest(dict(sample_id=k[0], replica=k[1], arm=k[2], input=case["input"], analysis_input=case["analysis_input"],
                                      predicted_answer=row["predicted_answer"], execution_status=row["execution_status"], plan_sha256=ph,
                                      seed=row["seed"], gpu_id=row["gpu_id"], endpoint=row["endpoint"], trace_sha256=row["trace_sha256"],
                                      logical_physical_bindings=row["logical_physical_bindings"]))
            check(score["generation_fingerprint"] == fingerprint, "score_generation_fingerprint:" + str(k))
        complete = set(results) == expected and score_keys == expected and not unresolved
        if not self.allow_partial:
            check(complete, "all31831_generations_and_resolved_scores_required")
            sentinel = json.loads((output / "generation_complete.json").read_text())
            check(sentinel["completed"] is True and sentinel["plan_sha256"] == ph and sentinel["expected_jobs"] == len(expected), "whole_generation_complete")
        logical = {}
        for rep, arm in directories:
            starts, ends = self.journal(r.job_dir(output, arm, rep) / "requests.jsonl", "start", "end", "logical_id")
            for lid, row in ends.items():
                k, stage = key(row), row["stage"]
                check(k in expected and k[1:] == (rep, arm) and stage in STAGES, "logical_planned_stage:" + str(k))
                if k not in results:
                    check(self.allow_partial, "logical_has_terminal_result:" + str(k))
                    continue
                check(stage not in logical.setdefault(k, {}), "one_logical_request_per_stage:" + str(k))
                check(starts[lid]["request_sha256"] == row["request_sha256"] and row["plan_sha256"] == ph, "logical_start_end_binding:" + str(k))
                logical[k][stage] = row
            for lid, row in starts.items():
                if key(row) in results:
                    check(lid in ends, "terminal_job_logical_request_settled:" + str(key(row)))
        pstarts, pends = self.journal(output / "physical_requests.jsonl", "start", "end", "request_id")
        jstarts, jends = self.journal(output / "judge_requests.jsonl", "request_start", "request_end", "request_id")
        for rid, end in pends.items():
            start = pstarts[rid]
            check(all(start[field] == end[field] for field in ("sample_id", "arm", "replica", "stage", "seed", "gpu_id", "endpoint",
                                                             "plan_sha256", "request_sha256", "request_wire", "image_count", "images")),
                  "physical_start_end_request_binding:" + rid)
        for rid, end in jends.items():
            check(jstarts[rid]["label"] == end["label"], "judge_start_end_identity:" + str(rid))
        if not self.allow_partial:
            check(pstarts.keys() == pends.keys() and jstarts.keys() == jends.keys(), "all_physical_generation_and_judge_requests_settled")
            check(all(row.get("outcome") == "response_received" for row in pends.values()), "no_unknown_physical_generation_outcome")
        check(all(row["plan_sha256"] == ph for row in list(pstarts.values()) + list(pends.values())), "physical_plan_identity")
        index_path = output / "wire_audit_cache_index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else None
        if index:
            check(index["plan_sha256"] == ph and index["decoder_sha256"] == file_hash(r.ROOT / "src/t029/wire_audit_cache.py"), "independent_wire_cache_identity")
        wire_verified, wire_pending = set(), set()
        physical_claims = Counter()
        share_users = defaultdict(set)
        for k, stages in logical.items():
            for row in stages.values():
                share_users[row["physical_request_id"]].add(k)
        for k, row in results.items():
            stages = logical.get(k, {})
            check("retrieval" in stages, "terminal_job_has_navigation:" + str(k))
            trace_bytes = Path(row["trace_path"]).read_bytes()
            check(r.sha(trace_bytes) == row["trace_sha256"], "result_trace_hash:" + str(k))
            trace = json.loads(trace_bytes)
            check(trace["plan_sha256"] == ph and trace["input"] == row["input"] and trace["logical_physical_bindings"] == row["logical_physical_bindings"], "trace_result_binding:" + str(k))
            bindings = []
            for stage, event in stages.items():
                rid = event["physical_request_id"]
                check(rid in pends, "logical_physical_origin_exists:" + str(k) + stage)
                origin = pends[rid]
                check(event["request_wire"] == origin["request_wire"] and event["response_wire"] == origin["response_wire"]
                      and event["request_sha256"] == origin["request_sha256"] and event["usage"] == origin["usage"]
                      and event["choices"] == origin["choices"] and event["images"] == origin["images"], "logical_exact_origin_payload_usage_images:" + str(k) + stage)
                check(event["sample_id"] == origin["sample_id"] == k[0] and event["replica"] == origin["replica"] == k[1]
                      and event["stage"] == origin["stage"] and event["gpu_id"] == origin["gpu_id"] == row["gpu_id"]
                      and event["endpoint"] == origin["endpoint"] == row["endpoint"], "logical_cache_case_replica_GPU_scope:" + str(k) + stage)
                check(event["image_count"] == len(event["images"]) == len(event["image_provenance"]), "logical_actual_image_count:" + str(k) + stage)
                for image, provenance in zip(event["images"], event["image_provenance"]):
                    check(image["sha256"] == provenance["canonical_png_sha256"] and image["bytes"] == provenance["canonical_png_bytes"],
                          "original_to_actual_image_provenance_order:" + str(k) + stage)
                if event["physical"]:
                    physical_claims[rid] += 1
                    check(event["logical_id"] == origin["logical_id"], "physical_first_origin_binding:" + str(k) + stage)
                check(event["physical"] is not event["reused"], "physical_or_cached_exposure:" + str(k) + stage)
                bindings.append(dict(stage=stage, request_id=rid, reused=event["reused"], request_sha256=event["request_sha256"]))
                if rid not in wire_verified and rid not in wire_pending:
                    entry = (index or {}).get("entries", {}).get(rid)
                    if entry is None:
                        wire_pending.add(rid)
                    else:
                        data = Path(entry["path"]).read_bytes()
                        check(r.sha(data) == entry["sha256"] and entry["end_event_sha256"] == digest(origin), "verified_wire_metadata_hash:" + rid)
                        metadata = json.loads(data)
                        check(metadata["version"] == "T029_decoded_wire_v2" and metadata["decoder_sha256"] == index["decoder_sha256"]
                              and metadata["end_event_sha256"] == entry["end_event_sha256"]
                              and metadata["request_id"] == rid and metadata["usage"] == origin["usage"]
                              and metadata["choices_sha256"] == digest(origin.get("choices"))
                              and metadata["actual_request_sha256"] == origin["request_sha256"]
                              and [dict(sha256=image["png_sha256"], bytes=image["png_bytes"]) for image in metadata["images"]] == origin["images"],
                              "actual_wire_usage_and_images_binding:" + rid)
                        wire_verified.add(rid)
            check(bindings == row["logical_physical_bindings"], "result_actual_stage_binding:" + str(k))
            check(row["logical_calls"] == len(stages) and row["physical_calls"] == sum(event["physical"] for event in stages.values())
                  and row["reused_calls"] == sum(event["reused"] for event in stages.values()), "result_logical_physical_counts:" + str(k))
            for field in TOKEN_FIELDS:
                check(row[field] == sum((event.get("usage") or {}).get(field, 0) or 0 for event in stages.values() if event["physical"]), "result_physical_usage_check_only:" + str(k) + field)
            for field in TOKEN_FIELDS[:2]:
                check(row["logical_" + field] == sum((event.get("usage") or {}).get(field, 0) or 0 for event in stages.values()), "result_logical_usage:" + str(k) + field)
            check(row["logical_reading_pages"] == sum(event["image_count"] for event in stages.values()), "result_logical_page_count:" + str(k))
            qa = stages.get("qa")
            if qa:
                inputs = [event for event in trace["trace"] if event["event"] == "qa_input"]
                images = [event for event in trace["trace"] if event["event"] == "qa_images"]
                check(len(inputs) == len(images) == 1 and row["pages_for_qa"] == inputs[0]["pages_for_qa"] == images[0]["pages_for_qa"], "QA_page_labels_and_order_exact:" + str(k))
                check(inputs[0]["image_physical_pages"] == images[0]["image_physical_pages"] == row["pages_for_qa"], "QA_physical_page_sequence_exact:" + str(k))
                check(len(row["pages_for_qa"]) == qa["image_count"] and images[0]["image_sha256"] == [p["original_png_sha256"] for p in qa["image_provenance"]], "QA_actual_images_match_page_exposures:" + str(k))
        check(all(count == 1 for count in physical_claims.values()), "physical_origin_charged_at_most_once")
        if not self.allow_partial:
            check(not wire_pending and physical_claims.keys() == pstarts.keys(), "all_final_actual_wire_origins_covered")
        activation = self.input_activation(plan, cases, results, logical)
        replicas = {}
        for rep in sorted({k[1] for k in expected}):
            arms = {}
            for arm in plan["arms"]:
                planned = {k for k in expected if k[1:] == (rep, arm)}
                if not planned:
                    continue
                observed = sorted(planned & results.keys())
                entered = [k for k in observed if "qa" in logical[k]]
                stage_rows = {}
                for stage in STAGES:
                    records = [logical[k][stage] for k in observed if stage in logical[k]]
                    sums = {field: sum((event.get("usage") or {}).get(field, 0) or 0 for event in records) for field in TOKEN_FIELDS}
                    reported = {field: [event["usage"][field] for event in records if isinstance(event.get("usage"), dict) and event["usage"].get(field) is not None] for field in TOKEN_FIELDS}
                    per_case = {field: [0 if stage not in logical[k] else logical[k][stage]["usage"][field]
                                       for k in observed if stage not in logical[k] or (isinstance(logical[k][stage].get("usage"), dict) and logical[k][stage]["usage"].get(field) is not None)] for field in TOKEN_FIELDS}
                    stage_rows[stage] = dict(logical_calls=len(records), cache_hit_exposures=sum(event["reused"] for event in records),
                        exposures_shared_with_other_observed_arms=sum(len(share_users[event["physical_request_id"]]) > 1 for event in records),
                        reported_tokens=sums, tokens_per_call_with_reported_usage={field: distribution(values) for field, values in reported.items()},
                        tokens_per_observed_terminal_case={field: distribution(values) for field, values in per_case.items()},
                        unreported_usage_calls=sum(reported_usage(event) is None for event in records),
                        unreported_token_field_calls={field: len(records) - len(values) for field, values in reported.items()},
                        actual_image_exposures=distribution([event["image_count"] for event in records]),
                        HTTP_status_counts=dict(Counter(label(event.get("status_code")) for event in records)),
                        finish_reason_counts=dict(Counter(label((event.get("choices") or [{}])[0].get("finish_reason")) for event in records)))
                failures = [results[k] for k in observed if results[k]["execution_status"] == "failed"]
                arms[arm] = dict(expected_cases=len(planned), observed_terminal_cases=len(observed), unobserved_cases=len(planned) - len(observed),
                    entered_QA_cases=len(entered), not_entered_QA_among_observed_cases=len(observed) - len(entered),
                    QA_pages_per_observed_terminal_case=distribution([logical[k].get("qa", {}).get("image_count", 0) for k in observed]),
                    QA_pages_conditional_on_QA_call=distribution([logical[k]["qa"]["image_count"] for k in entered]),
                    stages=stage_rows, execution_status_counts=dict(Counter(results[k]["execution_status"] for k in observed)),
                    final_finish_reason_counts=dict(Counter(label(results[k].get("final_finish_reason")) for k in observed)),
                    extraction_reason_counts=dict(Counter(label(results[k]["final_extraction"].get("reason")) for k in observed)),
                    failure_extraction_reason_counts=dict(Counter(label(row["final_extraction"].get("reason")) for row in failures)),
                    recorded_error_type_counts=dict(Counter(error_type(results[k].get("error")) for k in observed)),
                    pre_QA_recorded_error_type_counts=dict(Counter(error_type(results[k].get("error")) for k in observed if "qa" not in logical[k])))
            replicas[str(rep)] = dict(expected_cases=len({k[0] for k in expected if k[1] == rep}),
                                      expected_jobs=sum(value["expected_cases"] for value in arms.values()), arms=arms)
        generation, judge = physical_cost(pstarts, pends), physical_cost(jstarts, jends)
        physical_by_stage = {stage: physical_cost({rid: event for rid, event in pstarts.items() if event["stage"] == stage},
                                                  {rid: event for rid, event in pends.items() if event["stage"] == stage}) for stage in STAGES}
        metrics_path = output / "metrics.json"
        compared = False
        metrics_sha = None
        if metrics_path.exists():
            metrics_bytes = metrics_path.read_bytes()
            metrics = json.loads(metrics_bytes)
            if not self.allow_partial:
                check(metrics["plan_sha256"] == ph and all(metrics[field] == len(expected) for field in ("generated_jobs", "scored_jobs", "resolved_scores")), "final_metrics_complete")
                for group, computed in (("generation", generation), ("judge", judge)):
                    for field, value in computed.items():
                        check(metrics["costs"][group][field] == value, "physical_cost_matches_final_metrics:" + group + field)
                compared, metrics_sha = True, r.sha(metrics_bytes)
        if not self.allow_partial:
            check(compared, "final_metrics_cost_comparison_required")
        check((output / "plan.json").read_bytes() == plan_bytes, "plan_unchanged_during_summary")
        proof = dict(version="T029_descriptive_arm_usage_v1", created_utc=datetime.now(timezone.utc).isoformat(),
            plan_sha256=ph, freeze_sha256=file_hash(output / "freeze.json"), source_sha256=file_hash(__file__),
            formal_output=not self.allow_partial, complete_generation_and_score_coverage=complete,
            coverage=dict(expected_jobs=len(expected), observed_terminal_jobs=len(results), scored_jobs_in_later_snapshot=len(score_keys),
                          scored_observed_terminal_jobs=len(score_keys & results.keys()), deferred_later_score_rows=deferred_scores,
                          unresolved_score_count=len(unresolved), actual_wire_metadata_verified_requests=len(wire_verified),
                          actual_wire_metadata_pending_request_ids=sorted(wire_pending),
                          generation_in_flight_request_ids=sorted(pstarts.keys() - pends.keys()),
                          generation_known_unknown_outcome_ids=[rid for rid, event in pends.items() if event.get("outcome") == "unknown"]),
            replicas=replicas, actual_input_activation=activation,
            global_fresh_physical_cost=dict(generation=generation, generation_by_stage=physical_by_stage, judge=judge),
            physical_cost_matches_final_metrics=compared, metrics_sha256=metrics_sha,
            actual_wire_metadata_bindings_digest=digest({rid: index["entries"][rid] for rid in sorted(wire_verified)}) if index else None,
            conventions=dict(method_usage="Logical token/image exposures including cached completions; no per-arm first-requester bill is presented as method cost.",
                experiment_cost="Unique global physical request IDs; replica2/3 included here and reported separately by arm.",
                denominator="Replica1 expected_n=1091 per arm. Partial tables use observed terminal jobs and report unobserved jobs separately; missing pending jobs are never filled as zero.",
                QA_pages="Count actual images sent in a QA request, preserving duplicate page labels and order. No QA call contributes zero only to the observed-case distribution.",
                missing_usage="Token totals sum reported fields; unreported usage is counted and excluded from token distributions rather than imputed.",
                P90="Linear interpolation at (n-1)*0.90; median is the conventional sample median.",
                failures="Execution status, extraction reason, finish reason and recorded error class are distinct dimensions; length alone is not defined as failure.",
                old_attempt="Interrupted T029 outputs excluded; its costs are reported separately by recovery_final_audit total_cost.json.",
                partial_snapshot="Each append log is read under flock. A live partial report binds captured prefixes, not a single global instant."),
            assertions=sum(self.checks.values()), assertion_namespaces=dict(self.checks), input_snapshots=self.snapshots,
            no_API_calls=True, no_new_judging=True, no_new_effect_tests=True)
        return proof, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    formal = directory / "arm_usage.json"
    if args.allow_partial:
        if args.output is None:
            parser.error("--allow-partial requires an explicit artifact-tree --output")
        plan = json.loads((directory / "plan.json").read_text())
        target = args.output.resolve()
        if target == formal or not target.is_relative_to(r.resolve(plan["config"]["artifact_dir"])):
            parser.error("Partial output must be inside the plan's artifact directory and cannot overwrite formal arm_usage.json")
    else:
        target = args.output.resolve() if args.output else formal
        if target != formal:
            parser.error("Formal output must be <directory>/arm_usage.json")
    summary, _ = Summary(directory, args.allow_partial).run()
    r.save(target, summary)
    print(json.dumps(dict(output=str(target), formal_output=summary["formal_output"], coverage=summary["coverage"],
                          assertions=summary["assertions"], source_sha256=summary["source_sha256"])))


if __name__ == "__main__":
    main()
