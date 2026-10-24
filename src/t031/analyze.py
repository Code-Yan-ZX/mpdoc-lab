"""CPU-only, rerunnable mechanical analysis of partial or complete T031 outputs.

No model calls, judge calls, accuracy estimates, or writes to frozen inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics

from src.t030.core import ROOT, apply_output, canonical, digest, parse_json, save, semantic_records, sha

DEFAULT_OUT = ROOT / "research/results/T031"
MASS_KEYS = ("empty_event_mass", "edit_event_mass", "other_mass", "conditional_edit_mass")


def training_supervision():
    """Count actual encoded targets; coefficients are not measured gradient norms."""
    import torch
    from src.t030.train import encode_row, load_processor
    torch.set_num_threads(4)
    processor = load_processor()
    report = {"normalization": "CE mean over answer tokens within each single example, then loss/4 accumulated over four examples per optimizer update",
        "formula": "L_update = (1/4) sum_i [(1/T_i) sum_t CE(i,t)]",
        "sample_weights": "Each example has equal explicit scalar weight 1/4 within its update; over the once-seen 256-row epoch its normalized coefficient is 1/256. Token i,t has coefficient 1/(4*T_i) within its update.",
        "interpretation": "These are objective coefficients, not measured gradient contributions. Gradient vectors, clipping and AdamW prevent attributing parameter movement by token count or sample count alone. The saved train log has only four-example mean loss, so mode-specific CE cannot be recovered from it.",
        "source_sha256": sha(ROOT / "src/t030/train.py"), "conditions": {}}
    for condition in ("ordinary_data", "intervention_data"):
        path = ROOT / "research/results/T030/training" / (condition + ".jsonl")
        data = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        groups, details = defaultdict(list), []
        for row in data:
            _, targets, _, stats = encode_row(processor, row)
            mode = row["metadata"]["output_mode"]
            if mode == "patch":
                empty = json.loads(row["answer"])["edits"] == []
            else:
                empty = canonical(row["metadata"]["draft"]) == canonical(row["metadata"]["correct_records"])
            detail = {"id": row["id"], "mode": mode, "patch_equivalent": "empty" if empty else "nonempty",
                      "corruption_type": row["metadata"]["corruption_type"], "target_tokens": stats["target_tokens"],
                      "first_target_token_ids": targets[0, :8].tolist()}
            details.append(detail)
            groups[(mode, detail["patch_equivalent"])].append(detail)
        tokens = sum(r["target_tokens"] for r in details)
        train_log = ROOT / "research/results/T030/training_runs" / condition / "train_log.jsonl"
        log = [json.loads(s) for s in train_log.read_text().splitlines() if s.strip()]
        assert tokens == sum(r["target_tokens"] for r in log)
        assert Counter(r["id"] for r in details) == Counter(sid for r in log for sid in r["ids"])
        summary = []
        for (mode, equivalent), values in groups.items():
            lengths = [r["target_tokens"] for r in values]
            summary.append({"mode": mode, "patch_equivalent": equivalent, "examples": len(values),
                "target_tokens": sum(lengths), "target_token_share": sum(lengths)/tokens,
                "explicit_example_objective_share": len(values)/len(data),
                "target_length_min": min(lengths), "target_length_max": max(lengths),
                "target_length_mean": statistics.mean(lengths),
                "per_token_coefficient_within_update_min": 1/(4*max(lengths)),
                "per_token_coefficient_within_update_max": 1/(4*min(lengths))})
        patches = [r for r in details if r["mode"] == "patch"]
        common = []
        for position in range(min(len(r["first_target_token_ids"]) for r in patches)):
            ids = {r["first_target_token_ids"][position] for r in patches}
            if len(ids) != 1:
                break
            common.append(next(iter(ids)))
        decision_position = len(common)
        branch = {}
        for category in ("empty", "nonempty"):
            members = [r for r in patches if r["patch_equivalent"] == category]
            ids = sorted({r["first_target_token_ids"][decision_position] for r in members})
            branch[category] = {"examples": len(members), "first_divergent_token_ids": ids,
                "decoded_first_divergent_tokens": processor.tokenizer.batch_decode([[i] for i in ids]),
                "summed_decision_token_ce_coefficients_across_updates": sum(1/(4*r["target_tokens"]) for r in members)}
        assert not set(branch["empty"]["first_divergent_token_ids"]) & set(branch["nonempty"]["first_divergent_token_ids"])
        empty_weight, edit_weight = [branch[k]["summed_decision_token_ce_coefficients_across_updates"] for k in ("empty", "nonempty")]
        report["conditions"][condition] = {"data_sha256": sha(path), "train_log_sha256": sha(train_log),
            "examples": len(data), "unique_sources": len({r["source_id"] for r in data}),
            "target_tokens": tokens, "matches_actual_train_log_tokens_and_sample_ids": True,
            "by_mode_and_patch_equivalent": summary,
            "rewrite_token_share": sum(r["target_tokens"] for r in details if r["mode"] == "rewrite")/tokens,
            "rewrite_explicit_example_objective_share": sum(r["mode"] == "rewrite" for r in details)/len(data),
            "patch_first_divergent_token_supervision": {"common_actual_target_token_prefix": common,
                "first_divergent_position_zero_based": decision_position, "classes": branch,
                "empty_to_nonempty_summed_ce_coefficient_ratio": empty_weight/edit_weight,
                "empty_share_of_summed_branch_ce_coefficients": empty_weight/(empty_weight+edit_weight),
                "limit": "An explicit scalar CE coefficient imbalance at the actual target-token branch. It does not measure realized gradient norms, prove a learned shortcut, or establish the cause of real-document NOOPs."},
            "per_example": details}
    report["cuda_initialized"] = torch.cuda.is_initialized()
    assert not report["cuda_initialized"]
    report["status"] = "PASS"
    return report


def read_snapshot(path, snapshots):
    path = Path(path)
    if not path.exists():
        snapshots[path.name] = {"exists": False, "rows": 0}
        return []
    raw = path.read_bytes()
    records, incomplete_tail = [], False
    lines = raw.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                incomplete_tail = True
            else:
                raise
    snapshots[path.name] = {"exists": True, "rows": len(records), "bytes": len(raw),
                           "sha256": hashlib.sha256(raw).hexdigest(), "incomplete_tail": incomplete_tail}
    return records


def prefix_key(request):
    return digest({k: v for k, v in request.items() if k not in ("max_tokens", "prefix")})


def execution_costs(jobs, responses, gen_calls, prefix_calls, starts, ends, issues):
    """Account physical invocations, including separate diagnostic prefills."""
    from transformers import AutoTokenizer
    from src.t030.core import MODEL
    from src.t031.diagnose import ACTION_PREFIX
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    action_ids = tokenizer.encode(ACTION_PREFIX, add_special_tokens=False)
    forced_prefix_ids = {j["request"]["prefix"]: tokenizer.encode(j["request"]["prefix"], add_special_tokens=False)
                         for j in jobs.values()}
    generation_details, prefix_details = [], []
    for invocation in gen_calls:
        sid = invocation["id"]
        response, job = responses.get(sid), jobs.get(sid)
        row = {"id": sid, "number": invocation["number"], "available": bool(response and job)}
        if response and job:
            added = len(forced_prefix_ids[job["request"]["prefix"]])
            row.update(base_prompt_tokens=response["prompt_tokens"], forced_prefix_tokens=added,
                       input_tokens=response["prompt_tokens"]+added,
                       completion_tokens=response["completion_tokens"], job_seconds=response["seconds"])
        generation_details.append(row)
    key_to_jobs = defaultdict(list)
    for sid, job in jobs.items():
        key_to_jobs[prefix_key(job["request"])].append(sid)
    # Iterate physical invocation rows, never deduplicate them again. Several
    # logical jobs can share one prefix invocation through the runner's cache.
    for invocation in prefix_calls:
        key = invocation["key"]
        available_jobs = [sid for sid in key_to_jobs[key] if sid in responses]
        lengths = {responses[sid]["prompt_tokens"] for sid in available_jobs}
        row = {"key": key, "number": invocation["number"], "available": len(lengths) == 1,
               "matching_completed_jobs": available_jobs}
        if len(lengths) > 1:
            issues.append({"kind": "shared_prefix_prompt_token_length_mismatch", "key": key})
        if len(lengths) == 1:
            length = next(iter(lengths))
            row.update(base_prompt_tokens=length, action_prefix_tokens=len(action_ids),
                       input_tokens=length+len(action_ids))
        prefix_details.append(row)
    generated = [r for r in generation_details if r["available"]]
    prefixed = [r for r in prefix_details if r["available"]]
    gen_input = sum(r["input_tokens"] for r in generated)
    prefix_input = sum(r["input_tokens"] for r in prefixed)
    first_start = min((r["unix"] for r in starts.values()), default=None)
    last_end = max((r["unix"] for r in ends.values()), default=None)
    return {"token_accounting_status": "COMPLETE" if len(generated) == len(gen_calls) and len(prefixed) == len(prefix_calls) else "PARTIAL_LOWER_BOUND",
        "new_generation_input_tokens_excluding_forced_prefix": sum(r["base_prompt_tokens"] for r in generated),
        "new_generation_forced_prefix_input_tokens": sum(r["forced_prefix_tokens"] for r in generated),
        "new_generation_input_tokens_including_forced_prefix": gen_input,
        "new_completion_tokens": sum(r["completion_tokens"] for r in generated),
        "prefix_forward_input_tokens": prefix_input,
        "prefix_forward_action_prefix_tokens": len(prefixed)*len(action_ids),
        "prefill_calls_total": len(gen_calls)+len(prefix_calls),
        "prefill_input_tokens_total": gen_input+prefix_input,
        "new_generation_job_seconds": sum(r["job_seconds"] for r in generated),
        "all_completed_job_seconds": sum(r["seconds"] for r in responses.values()),
        "reused_response_job_seconds": sum(r["seconds"] for sid,r in responses.items() if sid in jobs and "reference" in jobs[sid]),
        "first_request_start_unix": first_start, "last_request_end_unix": last_end,
        "execution_wall_seconds_first_start_to_last_end": last_end-first_start if first_start is not None and last_end is not None else None,
        "action_prefix_token_ids": action_ids,
        "forced_prefix_token_ids": {k:v for k,v in forced_prefix_ids.items() if k},
        "generation_token_details": generation_details, "prefix_forward_token_details": prefix_details,
        "cost_scope": "Generation token totals include only physical new-generation invocations; the five reused decoded responses contribute no generation input/completion tokens. Their newly executed prefix forwards remain counted. New-generation job seconds include preprocessing and any uncached diagnostic prefix forward inside Engine.run; decode-only time was not recorded. First-start-to-last-end wall time excludes initial model loading. Partial costs are known lower bounds until associated responses expose prompt lengths."}


def index_unique(records, key, label, issues):
    counts = Counter(r[key] for r in records)
    duplicates = [k for k, count in counts.items() if count > 1]
    if duplicates:
        issues.append({"kind": "duplicate_" + label, "keys": duplicates})
    return {r[key]: r for r in records}


def replay(text, draft, pages, finish_reason):
    parsed, after, error = None, None, None
    try:
        if finish_reason == "length":
            raise ValueError("Truncated generation")
        parsed = parse_json(text)
        after = apply_output(draft, parsed, "patch", pages)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        error = str(exc)
    return parsed, after, error


def ledger_diff(before, after):
    if after is None:
        return None
    old, new = ({r["id"]: r for r in canonical(rs)} for rs in (before, after))
    return {"added": sorted(new.keys() - old.keys()), "deleted": sorted(old.keys() - new.keys()),
            "updated": {key: {field: {"before": old[key][field], "after": new[key][field]}
                              for field in old[key] if old[key][field] != new[key][field]}
                        for key in sorted(old.keys() & new.keys()) if old[key] != new[key]}}


def project(records):
    return [{k: v for k, v in r.items() if k != "evidence"} for r in canonical(records)]


def summarize(records):
    available = [r for r in records if r["available"]]
    return {"denominator": len(records), "available": len(available),
            "pending": len(records) - len(available),
            "outcomes": dict(Counter(r["outcome"] for r in available)),
            "semantic_changed": sum(r["semantic_changed"] is True for r in available),
            "new_generations": sum(r["new_generation"] is True for r in available),
            "mean_action_probabilities": {key: statistics.mean(values) if values else None
                for key in MASS_KEYS
                for values in [[r["action_probabilities"][key] for r in records
                                if r.get("action_probabilities") and r["action_probabilities"].get(key) is not None]]},
            "prefix_probabilities_available": sum(bool(r.get("action_probabilities")) for r in records)}


def compare(left, right, kind):
    result = {"kind": kind, "left": left["id"], "right": right["id"],
              "left_outcome": left["outcome"], "right_outcome": right["outcome"],
              "both_generated": left["available"] and right["available"]}
    a, b = left.get("action_probabilities"), right.get("action_probabilities")
    result["prefix_both_available"] = bool(a and b)
    if a and b:
        result["right_minus_left_action_probabilities"] = {
            key: b[key] - a[key] if a.get(key) is not None and b.get(key) is not None else None
            for key in MASS_KEYS}
        result["left_action_probabilities"] = {k: a.get(k) for k in MASS_KEYS}
        result["right_action_probabilities"] = {k: b.get(k) for k in MASS_KEYS}
    return result


def kernel_comparison(anchor, pair, issues):
    result = {"anchor": anchor, "status": "PENDING"}
    if not all(backend in pair for backend in ("fla", "reference")):
        return result
    a, b = pair["fla"], pair["reference"]
    result.update(compare(b, a, "fla_minus_reference"))
    if a["available"] and b["available"]:
        result["generation_text_equal"] = a["text"] == b["text"]
        result["both_generations_untruncated"] = a["finish_reason"] != "length" and b["finish_reason"] != "length"
        result["generation_finishes"] = {"fla": a["finish_reason"], "reference": b["finish_reason"]}
    probs = [r.get("action_probabilities") for r in (a, b)]
    if not all(p and p.get("logits_path") for p in probs):
        return result
    for p in probs:
        path = Path(p["logits_path"])
        if not path.exists() or sha(path) != p["logits_sha256"]:
            issues.append({"kind": "kernel_logit_hash_mismatch", "path": str(path)})
            result["status"] = "FAIL"
            return result
    import torch
    x, y = [torch.load(p["logits_path"], map_location="cpu", weights_only=True).float() for p in probs]
    if x.shape != y.shape or not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
        issues.append({"kind": "invalid_kernel_logits", "anchor": anchor})
        result["status"] = "FAIL"
        return result
    difference = x - y
    logp, logq = x.log_softmax(-1), y.log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    result["logits"] = {"count": x.numel(), "max_absolute_difference": float(difference.abs().max()),
        "mean_absolute_difference": float(difference.abs().mean()), "rms_difference": float(difference.square().mean().sqrt()),
        "argmax_equal": int(x.argmax()) == int(y.argmax()), "fla_argmax": int(x.argmax()),
        "reference_argmax": int(y.argmax()), "total_variation": float((p-q).abs().sum()/2),
        "kl_fla_to_reference": float((p*(logp-logq)).sum()),
        "kl_reference_to_fla": float((q*(logq-logp)).sum()),
        "top8_token_set_equal": set(x.topk(8).indices.tolist()) == set(y.topk(8).indices.tolist())}
    result["status"] = "MEASURED"
    result["interpretation_limit"] = "Two fixed inputs; no predeclared numeric equivalence tolerance. Generation equality excludes neither unmeasured inputs nor longer continuations."
    return result


def analyze(out):
    snapshots, issues = {}, []
    plan = json.loads((out / "plan.json").read_text())
    freeze = json.loads((out / "freeze.json").read_text())
    frozen_sha = sha(out / "freeze.json")
    # Read completion first: a run finishing during this snapshot remains PARTIAL
    # until the next invocation, rather than producing a false inconsistent-completion failure.
    completion = json.loads((out / "completion.json").read_text()) if (out / "completion.json").exists() else None
    jobs = index_unique(plan["jobs"], "id", "planned_job", issues)
    responses = index_unique(read_snapshot(out / "responses.jsonl", snapshots), "id", "response", issues)
    prefixes = index_unique(read_snapshot(out / "prefix_responses.jsonl", snapshots), "key", "prefix_response", issues)
    journal = read_snapshot(out / "requests.jsonl", snapshots)
    gen_calls = read_snapshot(out / "generation_invocations.jsonl", snapshots)
    prefix_calls = read_snapshot(out / "prefix_invocations.jsonl", snapshots)
    for key in responses.keys() - jobs.keys():
        issues.append({"kind": "unplanned_response", "id": key})
    starts = index_unique([r for r in journal if r["event"] == "start"], "id", "request_start", issues)
    ends = index_unique([r for r in journal if r["event"] == "end"], "id", "request_end", issues)
    planned_prefixes = {prefix_key(j["request"]) for j in jobs.values()}
    generation_ids = [r["id"] for r in gen_calls]
    prefix_ids = [r["key"] for r in prefix_calls]
    if len(set(generation_ids)) != len(generation_ids) or len(set(prefix_ids)) != len(prefix_ids):
        issues.append({"kind": "duplicate_physical_invocation"})
    for r in gen_calls:
        if r["id"] not in jobs or "reference" in jobs[r["id"]]:
            issues.append({"kind": "unplanned_generation", "id": r["id"]})
    if set(prefix_ids) - planned_prefixes or prefixes.keys() - planned_prefixes:
        issues.append({"kind": "unplanned_prefix_forward"})
    if [r["number"] for r in gen_calls] != list(range(1, len(gen_calls)+1)) or [r["number"] for r in prefix_calls] != list(range(1, len(prefix_calls)+1)):
        issues.append({"kind": "nonsequential_physical_invocation_numbers"})
    if len(gen_calls) > freeze["new_generation_cap"] or len(prefix_calls) > freeze["prefix_forward_cap"]:
        issues.append({"kind": "budget_exceeded"})
    for key, row in starts.items():
        if key not in jobs:
            issues.append({"kind": "unplanned_request", "id": key}); continue
        spec = dict(jobs[key]["request"], freeze_sha256=frozen_sha)
        if row["spec"] != spec or row["fingerprint"] != digest(spec):
            issues.append({"kind": "request_spec_mismatch", "id": key})
    for key, row in ends.items():
        if not row["success"]:
            issues.append({"kind": "failed_request", "id": key, "error": row.get("error")})
    records, kernels, counterfactuals = [], defaultdict(dict), []
    for key, job in jobs.items():
        request = job["request"]
        response = responses.get(key)
        event = prefixes.get(prefix_key(request), {}).get("result")
        record = {"id": key, "kind": job["kind"], "case_id": job.get("case_id"),
                  "source_id": job.get("source_id"), "variant": job["variant"], "actor": request["adapter"],
                  "available": response is not None, "outcome": "pending", "oracle": job["oracle"],
                  "forced": job["forced"], "planned_reference_reuse": "reference" in job,
                  "draft_record_count": len(request["draft"]), "image_count": len(request["images"]),
                  "max_pixels": request["max_pixels"], "action_probabilities": event,
                  "semantic_changed": None, "new_generation": None}
        if response:
            parsed, after, error = replay(response["text"], request["draft"], request["pages"], response["finish_reason"])
            empty = isinstance(parsed, dict) and parsed.get("edits") == []
            semantic = semantic_records(after) != semantic_records(request["draft"]) if after is not None else None
            if (after != response["records_after"] or error != response["parse_error"] or
                    empty != response["raw_empty_edits"] or semantic != response["semantic_changed"]):
                issues.append({"kind": "response_replay_mismatch", "id": key})
            if response["request_fingerprint"] != digest(dict(request, freeze_sha256=frozen_sha)):
                issues.append({"kind": "response_fingerprint_mismatch", "id": key})
            if response["new_generation"] != ("reference" not in job):
                issues.append({"kind": "response_generation_origin_mismatch", "id": key})
            if request["prefix"] and not response["text"].startswith(request["prefix"]):
                issues.append({"kind": "forced_prefix_missing_from_response", "id": key})
            if "reference" in job and any(response[field] != job["reference"]["response"][field]
                                          for field in ("text", "completion_tokens", "finish_reason")):
                issues.append({"kind": "reference_response_mismatch", "id": key})
            if event != response["action_probabilities"]:
                issues.append({"kind": "prefix_response_mismatch", "id": key})
            outcome = "parse_error" if error else "noop" if empty else "edits_semantic_change" if semantic else "edits_semantic_unchanged"
            record.update(outcome=outcome, parse_error=error, raw_empty_edits=empty, semantic_changed=semantic,
                new_generation=response["new_generation"], text=response["text"], records_after=after,
                field_changes=ledger_diff(request["draft"], after), finish_reason=response["finish_reason"],
                completion_tokens=response["completion_tokens"], prompt_tokens=response["prompt_tokens"],
                image_grid_thw=response["image_grid_thw"], seconds=response["seconds"])
        if job["kind"] == "kernel":
            kernels[key.rsplit(":", 1)[0]][request["backend"]] = record
        if job["kind"] == "counterfactual":
            evaluation = job["evaluation_only"]
            original = evaluation["original_response"]
            _, old_after, old_error = replay(original["text"], request["draft"], request["pages"], original["finish_reason"])
            expected = evaluation["expected_records"]
            old_truth = {r["id"]: r for r in canonical(evaluation["original_correct_records"])}
            new_truth = {r["id"]: r for r in canonical(expected)}
            changed_target_ids = [sid for sid, r in new_truth.items() if r["value"] != old_truth[sid]["value"]]
            assert len(changed_target_ids) == 1
            cf = {"id": key, "available": record["available"], "actor": request["adapter"],
                  "source_id": job["source_id"], "changed_cell": evaluation["changed_cell"],
                  "old_source_value": evaluation["old_source_value"], "new_source_value": evaluation["new_source_value"],
                  "original_recorded_recovered": evaluation["original_result"]["recovered"],
                  "original_replayed_recovered": old_after is not None and project(old_after) == project(evaluation["original_correct_records"]),
                  "original_parse_error": old_error, "original_records_after": old_after,
                  "expected_counterfactual_records": expected, "exact_counterfactual_recovered": None,
                  "changed_target_record_ids": changed_target_ids, "target_binding_followed": None}
            if response:
                after = record["records_after"]
                recovered = after is not None and project(after) == project(expected)
                if recovered != response["exact_counterfactual_ledger_recovered"]:
                    issues.append({"kind": "counterfactual_recovery_replay_mismatch", "id": key})
                cf.update(exact_counterfactual_recovered=recovered,
                    counterfactual_records_after=after, outcome=record["outcome"],
                    unchanged_from_original=after is not None and old_after is not None and project(after) == project(old_after),
                    target_binding_followed=after is not None and all(
                        project([r for r in after if r["id"] == sid]) == project([new_truth[sid]]) for sid in changed_target_ids),
                    emitted_new_source_value=after is not None and any(r["value"] == str(evaluation["new_source_value"]) for r in after))
            counterfactuals.append(cf)
        records.append(record)
    by_id = {r["id"]: r for r in records}
    comparisons = []
    for sid in plan["cases"]:
        def add(left, right, kind):
            if left in by_id and right in by_id:
                comparisons.append(compare(by_id[left], by_id[right], kind))
        for form in ("full", "minimal"):
            for pixels in (512, 1024):
                add(f"{sid}:{form}{pixels}:base", f"{sid}:{form}{pixels}:intervention_data", "adapter_minus_base")
            for actor in ("base", "intervention_data"):
                add(f"{sid}:{form}512:{actor}", f"{sid}:{form}1024:{actor}", "1024_minus_512")
        for actor in ("base", "intervention_data"):
            for pixels in (512, 1024):
                add(f"{sid}:full{pixels}:{actor}", f"{sid}:minimal{pixels}:{actor}", "minimal_minus_full")
            for variant in ("compact512", "oracle512"):
                add(f"{sid}:minimal512:{actor}", f"{sid}:{variant}:{actor}", variant + "_minus_minimal512")
        add(f"{sid}:full512:intervention_data", f"{sid}:forced_full512:intervention_data", "forced_minus_unforced")
    groups = defaultdict(list)
    for r in records:
        groups[(r["kind"], r["variant"], r["actor"])].append(r)
    protected = json.loads((out / "T030_before.json").read_text())
    checks = {}
    for group, paths in (("t030_snapshot", protected), ("diagnostic_frozen_files", freeze["files"]), ("frozen_artifacts", freeze["artifacts"])):
        mismatches = []
        for name, expected in paths.items():
            path = Path(name) if Path(name).is_absolute() else ROOT / name
            if not path.exists() or sha(path) != expected:
                mismatches.append(name)
        checks[group] = {"checked": len(paths), "status": "FAIL" if mismatches else "PASS", "mismatches": mismatches}
        if mismatches:
            issues.append({"kind": "protection_hash_mismatch", "group": group, "paths": mismatches})
    unknown_requests = sorted(starts.keys() - ends.keys())
    unresolved_generation_ids = sorted(set(generation_ids) - responses.keys())
    unresolved_prefix_keys = sorted(set(prefix_ids) - prefixes.keys())
    if completion:
        if (len(responses) != len(jobs) or unknown_requests or unresolved_generation_ids or unresolved_prefix_keys or
                completion["response_sha256"] != snapshots["responses.jsonl"]["sha256"] or completion["freeze_sha256"] != frozen_sha or
                completion["jobs"] != len(jobs) or completion["new_generations"] != len(gen_calls) or
                completion["prefix_forwards_this_process"] != len(prefix_calls)):
            issues.append({"kind": "inconsistent_completion"})
        for key in responses:
            if key not in starts or key not in ends or (responses[key]["new_generation"] and key not in generation_ids):
                issues.append({"kind": "missing_completed_journal_entry", "id": key})
    kernel_summary = [kernel_comparison(anchor, pair, issues) for anchor, pair in kernels.items()]
    if completion and any(k["status"] != "MEASURED" for k in kernel_summary):
        issues.append({"kind": "incomplete_kernel_logit_comparison"})
    costs = execution_costs(jobs, responses, gen_calls, prefix_calls, starts, ends, issues)
    report = {"status": "FAIL" if issues else "COMPLETE" if completion else "PARTIAL",
        "scope": "Post-hoc mechanical diagnostics only; no judge, accuracy metric, or automatic fact-correctness claims for real cases.",
        "analysis_source_sha256": sha(__file__), "freeze_sha256": frozen_sha, "snapshots": snapshots,
        "counts": summarize(records), "issues": issues, "protection": checks,
        "budget": {"planned_jobs": len(jobs), "planned_new_generations": sum("reference" not in j for j in jobs.values()),
            "planned_unique_prefix_requests": len(planned_prefixes), "available_responses": len(responses),
            "generation_invocations": len(gen_calls), "generation_cap": freeze["new_generation_cap"],
            "prefix_invocations": len(prefix_calls), "prefix_cap": freeze["prefix_forward_cap"],
            "unknown_or_inflight_requests": unknown_requests,
            "unresolved_generation_invocations": unresolved_generation_ids,
            "unresolved_prefix_invocations": unresolved_prefix_keys,
            "completion_record": completion, **costs},
        "by_kind_variant_actor": [{"kind": k, "variant": v, "actor": a, **summarize(rs)} for (k,v,a),rs in groups.items()],
        "per_job": records, "comparisons": comparisons, "counterfactuals": counterfactuals,
        "counterfactual_summary": {actor: {"denominator": len(rs), "available": sum(r["available"] for r in rs),
            "original_exact_recovered": sum(r["original_replayed_recovered"] for r in rs),
            "counterfactual_target_binding_followed": sum(r["target_binding_followed"] is True for r in rs),
            "counterfactual_exact_recovered": sum(r["exact_counterfactual_recovered"] is True for r in rs)}
            for actor in ("ordinary_data", "intervention_data")
            for rs in [[r for r in counterfactuals if r["actor"] == actor]]},
        "kernel_comparisons": kernel_summary,
        "interpretation_limits": [
            "Action masses condition on a supplied JSON prefix and are not error probabilities or autonomous repair rates.",
            "The supplied action prefix need not tokenize as a shared prefix of natural empty/nonempty JSON outputs. Conditional edit mass is an artificial-token-sequence statistic and cannot establish the natural NOOP decision gate or its cause. The runner did not save generated token IDs; retokenizing output strings is only indirect evidence about the natural sequence.",
            "A valid edit is not evidence of a correct repair; real cases require source review.",
            "Oracle source text and selected minimal records use privileged curated reviewer information.",
            "Forced nonempty prefixes assess conditional ability and cannot count as spontaneous repair.",
            "Synthetic counterfactual recovery ignores evidence wording but checks all other canonical fields.",
            "Unfinished requests remain unresolved; this analyzer never retries a request."]}
    supervision_path = out / "training_supervision.json"
    if supervision_path.exists():
        report["training_supervision"] = json.loads(supervision_path.read_text())
        report["training_supervision_sha256"] = sha(supervision_path)
    review_path = out / "execution_review.json"
    if review_path.exists():
        review_bytes = review_path.read_bytes()
        review = json.loads(review_bytes)
        if "prefix_tokenization_review" in review:
            report["prefix_tokenization_review"] = review["prefix_tokenization_review"]
            report["prefix_tokenization_review_source"] = {"path": str(review_path),
                "sha256": hashlib.sha256(review_bytes).hexdigest()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--training-supervision", action="store_true", help="CPU encode frozen training rows and count exact target-token/objective weights")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.training_supervision:
        save(args.out / "training_supervision.json", training_supervision())
    report = analyze(args.out)
    destination = args.output or args.out / "analysis.json"
    save(destination, report)
    print(json.dumps({"status": report["status"], "responses": report["counts"]["available"],
        "planned": report["counts"]["denominator"], "outcomes": report["counts"]["outcomes"],
        "issues": report["issues"], "output": str(destination)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
