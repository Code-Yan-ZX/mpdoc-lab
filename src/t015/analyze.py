"""Analyze the T015 controlled evidence-policy experiment without model calls.

Example: python src/t015/analyze.py --results-dir research/results/T015
Pilot/subset runs should include a manifest with sample_ids or n_samples, or pass
--expected-n. Incomplete runs require --allow-partial; their completed-cohort
accuracy stays null and observed-subset statistics are explicitly provisional.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path
import re
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("F0", "F1", "O0", "O1", "G1", "C1")
POLICIES = ("fixed", "operator", "generic", "claims")
NA = "Not answerable"


def read_rows(path: Path) -> list[dict]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    rows = json.loads(content) if content.startswith("[") else [
        json.loads(line) for line in content.splitlines() if line.strip()
    ]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected JSON objects in {path}")
    return rows


def file_info(path: Path) -> dict:
    return {"path": str(path.resolve()), "exists": path.exists(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None}


def text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(text(part) for part in value).strip()
    return str(value).strip()


def normalize_pages(value: Any) -> tuple[int, ...]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Missing/invalid GT evidence-page identity: {value!r}")
    if any(isinstance(page, bool) or str(page).strip() != str(int(page)) for page in value):
        raise ValueError(f"Invalid GT evidence pages: {value!r}")
    return tuple(sorted(int(page) for page in value))


def source_value(row: dict, name: str) -> Any:
    source = row.get("input") if isinstance(row.get("input"), dict) else {}
    return row.get(name, source.get(name))


def metadata_identity(row: dict) -> tuple:
    doc, question = source_value(row, "doc_id"), source_value(row, "question")
    pages = row.get("gt_evidence_pages", source_value(row, "evidence_pages"))
    if not isinstance(doc, str) or not isinstance(question, str) or not doc or not question:
        raise ValueError("Every prediction needs doc_id, question, and GT evidence_pages")
    identity = (doc, question, normalize_pages(pages))
    if isinstance(row.get("input"), dict):
        inp = row["input"]
        for name, current in (("doc_id", doc), ("question", question)):
            if name in inp and inp[name] != current:
                raise ValueError(f"Top-level/input {name} mismatch for {identity!r}")
        if "evidence_pages" in inp and normalize_pages(inp["evidence_pages"]) != identity[2]:
            raise ValueError(f"Top-level/input GT evidence-page mismatch for {identity!r}")
    return identity


def sample_id(row: dict) -> str:
    sid = source_value(row, "sample_id")
    if isinstance(sid, bool) or not isinstance(sid, (str, int)) or not str(sid):
        raise ValueError("Missing/invalid sample_id; doc/question-only matching is forbidden")
    return str(sid)


def unique_index(rows: list[dict], label: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        sid = sample_id(row)
        if sid in result:
            raise ValueError(f"Duplicate sample_id {sid!r} in {label}")
        result[sid] = row
    return result


def correct(row: dict) -> int:
    # -1, missing scores, transport errors and pipeline errors remain incorrect.
    return int(row.get("score") == 1 and not row.get("error"))


def explicit_refusal(answer: Any) -> bool:
    """Only recognize the final normalized refusal string, never judge errors.

    Allow harmless answer wrappers, whitespace, case and terminal punctuation.
    Do not label empty/invalid output or every incorrect answer as a refusal.
    """
    value = text(answer)
    wrapper = re.fullmatch(r"\s*<answer>\s*(.*?)\s*</answer>\s*", value, flags=re.I | re.S)
    if wrapper:
        value = wrapper.group(1)
    value = re.sub(r"\s+", " ", value).strip().rstrip(".!。！").strip().casefold()
    return value == NA.casefold()


def ratio(count: int, denominator: int) -> float | None:
    return 100 * count / denominator if denominator else None


def bootstrap(differences, *, resamples: int, seed: int) -> dict:
    diff = np.asarray(differences, dtype=float)
    if len(diff) == 0:
        return {"n": 0, "delta_pp": None, "paired_bootstrap_ci95_pp": None}
    values, counts = np.unique(diff, return_counts=True)
    # Resample each complete within-sample difference, preserving all arm pairing.
    draws = np.random.default_rng(seed).multinomial(len(diff), counts / len(diff), size=resamples)
    distribution = draws @ values / len(diff) * 100
    return {"n": len(diff), "delta_pp": float(diff.mean() * 100),
            "paired_bootstrap_ci95_pp": np.quantile(distribution, [.025, .975]).tolist()}


def paired(a: dict, b: dict, expected: set[str], *, resamples: int, seed: int) -> dict:
    keys = sorted(expected & set(a) & set(b))
    diffs = [correct(a[key]) - correct(b[key]) for key in keys]
    wins, losses = diffs.count(1), diffs.count(-1)
    discordant = wins + losses
    p = min(1., 2 * sum(comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant) if discordant else 1.
    return {**bootstrap(diffs, resamples=resamples, seed=seed),
            "n_expected": len(expected), "n_missing_pairs": len(expected) - len(keys),
            "status": "complete" if len(keys) == len(expected) else "partial" if keys else "missing",
            "correct_a": sum(correct(a[key]) for key in keys),
            "correct_b": sum(correct(b[key]) for key in keys),
            "wins": wins, "losses": losses, "ties": len(keys) - discordant,
            "mcnemar_exact_p": p if keys else None}


def group_metrics(predictions: dict, evaluations: dict, expected: set[str], metadata: dict) -> dict:
    evaluated = expected & set(evaluations)
    predicted = expected & set(predictions)
    n_correct = sum(correct(evaluations[key]) for key in evaluated)
    all_judged = evaluated == expected
    answerable = {key for key in predicted if not metadata[key]["is_na"]}
    unanswerable = predicted - answerable
    refused = {key for key in predicted if explicit_refusal(predictions[key].get("final_answer"))}
    # Empty or invalid outputs are neither a substantive answer nor a refusal.
    substantive = {key for key in predicted if text(predictions[key].get("final_answer")) and key not in refused}
    na_wrong_answers = {key for key in evaluated & unanswerable & substantive if not correct(evaluations[key])}
    return {
        "status": "complete" if all_judged and predicted == expected else "partial" if evaluated else "missing",
        "n_expected": len(expected), "n_predicted": len(predicted), "n_evaluated": len(evaluated),
        "n_missing_predictions": len(expected - predicted), "n_missing_evaluations": len(expected - evaluated),
        "correct": n_correct,
        "accuracy_pct": ratio(n_correct, len(expected)) if all_judged else None,
        "observed_rows_accuracy_pct": ratio(n_correct, len(evaluated)),
        "score_minus1": sum(evaluations[key].get("score") == -1 for key in evaluated),
        "error_rows": sum(bool(evaluations[key].get("error")) for key in evaluated),
        "missing_score_rows": sum("score" not in evaluations[key] for key in evaluated),
        "empty_predictions": sum(not text(predictions[key].get("final_answer")) for key in predicted),
        "refusal_rule": "final_answer normalizes exactly to Not answerable; empty/invalid outputs are not refusals",
        "n_explicit_refusals": len(refused),
        "false_refusals": len(refused & answerable),
        "false_refusal_denominator": len(answerable),
        "false_refusal_pct": ratio(len(refused & answerable), len(answerable)),
        "NA_non_refusal_outputs": len(substantive & unanswerable),
        "NA_non_refusal_denominator": len(unanswerable),
        "NA_non_refusal_pct": ratio(len(substantive & unanswerable), len(unanswerable)),
        "NA_judged_wrong_answers": len(na_wrong_answers),
        "NA_judged_wrong_answer_denominator": len(evaluated & unanswerable),
        "NA_judged_wrong_answer_pct": ratio(len(na_wrong_answers), len(evaluated & unanswerable)),
    }


def numeric_summary(values: list[float], n_expected: int) -> dict:
    return {"n_known": len(values), "n_unknown": n_expected - len(values),
            "sum": float(sum(values)) if values else None,
            "mean": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def number(value: Any) -> float | None:
    return float(value) if isinstance(value, (float, int)) and not isinstance(value, bool) else None


def call_records(row: dict) -> list[dict] | None:
    for field in ("calls", "call_records", "llm_calls"):
        if isinstance(row.get(field), list):
            return [item for item in row[field] if isinstance(item, dict)]
    return None


def cost_value(row: dict, field: str) -> float | None:
    if field in {"calls", "prompt_tokens", "completion_tokens", "total_tokens",
                 "physical_requests", "cache_hits", "physical_total_tokens"}:
        if row.get("calls_incomplete") or (row.get("error") and call_records(row) == []):
            return None
    aliases = {
        "calls": ("n_calls", "n_model_calls", "calls_total", "total_calls", "calls"),
        "prompt_tokens": ("prompt_tokens", "input_tokens"),
        "completion_tokens": ("completion_tokens", "output_tokens"),
        "total_tokens": ("total_tokens",),
        "pages": ("n_pages", "n_pages_used", "unique_pages"),
        "collected_pages": ("n_collected_pages",),
        "physical_requests": ("n_physical_requests",),
        "cache_hits": ("n_cache_hits",),
        "physical_total_tokens": ("physical_total_tokens",),
    }
    for container in (row, row.get("cost", {}), row.get("usage", {}), row.get("costs", {})):
        if isinstance(container, dict):
            for alias in aliases[field]:
                result = number(container.get(alias))
                if result is not None:
                    return result
    if field == "pages":
        for alias in ("pages_used", "final_pages", "visited_pages"):
            if isinstance(row.get(alias), list):
                return float(len(set(row[alias])))
    if field == "collected_pages" and isinstance(row.get("collected_pages"), list):
        return float(len(set(row["collected_pages"])))
    records = call_records(row)
    if records is not None:
        if field == "calls":
            return float(len(records))
        if field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usages = [cost_value(call, field) for call in records]
            if usages and all(value is not None for value in usages):
                return float(sum(usages))
        if field == "physical_requests":
            flags = [call.get("physical_request") for call in records]
            if all(isinstance(value, bool) for value in flags):
                return float(sum(flags))
        if field == "cache_hits":
            flags = [call.get("cache_reused", False if call.get("physical_request") is True else None)
                     for call in records]
            if all(isinstance(value, bool) for value in flags):
                return float(sum(flags))
        if field == "physical_total_tokens":
            if all(isinstance(call.get("physical_request"), bool) for call in records):
                usages = [cost_value(call, "total_tokens") for call in records if call["physical_request"]]
                if all(value is not None for value in usages):
                    return float(sum(usages))
    return None


def parser_valid(row: dict) -> bool | None:
    for key in ("parse_valid", "parser_valid", "valid_parse"):
        if isinstance(row.get(key), bool):
            return row[key]
    status = row.get("parser_status", row.get("parse_status"))
    if isinstance(status, str):
        if status.lower() in {"ok", "valid", "repaired", "answer", "not_answerable"}:
            return True
        if status.lower() in {"fallback", "invalid", "error", "unparseable", "original", "no_response"}:
            return False
    if isinstance(row.get("parsed"), dict):
        return parser_valid(row["parsed"])
    if row.get("forced_abstain") is True and explicit_refusal(row.get("final_answer")):
        return True
    records = call_records(row)
    if records is not None and isinstance(row.get("consolidation"), bool):
        if row["consolidation"]:
            selected = [call for call in records if call.get("stage") == "consolidation"]
            return parser_valid(selected[-1]) if selected else None
        selected = [call for call in records if call.get("stage") == "qa"]
        round_no = row.get("selected_round")
        if isinstance(round_no, int) and 1 <= round_no <= len(selected):
            return parser_valid(selected[round_no - 1])
    return None


def trace_diagnostics(traces: dict) -> dict:
    statuses, finish_reasons = Counter(), Counter()
    observed, valid = Counter(), Counter()

    def visit(value: Any, stage: str = "unknown") -> None:
        if isinstance(value, list):
            for child in value:
                visit(child, stage)
        elif isinstance(value, dict):
            stage = str(value.get("stage", value.get("kind", stage)))
            outcome = parser_valid(value)
            if outcome is not None:
                observed[stage] += 1
                valid[stage] += int(outcome)
                status = str(value.get("parser_status", value.get("parse_status", "valid" if outcome else "invalid")))
                statuses[f"{stage}:{status}"] += 1
            if value.get("finish_reason") is not None:
                finish_reasons[f"{stage}:{value['finish_reason']}"] += 1
            for key, child in value.items():
                if key not in {"input", "parsed", "calls", "call_records", "llm_calls"}:
                    visit(child, key if key in {"qa", "controller", "consolidation", "reader"} else stage)

    for row in traces.values():
        # Call arrays often duplicate round records. Prefer arrays when present.
        records = call_records(row)
        if records is not None:
            visit(records)
        else:
            visit(row)
    schedules = Counter(tuple(len(round_.get("pages", [])) for round_ in row.get("rounds", [])) for row in traces.values())
    selected_rounds = Counter(str(row.get("selected_round", "unknown")) for row in traces.values())
    budget_valid = 0
    prefix_valid = 0
    for row in traces.values():
        records = call_records(row) or []
        stages = Counter(call.get("stage") for call in records)
        rounds = row.get("rounds", [])
        if (len(rounds) == 3 and stages.get("qa") == 3 and stages.get("controller") == 3
                and stages.get("consolidation") == 1):
            budget_valid += 1
        round_no = row.get("selected_round")
        if isinstance(round_no, int) and 1 <= round_no <= len(rounds):
            selected = rounds[round_no - 1]
            if row.get("pages_used") == selected.get("pages"):
                prefix_valid += 1
    return {"n_traces": len(traces), "parse_validity": {
        stage: {"n_observed": observed[stage], "n_valid": valid[stage],
                "valid_pct": ratio(valid[stage], observed[stage])} for stage in sorted(observed)
    }, "parser_status_counts": dict(statuses), "finish_reason_counts": dict(finish_reasons),
        "round_page_schedules": {"/".join(map(str, schedule)) or "no_rounds": count for schedule, count in schedules.items()},
        "selected_rounds": dict(selected_rounds),
        "n_3qa_3controller_1consolidation_traces": budget_valid,
        "n_selected_pages_match_prefix": prefix_valid,
        "n_trace_errors": sum(bool(row.get("error")) for row in traces.values()),
        "budget_audit_scope": "Call-record counts and stored prefix page IDs only; this is not a semantic proof of absence of future evidence in prompts"}


def costs(predictions: dict, traces: dict) -> dict:
    combined = {}
    for sid, row in predictions.items():
        # Per-arm fields take precedence because F0/F1 can share a trajectory.
        combined[sid] = {**traces.get(sid, {}), **row}
    result = {field: numeric_summary([
        value for row in combined.values() if (value := cost_value(row, field)) is not None
    ], len(combined)) for field in ("calls", "pages", "collected_pages", "prompt_tokens", "completion_tokens", "total_tokens",
                                  "physical_requests", "cache_hits", "physical_total_tokens")}
    # Keep the original fields for existing driver/report consumers and provide
    # explicit names for the matched logical budget and replayed cached usage.
    result["logical_calls"] = dict(result["calls"])
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        result[f"nominal_{field}"] = dict(result[field])
    parsed = [value for row in predictions.values() if (value := parser_valid(row)) is not None]
    result["prediction_parse_validity"] = {
        "n_known": len(parsed), "n_unknown": len(predictions) - len(parsed),
        "n_valid": sum(parsed), "valid_pct": ratio(sum(parsed), len(parsed)),
    }
    result["cost_interpretation"] = "calls/logical_calls and token/nominal_token fields describe the logical budget and nominal usage, including replayed cached QA. Off has 6 calls and on 7; off/on share a generated trajectory. physical_requests/cache_hits/physical_total_tokens describe recorded experiment execution; cache ownership depends on scheduling and these are not method-efficiency estimates. Off/on fields overlap and must not be summed across six arms. pages counts selected prefix; collected_pages counts actual final page set. Missing usage is unknown; SDK transport retries are not counted."
    return result


def experiment_execution_costs(trace_indices: dict, expected_n: int) -> dict:
    """Count each stored policy trajectory once, avoiding off/on duplication."""
    rows = [row for index in trace_indices.values() for row in index.values()]
    summary = {field: numeric_summary([
        value for row in rows if (value := cost_value(row, field)) is not None
    ], len(rows)) for field in ("calls", "physical_requests", "cache_hits", "physical_total_tokens")}
    return {"n_stored_policy_trajectories": len(rows), "n_expected_policy_trajectories": expected_n * len(POLICIES),
            "observed_trajectory_costs": summary,
            "interpretation": "Each fixed/operator/generic/claims trajectory counted once; logical calls include replayed QA. Physical execution counts are cache- and scheduling-dependent, omit unrecorded SDK retry attempts, and are auxiliary experiment overhead rather than intrinsic method efficiency."}


def manifest_cohort(path: Path | None) -> tuple[set[str] | None, int | None]:
    if path is None or not path.exists():
        return None, None
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"Manifest must contain an object: {path}")
    for name in ("sample_ids", "selected_sample_ids", "expected_sample_ids"):
        if isinstance(content.get(name), list):
            ids = [str(value) for value in content[name]]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate sample IDs in {path}")
            return set(ids), len(ids)
    for name in ("samples", "selected_samples"):
        if isinstance(content.get(name), list) and all(isinstance(row, dict) and "sample_id" in row for row in content[name]):
            ids = [sample_id(row) for row in content[name]]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate sample IDs in {path}")
            return set(ids), len(ids)
    for name in ("n_samples", "n_selected", "selected_count", "expected_n", "n"):
        count = content.get(name)
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            return None, count
    return None, None


def legacy_reference(path: Path, manifest: Path | None, benchmark: list[dict],
                     expected_ids: set[str], operator_eval: dict, *, resamples: int, seed: int) -> dict:
    """Historical reference only: recover IDs through original benchmark rows.

    The legacy judge has no sample_id. Its lookup uses all three identity fields,
    including GT evidence pages, so the benchmark's conflicting duplicate question
    is never collapsed. Failure to load this optional reference cannot change any
    of the six intervention arms or their completeness/gating status.
    """
    result = {"source": file_info(path), "status": "missing" if not path.exists() else "unknown",
              "groups": {}, "O1_minus_legacy_R2": {},
              "interpretation": "Historical same-sample reference, not a clean causal control: legacy reader context, page/image ordering, decoding and call budgets differ. Does not participate in the six-arm completeness check or study gate.",
              "identity_rule": "manifest sample_id_to_index -> original benchmark row -> (doc_id, question, sorted GT evidence_pages); no doc/question-only fallback"}
    if not path.exists():
        result["reason"] = "Optional historical evaluation file is missing"
        return result
    if manifest is None:
        result["reason"] = "A manifest with sample_id_to_index is required to match the selected cohort"
        return result
    try:
        mapping = json.loads(manifest.read_text(encoding="utf-8")).get("sample_id_to_index")
        if not isinstance(mapping, dict) or not expected_ids.issubset(set(map(str, mapping))):
            result["reason"] = "Manifest lacks original-row indices for all selected sample IDs"
            return result
        selected = {}
        for sid in expected_ids:
            index = mapping[sid]
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(benchmark):
                raise ValueError(f"Invalid original benchmark row for {sid!r}")
            selected[sid] = benchmark[index]
        by_identity, collisions = {}, set()
        unresolved = 0
        raw_rows = read_rows(path)
        for row in raw_rows:
            try:
                key = metadata_identity(row)
            except (ValueError, TypeError):
                # Identity-free transport-error rows cannot safely be assigned;
                # their selected benchmark IDs remain missing, never dropped.
                unresolved += 1
                continue
            if key in by_identity:
                collisions.add(key)
            by_identity[key] = row
        for key in collisions:
            del by_identity[key]
        matched = {}
        for sid, source in selected.items():
            row = by_identity.get(metadata_identity(source))
            if row is None:
                continue
            if "ground_truth" in row and text(row["ground_truth"]) != text(source.get("answer")):
                raise ValueError(f"Historical GT answer mismatch for {sid!r}")
            if "is_notanswerable_gt" in row and row["is_notanswerable_gt"] != (text(source.get("answer")) == NA):
                raise ValueError(f"Historical answerability mismatch for {sid!r}")
            matched[sid] = row
        groups = {"overall": expected_ids,
                  "A": {sid for sid, row in selected.items() if text(row.get("answer")) != NA},
                  "NA": {sid for sid, row in selected.items() if text(row.get("answer")) == NA}}
        for label, expected in groups.items():
            known = expected & set(matched)
            n_correct = sum(correct(matched[sid]) for sid in known)
            result["groups"][label] = {
                "status": "complete" if known == expected else "partial" if known else "missing",
                "n_expected": len(expected), "n_evaluated": len(known), "n_missing": len(expected - known),
                "correct": n_correct,
                "accuracy_pct": ratio(n_correct, len(expected)) if known == expected else None,
                "observed_rows_accuracy_pct": ratio(n_correct, len(known)),
                "score_minus1": sum(matched[sid].get("score") == -1 for sid in known),
                "error_rows": sum(bool(matched[sid].get("error")) for sid in known),
            }
            result["O1_minus_legacy_R2"][label] = paired(
                operator_eval, matched, expected, resamples=resamples, seed=seed)
        result.update(status="complete" if set(matched) == expected_ids else "partial" if matched else "missing",
                      source_rows=len(raw_rows), selected_rows=len(selected), matched_rows=len(matched),
                      source_rows_without_full_identity=unresolved, source_ambiguous_full_identities=len(collisions))
    except (ValueError, OSError, KeyError, TypeError) as error:
        result.update(status="invalid", reason=str(error), groups={}, O1_minus_legacy_R2={})
    return result


def analyze(args) -> dict:
    directory = args.results_dir.resolve()
    paths = lambda suffix: directory / f"{args.prefix}{suffix}"
    benchmark = read_rows(args.samples_file)
    benchmark_index = {}
    for row in benchmark:
        key = metadata_identity(row)
        if key in benchmark_index:
            raise ValueError(f"Duplicate full benchmark identity: {key!r}")
        benchmark_index[key] = row
    manifest = args.manifest_file
    if manifest is None:
        manifest = next((paths(name) for name in ("manifest.json", "run_manifest.json", "input_manifest.json") if paths(name).exists()), None)
    manifest_ids, manifest_n = manifest_cohort(manifest)
    expected_n = args.expected_n if args.expected_n is not None else manifest_n if manifest_n is not None else len(benchmark)
    if expected_n < 1:
        raise ValueError("Expected cohort must contain at least one sample")
    if manifest_n is not None and args.expected_n is not None and manifest_n != args.expected_n:
        raise ValueError(f"--expected-n {args.expected_n} disagrees with manifest {manifest_n}")
    predictions, evaluations, trace_indices, files, metadata = {}, {}, {}, {}, {}
    violations = []
    for policy in POLICIES:
        path = paths(f"{policy}_traces.jsonl")
        trace_indices[policy] = unique_index(read_rows(path), str(path)) if path.exists() else {}
        files[f"{policy}_traces"] = file_info(path)
    for arm in ARMS:
        prediction_path, evaluation_path = paths(f"{arm}_predictions.jsonl"), paths(f"{arm}_eval_gpt6luna.jsonl")
        predictions[arm] = unique_index(read_rows(prediction_path), str(prediction_path)) if prediction_path.exists() else {}
        evaluations[arm] = unique_index(read_rows(evaluation_path), str(evaluation_path)) if evaluation_path.exists() else {}
        files[arm] = {"predictions": file_info(prediction_path), "evaluations": file_info(evaluation_path)}
        for sid, row in predictions[arm].items():
            expected_policy = {"F": "fixed", "O": "operator", "G": "generic", "C": "claims"}[arm[0]]
            if row.get("policy", expected_policy) != expected_policy:
                raise ValueError(f"Prediction {arm}/{sid} has the wrong policy")
            if "consolidation" in row and row["consolidation"] != arm.endswith("1"):
                raise ValueError(f"Prediction {arm}/{sid} has the wrong consolidation condition")
            if "arm" in row and row["arm"] != arm:
                raise ValueError(f"Prediction {arm}/{sid} has a different arm tag")
            identity = metadata_identity(row)
            if identity not in benchmark_index:
                raise ValueError(f"Prediction {arm}/{sid} has no exact benchmark identity: {identity!r}")
            gt = benchmark_index[identity]
            inp = row.get("input", {})
            if isinstance(inp, dict) and "answer" in inp and text(inp["answer"]) != text(gt.get("answer")):
                raise ValueError(f"Prediction {arm}/{sid} GT answer disagrees with exact benchmark row")
            info = {"identity": identity, "is_na": text(gt.get("answer")) == NA,
                    "ground_truth": text(gt.get("answer"))}
            if sid in metadata and metadata[sid] != info:
                raise ValueError(f"Cross-arm sample identity mismatch for {sid!r}")
            metadata[sid] = info
    if len({item["identity"] for item in metadata.values()}) != len(metadata):
        raise ValueError("The same full benchmark identity has multiple sample IDs")
    if manifest is not None:
        declared_indices = json.loads(manifest.read_text(encoding="utf-8")).get("sample_id_to_index")
        if isinstance(declared_indices, dict):
            for sid, index in declared_indices.items():
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(benchmark):
                    raise ValueError(f"Manifest has an invalid benchmark index for {sid!r}")
                if str(sid) in metadata and metadata[str(sid)]["identity"] != metadata_identity(benchmark[index]):
                    raise ValueError(f"Sample {sid!r} disagrees with the manifest benchmark-row index")
    for arm in ARMS:
        for sid, row in evaluations[arm].items():
            if sid not in predictions[arm]:
                raise ValueError(f"Evaluation {arm}/{sid} has no corresponding prediction")
            expected = metadata[sid]
            for field in ("doc_id", "question"):
                observed = source_value(row, field)
                if observed is not None and observed != expected["identity"][0 if field == "doc_id" else 1]:
                    raise ValueError(f"Evaluation {arm}/{sid} {field} mismatch")
            pages = row.get("gt_evidence_pages", source_value(row, "evidence_pages"))
            if pages is not None and normalize_pages(pages) != expected["identity"][2]:
                raise ValueError(f"Evaluation {arm}/{sid} GT evidence-page mismatch")
            if "is_notanswerable_gt" in row and row["is_notanswerable_gt"] != expected["is_na"]:
                raise ValueError(f"Evaluation {arm}/{sid} answerability mismatch")
            if "ground_truth" in row and text(row["ground_truth"]) != expected["ground_truth"]:
                raise ValueError(f"Evaluation {arm}/{sid} GT answer mismatch")
            if "predicted_answer" in row and text(row["predicted_answer"]) != text(predictions[arm][sid].get("final_answer")):
                raise ValueError(f"Evaluation {arm}/{sid} prediction differs from stored final_answer (stale evaluation?)")
    expected_ids = set(manifest_ids) if manifest_ids is not None else set(metadata)
    if len(metadata) > expected_n:
        raise ValueError(f"Found {len(metadata)} sample IDs, exceeding expected cohort size {expected_n}")
    if len(expected_ids) != expected_n:
        violations.append(f"Cohort has {len(expected_ids)} known IDs; expected {expected_n}")
    if manifest_ids is not None and set(metadata) - manifest_ids:
        raise ValueError("Predictions contain IDs outside the manifest cohort")
    for arm in ARMS:
        for label, rows in (("prediction", predictions[arm]), ("evaluation", evaluations[arm])):
            if set(rows) != expected_ids or len(rows) != expected_n:
                violations.append(f"{arm} {label}: {len(rows)}/{expected_n}; {len(expected_ids - set(rows))} known IDs missing")
    complete = not violations
    groups = {"overall": expected_ids,
              "A": {sid for sid in expected_ids & set(metadata) if not metadata[sid]["is_na"]},
              "NA": {sid for sid in expected_ids & set(metadata) if metadata[sid]["is_na"]}}
    runs = {}
    for arm in ARMS:
        policy = {"F": "fixed", "O": "operator", "G": "generic", "C": "claims"}[arm[0]]
        runs[arm] = {
            "policy": policy, "consolidation": arm.endswith("1"),
            "groups": {label: group_metrics(predictions[arm], evaluations[arm], keys, metadata) for label, keys in groups.items()},
            "costs": costs(predictions[arm], trace_indices[policy]),
        }
        if len(expected_ids) != expected_n:
            # With only N (rather than a full manifest), unseen rows cannot be
            # assigned to A/NA or paired. Never promote known-ID accuracy to full N.
            runs[arm]["groups"]["overall"]["accuracy_pct"] = None
            runs[arm]["groups"]["overall"]["status"] = "partial" if evaluations[arm] else "missing"
            runs[arm]["groups"]["overall"]["n_expected"] = expected_n
            runs[arm]["groups"]["overall"]["n_missing_predictions"] = expected_n - len(predictions[arm])
            runs[arm]["groups"]["overall"]["n_missing_evaluations"] = expected_n - len(evaluations[arm])
        if len(metadata) < expected_n:
            for label in ("A", "NA"):
                entry = runs[arm]["groups"][label]
                entry["known_identity_subset_only"] = True
                entry["n_unknown_answerability_rows"] = expected_n - len(metadata)
                entry["accuracy_pct"] = None
                entry["status"] = "partial" if entry["n_evaluated"] else "missing"
    comparisons = {}
    pairs = (("O0", "F0"), ("O1", "F1"), ("F1", "F0"), ("O1", "O0"), ("O1", "F0"),
             ("O1", "G1"), ("O1", "C1"), ("G1", "F1"), ("C1", "F1"), ("G1", "C1"))
    for name_a, name_b in pairs:
        comparisons[f"{name_a}_minus_{name_b}"] = {
            label: paired(evaluations[name_a], evaluations[name_b], keys,
                          resamples=args.bootstrap_resamples, seed=args.seed)
            for label, keys in groups.items()
        }
        if len(expected_ids) != expected_n:
            entry = comparisons[f"{name_a}_minus_{name_b}"]["overall"]
            entry["n_expected"] = expected_n
            entry["n_missing_pairs"] = max(0, expected_n - entry["n"])
            entry["status"] = "partial" if entry["n"] else "missing"
        if len(metadata) < expected_n:
            for label in ("A", "NA"):
                entry = comparisons[f"{name_a}_minus_{name_b}"][label]
                entry["n_unknown_answerability_rows"] = expected_n - len(metadata)
                entry["status"] = "partial" if entry["n"] else "missing"
    factorial = {}
    for label, group in groups.items():
        keys = sorted(group & set.intersection(*(set(evaluations[arm]) for arm in ("F0", "F1", "O0", "O1"))))
        f0, f1, o0, o1 = (np.asarray([correct(evaluations[arm][sid]) for sid in keys], dtype=float) for arm in ("F0", "F1", "O0", "O1"))
        factorial[label] = {"n_expected": len(group), "n": len(keys),
                            "status": "complete" if len(keys) == len(group) else "partial" if keys else "missing",
                            "operator_main_effect": bootstrap((o0 + o1 - f0 - f1) / 2, resamples=args.bootstrap_resamples, seed=args.seed),
                            "consolidation_main_effect": bootstrap((f1 + o1 - f0 - o0) / 2, resamples=args.bootstrap_resamples, seed=args.seed),
                            "interaction_O1_minus_O0_minus_F1_plus_F0": bootstrap(o1 - o0 - f1 + f0, resamples=args.bootstrap_resamples, seed=args.seed)}
        if label == "overall" and len(expected_ids) != expected_n:
            factorial[label]["n_expected"] = expected_n
            factorial[label]["status"] = "partial" if keys else "missing"
        if label != "overall" and len(metadata) < expected_n:
            factorial[label]["n_unknown_answerability_rows"] = expected_n - len(metadata)
            factorial[label]["status"] = "partial" if keys else "missing"
    return {
        "status": "complete" if complete else "partial" if any(evaluations.values()) else "missing",
        "rules": {
            "judge": "gpt-6-luna; this program performs no model calls",
            "correctness": "score == 1 and no error; -1, missing scores and error rows stay in denominators",
            "identity": "sample_id plus exact doc_id, question, sorted GT evidence_pages, checked against benchmark; duplicate IDs/full identities rejected",
            "incomplete": "accuracy_pct is null until the stated cohort is judged; observed_rows_accuracy_pct and partial paired statistics are descriptive only",
            "refusal": "Only final_answer normalized exactly to Not answerable; empty/invalid output is not a refusal",
            "bootstrap": f"{args.bootstrap_resamples} resamples of aligned row differences, seed {args.seed}; intervals in percentage points",
            "mcnemar": "two-sided exact discordant-pair binomial test; factorial effects use paired bootstrap, not McNemar",
            "multiplicity": "Unadjusted exploratory p-values across comparisons and A/NA strata",
            "scope": "All policies generate 3 QA + 3 controller calls. Fixed selects round 3; adaptive policies may select an earlier prefix. Consolidation adds one call on that prefix; off/on share a trajectory. Policy effects therefore combine page selection and prefix stopping; cost records are audited as stored.",
        },
        "coverage": {"expected_n": expected_n, "known_ids": len(expected_ids),
                     "unknown_expected_id_count": max(0, expected_n - len(expected_ids)),
                     "metadata_known": len(metadata), "allow_partial": args.allow_partial,
                     "manifest": file_info(manifest) if manifest is not None else None,
                     "samples": file_info(args.samples_file), "violations": violations,
                     "A_NA_scope": "Groups contain only identities known from predictions; unknown expected IDs cannot be assigned an answerability label"},
        "files": files, "runs": runs, "paired_comparisons": comparisons,
        "factorial_2x2": factorial,
        "trace_diagnostics": {policy: trace_diagnostics(rows) for policy, rows in trace_indices.items()},
        "experiment_execution_costs": experiment_execution_costs(trace_indices, expected_n),
        "reference_runs": {"legacy_R2": legacy_reference(
            getattr(args, "legacy_reference", ROOT / "research/results/T002/full_R2_eval_gpt6luna.jsonl"),
            manifest, benchmark, expected_ids, evaluations["O1"],
            resamples=args.bootstrap_resamples, seed=args.seed)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", "--results_dir", type=Path, default=ROOT / "research/results/T015")
    parser.add_argument("--samples-file", type=Path, default=ROOT / "data/MMLongBench/samples.json")
    parser.add_argument("--manifest-file", type=Path)
    parser.add_argument("--legacy-reference", type=Path,
                        default=ROOT / "research/results/T002/full_R2_eval_gpt6luna.jsonl",
                        help="Optional historical same-sample reference; never affects intervention completeness/gates")
    parser.add_argument("--prefix", default="", help="Literal prefix before F0_predictions.jsonl and other file names")
    parser.add_argument("--expected-n", type=int, help="Expected selected cohort size; default manifest count or benchmark N")
    parser.add_argument("--allow-partial", action="store_true", help="Write explicitly provisional observed-subset statistics")
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261016)
    args = parser.parse_args()
    if args.bootstrap_resamples < 1 or (args.expected_n is not None and args.expected_n < 1):
        parser.error("--bootstrap-resamples and --expected-n must be positive")
    try:
        result = analyze(args)
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.exit(2, f"T015 analysis refused invalid inputs: {error}\n")
    output = args.output_file or args.results_dir / f"{args.prefix}metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"T015 {result['status']}: expected={result['coverage']['expected_n']} known_ids={result['coverage']['known_ids']}")
    for arm, run in result["runs"].items():
        group = run["groups"]["overall"]
        accuracy = "pending" if group["accuracy_pct"] is None else f"{group['accuracy_pct']:.2f}%"
        observed = "none" if group["observed_rows_accuracy_pct"] is None else f"{group['observed_rows_accuracy_pct']:.2f}%"
        print(f"{arm}: judged={group['n_evaluated']}/{result['coverage']['expected_n']} correct={group['correct']} cohort_accuracy={accuracy} observed_accuracy={observed}")
    for name, comparison in result["paired_comparisons"].items():
        row = comparison["overall"]
        if row["delta_pp"] is not None:
            print(f"{name}: {row['delta_pp']:+.2f} pp CI={row['paired_bootstrap_ci95_pp']} p={row['mcnemar_exact_p']:.5g} n={row['n']} ({row['status']})")
    print(f"Saved {output.resolve()}")
    if result["status"] != "complete" and not args.allow_partial:
        parser.exit(2, "Incomplete T015 cohort; see coverage.violations. Use --allow-partial for provisional statistics.\n")


if __name__ == "__main__":
    main()
