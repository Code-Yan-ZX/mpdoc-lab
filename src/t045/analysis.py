"""Complete-denominator, research-only T045 reporting. No model/API calls.

All differences are explicitly ``arm_b - arm_a``. Bootstrap units are physical
PDF SHA256 values, including when several document names refer to the same PDF.
An incomplete selected split produces progress only, never partial accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.t045.common import ART, OUT, digest, rows, save, sha

EXPECTED_COUNTS = {"interface": 6, "formal": 160}
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20261028045
COMPLETED_METHOD_VIEW_ARMS = ("A_sd", "C_hybrid", "E_plain", "F_context")
PAIR_FIELDS = (
    "split", "arm_a", "arm_b", "direction", "n", "pdf_clusters",
    "a_correct", "b_correct", "b_wins", "b_losses", "both_correct",
    "both_incorrect", "net_correct", "net_percentage_points",
    "mcnemar_exact_two_sided_p", "b_greater_exact_one_sided_p",
    "cluster_bootstrap_ci95_low_pp", "cluster_bootstrap_ci95_high_pp",
    "bootstrap_replicates", "bootstrap_seed",
)


def generation_fingerprint(result: dict, case: dict) -> str:
    """Identical binding to grade.fingerprint, without importing its API code."""
    return digest(dict(result=result, input=case["input"], pdf_sha256=case["pdf_sha256"]))


def exact_mcnemar(wins: int, losses: int) -> tuple[float, float]:
    """Return exact two-sided McNemar and one-sided P(B greater than A)."""
    n = wins + losses
    if not n:
        return 1.0, 1.0
    denominator = 2**n
    lower_tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / denominator
    greater_tail = sum(math.comb(n, k) for k in range(wins, n + 1)) / denominator
    return min(1.0, 2 * lower_tail), greater_tail


def paired_comparisons(
    cases: list[dict], scores: dict[str, dict[str, int]], arms: list[str], split: str,
    *, replicates: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED,
) -> list[dict]:
    """Question-weighted paired effect, resampling whole physical PDF clusters.

    Each bootstrap replicate samples the original number of PDF clusters with
    replacement. All questions in a sampled PDF travel together; the replicate's
    question count is its denominator, rather than the number of clusters.
    """
    if not cases or replicates < 1:
        raise ValueError("Nonempty cases and positive bootstrap replicates required")
    ids = [c["sample_id"] for c in cases]
    cluster_ids = sorted({c["pdf_sha256"] for c in cases})
    positions = {value: index for index, value in enumerate(cluster_ids)}
    membership = np.array([positions[c["pdf_sha256"]] for c in cases], dtype=np.int64)
    counts = np.bincount(membership, minlength=len(cluster_ids))
    # Identical cluster draws for every contrast in this split. Split-specific
    # seeds avoid implying independent questions across the six interface cases.
    split_seed = seed + (0 if split == "formal" else 1)
    rng = np.random.default_rng(split_seed)
    draws = rng.integers(0, len(cluster_ids), size=(replicates, len(cluster_ids)))
    sampled_n = counts[draws].sum(axis=1)
    result = []
    for arm_a, arm_b in itertools.combinations(arms, 2):
        a = np.array([scores[arm_a][sid] for sid in ids], dtype=np.int64)
        b = np.array([scores[arm_b][sid] for sid in ids], dtype=np.int64)
        difference = b - a
        wins, losses = int((difference == 1).sum()), int((difference == -1).sum())
        sums = np.bincount(membership, weights=difference, minlength=len(cluster_ids))
        boot = 100 * sums[draws].sum(axis=1) / sampled_n
        lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
        two_sided, greater = exact_mcnemar(wins, losses)
        result.append(dict(
            split=split, arm_a=arm_a, arm_b=arm_b, direction=f"{arm_b} - {arm_a}",
            n=len(cases), pdf_clusters=len(cluster_ids), a_correct=int(a.sum()),
            b_correct=int(b.sum()), b_wins=wins, b_losses=losses,
            both_correct=int(((a == 1) & (b == 1)).sum()),
            both_incorrect=int(((a == 0) & (b == 0)).sum()),
            net_correct=wins-losses, net_percentage_points=100 * (wins-losses) / len(cases),
            mcnemar_exact_two_sided_p=two_sided, b_greater_exact_one_sided_p=greater,
            cluster_bootstrap_ci95_low_pp=float(lo), cluster_bootstrap_ci95_high_pp=float(hi),
            bootstrap_replicates=replicates, bootstrap_seed=split_seed,
        ))
    return result


def _refusal(value: Any) -> bool:
    # Exact evaluator-style sentinel, not a heuristic classifier of prose.
    return isinstance(value, str) and value.strip().casefold() == "not answerable"


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def audit_generation_requests(events: list[dict], generations: dict[str, list[dict]],
                              cases: list[dict], plan_sha256: str,
                              included_arms: dict[str, list[str]]) -> dict:
    """Reconcile physical requests with results; never multiply usage by n.

    `generated_candidates` means observed returned choices, not an estimate of
    server work. It is unknown when any request is pending or its outcome is
    unknown. A start records a physical HTTP attempt, not proof of delivery.
    """
    case_map = {c["sample_id"]: c for c in cases}
    starts, ends = {}, {}
    errors = []
    for event in events:
        arm, split = event.get("arm"), event.get("split")
        if split not in included_arms or arm not in included_arms[split]:
            continue
        rid, sid = event.get("request_id"), event.get("sample_id")
        if not isinstance(rid, str) or not rid or sid not in case_map:
            errors.append("Request has invalid request/sample identity")
            continue
        if event.get("plan_sha256") != plan_sha256 or case_map[sid]["split"] != split:
            errors.append(f"Request identity/plan mismatch: {rid}")
        target = starts if event.get("event") == "start" else ends if event.get("event") == "end" else None
        if target is None:
            errors.append(f"Unknown request event: {rid}")
        elif rid in target:
            errors.append(f"Duplicate {event['event']} request event: {rid}")
        else:
            target[rid] = event
    for rid, end in ends.items():
        start = starts.get(rid)
        if start is None:
            errors.append(f"Response without request start: {rid}")
            continue
        for key in ("sample_id", "arm", "split", "plan_sha256", "n", "image_count", "payload_sha256"):
            if start.get(key) != end.get(key):
                errors.append(f"Request/response {key} mismatch: {rid}")
        if end.get("outcome") not in ("received", "unknown"):
            errors.append(f"Invalid request outcome: {rid}")
        if end.get("outcome") == "received":
            count, finishes = end.get("choices_count"), end.get("finish_reasons")
            if type(count) is not int or count < 0 or not isinstance(finishes, list) or len(finishes) != count:
                errors.append(f"Response choice/finish count mismatch: {rid}")
            elif any(f is not None and not isinstance(f, str) for f in finishes):
                errors.append(f"Invalid choice finish reason: {rid}")
    for rid, start in starts.items():
        if type(start.get("n")) is not int or not 1 <= start["n"] <= 8:
            errors.append(f"Invalid requested candidate multiplicity: {rid}")
        if type(start.get("image_count")) is not int or start["image_count"] < 0:
            errors.append(f"Invalid request image count: {rid}")

    linked = set()
    for arm, results in generations.items():
        for result in results:
            split, sid = result.get("split"), result.get("sample_id")
            if split not in included_arms or arm not in included_arms[split]:
                continue
            request_ids = result.get("request_ids")
            if not isinstance(request_ids, list) or any(not isinstance(r, str) for r in request_ids) or len(set(request_ids)) != len(request_ids):
                errors.append(f"Invalid result request_ids: {arm}:{sid}")
                continue
            if len(request_ids) != result.get("calls"):
                errors.append(f"Result physical call count mismatch: {arm}:{sid}")
            sample_ends = []
            for rid in request_ids:
                if rid in linked:
                    errors.append(f"Physical request linked to multiple results: {rid}")
                linked.add(rid)
                end = ends.get(rid)
                if end is None or end.get("outcome") != "received" or (end.get("arm"), end.get("sample_id")) != (arm, sid):
                    errors.append(f"Result references missing/unsettled/foreign response: {arm}:{sid}:{rid}")
                else:
                    sample_ends.append(end)
            # Same recorded subtotal convention as the frozen Recorder.summary.
            known = [r["usage"] for r in sample_ends if isinstance(r.get("usage"), dict)]
            expected = dict(
                prompt_tokens=sum(u.get("prompt_tokens", 0) for u in known),
                completion_tokens=sum(u.get("completion_tokens", 0) for u in known),
                unknown_usage_calls=len(sample_ends)-len(known),
                image_exposures=sum(r.get("image_count", 0)*r.get("n", 0) for r in sample_ends),
                length_choices=sum(f == "length" for r in sample_ends for f in r.get("finish_reasons", [])),
            )
            for key, expected_value in expected.items():
                if result.get(key) != expected_value:
                    errors.append(f"Result/journal {key} mismatch: {arm}:{sid}")

    by_split = {}
    for split, arms in included_arms.items():
        by_split[split] = {}
        for arm in arms:
            arm_starts = [r for r in starts.values() if r["split"] == split and r["arm"] == arm]
            arm_ends = [ends[r["request_id"]] for r in arm_starts if r["request_id"] in ends]
            received = [r for r in arm_ends if r.get("outcome") == "received"]
            pending = len(arm_starts)-len(arm_ends)
            unknown = sum(r.get("outcome") == "unknown" for r in arm_ends)
            returned = sum(r["choices_count"] for r in received if type(r.get("choices_count")) is int)
            usage_complete = all(isinstance(r.get("usage"), dict) and
                                 all(_number(r["usage"].get(k)) for k in ("prompt_tokens", "completion_tokens"))
                                 for r in received) and not pending and not unknown
            prompt = sum(r["usage"]["prompt_tokens"] for r in received
                         if isinstance(r.get("usage"), dict) and _number(r["usage"].get("prompt_tokens")))
            completion = sum(r["usage"]["completion_tokens"] for r in received
                             if isinstance(r.get("usage"), dict) and _number(r["usage"].get("completion_tokens")))
            by_split[split][arm] = dict(
                physical_http_calls=len(arm_starts), physical_http_responses=len(received),
                pending_http_calls=pending, unknown_outcome_http_calls=unknown,
                requested_candidates=sum(r["n"] for r in arm_starts if type(r.get("n")) is int),
                generated_candidates=returned if not pending and not unknown and not errors else None,
                returned_candidates_observed=returned,
                requested_multiplicity_counts=dict(sorted(Counter(str(r.get("n")) for r in arm_starts).items())),
                choice_finish_counts=dict(sorted(Counter(f or "unknown" for r in received for f in r.get("finish_reasons", [])).items())),
                http_status_counts=dict(sorted(Counter(str(r.get("status_code")) for r in received).items())),
                image_blocks_sent=sum(r["image_count"] for r in arm_starts if type(r.get("image_count")) is int),
                candidate_image_exposures_requested=sum(r["image_count"]*r["n"] for r in arm_starts
                                                        if type(r.get("image_count")) is int and type(r.get("n")) is int),
                prompt_tokens=prompt if usage_complete else None,
                completion_tokens=completion if usage_complete else None,
                prompt_tokens_recorded_subtotal=prompt, completion_tokens_recorded_subtotal=completion,
                request_ids_without_final_result=[r["request_id"] for r in arm_starts if r["request_id"] not in linked],
            )
    return dict(
        validation_errors=errors, by_split=by_split,
        complete=not errors and starts.keys() == ends.keys() and
                 all(e.get("outcome") == "received" for e in ends.values()) and starts.keys() == linked,
        definitions=dict(
            physical_http_calls="Unique physical HTTP attempts recorded at start; a start is not proof of network delivery.",
            generated_candidates="Returned response choices across all HTTP calls, including intermediate candidates; null for unsettled/invalid requests.",
            tokens="Raw service usage, summed once per response, never multiplied by n; not an estimate of hardware FLOPs or prefix-cache savings.",
            image_blocks_sent="Image blocks in request payloads, counted once per physical HTTP attempt.",
            candidate_image_exposures_requested="Request image blocks times requested completion multiplicity; not unique pages or actual visual tokens.",
        ),
    )


def docpilot_termination(result: dict, trace: dict) -> dict:
    """Describe frozen native state without changing its answer or score."""
    state = trace.get("state")
    if not isinstance(state, dict):
        if result.get("execution_status") == "failed":
            return dict(classification="adapter_execution_failure_without_native_state",
                        error_type=trace.get("error_type"))
        raise ValueError("Successful DocPilot result missing native state")
    candidate = state.get("candidate_answer")
    answer = candidate.get("answer", "") if isinstance(candidate, dict) else ""
    if answer != result.get("predicted_answer"):
        raise ValueError("DocPilot native candidate differs from frozen predicted answer")
    done = state.get("done")
    if type(done) is not bool:
        raise ValueError("DocPilot native done flag missing")
    budget, history = state.get("budget", {}), state.get("history", [])
    steps, cap = budget.get("step_used"), budget.get("max_steps")
    verification = state.get("verification")
    accepted = verification.get("accepted") if isinstance(verification, dict) else None
    finish_steps = sum(h.get("action", {}).get("action_type") == "finish" for h in history)
    limit_reached = type(steps) is int and type(cap) is int and steps >= cap
    if done:
        classification = "native_terminal_accepted" if accepted is True else "native_terminal_other"
    elif limit_reached:
        classification = "step_budget_reached_with_candidate" if answer else "step_budget_reached_without_candidate"
    else:
        classification = "nonterminal_with_candidate" if answer else "nonterminal_without_candidate"
    return dict(classification=classification, native_done=done,
                execution_status=result.get("execution_status"),
                verification="accepted" if accepted is True else "rejected" if accepted is False else "absent",
                has_candidate_answer=bool(answer), answer_returned_without_native_terminal=bool(answer) and not done,
                native_step_used=steps, native_max_steps=cap, finish_action_count=finish_steps,
                decision_action_count=len(history)-finish_steps,
                last_action_type=history[-1].get("action", {}).get("action_type") if history else None,
                token_length_truncated=result.get("final_finish_reason") == "length")


SOURCE_STRATA = ("cards_changed", "identical_nonempty", "both_empty")


def describe_source_cards(plain: dict, context: dict, source_identity: dict) -> dict:
    """Classify the actual card strings rendered by the frozen navigator.

    Offsets, extraction metadata and serialized card-file hashes are deliberately
    absent from the classification rule. Only the candidate pages' card text is
    rendered, in the exact physical-page order used by runner.simple.
    """
    for body in (plain, context):
        for key in ("sample_id", "question_sha256", "pdf_sha256"):
            if body.get(key) != source_identity[key]:
                raise ValueError(f"Source card {key} binding mismatch")
    candidates = plain.get("candidate_pages")
    if (not isinstance(candidates, list) or any(type(p) is not int or p < 1 for p in candidates)
            or len(set(candidates)) != len(candidates) or candidates != context.get("candidate_pages")):
        raise ValueError("Source card candidate pages differ or are invalid")
    texts = []
    rendered = []
    for body in (plain, context):
        cards = body.get("cards")
        if not isinstance(cards, dict):
            raise ValueError("Source card map missing")
        selected = {str(p): cards.get(str(p), "") for p in candidates}
        if any(not isinstance(value, str) for value in selected.values()):
            raise ValueError("Source card text must be a string")
        texts.append(selected)
        rendered.append("".join(f"Page {p}: {selected[str(p)]}\n\n" for p in sorted(candidates) if selected[str(p)]))
    e, f = texts
    if any(len(e[str(p)]) != len(f[str(p)]) for p in candidates):
        raise ValueError("Paired source card character budgets differ")
    changed = [p for p in candidates if e[str(p)] != f[str(p)]]
    category = ("cards_changed" if rendered[0] != rendered[1] else
                "identical_nonempty" if rendered[0] else "both_empty")
    return dict(
        **source_identity, category=category, candidate_page_count=len(candidates),
        changed_card_pages=changed, changed_card_count=len(changed),
        both_empty_card_count=sum(not e[str(p)] and not f[str(p)] for p in candidates),
        plain_nonempty_card_count=sum(bool(v) for v in e.values()),
        context_nonempty_card_count=sum(bool(v) for v in f.values()),
        plain_rendered_characters=len(rendered[0]), context_rendered_characters=len(rendered[1]),
        identical_rendered_navigation_cards=rendered[0] == rendered[1],
        plain_rendered_cards_sha256=digest(rendered[0]), context_rendered_cards_sha256=digest(rendered[1]),
    )


def load_source_card_descriptors(cases: list[dict], artifact_directory: Path,
                                 frozen_resources: dict[str, str]) -> dict[str, dict]:
    """Read only pre-frozen card artifacts, with source identity and SHA checks."""
    descriptors = {}
    for case in cases:
        bodies = []
        for arm in ("E_plain", "F_context"):
            path = Path(artifact_directory) / "cards" / arm / (case["sample_id"] + ".json")
            expected = frozen_resources.get(str(path))
            if not expected or sha(path) != expected:
                raise ValueError(f"Source card missing frozen binding or SHA mismatch: {path}")
            bodies.append(json.loads(path.read_text()))
        identity = dict(sample_id=case["sample_id"], pdf_sha256=case["pdf_sha256"],
                        question_sha256=case["question_sha256"])
        descriptors[case["sample_id"]] = describe_source_cards(*bodies, identity)
    return descriptors


def _accounting(generations: list[dict], denominator: int) -> dict:
    """Report missing/unknown accounting explicitly, never as known zero cost."""
    fields = ("calls", "prompt_tokens", "completion_tokens", "image_exposures",
              "length_choices", "elapsed_seconds", "model_http_seconds")
    result: dict[str, Any] = {}
    unknown_usage_rows = [r for r in generations if not _number(r.get("unknown_usage_calls"))]
    unknown_usage_calls = sum(r["unknown_usage_calls"] for r in generations if _number(r.get("unknown_usage_calls")))
    result["unknown_usage_calls"] = unknown_usage_calls
    result["missing_usage_status_samples"] = len(unknown_usage_rows)
    for field in fields:
        available = [r[field] for r in generations if _number(r.get(field))]
        missing = len(generations) - len(available)
        subtotal = sum(available)
        complete = missing == 0
        if field in ("prompt_tokens", "completion_tokens"):
            complete = complete and unknown_usage_calls == 0 and not unknown_usage_rows
        result[field] = subtotal if complete else None
        result[field + "_recorded_subtotal"] = subtotal
        result[field + "_missing_samples"] = missing
        result[field + "_per_expected_sample"] = subtotal / denominator if complete and denominator else None
    result["qa_page_exposures"] = sum(len(r["pages_for_qa"]) for r in generations if isinstance(r.get("pages_for_qa"), list))
    result["qa_pages_missing_samples"] = sum(not isinstance(r.get("pages_for_qa"), list) for r in generations)
    result["final_truncations"] = sum(r.get("final_finish_reason") == "length" for r in generations)
    result["samples_with_any_length_finish"] = sum(_number(r.get("length_choices")) and r["length_choices"] > 0 for r in generations)
    result["refusal_sentinel_count"] = sum(_refusal(r.get("predicted_answer")) for r in generations)
    result["execution_failures"] = sum(r.get("execution_status") != "success" for r in generations)
    result["execution_successes"] = sum(r.get("execution_status") == "success" for r in generations)
    return result


def _arm_list(value: Any, name: str, allowed: list[str] | None = None) -> list[str]:
    arms = list(value) if isinstance(value, (list, dict)) else []
    if not arms or any(not isinstance(a, str) or not a for a in arms) or len(arms) != len(set(arms)):
        raise ValueError(f"{name} must contain unique nonempty arm names")
    if allowed is not None and set(arms) - set(allowed):
        raise ValueError(f"{name} contains arms outside the frozen plan")
    return arms


def _direction(pairs: list[dict], treatment: str, control: str) -> dict | None:
    for row in pairs:
        if {row["arm_a"], row["arm_b"]} == {treatment, control}:
            sign = 1 if row["arm_b"] == treatment else -1
            lo, hi = row["cluster_bootstrap_ci95_low_pp"], row["cluster_bootstrap_ci95_high_pp"]
            return dict(treatment=treatment, control=control,
                        net_percentage_points=sign * row["net_percentage_points"],
                        cluster_bootstrap_ci95_pp=[lo, hi] if sign == 1 else [-hi, -lo],
                        exact_two_sided_p=row["mcnemar_exact_two_sided_p"])
    return None


def _decision(summary: dict) -> dict:
    decision: dict[str, Any] = dict(
        scope="internal_development_research_only", automatic_actions=[],
        sota_claim=False, interface_scores_are_method_eligibility_criteria=False,
    )
    if summary.get("report_view_arms") is not None:
        decision.update(comparison_scope="fixed_completed_method_view_of_original_six_arm_study",
                        report_view_arms=summary["report_view_arms"],
                        six_method_ranking_provided=False)
    if summary["status"] != "complete":
        decision.update(status="withheld_incomplete_or_invalid",
                        recommendation="Resolve missing or invalid records before comparing methods.")
        return decision
    formal = summary.get("effects", {}).get("formal")
    if formal is None:
        decision.update(status="interface_only_no_method_selection",
                        recommendation="Use interface execution and receipt checks to establish eligibility; do not select methods by these scores.")
        return decision
    arm_stats = formal["arms"]
    best = max(r["correct"] for r in arm_stats.values())
    leaders = [a for a, r in arm_stats.items() if r["correct"] == best]
    decision.update(status="manual_research_review", observed_accuracy_leaders=leaders,
                    recommendation="Review the observed leaders together with paired uncertainty and generation cost; these development results do not establish external superiority.")
    pairs = formal["paired"]
    # These two controls answer different questions: E isolates the card
    # construction mechanism; C tests whether that mechanism beats full-source
    # retrieval with the same backbone. Do not substitute F>A for either test.
    context_arm = next((a for a in arm_stats if a in ("F_context", "F_dependency")), None)
    plain_arm = next((a for a in arm_stats if a == "E_plain"), None)
    if context_arm and plain_arm:
        context = _direction(pairs, context_arm, plain_arm)
        assert context is not None
        effect = context["net_percentage_points"]
        low = context["cluster_bootstrap_ci95_pp"][0]
        context["assessment"] = ("no_positive_point_estimate" if effect <= 0 else
                                  "positive_exploratory_signal" if low > 0 else
                                  "positive_point_estimate_uncertain")
        context["execution_failure_difference"] = (arm_stats[context_arm]["execution_failures"] -
                                                   arm_stats[plain_arm]["execution_failures"])
        context["refusal_sentinel_difference"] = (arm_stats[context_arm]["refusal_sentinel_count"] -
                                                  arm_stats[plain_arm]["refusal_sentinel_count"])
        context["recipe_disposition"] = ("stop_this_recipe_for_no_observed_net_gain" if effect <= 0 else
                                          "review_all_discordant_source_cases_before_any_followup")
        decision["context_construction_vs_plain"] = context
        if "C_hybrid" in arm_stats:
            decision["context_vs_full_source_retrieval"] = _direction(pairs, context_arm, "C_hybrid")
    decision["inference_limits"] = [
        "All selected examples are previously exposed internal development data.",
        "McNemar probabilities are exact for paired question outcomes but assume independent discordant questions; repeated questions from a PDF may violate that assumption.",
        "PDF-cluster bootstrap intervals describe paired uncertainty while preserving within-PDF dependence; all pairwise comparisons are exploratory and unadjusted for multiplicity.",
        "Legacy image_exposures are completion-multiplicity-weighted image blocks; image_blocks_sent separately counts physical request payload image blocks.",
    ]
    return decision


def analyze_data(
    plan: dict, cases: list[dict], generations: dict[str, list[dict]], judgments: list[dict],
    *, plan_sha256: str, eligibility: dict | None = None,
    splits: tuple[str, ...] = ("interface", "formal"),
    expected_counts: dict[str, int] | None = None, force_progress: bool = False,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    report_view_arms: tuple[str, ...] | None = None,
) -> dict:
    """Pure reporting entry point; smaller expected counts are for CPU fixtures.

    CLI always enforces the fixed 6-interface/160-formal protocol. Eligibility is
    an independently recorded interface decision, never inferred from accuracy.
    """
    expected_counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    arms = _arm_list(plan.get("arms"), "plan.arms")
    eligibility = eligibility or {}
    formal_arms = _arm_list(eligibility.get("formal_arms", arms), "eligibility.formal_arms", arms)
    interface_arms = _arm_list(eligibility.get("interface_arms", arms), "eligibility.interface_arms", arms)
    if not splits or any(s not in EXPECTED_COUNTS for s in splits) or len(set(splits)) != len(splits):
        raise ValueError("Choose unique interface/formal splits")
    by_split_arms = {"formal": formal_arms, "interface": interface_arms}
    # This is an explicitly fixed reporting view, not a changed experimental
    # plan or eligibility decision. Default all-method analysis is unchanged.
    if report_view_arms is not None:
        if tuple(report_view_arms) != COMPLETED_METHOD_VIEW_ARMS or splits != ("formal",):
            raise ValueError("Only the fixed A/C/E/F formal completed-method view is supported")
        _arm_list(list(report_view_arms), "report_view_arms", formal_arms)
    effect_arms = {s: list(report_view_arms) if report_view_arms is not None else by_split_arms[s]
                   for s in splits}
    summary: dict[str, Any] = dict(
        experiment="T045", status="progress_only", research_only=True,
        protocol_backbone="Qwen3.5-9B", protocol_judge="gpt-6-luna",
        plan_sha256=plan_sha256, requested_splits=list(splits),
        expected_counts={s: expected_counts[s] for s in splits},
        planned_arms=arms, formal_arms=formal_arms, interface_arms=interface_arms,
        excluded_formal_arms=[a for a in arms if a not in formal_arms],
        eligibility=eligibility, progress={}, validation_errors=[],
        denominator_policy="Every expected sample including execution failures; unresolved judgments block all selected-split effects.",
        comparison_direction="arm_b - arm_a; b_wins means B correct and A incorrect",
        bootstrap=dict(unit="physical_pdf_sha256", replicates=bootstrap_replicates,
                       seed=BOOTSTRAP_SEED, estimand="question-weighted paired accuracy difference"),
        primary_comparison=plan.get("primary_comparison", "F_context minus E_plain"),
        effect_arms_by_split=effect_arms,
    )
    if report_view_arms is not None:
        summary.update(
            report_view_arms=list(report_view_arms),
            report_view=dict(
                kind="fixed_completed_method_view_of_original_six_arm_study",
                arm_selection_basis="Explicitly fixed A/C/E/F reporting scope; not chosen using correctness scores.",
                original_plan_sha256=plan_sha256,
                original_planned_arms=arms,
                original_formal_arms=formal_arms,
                primary_comparison="F_context minus E_plain",
                completion_denominator_per_arm=expected_counts["formal"],
                full_study_continues=True, remaining_methods=[a for a in arms if a not in report_view_arms],
                study_plan_or_eligibility_changed=False, six_method_ranking_provided=False,
                interpretation="Complete 160-question method comparisons within the fixed A/C/E/F view; B/D continue under the original six-arm plan. This view does not establish a six-method ranking or SOTA.",
            ),
        )
    errors = summary["validation_errors"]
    case_map: dict[str, dict] = {}
    for case in cases:
        sid = case.get("sample_id")
        if not isinstance(sid, str) or not sid:
            errors.append("Case missing nonempty sample_id")
            continue
        if sid in case_map:
            errors.append(f"Duplicate case {sid}")
        case_map[sid] = case
        pdf_hash = case.get("pdf_sha256")
        if not isinstance(pdf_hash, str) or len(pdf_hash) != 64 or any(c not in "0123456789abcdef" for c in pdf_hash):
            errors.append(f"Case {sid} missing physical PDF SHA256")
        if case.get("split") not in EXPECTED_COUNTS:
            errors.append(f"Unknown case split for {sid}")
        if not isinstance(case.get("input"), dict):
            errors.append(f"Missing original input for {sid}")
    by_split = {s: [c for c in cases if c.get("split") == s] for s in splits}
    for split, selected in by_split.items():
        if len(selected) != expected_counts[split]:
            errors.append(f"{split} case denominator {len(selected)} != expected {expected_counts[split]}")

    gen_index: dict[tuple[str, str], list[dict]] = defaultdict(list)
    grade_index: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for arm, values in generations.items():
        if arm not in arms:
            errors.append(f"Result file for unplanned arm {arm}")
            continue
        for row in values:
            sid = row.get("sample_id")
            if sid not in case_map:
                errors.append(f"Unknown generation sample {arm}:{sid}")
                continue
            if row.get("arm") != arm:
                errors.append(f"Result stored under wrong arm {arm}:{sid}")
                continue
            gen_index[(sid, arm)].append(row)
    for row in judgments:
        sid, arm = row.get("sample_id"), row.get("arm")
        if sid not in case_map or arm not in arms:
            errors.append(f"Unknown judgment identity {arm}:{sid}")
            continue
        grade_index[(sid, arm)].append(row)

    settled: dict[str, dict[str, dict[str, int]]] = {}
    all_complete = True
    for split, selected in by_split.items():
        effective = effect_arms[split]
        split_progress = summary["progress"][split] = {}
        settled[split] = {}
        for arm in arms:
            included = arm in effective
            scores: dict[str, int] = {}
            valid_generations = []
            absent_generation, absent_judgment, unresolved, invalid = [], [], [], []
            local_errors = []
            for case in selected:
                sid = case["sample_id"]
                found_gen = gen_index.get((sid, arm), [])
                found_grade = grade_index.get((sid, arm), [])
                if not found_gen:
                    absent_generation.append(sid)
                if not found_grade:
                    absent_judgment.append(sid)
                if len(found_gen) > 1 or len(found_grade) > 1:
                    local_errors.append(f"Duplicate generation or judgment: {arm}:{sid}")
                    invalid.append(sid)
                    continue
                if found_gen:
                    result = found_gen[0]
                    valid_generations.append(result)
                    mismatches = []
                    for key, expected in (("split", split), ("pdf_sha256", case["pdf_sha256"]),
                                          ("input_sha256", digest(case["input"])), ("plan_sha256", plan_sha256)):
                        if result.get(key) != expected:
                            mismatches.append(f"generation.{key}")
                    if result.get("execution_status") not in ("success", "failed"):
                        mismatches.append("generation.execution_status")
                    if not isinstance(result.get("predicted_answer"), str):
                        mismatches.append("generation.predicted_answer")
                    if found_grade:
                        judgment = found_grade[0]
                        if judgment.get("unresolved_judge") is not False:
                            unresolved.append(sid)
                        for key, expected in (("split", split), ("pdf_sha256", case["pdf_sha256"]),
                                              ("plan_sha256", plan_sha256),
                                              ("predicted_answer", result.get("predicted_answer")),
                                              ("generation_fingerprint", generation_fingerprint(result, case)),
                                              ("judge_model", "gpt-6-luna"), ("judge_max_tokens", 512),
                                              ("judge_temperature", 0), ("add_notanswerable", True),
                                              ("execution_failure", result.get("execution_status") != "success")):
                            if judgment.get(key) != expected:
                                mismatches.append(f"judgment.{key}")
                        score = judgment.get("score")
                        if not isinstance(score, (int, float)) or isinstance(score, bool) or score not in (0, 1):
                            if sid not in unresolved:
                                mismatches.append("judgment.score")
                        elif result.get("execution_status") != "success" and score != 0:
                            mismatches.append("execution_failure_must_score_zero")
                        elif not mismatches and sid not in unresolved:
                            scores[sid] = int(score)
                    if mismatches:
                        invalid.append(sid)
                        local_errors.append(f"Binding/configuration mismatch {arm}:{sid}: {', '.join(mismatches)}")
            complete = not (absent_generation or absent_judgment or unresolved or invalid)
            split_progress[arm] = dict(
                included_in_effects=included, expected_samples=expected_counts[split],
                eligible_under_study_protocol=arm in by_split_arms[split],
                generation_records=len(valid_generations), settled_valid_labels=len(scores),
                complete=complete, missing_generation_ids=absent_generation,
                missing_judgment_ids=absent_judgment, unresolved_judge_ids=unresolved,
                invalid_record_ids=sorted(set(invalid)), record_errors=local_errors,
                accounting_on_available_generations=_accounting(valid_generations, expected_counts[split]),
            )
            if included:
                all_complete = all_complete and complete
                errors.extend(local_errors)
                settled[split][arm] = scores

    if errors:
        summary["status"] = "invalid_progress_only"
    elif all_complete and not force_progress:
        summary["status"] = "complete"
        summary["effects"] = {}
        for split, selected in by_split.items():
            effective = effect_arms[split]
            arm_summaries = {}
            for arm in effective:
                generation_rows = [gen_index[(c["sample_id"], arm)][0] for c in selected]
                correct = sum(settled[split][arm].values())
                n = expected_counts[split]
                groups = {}
                for group in sorted({c.get("group", "unspecified") for c in selected}):
                    group_cases = [c for c in selected if c.get("group", "unspecified") == group]
                    group_results = [gen_index[(c["sample_id"], arm)][0] for c in group_cases]
                    group_correct = sum(settled[split][arm][c["sample_id"]] for c in group_cases)
                    refusal_correct = sum(
                        _refusal(r["predicted_answer"]) and settled[split][arm][r["sample_id"]] == 1
                        for r in group_results
                    )
                    groups[group] = dict(
                        n=len(group_cases), correct=group_correct,
                        incorrect=len(group_cases)-group_correct,
                        accuracy_percent=100*group_correct/len(group_cases),
                        correct_refusal_sentinels=refusal_correct,
                        **_accounting(group_results, len(group_cases)),
                    )
                arm_summaries[arm] = dict(
                    n=n, correct=correct, incorrect=n-correct,
                    accuracy=correct/n, accuracy_percent=100*correct/n,
                    by_group=groups, **_accounting(generation_rows, n),
                )
            summary["effects"][split] = dict(
                n=expected_counts[split], physical_pdf_clusters=len({c["pdf_sha256"] for c in selected}),
                group_counts=dict(Counter(c.get("group", "unspecified") for c in selected)),
                arms=arm_summaries,
                paired=paired_comparisons(selected, settled[split], effective, split,
                                          replicates=bootstrap_replicates),
            )
            summary["effects"][split]["discordant_samples"] = [
                dict(arm_a=a, arm_b=b,
                     b_win_ids=[c["sample_id"] for c in selected
                                if settled[split][b][c["sample_id"]] > settled[split][a][c["sample_id"]]],
                     b_loss_ids=[c["sample_id"] for c in selected
                                 if settled[split][b][c["sample_id"]] < settled[split][a][c["sample_id"]]])
                for a, b in itertools.combinations(effective, 2)
            ]
    summary["decision"] = _decision(summary)
    return summary


def write_report(directory: Path, summary: dict, suffix: str = "") -> None:
    """Overwrite even stale complete artifacts when a rerun finds missing data."""
    directory = Path(directory)
    save(directory / f"summary{suffix}.json", summary)
    save(directory / f"decision{suffix}.json", summary["decision"])
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=PAIR_FIELDS, lineterminator="\n")
    writer.writeheader()
    for effect in summary.get("effects", {}).values():
        writer.writerows(effect["paired"])
    path = directory / f"paired{suffix}.csv"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(buf.getvalue())
    temporary.replace(path)
    subgroup_buf = io.StringIO(newline="")
    subgroup_writer = csv.DictWriter(subgroup_buf, fieldnames=("source_stratum", *PAIR_FIELDS), lineterminator="\n")
    subgroup_writer.writeheader()
    if summary["status"] == "complete":
        for split_report in summary.get("source_intervention", {}).get("by_split", {}).values():
            for category, group in split_report["groups"].items():
                if group.get("paired_F_minus_E") is not None:
                    subgroup_writer.writerow(dict(source_stratum=category, **group["paired_F_minus_E"]))
    subgroup_path = directory / f"source_strata_paired{suffix}.csv"
    temporary = subgroup_path.with_suffix(subgroup_path.suffix + ".tmp")
    temporary.write_text(subgroup_buf.getvalue())
    temporary.replace(subgroup_path)


def attach_runtime_reporting(summary: dict, generations: dict[str, list[dict]],
                             cases: list[dict], events: list[dict],
                             native_traces: dict[str, dict], trace_errors: list[str] | None = None) -> dict:
    """Attach receipt-based cost and native termination, withholding stale effects."""
    included = summary.get("effect_arms_by_split") or {
        s: summary["formal_arms"] if s == "formal" else summary["interface_arms"]
        for s in summary["requested_splits"]}
    audit = audit_generation_requests(events, generations, cases, summary["plan_sha256"], included)
    summary["generation_cost_audit"] = audit
    errors = audit["validation_errors"] + list(trace_errors or [])
    for split, arm_costs in audit["by_split"].items():
        for arm, cost in arm_costs.items():
            summary["progress"][split][arm]["request_accounting"] = cost
            effect = summary.get("effects", {}).get(split)
            if effect is not None:
                effect["arms"][arm]["request_accounting"] = cost
    native_details = {}
    for split, arms in included.items():
        if "D_docpilot" not in arms:
            continue
        details = {}
        for result in generations.get("D_docpilot", []):
            if result.get("split") != split:
                continue
            sid = result["sample_id"]
            try:
                details[sid] = docpilot_termination(result, native_traces[sid])
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(f"DocPilot native trace invalid {sid}: {exc}")
        native = dict(
            result_samples=sum(r.get("split") == split for r in generations.get("D_docpilot", [])),
            audited_samples=len(details),
            classification_counts=dict(sorted(Counter(r["classification"] for r in details.values()).items())),
            verification_counts=dict(sorted(Counter(r.get("verification", "unavailable") for r in details.values()).items())),
            per_sample=details,
            interpretation="Describes native termination only; budget candidates retain the frozen prediction and standing score. Automatic finish is excluded from decision_action_count.",
        )
        native_details[split] = native
        summary["progress"][split]["D_docpilot"]["native_termination"] = native
        effect = summary.get("effects", {}).get(split)
        if effect is not None:
            effect["arms"]["D_docpilot"]["native_termination"] = native
    summary["docpilot_native_termination"] = native_details
    if errors:
        summary["validation_errors"].extend(errors)
        summary["status"] = "invalid_progress_only"
    elif summary["status"] == "complete" and not audit["complete"]:
        summary["status"] = "progress_only"
    if summary["status"] != "complete":
        summary.pop("effects", None)
    summary["decision"] = _decision(summary)
    return summary


def attach_source_intervention_reporting(summary: dict, descriptors: dict[str, dict],
                                         cases: list[dict], judgments: list[dict],
                                         request_events: list[dict] | None = None) -> dict:
    """Posthoc source-only descriptors; subgroup outcomes require full completion."""
    selected = [c for c in cases if c["split"] in summary["requested_splits"]]
    expected_ids = {c["sample_id"] for c in selected}
    if set(descriptors) != expected_ids:
        raise ValueError("Source intervention descriptors do not cover the exact selected cases")
    if any(d.get("category") not in SOURCE_STRATA for d in descriptors.values()):
        raise ValueError("Invalid source intervention category")
    report = dict(
        scope="posthoc_source_only_descriptive_stratification", confirmatory=False,
        grouping_uses_predictions_or_scores=False,
        primary_denominator_unchanged=summary["expected_counts"],
        category_definitions=dict(
            cards_changed="The exact rendered navigation card strings differ between E and F.",
            identical_nonempty="The exact rendered navigation card strings are equal and nonempty.",
            both_empty="Both rendered navigation card strings are empty; the shared question/prompt remain present.",
        ),
        interpretation=[
            "These strata are reporting additions, not pre-registered confirmatory subgroups; no sample is removed from the primary 160-question comparison.",
            "Identical card text with identical navigation payload and seed can still produce generation/execution variation in this run; outcome differences in that stratum cannot establish a card-construction effect.",
            "Navigation changes may affect both selected pages and the generated document overview passed to QA; effects are not attributable solely to page selection.",
            "Subgroup intervals and exact tests are exploratory and unadjusted; they are not a test of effect heterogeneity between strata.",
        ],
        descriptors=descriptors, by_split={},
    )
    navigation = defaultdict(list)
    for event in request_events or []:
        if event.get("event") == "start" and event.get("stage") == "navigation" and event.get("arm") in ("E_plain", "F_context"):
            navigation[(event.get("sample_id"), event["arm"])].append(event)
    for split in summary["requested_splits"]:
        split_cases = [c for c in selected if c["split"] == split]
        groups = {}
        for category in SOURCE_STRATA:
            group_cases = [c for c in split_cases if descriptors[c["sample_id"]]["category"] == category]
            ids = [c["sample_id"] for c in group_cases]
            payload_counts = Counter()
            for sid in ids:
                e, f = navigation.get((sid, "E_plain"), []), navigation.get((sid, "F_context"), [])
                if len(e) == len(f) == 1 and e[0].get("payload_sha256") and f[0].get("payload_sha256"):
                    payload_counts["same_payload_and_seed" if (e[0]["payload_sha256"], e[0].get("seed")) ==
                                   (f[0]["payload_sha256"], f[0].get("seed")) else "different_payload_or_seed"] += 1
                else:
                    payload_counts["not_yet_comparable"] += 1
            groups[category] = dict(n=len(group_cases), sample_ids=ids,
                                    physical_pdf_clusters=len({c["pdf_sha256"] for c in group_cases}),
                                    navigation_request_comparison=dict(payload_counts))
        report["by_split"][split] = dict(n=len(split_cases), groups=groups)
        effect = summary.get("effects", {}).get(split)
        if summary["status"] != "complete" or effect is None or not {"E_plain", "F_context"}.issubset(effect["arms"]):
            continue
        scores = {arm: {r["sample_id"]: int(r["score"]) for r in judgments
                        if r["arm"] == arm and r["split"] == split}
                  for arm in ("E_plain", "F_context")}
        for category, group in groups.items():
            group_cases = [c for c in split_cases if c["sample_id"] in set(group["sample_ids"])]
            group["paired_F_minus_E"] = (paired_comparisons(group_cases, scores, ["E_plain", "F_context"], split)[0]
                                          if group_cases else None)
        whole = next(p for p in effect["paired"] if {p["arm_a"], p["arm_b"]} == {"E_plain", "F_context"})
        whole = (whole if whole["arm_b"] == "F_context" else
                 dict(whole, b_wins=whole["b_losses"], b_losses=whole["b_wins"], net_correct=-whole["net_correct"]))
        group_pairs = [g["paired_F_minus_E"] for g in groups.values() if g["paired_F_minus_E"] is not None]
        for field in ("n", "b_wins", "b_losses", "net_correct"):
            if sum(p[field] for p in group_pairs) != whole[field]:
                raise ValueError(f"Source strata do not reconstruct the primary comparison: {field}")
        report["by_split"][split]["primary_pair_totals_reconstructed"] = True
    summary["source_intervention"] = report
    return summary


def analyze_directory(directory: Path = OUT, *, split: str = "all", force_progress: bool = False,
                      report_view_arms: tuple[str, ...] | None = None) -> dict:
    directory = Path(directory)
    plan_path = directory / "plan.json"
    plan = json.loads(plan_path.read_text())
    ph = sha(plan_path)
    cases_path = Path(plan.get("cases_path", ART / "cases.jsonl"))
    case_rows = rows(cases_path)
    input_errors = []
    if plan.get("model") != "Qwen3.5-9B":
        input_errors.append("Plan backbone differs from fixed Qwen3.5-9B protocol")
    if plan.get("formal_questions") != 160 or plan.get("interface_questions") != 6:
        input_errors.append("Plan denominators differ from fixed 160-formal/6-interface protocol")
    expected_judge = dict(model="gpt-6-luna", max_tokens=512, temperature=0, add_notanswerable=True)
    if plan.get("judge") != expected_judge:
        input_errors.append("Plan judge differs from standing evaluator protocol")
    if plan.get("cases_sha256") != sha(cases_path):
        input_errors.append("Case file SHA256 differs from frozen plan")
    freeze_path = directory / "freeze.json"
    frozen = json.loads(freeze_path.read_text()) if freeze_path.exists() else {}
    if freeze_path.exists() and frozen.get("plan_sha256") != ph:
        input_errors.append("Plan SHA256 differs from freeze record")
    arms = _arm_list(plan.get("arms"), "plan.arms")
    eligibility_path = directory / "eligibility.json"
    eligibility = json.loads(eligibility_path.read_text()) if eligibility_path.exists() else None
    if eligibility and eligibility.get("plan_sha256", ph) != ph:
        input_errors.append("Eligibility refers to a different plan")
    selected_splits = ("interface", "formal") if split == "all" else (split,)
    generations = {a: rows(directory / "arms" / a / "results.jsonl") for a in arms}
    judgments = rows(directory / "judgments.jsonl")
    result = analyze_data(
        plan, case_rows, generations,
        judgments, plan_sha256=ph, eligibility=eligibility,
        splits=selected_splits, force_progress=force_progress or bool(input_errors),
        report_view_arms=report_view_arms,
    )
    native_traces, trace_errors = {}, []
    for row in generations.get("D_docpilot", []):
        included = result["effect_arms_by_split"].get(row.get("split"), [])
        if row.get("split") not in selected_splits or "D_docpilot" not in included:
            continue
        try:
            path = Path(row["trace_path"])
            if sha(path) != row["trace_sha256"]:
                raise ValueError("SHA256 mismatch")
            native_traces[row["sample_id"]] = json.loads(path.read_text())
        except (ValueError, KeyError, TypeError, OSError) as exc:
            trace_errors.append(f"DocPilot trace binding failed {row['sample_id']}: {exc}")
    # Read the journal after results, so newly finalized rows cannot refer to a
    # request absent merely because an earlier journal snapshot was used.
    request_events = rows(directory / "generation_requests.jsonl")
    attach_runtime_reporting(result, generations, case_rows, request_events, native_traces, trace_errors)
    if input_errors:
        result["status"] = "invalid_progress_only"
        result["validation_errors"].extend(input_errors)
        result.pop("effects", None)
        result["decision"] = _decision(result)
    if {"E_plain", "F_context"}.issubset(arms):
        try:
            selected_cases = [c for c in case_rows if c["split"] in selected_splits]
            descriptors = load_source_card_descriptors(selected_cases, cases_path.parent,
                                                        frozen.get("prepared_resources", {}))
            attach_source_intervention_reporting(result, descriptors, selected_cases, judgments, request_events)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            result["status"] = "invalid_progress_only"
            result["validation_errors"].append(f"Source intervention reporting validation: {exc}")
            result.pop("effects", None)
            result.pop("source_intervention", None)
            result["decision"] = _decision(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--split", choices=("all", "interface", "formal"), default="all")
    parser.add_argument("--progress", action="store_true", help="Suppress effects even when all selected records are complete")
    args = parser.parse_args()
    suffix = "" if args.split == "all" else "_" + args.split
    try:
        summary = analyze_directory(args.out, split=args.split, force_progress=args.progress)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        summary = dict(experiment="T045", status="invalid_progress_only", research_only=True,
                       requested_splits=[args.split], validation_errors=[f"{type(exc).__name__}: {exc}"])
        summary["decision"] = _decision(summary)
    write_report(args.out, summary, suffix)
    print(json.dumps(dict(status=summary["status"], summary_path=str(args.out / f"summary{suffix}.json"),
                         validation_errors=summary.get("validation_errors", [])), ensure_ascii=False))


if __name__ == "__main__":
    main()
