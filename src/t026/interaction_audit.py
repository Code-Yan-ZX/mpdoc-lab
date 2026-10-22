"""Read-only recount of historical retry/cap factorial and T021 differences.

No model, judge, encoder, GPU, baseline execution, or old-file mutation. The
only output is research/results/T026/interaction_audit.json.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T026/interaction_audit.json"
INPUTS = {}


def bind(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    key = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    data = p.read_bytes()
    INPUTS[key] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return data


def load(path):
    return json.loads(bind(path))


def lines(path):
    return [json.loads(line) for line in bind(path).decode().splitlines() if line.strip()]


def identity(r):
    return (r["doc_id"], r["question"], tuple(sorted(r.get("evidence_pages", []))))


def correct(r):
    return int(r.get("score") == 1 and not r.get("error"))


def mcnemar(a, b):
    wins = int(np.sum((a == 1) & (b == 0)))
    losses = int(np.sum((a == 0) & (b == 1)))
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.0
    return {"wins": wins, "losses": losses, "exact_two_sided_mcnemar_p": p}


def main():
    cells = {
        "A0": {"retry_attempts": 3, "cap": 9, "score": "research/results/T002/full_R2_eval_gpt6luna.jsonl", "result": "research/results/T002/full_R2_results.json"},
        "A1": {"retry_attempts": 1, "cap": 9, "score": "research/results/T010/A1_eval_gpt6luna.jsonl", "result": "research/results/T010/A1_results.json"},
        "A2": {"retry_attempts": 3, "cap": 0, "score": "research/results/T010/A2_eval_gpt6luna.jsonl", "result": "research/results/T010/A2_results.json"},
        "A3": {"retry_attempts": 1, "cap": 0, "score": "research/results/T010/A3_eval_gpt6luna.jsonl", "result": "research/results/T010/A3_results.json"},
    }
    arm_rows, validation = {}, {}
    for arm, spec in cells.items():
        scores, results = lines(spec["score"]), load(spec["result"])
        sm = {identity(r): r for r in scores}
        rm = {identity(r["input"]): r for r in results}
        assert len(scores) == len(results) == len(sm) == len(rm) == 1091
        assert set(sm) == set(rm)
        assert all((sm[k].get("predicted_answer") or "") == (rm[k].get("final_answer") or "") for k in sm)
        arm_rows[arm] = sm
        validation[arm] = {
            "rows": len(scores), "full_identity_rows": len(sm),
            "doc_question_identities": len({(r["doc_id"], r["question"]) for r in scores}),
            "negative_scores_counted_incorrect": sum(r.get("score", 0) < 0 for r in scores),
            "error_rows_counted_incorrect": sum(bool(r.get("error")) for r in scores),
            "predictions_bound_to_original_results": "Exact text equality, treating original null and judge empty string as the same absent prediction",
        }
    keys = list(arm_rows["A0"])
    assert all(set(rows) == set(keys) for rows in arm_rows.values())
    docs = sorted({k[0] for k in keys})
    y = np.asarray([[correct(arm_rows[a][k]) for k in keys] for a in cells], dtype=np.int64)
    assert y.sum(axis=1).tolist() == [692, 682, 683, 699]

    # Positive always means enabling the named feature increases correctness.
    contrasts = {
        "retry_enabled_given_cap9": (np.array([1, -1, 0, 0.0]), "A0-A1", (0, 1)),
        "retry_enabled_given_no_cap": (np.array([0, 0, 1, -1.0]), "A2-A3", (2, 3)),
        "cap9_enabled_given_retry3": (np.array([1, 0, -1, 0.0]), "A0-A2", (0, 2)),
        "cap9_enabled_given_retry1": (np.array([0, 1, 0, -1.0]), "A1-A3", (1, 3)),
        "retry_enabled_average": (np.array([.5, -.5, .5, -.5]), "(A0-A1+A2-A3)/2", None),
        "cap9_enabled_average": (np.array([.5, .5, -.5, -.5]), "(A0-A2+A1-A3)/2", None),
        "retry_cap_interaction": (np.array([1, -1, -1, 1.0]), "A0-A1-A2+A3 = y11-y01-y10+y00", None),
        "both_enabled_minus_both_disabled": (np.array([1, 0, 0, -1.0]), "A0-A3 (joint package contrast; NOT interaction)", (0, 3)),
    }
    vectors = np.asarray([coef @ y for coef, _, _ in contrasts.values()]).T
    doc_n = np.asarray([sum(k[0] == doc for k in keys) for doc in docs])
    doc_sums = np.asarray([vectors[[i for i, k in enumerate(keys) if k[0] == doc]].sum(axis=0) for doc in docs])
    assert int(doc_n.sum()) == 1091 and len(docs) == 135

    # Draw complete document clusters with replacement, retaining all questions
    # and paired treatment cells in each sampled document. Ratio denominator
    # varies because documents contain different numbers of benchmark rows.
    seed, repetitions = 20261022, 100000
    rng = np.random.default_rng(seed)
    boot = np.empty((repetitions, len(contrasts)), dtype=float)
    for offset in range(0, repetitions, 1000):
        count = min(1000, repetitions - offset)
        weights = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=count)
        boot[offset:offset + count] = 100 * (weights @ doc_sums) / (weights @ doc_n)[:, None]
    effect_results = {}
    for index, (name, (_, formula, pair)) in enumerate(contrasts.items()):
        ci = np.quantile(boot[:, index], [.025, .975]).tolist()
        effect_results[name] = {
            "formula": formula, "signed_correct_count_contrast": float(vectors[:, index].sum()),
            "effect_pp": float(vectors[:, index].mean() * 100),
            "document_cluster_bootstrap_percentile_ci95_pp": ci,
            "ci_excludes_zero": not ci[0] <= 0 <= ci[1],
            "row_contrast_histogram": dict(sorted(Counter(str(float(v)) for v in vectors[:, index]).items())),
        }
        if pair:
            effect_results[name].update(mcnemar(y[pair[0]], y[pair[1]]))
    previous = load("research/results/experiment_review/metrics.json")
    prior = previous["T010_factorial"]
    assert math.isclose(effect_results["retry_enabled_average"]["effect_pp"], prior["retry_on_average"]["delta_pp"])
    assert math.isclose(effect_results["cap9_enabled_average"]["effect_pp"], prior["cap_on_average"]["delta_pp"])
    assert math.isclose(effect_results["retry_cap_interaction"]["effect_pp"], prior["interaction_A0_minus_A1_minus_A2_plus_A3"]["delta_pp"])

    old_diffs = sorted((ROOT / "research/results/T022/provenance").glob("official_vs_legacy__*.diff"))
    diff_audit = {}
    for path in old_diffs:
        body = bind(path).decode()
        diff_audit[path.name] = {"identical": not body.strip(), "diff_bytes": len(body.encode())}
    for suffix in ["modules__step03_target_page_qa.py", "prompts__doc_qa_prompt.txt", "prompts__page_retrieval_prompt.txt", "pipeline__groupchat_controller.py"]:
        assert diff_audit[f"official_vs_legacy__{suffix}.diff"]["identical"]
    frozen = load("research/results/T021/run_freeze.json")
    bind("src/t021/baselines.py")
    bind("src/t021/transport.py")
    bind("research/results/T019/evidence/run_R2.sh")
    bind("/home/yzx/doct/artifacts/batch_chain_v2.sh")
    bind("research/reports/T010_report.md")
    call_graph = load("research/results/T022/provenance/call_graph.json")
    trace_summary = load("research/results/T022/provenance/trace_summary.json")
    sdp_trace_cases = load("research/results/T022/provenance/sdp_trace_cases.json")
    comparisons = lines("research/results/T025/mechanical_comparison.jsonl")
    assert len(comparisons) == 224
    fixed_score_maps = {
        a: {r["sample_id"]: r for r in lines(f"research/results/T021/revision_v2/formal/{a}/scores.jsonl")}
        for a in ["sd", "sdp"]
    }
    assert sum(correct(r) for r in fixed_score_maps["sd"].values()) == 628
    assert sum(correct(r) for r in fixed_score_maps["sdp"].values()) == 664
    discrepancy = {sid for sid in fixed_score_maps["sd"] if correct(fixed_score_maps["sd"][sid]) != correct(fixed_score_maps["sdp"][sid])}
    assert discrepancy == {r["sample_id"] for r in comparisons}
    assert all(r["first_retrieval_comparison"]["same_outside_summary_prompt"] and r["first_retrieval_comparison"]["same_sampling_and_request_parameters"] for r in comparisons)
    assert all(r["methods"][m]["physical_counts"]["physical_generation_calls"] == 3 for r in comparisons for m in ["sd", "sdp"])
    assert all(r["methods"][m]["physical_counts"]["qa_calls_beyond_normal_single_turn"] == 0 and r["methods"][m]["physical_counts"]["retrieval_calls_beyond_normal_two_turns"] == 0 for r in comparisons for m in ["sd", "sdp"])
    cap_cases = [r for r in comparisons if r["methods"]["sdp"]["first_accepted_navigation"]["cap_removed_pages"]]
    cap_direction = Counter(r["direction"] for r in cap_cases)
    assert dict(cap_direction) == {"sdp_loss": 15, "sdp_win": 5}
    retried = [r for r in sdp_trace_cases if r["qa_calls"] > 1]
    assert [r["sample_id"] for r in retried] == ["mmlb-1072"]
    assert all(r["sample_id"] not in discrepancy for r in retried)
    cap_inactive = [r for r in comparisons if not r["methods"]["sdp"]["first_accepted_navigation"]["cap_removed_pages"]]
    inactive_direction = Counter(r["direction"] for r in cap_inactive)
    assert len(cap_inactive) == 204 and dict(inactive_direction) == {"sdp_loss": 79, "sdp_win": 125}
    retry_trace = load(retried[0]["trace_path"])
    assert INPUTS[retried[0]["trace_path"]]["sha256"] == retried[0]["trace_sha256"]
    retry_result = next(r for r in lines("research/results/T021/formal/sdp/results.jsonl") if r["sample_id"] == "mmlb-1072")
    assert retry_result["calls"] == 4 and len(retry_result["qa_inputs"]) == 2
    retry_events = [{"event": e["event"], **({"raw_content_is_none": e["raw_content"] is None} if "raw_content" in e else {}), **({"pages_for_qa": e["pages_for_qa"]} if e["event"] == "qa_input" else {})} for e in retry_trace["trace"]]
    t021_mechanisms = {
        "full_fixed_accuracy": {a: sum(correct(r) for r in fixed_score_maps[a].values()) for a in ["sd", "sdp"]},
        "discordant_pairs": 224,
        "discordant_pairs_with_extra_outer_retry_http_calls": 0,
        "physical_requests_per_discordant_pair_per_method": 3,
        "retry_direct_recovery_cannot_explain_any_of_fixed_36_net_cases": True,
        "unique_full_cohort_qa_retry_case": {
            "sample_id": "mmlb-1072", "in_discordant_cohort": False,
            "unchanged_old_scores": {a: fixed_score_maps[a]["mmlb-1072"].get("score") for a in ["sd", "sdp"]},
            "score_source_paths": {a: f"research/results/T021/revision_v2/formal/{a}/scores.jsonl" for a in ["sd", "sdp"]},
            "trace_path": retried[0]["trace_path"], "trace_sha256": retried[0]["trace_sha256"],
            "original_result_calls": retry_result["calls"], "original_request_ids": retry_result["request_ids"],
            "ordered_trace_events": retry_events,
            "interpretation": "Same-grade case: the single observed QA outer retry cannot contribute to the fixed SD-vs-SDP net difference.",
        },
        "cap_actually_removed_pages_discordant_cases": {"count": len(cap_cases), "directions": dict(cap_direction), "sample_ids": [r["sample_id"] for r in cap_cases], "causal_effect": "NOT IDENTIFIED; 5 wins/15 losses is co-occurrence and must not be treated as cap ablation."},
        "cap_did_not_remove_pages_discordant_cases": {"count": len(cap_inactive), "directions": dict(inactive_direction), "net_fixed_wins": 46, "sample_ids": [r["sample_id"] for r in cap_inactive], "causal_effect": "NOT IDENTIFIED; 125 wins/79 losses is the fixed-cohort complement, not a cap-off rerun or estimated removal effect."},
        "first_retrieval_same_parameters_outside_summaries": 224,
        "same_candidate_set": sum(r["candidate_comparison"]["same_set"] for r in comparisons),
        "different_candidate_set": sum(not r["candidate_comparison"]["same_set"] for r in comparisons),
    }
    result = {
        "task": "T026", "version": "historical_retry_cap_factorial_and_actual_difference_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Read-only historical files; no API/judge/encoder/GPU, baseline rerun, new method or score mutation.",
        "correctness_policy": "All 1091 original rows retained; correct iff score==1 and no error; paired identity=(doc_id,question,sorted GT evidence_pages), so conflicting doc/question duplicate retained twice.",
        "cells": {a: {**spec, "correct": int(y[i].sum()), "accuracy_pct": float(y[i].mean()*100), "validation": validation[a]} for i, (a, spec) in enumerate(cells.items())},
        "bootstrap": {"method": "Paired document-cluster percentile bootstrap; sample 135 document clusters with replacement, retaining complete paired rows in each cluster; question-weighted ratio estimator", "documents": len(docs), "rows": len(keys), "replicates": repetitions, "numpy_rng": "default_rng / PCG64", "seed": seed, "independent_arm_bootstrap": False},
        "effects": effect_results,
        "prior_recount_crosscheck": {"all_three_factorial_point_estimates_match": True, "prior_bootstrap_was_row_paired_not_document_cluster": True, "prior_factorial": prior},
        "old_report_errors": ["Original analyze_t010.py deduplicates by doc/question and treats negative scores as truthy correct.", "Original analyzer reverses cap effect at retry1 and retry effect without cap.", "A0-A3 is the all-on versus all-off contrast, not the factorial interaction; the true interaction is A0-A1-A2+A3.", "EXPERIMENT_REVIEW already corrected the point estimates; averaging opposite conditional signs cannot show zero conditional effects or zero interaction."],
        "factorial_interpretation": "Observed conditional signs reverse; interaction point estimate +2.383pp is compatible with a combination effect, but its document-cluster 95% CI crosses zero. Four single historical generations with an older reused A0 are not repeated, contemporaneous trials. The interaction is neither confirmed nor excluded; marginal nonsignificance cannot justify claiming each module has zero effect.",
        "t021_actual_mechanisms": t021_mechanisms,
        "actual_differences": [
            {"item": "candidate_source", "sd": "Live CPU float32 ColQwen2.5 query scoring over retained page embeddings, top30", "sdp": "Previously generated GPU ColQwen2.5 original-question top30 cache", "active": True, "note": "Candidate rank itself is sorted numerically in the prompt; candidate set and absent/empty summary filtering can change actual navigation input."},
            {"item": "summary_resource", "sd": "Official SimpleDoc local historical reproduction page summaries; defaults no appended PDF text, extract first summary tag pair", "sdp": "DocMemo-produced page summaries; append nonempty PDF text and retain returned body", "active": True, "note": "Same nominal page-summary prompt. Jointly bundles PDF-text input, response extraction, and historical generation context; not a controlled short-vs-long length treatment."},
            {"item": "qa_page_cap", "sd": "max_pages=10 argument is inert in official ReasoningAgent", "sdp": "Effective truncation to first9 selected labels before rendering", "active": True},
            {"item": "outer_failure_retry", "sd": "No ordinary-agent external loop; SDK transport retries are separate", "sdp": "Up to3 attempts in retrieval and QA ordinary agents", "active": True, "note": "Configured but no additional physical retry call in any of the224 discordances; direct recovery contribution to net36 is zero in these traces."},
            {"item": "retrieval_failure_fallback", "sd": "Returns Python dict on failed retrieval", "sdp": "Returns JSON string on exhausted retry", "active": "error-only branch", "note": "No extra physical retry/error recovery branch supplies any of the224 discordances; common controller expects JSON content."},
        ],
        "inherited_or_inactive": {
            "byte_identical_core": ["modules/step03_target_page_qa.py", "prompts/doc_qa_prompt.txt", "prompts/page_retrieval_prompt.txt", "pipeline/groupchat_controller.py"],
            "disabled": call_graph["not_enabled"],
            "not_called": call_graph["not_t021_sdp"],
            "no_actual_query_rewrite": True, "one_qa_round_not_three_qa_cycles": True,
            "shared_t021_adapters": ["Physical image/label alignment and invalid/duplicate label removal", "Output max_tokens16384 and native thinking disabled", "Offline common v2 final-only extraction; original v1 parser remained in controller during generation"],
            "same_actual_first_wire_non_summary_parameters_in_all224": True,
        },
        "t010_to_t021_nontransportability": [
            {"condition": "output_budget", "t010": "CLI retrieval4096 / QA2048; retrieval may further lower based on input length", "t021": "Actual HTTP transport forces16384 for both", "evidence": ["research/results/T019/evidence/run_R2.sh", "/home/yzx/doct/artifacts/batch_chain_v2.sh", "src/t021/transport.py"]},
            {"condition": "image_label_alignment", "t010": "Original renderer sorts/deduplicates physical images while selected-label order may differ", "t021": "Both methods align images and labels in selected order", "evidence": ["modules/step03_target_page_qa.py", "src/t021/baselines.py"]},
            {"condition": "extraction_and_control", "t010": "Original ordinary-agent postprocess; retained extracted final_answer may contain reasoning/tag fragments", "t021": "Shared final-only parser during generation plus v2 offline final-only revision", "evidence": ["research/results/T010/A1_results.json", "src/t021/baselines.py", "research/results/T021/revision_v2/freeze.json"]},
            {"condition": "thinking_and_wire_audit", "t010": "No complete per-request wire ledger proving a common explicit thinkingfalse; old retained outputs contain think fragments; do not infer actual flag solely from CLI", "t021": "Transport explicitly transmits enable_thinkingfalse and records old request wire", "evidence": ["/home/yzx/doct/artifacts/batch_chain_v2.sh", "src/t021/transport.py"]},
            {"condition": "generation_timing_randomness", "t010": "A0 reused an older T002 generation; A1/A2/A3 generated in sequential later phases across3 service endpoints; single generation each", "t021": "Fresh baseline generations under T021; fixed scores628/664; no seed actually transmitted in224 wire pairs", "evidence": ["/home/yzx/doct/artifacts/batch_chain_v2.sh", "research/reports/T010_report.md", "research/results/T025/mechanical_comparison.jsonl"]},
            {"condition": "response_cache", "t010": "AG2 cache_seed42 configuration; actual cache-hit status lacks physical request ledger", "t021": "cache_seedNone, generated response cachefalse with recorded physical calls", "evidence": ["research/results/T019/evidence/run_R2.sh", "src/t021/baselines.py"]},
            {"condition": "estimand", "t010": "Within legacy local summary/cache environment, toggle retry and cap only; no official SD arm", "t021": "SD vs SDP jointly varies summary resources, candidates and cap/retry implementation", "evidence": ["research/reports/T010_report.md", "src/t021/baselines.py"]},
        ],
        "evidence_note": "T022 source comparison/trace ledgers and T025 original-wire comparison are previously audited evidence; this script binds their bytes and recomputes current aggregate statements, without rerunning encoder/model/QA.",
        "source_diffs": diff_audit,
        "t021_frozen_config": {k: frozen["config"][k] for k in ["model", "served_model", "native_thinking", "max_tokens", "context", "judge"]},
        "t022_trace_counts": {a: {"qa_calls_by_case": trace_summary[a]["qa_calls_by_case"], "candidate_calls_by_case": trace_summary[a]["candidate_calls_by_case"]} for a in ["sd", "sdp"]},
    }
    # Bind every additional cited local source before final output.
    for path in ["modules/step03_target_page_qa.py", "research/results/T021/revision_v2/freeze.json"]:
        bind(path)
    bind(Path(__file__))
    result["input_manifest"] = INPUTS
    result["new_generation_calls"] = result["new_judge_calls"] = result["new_encoder_calls"] = result["gpu_calls"] = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(OUT), "rows": len(keys), "docs": len(docs), "interaction": effect_results["retry_cap_interaction"], "bound_files": len(INPUTS)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
