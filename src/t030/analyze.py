"""Fixed-denominator T030 analysis and conservative protocol expansion gate.

No model or judge calls. Missing judgments remain unknown; no complete-case
substitution is used for any accuracy, paired test, or expansion decision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

from .core import ART, MODEL, OUT, ROOT, SEED, digest, save, sha
from .grade import ARMS, load_cases, read_jsonl, result_index, score_index, verify_execution_audit
from .runtime import verify_freeze

CORE = {"mmlb-0017", "mmlb-0214", "mmlb-0363", "mmlb-0379", "mmlb-0547"}
PRIMARY = ("intervention_data:patch", "ordinary_data:patch")


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.0


def quantile(values, q):
    position = (len(values) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def cluster_bootstrap(differences, clusters, seed=SEED, repetitions=20000):
    """Resample PDFs with replacement, retaining every question in each PDF.

    The statistic is question-weighted accuracy difference, with a variable
    bootstrap denominator when documents contain different question counts.
    """
    if len(differences) != len(clusters):
        raise ValueError("Every paired difference requires one document cluster")
    grouped = defaultdict(list)
    for difference, cluster in zip(differences, clusters):
        grouped[cluster].append(difference)
    aggregate = [(sum(v), len(v)) for _, v in sorted(grouped.items())]
    if not aggregate or repetitions < 1:
        raise ValueError("Nonempty cluster sample and positive repetitions required")
    rng = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        draws = [aggregate[rng.randrange(len(aggregate))] for _ in aggregate]
        estimates.append(sum(v for v, n in draws) / sum(n for v, n in draws))
    estimates.sort()
    return {"method": "PDF_cluster_percentile_bootstrap_question_weighted",
            "clusters": len(aggregate), "replicates": repetitions, "seed": seed,
            "ci95": [quantile(estimates, .025), quantile(estimates, .975)]}


def rate(values):
    n, known = len(values), [v for v in values if v is not None]
    correct = sum(known)
    unknown = n - len(known)
    return {"correct": correct, "denominator": n, "unresolved": unknown,
            "accuracy": correct / n if n and not unknown else None,
            "accuracy_bounds": [correct / n, (correct + unknown) / n] if n else [None, None]}


def paired(cases, left, right, repetitions=20000):
    if len(cases) != len(left) or len(cases) != len(right):
        raise ValueError("Paired comparison must retain every frozen case")
    valid = [(c, a, b) for c, a, b in zip(cases, left, right) if a is not None and b is not None]
    wins = sum(a == 1 and b == 0 for c, a, b in valid)
    losses = sum(a == 0 and b == 1 for c, a, b in valid)
    complete = len(valid) == len(cases)
    result = {"denominator": len(cases), "resolved_pairs": len(valid), "unresolved_pairs": len(cases) - len(valid),
              "wins": wins, "losses": losses, "ties": len(valid) - wins - losses,
              "net_correct": wins - losses if complete else None,
              "delta": (wins - losses) / len(cases) if complete and cases else None,
              "mcnemar_two_sided_exact_p": exact_mcnemar(wins, losses) if complete else None,
              "bootstrap": None}
    if complete and cases:
        result["bootstrap"] = cluster_bootstrap([a - b for c, a, b in valid],
                                                  [c["pdf_sha256"] for c, a, b in valid], repetitions=repetitions)
    return result


def summarize_split(cases, results, scores, repetitions=20000):
    baseline = [c["evaluation_only"]["baseline_score"] for c in cases]
    values = {arm: [scores.get((c["case_id"], arm), {}).get("score") for c in cases] for arm in ARMS}
    groups = {"broad_error_12": [i for i, c in enumerate(cases) if c["stratum"] == "natural_binding_error"],
              "core_binding_5": [i for i, c in enumerate(cases) if c["sample_id"] in CORE],
              "correct_numeric_24": [i for i, c in enumerate(cases) if c["stratum"] == "correct_numeric_control"],
              "not_answerable_12": [i for i, c in enumerate(cases) if c["stratum"] == "not_answerable_control"]}
    summary = {"denominator": len(cases), "pdfs": len({c["pdf_sha256"] for c in cases}),
               "baseline": rate(baseline), "arms": {}, "primary": {}, "secondary": {}}
    for arm, arm_values in values.items():
        item = rate(arm_values)
        item["vs_saved_original"] = paired(cases, arm_values, baseline, repetitions)
        item["groups"] = {}
        for group, indices in groups.items():
            selected = [arm_values[i] for i in indices]
            subgroup = rate(selected)
            subgroup["baseline_correct"] = sum(baseline[i] for i in indices)
            subgroup["repaired"] = sum(baseline[i] == 0 and arm_values[i] == 1 for i in indices)
            subgroup["harmed"] = sum(baseline[i] == 1 and arm_values[i] == 0 for i in indices)
            subgroup["repaired_case_ids"] = [cases[i]["case_id"] for i in indices if baseline[i] == 0 and arm_values[i] == 1]
            subgroup["harmed_case_ids"] = [cases[i]["case_id"] for i in indices if baseline[i] == 1 and arm_values[i] == 0]
            item["groups"][group] = subgroup
        present = [results[(c["case_id"], arm)] for c in cases if (c["case_id"], arm) in results]
        item["execution"] = {"denominator": len(cases), "available_results": len(present),
            "repair_format_failures": sum(bool(r.get("repair_parse_error")) for r in present),
            "merge_format_failures": sum(bool(r.get("merge_error")) for r in present),
            "semantic_unchanged": sum(r.get("semantic_changed") is False for r in present),
            "original_answer_preserved": sum(r.get("original_preserved") is True for r in present)}
        summary["arms"][arm] = item
    summary["primary"] = {"left": PRIMARY[0], "right": PRIMARY[1],
                           **paired(cases, values[PRIMARY[0]], values[PRIMARY[1]], repetitions)}
    summary["secondary"]["intervention_patch_minus_rewrite"] = paired(
        cases, values["intervention_data:patch"], values["intervention_data:rewrite"], repetitions)
    summary["secondary"]["interpretation"] = "Secondary/exploratory; only the prespecified primary controls expansion."
    return summary


def required_review_keys(cases, results):
    changed = {key for key, r in results.items()
               if r["predicted_answer"] != cases[key[0]]["method_input"]["predicted_answer"]}
    unchanged = set()
    for arm in ARMS:
        candidates = [key for key in results if key[1] == arm and cases[key[0]]["split"] == "confirm" and key not in changed]
        candidates.sort(key=lambda k: digest({"seed": SEED, "case_id": k[0], "arm": k[1]}))
        unchanged.update(candidates[:2])
    return {"changed_answer": sorted(changed), "fixed_unchanged_sample": sorted(unchanged)}


def mechanism_check(cases, results, scores, path):
    required = required_review_keys(cases, results)
    required_set = set(required["changed_answer"]) | set(required["fixed_unchanged_sample"])
    reviews = read_jsonl(path)
    if not Path(path).exists():
        return {"status": "pending", "passes": None, "reason": "Original-page mechanism reviews are missing",
                "required_review_keys": required}
    qualifying, errors, seen = [], [], set()
    for review in reviews:
        key = review.get("case_id"), review.get("arm")
        try:
            if key in seen or key not in results:
                raise ValueError("duplicate review or no matching result")
            seen.add(key)
            case = cases[key[0]]
            if review.get("result_sha256") != digest(results[key]):
                raise ValueError("review does not bind the exact result")
            if not isinstance(review.get("notes"), str) or not review["notes"].strip():
                raise ValueError("missing factual review notes")
            for field in ("original_page_supported", "true_binding_or_scope_repair", "format_or_recalculation_only"):
                if type(review.get(field)) is not bool:
                    raise ValueError("review must explicitly resolve " + field)
            expected_images = {(im["physical_page"], im["sha256"]) for im in case["method_input"]["actual_qa_images"]}
            refs = review.get("evidence_refs", [])
            if not isinstance(refs, list) or any(not isinstance(ref, dict) for ref in refs):
                raise ValueError("invalid original-page evidence references")
            if review.get("original_page_supported") is True and (not refs or any((r.get("physical_page"), r.get("sha256")) not in expected_images for r in refs)):
                raise ValueError("page support is not bound to original QA images")
            if (case["split"] == "confirm" and key[1] == PRIMARY[0]
                    and case["evaluation_only"]["baseline_score"] == 0 and scores.get(key, {}).get("score") == 1
                    and review.get("original_page_supported") is True
                    and review.get("true_binding_or_scope_repair") is True
                    and review.get("format_or_recalculation_only") is False):
                qualifying.append(case)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append({"case_arm": list(key), "error": str(exc)})
    pdfs = {c["pdf_sha256"] for c in qualifying}
    core = [c["case_id"] for c in qualifying if c["sample_id"] in CORE]
    missing = sorted(required_set - seen)
    return {"status": "invalid" if errors else "pending" if missing else "complete",
            "passes": False if errors else None if missing else len(pdfs) >= 2 and bool(core),
            "qualifying_case_ids": [c["case_id"] for c in qualifying], "qualifying_pdf_count": len(pdfs),
            "qualifying_core_case_ids": core, "review_count": len(reviews), "errors": errors,
            "required_review_keys": required, "missing_review_keys": missing,
            "scope": "Page evidence annotations support mechanism only; accuracy remains the standing judge score."}


def budget_check(results, directory=OUT, artifacts=ART, results_path=None):
    errors, pending, training = [], [], {}
    freeze = json.loads((directory / "freeze.json").read_text())
    training_freeze_sha = sha(directory / "freeze.json")
    archive = freeze.get("training_freeze_archive")
    if archive:
        archive_path = Path(archive["path"])
        archive_path = archive_path if archive_path.is_absolute() else ROOT / archive_path
        if not archive_path.exists() or sha(archive_path) != archive["sha256"]:
            errors.append("Archived training freeze is missing or changed")
        else:
            training_freeze_sha = archive["sha256"]
            old_freeze = json.loads(archive_path.read_text())
            for name, expected in old_freeze.get("files", {}).items():
                if name == "src/t030/train.py" or name.startswith("research/results/T030/training/"):
                    actual_path = ROOT / name
                    expected = expected.get("sha256") if isinstance(expected, dict) else expected
                    if sha(actual_path) != expected:
                        errors.append("Training source/data differ from archived freeze: " + name)
    configs, adapter_hashes, training_versions, sample_orders = [], {}, [], []
    expected_config = {"max_steps": 64, "grad_accum": 4, "lr": 1e-4, "rank": 8,
                       "last_n_layers": 8, "max_length": 4096, "max_pixels": 512 * 512, "seed": SEED,
                       "model": str(MODEL), "device": "cuda:0"}
    for condition in ("ordinary_data", "intervention_data"):
        path = artifacts / "adapters" / condition / "run_manifest.json"
        if not path.exists():
            pending.append(str(path)); continue
        manifest = json.loads(path.read_text())
        training_versions.append(manifest.get("versions"))
        adapter_hashes[condition] = digest({p.name: sha(p) for p in path.parent.glob("*") if p.is_file()})
        training[condition] = {k: manifest.get(k) for k in ("status", "completed_steps", "actual_samples", "elapsed_seconds", "trainable_parameters")}
        config = manifest.get("config", {})
        bindings = {str(Path(r["path"]).resolve()): r["sha256"] for r in manifest.get("frozen_manifests", [])}
        if bindings.get(str((directory / "freeze.json").resolve())) != training_freeze_sha:
            errors.append(condition + ": training manifest does not bind the original training freeze")
        if bindings.get(str((directory / "selection.json").resolve())) != sha(directory / "selection.json"):
            errors.append(condition + ": training selection binding differs")
        if any(config.get(k) != v for k, v in expected_config.items()) or manifest.get("status") != "complete" or manifest.get("completed_steps") != 64 or manifest.get("actual_samples") != 256:
            errors.append(condition + ": frozen training configuration/completion differs")
        configs.append({k: config.get(k) for k in expected_config})
        if manifest.get("train_script_sha256") != sha(ROOT / "src/t030/train.py"):
            errors.append(condition + ": training source differs")
        data_path = directory / "training" / (condition + ".jsonl")
        if not data_path.exists() or manifest.get("data_sha256") != sha(data_path):
            errors.append(condition + ": trained dataset differs")
        log = read_jsonl(path.parent / "train_log.jsonl")
        if len(log) != 64 or [r.get("step") for r in log] != list(range(1, 65)) or any(len(r.get("ids", [])) != 4 for r in log):
            errors.append(condition + ": actual optimizer/sample budget differs")
        training[condition]["target_tokens"] = sum(r.get("target_tokens", 0) for r in log)
        dataset = {r["id"]: r for r in read_jsonl(data_path)}
        used = [sid for r in log for sid in r.get("ids", [])]
        if len(used) != 256 or len(set(used)) != 256 or set(used) != set(dataset):
            errors.append(condition + ": optimizer did not see each frozen example exactly once")
        else:
            sample_orders.append([(dataset[sid]["source_id"], dataset[sid]["metadata"]["output_mode"]) for sid in used])
    if len(configs) == 2 and configs[0] != configs[1]:
        errors.append("Training conditions have different settings")
    if len(training_versions) == 2 and training_versions[0] != training_versions[1]:
        errors.append("Training conditions have different package/kernel environments")
    if len(sample_orders) == 2 and sample_orders[0] != sample_orders[1]:
        errors.append("Training conditions have different base-example/output-mode schedules")
    environment = directory / "generation_environment.json"
    if not environment.exists():
        pending.append("Formal generation environment/kernel audit")
    audit_path = directory / "execution_audit.json"
    execution_audit = None
    if not audit_path.exists():
        pending.append("Final saved_generation_payload_provenance audit")
    else:
        try:
            execution_audit = verify_execution_audit(results_path or directory / "results.jsonl", len(results), audit_path)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            errors.append(str(exc))
    requests = read_jsonl(directory / "generation_requests.jsonl")
    responses = read_jsonl(directory / "generation_responses.jsonl")
    if not requests or not responses:
        pending.append("generation request/response journals")
    starts, ends, by_fingerprint, smoke_responses = {}, {}, {}, []
    for row in requests:
        target = starts if row.get("event") == "start" else ends
        if row.get("request_id") in target:
            errors.append("Duplicate physical generation journal identity")
        target[row.get("request_id")] = row
    if set(starts) != set(ends):
        errors.append("Unsettled physical generation requests")
    for row in responses:
        fp = row.get("request_fingerprint")
        if fp in by_fingerprint:
            errors.append("Duplicate physical response fingerprint")
        by_fingerprint[fp] = row
        start = starts.get(row.get("request_id"), {})
        spec = start.get("spec", {})
        is_smoke = str(start.get("label", "")).startswith("smoke:")
        if is_smoke:
            smoke_responses.append(row)
        if (start.get("request_fingerprint") != fp or digest(spec) != fp
                or spec.get("temperature") != 0 or spec.get("seed") != SEED
                or spec.get("max_pixels") != 512 * 512 or spec.get("max_tokens", 0) > 2048
                or spec.get("native_thinking") is not False or spec.get("model") != str(MODEL)):
            errors.append("Generation configuration/fingerprint differs")
        if not is_smoke and (spec.get("freeze_sha256") != sha(directory / "freeze.json") or not environment.exists()
                            or spec.get("generation_environment_sha256") != sha(environment)):
            errors.append("Formal inference freeze/environment binding differs")
        if spec.get("adapter") in adapter_hashes and spec.get("adapter_sha256") != adapter_hashes[spec["adapter"]]:
            errors.append("Generation adapter weights/configuration differ")
        if row.get("completion_tokens", 2049) > spec.get("max_tokens", 0):
            errors.append("Generation exceeded token budget")
    usage = {}
    for arm in ARMS:
        logical = []
        unique = {}
        for (cid, result_arm), result in results.items():
            if result_arm != arm:
                continue
            fps = result.get("request_fingerprints", [])
            if len(fps) > 2:
                errors.append("More than repair+merge calls in an arm")
            for index, fp in enumerate(fps):
                response = by_fingerprint.get(fp)
                if response is None:
                    errors.append("Result references missing generation response"); continue
                spec = starts[response["request_id"]]["spec"]
                expected_adapter = result["condition"] if index == 0 else "base"
                if spec.get("adapter") != expected_adapter or spec.get("max_tokens") != 2048:
                    errors.append("Repair/merger adapter or output budget differs")
                logical.append(response); unique[fp] = response
        usage[arm] = {"logical_calls": len(logical), "unique_physical_responses": len(unique),
            "logical_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in logical),
            "logical_completion_tokens": sum(r.get("completion_tokens", 0) for r in logical),
            "logical_page_images": sum(r.get("num_images", 0) for r in logical),
            "unique_response_seconds": sum(r.get("seconds", 0) for r in unique.values())}
    return {"status": "fail" if errors else "pending" if pending else "pass",
            "passes": False if errors else None if pending else True,
            "errors": sorted(set(errors)), "pending": pending, "training": training, "usage_by_arm_all_splits": usage,
            "execution_audit": execution_audit,
            "generation_environment_sha256": sha(environment) if environment.exists() else None,
            "training_freeze_sha256": training_freeze_sha,
            "nonformal_smoke": {"physical_calls": len(smoke_responses),
                                "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in smoke_responses),
                                "completion_tokens": sum(r.get("completion_tokens", 0) for r in smoke_responses),
                                "seconds": sum(r.get("seconds", 0) for r in smoke_responses)},
            "environment_policy": "Match environments within training and within formal inference; cross-stage kernel differences are allowed.",
            "physical_calls_total_including_extraction_and_synthetic": len(starts),
            "physical_prompt_tokens_total": sum(r.get("prompt_tokens", 0) for r in responses),
            "physical_completion_tokens_total": sum(r.get("completion_tokens", 0) for r in responses),
            "physical_page_images_total": sum(r.get("num_images", 0) for r in responses),
            "physical_seconds_total": sum(r.get("seconds", 0) for r in responses)}


def synthetic_summary(path, validation_path=OUT / "training/intervention_val.jsonl"):
    records = read_jsonl(path)
    validation = read_jsonl(validation_path)
    expected = {r["id"] for r in validation}
    if len(validation) != 48 or len(expected) != 48:
        raise ValueError("Common synthetic validation must contain the fixed 48 examples")
    groups = {}
    expected_counts = {
        "corruption_type": {"clean": 12, "neighbor_entity": 12, "year_mismatch": 12, "equal_answer_swap": 12},
        "output_mode": {"patch": 24, "rewrite": 24},
    }
    for field, counts in expected_counts.items():
        if Counter(r["metadata"][field] for r in validation) != Counter(counts):
            raise ValueError("Common synthetic validation stratum counts differ: " + field)
        groups[field] = {name: {r["id"] for r in validation if r["metadata"][field] == name}
                         for name in counts}
    seen = set()
    for row in records:
        key = row["condition"], row["id"]
        if key in seen:
            raise ValueError("Duplicate synthetic result")
        if row["condition"] not in ("ordinary_data", "intervention_data") or row["id"] not in expected:
            raise ValueError("Synthetic result does not belong to the common fixed validation")
        seen.add(key)
    result = {}
    for condition in ("ordinary_data", "intervention_data"):
        observed = {r["id"]: r for r in records if r["condition"] == condition}

        def subgroup(ids):
            return {"recovered": sum(observed[sid].get("recovered") is True for sid in ids & observed.keys()),
                    "denominator": len(ids), "available": len(ids & observed.keys())}

        result[condition] = {**subgroup(expected), "missing_ids": sorted(expected - observed.keys()),
            "by_corruption_type": {name: subgroup(ids) for name, ids in groups["corruption_type"].items()},
            "by_output_mode": {name: subgroup(ids) for name, ids in groups["output_mode"].items()},
            "interpretation": "Both adapters use the identical fixed intervention-validation examples; recovered measures semantic ledger bindings, not only the computed answer."}
    return result


def expansion_gate(confirm, mechanism, budget):
    primary = confirm["primary"]
    complete = confirm["denominator"] == 48 and all(a["unresolved"] == 0 for a in confirm["arms"].values())
    primary_pass = None if primary["unresolved_pairs"] else (
        primary["net_correct"] >= 3 and primary["bootstrap"]["ci95"][0] > 0
        and primary["mcnemar_two_sided_exact_p"] <= .05)
    intervention = confirm["arms"][PRIMARY[0]]
    ordinary = confirm["arms"][PRIMARY[1]]
    safe = None if intervention["unresolved"] or ordinary["unresolved"] else (
        intervention["vs_saved_original"]["net_correct"] > 0
        and intervention["groups"]["correct_numeric_24"]["harmed"] <= 1
        and intervention["groups"]["correct_numeric_24"]["harmed"] <= ordinary["groups"]["correct_numeric_24"]["harmed"])
    checks = {"primary_at_least_3_ci_lower_positive_exact_p_le_005": primary_pass,
              "net_gain_vs_original_and_numeric_harm_at_most_1_not_above_ordinary": safe,
              "two_pdf_fact_supported_repairs_including_core": mechanism["passes"],
              "all_48_four_arm_judgments_resolved": True if complete else None,
              "matched_training_and_inference_budget": budget["passes"]}
    eligible = all(value is True for value in checks.values())
    decision = "eligible_for_next_small_expansion" if eligible else "do_not_expand" if any(v is False for v in checks.values()) else "pending"
    return {"checks": checks, "eligible": eligible, "decision": decision,
            "automatic_full_1091_run": False,
            "interpretation": "Failure on this enriched 48-case pilot does not establish universal ineffectiveness."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUT / "results.jsonl")
    parser.add_argument("--scores", type=Path, default=OUT / "scores.jsonl")
    parser.add_argument("--mechanism-reviews", type=Path, default=OUT / "mechanism_reviews.jsonl")
    parser.add_argument("--output", type=Path, default=OUT / "analysis.json")
    parser.add_argument("--bootstrap-replicates", type=int, choices=[20000], default=20000)
    args = parser.parse_args()
    verify_freeze()
    cases = load_cases()
    results = result_index(args.results, cases)
    scores = score_index(args.scores, cases, results)
    grouped = {split: [c for c in cases.values() if c["split"] == split] for split in ("confirm", "dev")}
    expected = Counter(c["stratum"] for c in grouped["confirm"])
    if len(grouped["confirm"]) != 48 or len(grouped["dev"]) != 8 or expected != Counter(
            natural_binding_error=12, correct_numeric_control=24, not_answerable_control=12):
        raise ValueError("Frozen confirm/dev denominators differ")
    if sum(c["sample_id"] in CORE for c in grouped["confirm"]) != 5:
        raise ValueError("Core binding subset differs")
    report = {split: summarize_split(grouped[split], results, scores, args.bootstrap_replicates) for split in grouped}
    report["confirm"]["inference_role"] = "Prespecified confirmation comparison; denominator 48."
    report["dev"]["inference_role"] = "Development diagnostics only; never controls the expansion gate."
    report["mechanism"] = mechanism_check(cases, results, scores, args.mechanism_reviews)
    report["budget"] = budget_check(results, results_path=args.results)
    report["synthetic_validation"] = synthetic_summary(OUT / "synthetic_results.jsonl")
    report["gate"] = expansion_gate(report["confirm"], report["mechanism"], report["budget"])
    report["artifacts"] = {"freeze_sha256": sha(OUT / "freeze.json"), "analyzer_sha256": sha(__file__),
                           "results_sha256": sha(args.results) if args.results.exists() else None,
                           "scores_sha256": sha(args.scores) if args.scores.exists() else None}
    report["scope"] = "Historically enriched mechanism pilot, not population or full-1091 accuracy; dev is separate."
    save(args.output, report)
    print(json.dumps({"output": str(args.output), "confirm": report["confirm"]["primary"], "gate": report["gate"]}, indent=2))


if __name__ == "__main__":
    main()
