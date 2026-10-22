"""Read-only paired factorial analysis of frozen T028 diagnostic cases.

The fixed historical benchmark is never regraded or overwritten. Primary
inference is conditional on the frozen diagnostic cohort. Population-weighted
views are exploratory; a small selected diagnostic is not a new full benchmark.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from src.t028.grade import (ARMS, OUT, indexed_results,
                           indexed_scores, load_plan, planned_keys, read_rows,
                           result_paths, save, sha)


def bits(arm):
    return int(arm[1]), int(arm[3]), int(arm[5])


def arm_for(values):
    return f"s{values[0]}c{values[1]}p{values[2]}"


def contrasts():
    """Return exact SD-anchored polynomial plus all conditional effects."""
    zero = (0.,) * 8

    def vector(mapping):
        return [float(mapping.get(a, 0)) for a in ARMS]

    result = {f"accuracy_{a}": vector({a: 1}) for a in ARMS}
    result["endpoint_local_minus_SD"] = vector({"s1c1p1": 1, "s0c0p0": -1})
    names = ("S", "C", "P")
    for mask in range(1, 8):
        active = [i for i in range(3) if mask & (1 << i)]
        name = "anchor_" + "x".join(names[i] for i in active)
        mapping = {}
        for submask in range(1 << len(active)):
            values = [0, 0, 0]
            for j, index in enumerate(active):
                values[index] = int(bool(submask & (1 << j)))
            mapping[arm_for(values)] = (-1) ** (len(active) - submask.bit_count())
        result[name] = vector(mapping)
    for index, name in enumerate(names):
        others = [i for i in range(3) if i != index]
        average = [0.] * 8
        for first in (0, 1):
            for second in (0, 1):
                low, high = [0, 0, 0], [0, 0, 0]
                for vals in (low, high):
                    vals[others[0]], vals[others[1]] = first, second
                high[index] = 1
                key = f"simple_{name}_given_{names[others[0]]}{first}_{names[others[1]]}{second}"
                result[key] = vector({arm_for(high): 1, arm_for(low): -1})
                average = [a + b / 4 for a, b in zip(average, result[key])]
        result[f"marginal_{name}"] = average
    expected = [sum(result[f"anchor_{'x'.join(names[i] for i in range(3) if mask & (1 << i))}"][j]
                    for mask in range(1, 8)) for j in range(8)]
    if expected != result["endpoint_local_minus_SD"]:
        raise AssertionError("Factorial coefficient identity failed")
    if zero != tuple(sum((result[f"accuracy_{a}"][j] for a in ARMS), 0.) - 1 for j in range(8)):
        raise AssertionError("Accuracy basis identity failed")
    return result


def bootstrap_group(ids, cases, values, coefficients, repetitions, seed, weighted=False):
    """Paired document-cluster ratio bootstrap, sharing draws across contrasts.

    Weights are the declared historical-stratum scaling weights. Stage quotas
    and guaranteed cap-active cases prevent interpreting them as full inclusion
    probabilities. This exploratory bootstrap cannot undo the diagnostic sample
    selection or identify the causal decomposition of the old full benchmark.
    """
    import numpy as np
    ids = list(ids)
    n = len(ids)
    weights = np.array([float(cases[s].get("population_weight", 1)) if weighted else 1.
                        for s in ids], dtype=float)
    if any(w <= 0 for w in weights):
        raise ValueError("Weights must be positive")
    scores = np.array([[values.get((sid, 1, arm), float("nan")) for arm in ARMS]
                       for sid in ids], dtype=float).reshape(n, 8)
    documents = sorted({cases[s]["input"]["doc_id"] for s in ids})
    doc_index = {doc: index for index, doc in enumerate(documents)}
    cluster_index = np.array([doc_index[cases[s]["input"]["doc_id"]] for s in ids], dtype=int)
    cluster_denominator = np.bincount(cluster_index, weights=weights, minlength=len(documents))
    denominator = float(weights.sum())
    if n:
        rng = np.random.default_rng(seed)
        draws = rng.multinomial(len(documents), [1. / len(documents)] * len(documents), size=repetitions)
        draw_denominator = draws @ cluster_denominator
    else:
        draws = np.empty((repetitions, 0))
        draw_denominator = np.zeros(repetitions)
    effects = {}
    for name, vector in coefficients.items():
        coef = np.array(vector)
        active = np.flatnonzero(coef)
        known = np.isfinite(scores[:, active]).all(axis=1)
        item_contrast = np.nansum(scores * coef, axis=1)
        lower, upper = item_contrast.copy(), item_contrast.copy()
        for index in active:
            unknown = ~np.isfinite(scores[:, index])
            lower[unknown] += min(0., coef[index])
            upper[unknown] += max(0., coef[index])
        complete = bool(known.all()) and bool(n)
        estimate = float(weights @ item_contrast / denominator) if complete else None
        ci = None
        if complete:
            numerator = np.bincount(cluster_index, weights=weights * item_contrast,
                                    minlength=len(documents))
            samples = (draws @ numerator) / draw_denominator
            ci = [float(q) for q in np.quantile(samples, [.025, .975])]
        pairwise = len(active) == 2 and set(coef[active]) == {-1., 1.}
        known_items = item_contrast[known]
        effects[name] = dict(
            coefficients=dict(zip(ARMS, vector)), complete=complete,
            known_cases=int(known.sum()), unresolved_case_ids=[s for s, k in zip(ids, known) if not k],
            estimate=estimate, effect_pp=100 * estimate if estimate is not None else None,
            estimate_bounds=[float(weights @ lower / denominator), float(weights @ upper / denominator)] if n else None,
            document_cluster_bootstrap95=ci,
            document_cluster_bootstrap95_pp=[100 * x for x in ci] if ci else None,
            weighted_correct_count_contrast=estimate * denominator if complete else None,
            raw_correct_count_contrast=float(item_contrast.sum()) if complete else None,
            raw_positive_cases=int((known_items > 0).sum()),
            raw_negative_cases=int((known_items < 0).sum()),
            raw_zero_cases=int((known_items == 0).sum()),
            pairwise_binary_contrast=pairwise)
    decomposition = [v["estimate"] for k, v in effects.items() if k.startswith("anchor_")]
    total = effects["endpoint_local_minus_SD"]["estimate"]
    if total is not None and all(x is not None for x in decomposition):
        if abs(sum(decomposition) - total) > 1e-10:
            raise AssertionError("Reported decomposition does not sum to endpoint difference")
    return dict(expected_n=n, document_clusters=len(documents), weighted=weighted,
                weight_sum=denominator, case_ids=ids,
                bootstrap_repetitions=repetitions, bootstrap_seed=seed,
                bootstrap_method="paired document-cluster percentile ratio bootstrap; same draws for all arms/contrasts",
                confidence_scope="Pointwise exploratory intervals; no multiplicity adjustment, no population confirmation.",
                effects=effects)


def execution_summary(ids, results, scores):
    summary = {}
    for arm in ARMS:
        keys = [(sid, 1, arm) for sid in ids]
        summary[arm] = dict(
            expected_n=len(keys), generated_n=sum(k in results for k in keys),
            execution_success_n=sum(results[k]["execution_status"] == "success" for k in keys if k in results),
            execution_failure_n=sum(results[k]["execution_status"] == "failed" for k in keys if k in results),
            execution_failure_ids=[k[0] for k in keys if k in results and results[k]["execution_status"] == "failed"],
            valid_judgments_n=sum(k in scores and not scores[k].get("unresolved_judge") for k in keys),
            unresolved_judge_ids=[k[0] for k in keys if k in scores and scores[k].get("unresolved_judge")],
            missing_score_ids=[k[0] for k in keys if k not in scores])
    return summary


def repeated_summary(cases, results, scores, values):
    ids = [s for s, c in cases.items() if 2 in c.get("replicas", [1])]
    arms = {}
    for arm in ARMS:
        known = [s for s in ids if (s, 1, arm) in values and (s, 2, arm) in values]
        arms[arm] = dict(
            expected_n=len(ids), known_score_pairs=len(known),
            correctness_flip_ids=[s for s in known if values[s, 1, arm] != values[s, 2, arm]],
            replica2_gain_ids=[s for s in known if values[s, 2, arm] > values[s, 1, arm]],
            replica2_loss_ids=[s for s in known if values[s, 2, arm] < values[s, 1, arm]],
            final_answer_changed_ids=[s for s in ids if all((s, r, arm) in results for r in (1, 2))
                                      and results[s, 1, arm]["predicted_answer"] != results[s, 2, arm]["predicted_answer"]],
            same_seed_pairs=sum(all((s, r, arm) in results for r in (1, 2))
                                and results[s, 1, arm].get("seed") == results[s, 2, arm].get("seed")
                                for s in ids))
    endpoints = {}
    for replica in (1, 2):
        known = [s for s in ids if all((s, replica, a) in values for a in ("s0c0p0", "s1c1p1"))]
        deltas = [values[s, replica, "s1c1p1"] - values[s, replica, "s0c0p0"] for s in known]
        endpoints[str(replica)] = dict(known_pairs=len(known), net_correct=sum(deltas),
                                      delta=sum(deltas) / len(ids) if len(known) == len(ids) and ids else None)
    return dict(case_ids=ids, n=len(ids), arms=arms, endpoint_differences=endpoints,
                interpretation="Same-seed repetitions are a small descriptive execution-noise check only; not a stability test or independent confirmation.")


def physical_cost(parent):
    path = Path(parent) / "physical_requests.jsonl"
    events = read_rows(path)
    starts, ends = {}, {}
    for event in events:
        if event.get("event") not in ("start", "end"):
            continue
        mapping = starts if event["event"] == "start" else ends
        request_id = event["request_id"]
        if request_id in mapping:
            raise ValueError(f"Duplicate physical generation event: {request_id}")
        mapping[request_id] = event
    if set(ends) - starts.keys():
        raise ValueError("Physical generation end has no matching start")
    settled = list(ends.values())
    usage = [e["usage"] for e in settled if isinstance(e.get("usage"), dict)]
    return dict(path=str(path), physical_requests=len(starts), settled_requests=len(ends),
                unknown_request_ids=sorted(set(starts)-set(ends)),
                unknown_outcome_ids=sorted(k for k, e in ends.items() if e.get("outcome") == "unknown"),
                usage_known_requests=len(usage), usage_unknown_requests=len(starts)-len(usage),
                prompt_tokens=sum(u.get("prompt_tokens", 0) or 0 for u in usage),
                completion_tokens=sum(u.get("completion_tokens", 0) or 0 for u in usage),
                total_tokens=sum(u.get("total_tokens", 0) or 0 for u in usage),
                image_exposures=sum(e.get("image_count", 0) or 0 for e in settled),
                by_stage={stage: sum(e.get("stage") == stage for e in starts.values())
                          for stage in ("retrieval", "qa")},
                interpretation="Physical unique calls only; reused logical arm exposures are not charged again.")


def export_csv(path, cases, results, values, coefficients):
    fields = ["sample_id", "dataset_index", "historical_stratum", "population_weight",
              "historical_local_minus_sd", *[f"score_{a}" for a in ARMS],
              *[k for k in coefficients if k.startswith("anchor_") or k == "endpoint_local_minus_SD"]]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for sid, case in cases.items():
            old = 1 if case["historical_stratum"] == "local_win" else -1 if case["historical_stratum"] == "local_loss" else 0
            row = dict(sample_id=sid, dataset_index=case.get("dataset_index"),
                       historical_stratum=case["historical_stratum"],
                       population_weight=case.get("population_weight", 1), historical_local_minus_sd=old)
            for arm in ARMS:
                row[f"score_{arm}"] = values.get((sid, 1, arm))
            for name, vector in coefficients.items():
                if name not in fields:
                    continue
                keys = [(sid, 1, a) for a, v in zip(ARMS, vector) if v]
                row[name] = (sum(values[sid, 1, a] * v for a, v in zip(ARMS, vector) if v)
                             if all(k in values for k in keys) else None)
            writer.writerow(row)


def analyze(args):
    plan, plan_hash, cases = load_plan(args)
    results = indexed_results(args, cases, plan_hash)
    scores = indexed_scores(args, cases, results, plan_hash)
    values = {k: float(r["score"]) for k, r in scores.items()
              if r.get("unresolved_judge") is False and r.get("score") in (0, 1)}
    ids = list(cases)
    discordant = [s for s in ids if cases[s]["historical_stratum"] in ("local_win", "local_loss")]
    coefficients = contrasts()
    groups = dict(primary_fixed_diagnostic=dict(ids=ids, weighted=False),
                  historical_discordant_subset=dict(ids=discordant, weighted=False),
                  exploratory_population_weighted=dict(ids=ids, weighted=True))
    for stratum in sorted({c["historical_stratum"] for c in cases.values()}):
        groups[f"historical_stratum_{stratum}"] = dict(
            ids=[s for s in ids if cases[s]["historical_stratum"] == stratum], weighted=False)
    views = {name: bootstrap_group(group["ids"], cases, values, coefficients,
                                   args.bootstrap, args.seed, group["weighted"])
             for name, group in groups.items()}
    original_wins = sum(c["historical_stratum"] == "local_win" for c in cases.values())
    original_losses = sum(c["historical_stratum"] == "local_loss" for c in cases.values())
    sources = Counter(s["judgment_source"]["kind"] for s in scores.values())
    requests = read_rows(args.judge_requests)
    starts = {r["request_id"]: r for r in requests if r.get("event") == "request_start"}
    ends = {r["request_id"]: r for r in requests if r.get("event") == "request_end"}
    result = dict(
        task="T028", version="factorial_diagnostic_analysis_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=plan_hash, cases=len(cases), planned_logical_results=len(planned_keys(cases)),
        generated_logical_results=len(results), saved_judgments=len(scores), resolved_binary_scores=len(values),
        historical_sample=dict(local_win=original_wins, local_loss=original_losses,
                               net=original_wins-original_losses,
                               interpretation="Selected diagnostic cases; sample size is not the historical net36.",
                               full_fixed_benchmark=dict(n=1091, sd_correct=628, local_correct=664, net=36,
                                                         unchanged=True, rerun=False)),
        identification=dict(
            factors=dict(S="existing page-summary resource/production bundle, not summary length",
                         C="frozen historically exposed candidate content, not online retrieval latency",
                         P="effective first9 QA-page cap vs uncapped selected pages"),
            retry="one attempt in all diagnostic arms; old direct retry recovery did not supply any discordant case",
            baseline="new contemporaneous diagnostic endpoint; no replacement/regrading of fixed historical baseline",
            estimand="conditional effects in the preselected fixed diagnostic cohort",
            limits=["The sample is selected using historical outcomes and mechanism metadata.",
                    "Intervals and weighted views do not establish a population causal explanation of all36 historical net cases.",
                    "Declared stratum weights do not correct mechanism quotas or guaranteed cap-active inclusion.",
                    "Summary-resource effects do not separately identify PDF-text input, response extraction or historical generation context.",
                    "A null or wide interval is not evidence that a component has no effect.",
                    "Anchor interactions are kept explicit; no arbitrary assignment to a single module."]),
        views=views, execution=execution_summary(ids, results, scores),
        same_input_repetitions=repeated_summary(cases, results, scores, values),
        judgment_sources=dict(sources),
        judge_cost=dict(physical_requests=len(starts), settled_requests=len(ends),
                        unknown_request_ids=sorted(set(starts)-set(ends)),
                        failed_request_ids=sorted(rid for rid, r in ends.items() if not r.get("success")),
                        new_request_retries=0),
        generation_cost=physical_cost(args.plan.parent),
        source_bindings=dict(plan_path=str(args.plan.resolve()), plan_sha256=plan_hash,
                             judgments_path=str(args.scores.resolve()),
                             judgments_sha256=sha(args.scores) if args.scores.exists() else None,
                             result_files=[dict(path=str(p), sha256=sha(p))
                                           for p in result_paths(args, cases)
                                           if p.exists()]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, result)
    export_csv(args.output.parent / "per_case_contributions.csv", cases, results, values, coefficients)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=OUT / "plan.json")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--scores", type=Path, default=OUT / "judgments.jsonl")
    parser.add_argument("--judge-requests", type=Path, default=OUT / "judge_requests.jsonl")
    parser.add_argument("--output", type=Path, default=OUT / "metrics.json")
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261028)
    args = parser.parse_args()
    if args.bootstrap < 1:
        raise ValueError("bootstrap repetitions must be positive")
    result = analyze(args)
    print(json.dumps(dict(cases=result["cases"], resolved_binary_scores=result["resolved_binary_scores"],
                          output=str(args.output)), ensure_ascii=False))


if __name__ == "__main__":
    main()
