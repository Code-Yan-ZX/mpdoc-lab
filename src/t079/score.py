"""Score the fixed-image T079 scope and eligibility experiment."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random


ARMS = ("direct", "00", "10", "01", "11")
COMPARISONS = (
    ("00", "direct"), ("10", "direct"), ("01", "direct"), ("11", "direct"),
    ("10", "00"), ("11", "01"), ("01", "00"), ("11", "10"), ("01", "10"), ("11", "00"),
)
FACTOR_CONTRASTS = {
    "scope": {"10": 0.5, "00": -0.5, "11": 0.5, "01": -0.5},
    "eligibility": {"01": 0.5, "00": -0.5, "11": 0.5, "10": -0.5},
    "interaction": {"11": 1, "10": -1, "01": -1, "00": 1},
    "eligibility_minus_scope": {"01": 1, "10": -1},
}
EXTRA_ID_CAUSES = ("qualified_outside_scope", "unqualified_in_scope", "other")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261202079


def as_count(value):
    return value if type(value) is int and value >= 0 else None


def bootstrap(values, documents):
    groups = defaultdict(list)
    for document, value in zip(documents, values, strict=True):
        groups[document].append(value)
    clusters = [(sum(group), len(group)) for group in groups.values()]
    if len(clusters) < 2:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    means = []
    for _ in range(BOOTSTRAP_DRAWS):
        sampled = rng.choices(clusters, k=len(clusters))
        means.append(100 * sum(total for total, _ in sampled) / sum(n for _, n in sampled))
    means.sort()
    return [means[int((len(means) - 1) * q)] for q in (0.025, 0.975)]


def mcnemar_exact(wins, losses):
    discordant = wins + losses
    tail = sum(comb(discordant, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def summarize_contrast(rows, weights):
    """Effect among completed comparisons and identification bounds over the fixed cohort."""
    paired = []
    lower = upper = 0
    for row in rows:
        flags = row["correct"]
        known = sum(weight * flags[arm] for arm, weight in weights.items() if flags[arm] is not None)
        unknown_weights = [weight for arm, weight in weights.items() if flags[arm] is None]
        lower += known + sum(min(0, weight) for weight in unknown_weights)
        upper += known + sum(max(0, weight) for weight in unknown_weights)
        if not unknown_weights:
            paired.append((row["document"], row["id"], known))

    values = [delta for _, _, delta in paired]
    documents = [document for document, _, _ in paired]
    wins = [key for _, key, delta in paired if delta > 0]
    losses = [key for _, key, delta in paired if delta < 0]
    return {
        "complete": len(paired),
        "expected": len(rows),
        "wins": len(wins),
        "losses": len(losses),
        "ties": len(paired) - len(wins) - len(losses),
        "win_ids": wins,
        "loss_ids": losses,
        "net": sum(values) if values else None,
        "effect_pp": 100 * sum(values) / len(values) if values else None,
        "bootstrap_95_pp": bootstrap(values, documents),
        "fixed_denominator_bounds_pp": [100 * lower / len(rows), 100 * upper / len(rows)] if rows else None,
    }


def paired(rows, arm, reference):
    result = summarize_contrast(rows, {arm: 1, reference: -1})
    if result["complete"] and len({row["document"] for row in rows}) == len(rows):
        result["mcnemar_p_exact"] = mcnemar_exact(result["wins"], result["losses"])
    return result


def arm_summary(rows, arm):
    correct = sum(row["correct"][arm] is True for row in rows)
    known = sum(row["correct"][arm] is not None for row in rows)
    usage = [row["usage"][arm] for row in rows]
    errors = [row["ids"][arm] for row in rows if row["ids"][arm] is not None]
    metrics = {
        "expected": len(rows),
        "known": known,
        "correct": correct,
        "wrong": known - correct,
        "unresolved": len(rows) - known,
        "accuracy_fixed_bounds": [correct / len(rows), (correct + len(rows) - known) / len(rows)] if rows else None,
        "statuses": dict(Counter(row["status"][arm] for row in rows)),
        "tokens": sum(v for v in usage if v is not None),
        "unknown_token_usage": usage.count(None),
        "scope_reports": sum(row["scope_exact"][arm] is not None for row in rows),
        "scope_exact": sum(row["scope_exact"][arm] is True for row in rows),
        "object_reports": len(errors),
        "object_sets_exact": sum(error["exact"] for error in errors),
        "missed_objects": sum(len(error["misses"]) for error in errors),
        "extra_objects": sum(len(error["extras"]) for error in errors),
        "extra_objects_by_source": {name: sum(len(error["extra_by_source"][name]) for error in errors)
                                    for name in EXTRA_ID_CAUSES},
        "duplicate_objects": sum(error["duplicates"] for error in errors),
        "answer_matches_unique_objects": sum(error["answer_matches_unique_objects"] for error in errors),
    }
    return metrics


def summarize_cohort(rows):
    return {
        "n": len(rows),
        "n_documents": len({row["document"] for row in rows}),
        "arms": {arm: arm_summary(rows, arm) for arm in ARMS},
        "paired": {f"{arm}_vs_{reference}": paired(rows, arm, reference) for arm, reference in COMPARISONS},
        "factorial": {name: summarize_contrast(rows, weights) for name, weights in FACTOR_CONTRASTS.items()},
    }


def choose_direction(covered):
    if not covered or not covered["n"]:
        return {"direction": "inconclusive", "reason": "no_fully_covered_cases"}
    paired_effects = covered["paired"]
    effects = covered["factorial"]
    if effects["scope"]["complete"] != covered["n"]:
        return {"direction": "inconclusive", "reason": "unresolved_factorial_outcomes"}

    scope = effects["scope"]["effect_pp"]
    eligibility = effects["eligibility"]["effect_pp"]
    eligible = {
        "scope": scope > 0 and min(paired_effects[name]["effect_pp"] for name in ("10_vs_00", "11_vs_01")) >= 0,
        "eligibility": eligibility > 0 and min(paired_effects[name]["effect_pp"] for name in ("01_vs_00", "11_vs_10")) >= 0,
    }
    joint_gain = paired_effects["11_vs_00"]["effect_pp"]
    conclusion = {"scope_effect_pp": scope, "eligibility_effect_pp": eligibility, "joint_effect_pp": joint_gain,
                  "nonnegative_simple_effects_and_positive_marginal": eligible}
    factor = "eligibility" if eligibility > scope else "scope"
    if scope == eligibility or not eligible[factor]:
        if joint_gain > 0:
            return conclusion | {"direction": "inconclusive", "reason": "joint_gain_no_stable_factor_lead"}
        return conclusion | {"direction": "inconclusive", "reason": "no_preferred_correction"}

    difference_ci = effects["eligibility_minus_scope"]["bootstrap_95_pp"]
    own_ci = effects[factor]["bootstrap_95_pp"]
    clearer = difference_ci and (difference_ci[0] > 0 if factor == "eligibility" else difference_ci[1] < 0)
    confidence = "directional" if clearer and own_ci and own_ci[0] > 0 else "exploratory"
    single_arm = "01" if factor == "eligibility" else "10"
    versus_direct = paired_effects[f"{single_arm}_vs_direct"]
    return conclusion | {
        "direction": "object_binding" if factor == "eligibility" else "continuation_tracking",
        "confidence": confidence,
        "factor_minus_direct_pp": versus_direct["effect_pp"],
        "factor_minus_direct_complete": versus_direct["complete"],
    }


def normalize_id(value):
    return value.strip().casefold()


def object_evidence(rows):
    sources = defaultdict(set)
    for item in rows:
        key = normalize_id(item["id"])
        if item["in_scope"] and item["qualifies"]:
            sources[key].add("target")
        elif not item["in_scope"] and item["qualifies"]:
            sources[key].add("qualified_outside_scope")
        elif item["in_scope"]:
            sources[key].add("unqualified_in_scope")
    return sources


def extra_object_causes(extras, sources):
    # Repeated identities can occur in both categories. The output ID alone cannot resolve such a tie.
    causes = {name: [] for name in EXTRA_ID_CAUSES}
    for key in sorted(extras):
        categories = sources.get(key, set())
        cause = next(iter(categories)) if len(categories) == 1 else "other"
        causes[cause].append(key)
    return causes


def score_row(case, responses):
    key = case["id"]
    gold = case["answer"]
    if as_count(gold) is None:
        raise ValueError(f"Invalid gold count for {key}: {gold!r}")
    scope = case["scope"]["pages"]
    candidates = case["pages"]
    sources = object_evidence(case["rows"])
    gold_ids = {key for key, categories in sources.items() if "target" in categories}
    if len(gold_ids) != gold:
        raise ValueError(f"Misaligned gold IDs and count for {key}")
    candidate_coverage = set(scope) <= set(candidates)
    row = dict(id=key, document=case["pdf_sha256"], gold=gold, candidate_coverage=candidate_coverage,
               family=case.get("family"),
               answers={}, correct={}, status={}, usage={}, scope_exact={}, ids={})
    for arm in ARMS:
        response = responses.get((key, arm), {})
        answer = as_count(response.get("answer"))
        status = response.get("status", "ok" if response else "unresolved")
        unresolved = status in {"unresolved", "transport", "transport_error", "error", "not_run"}
        if status == "http_error" and response.get("http_status") in {502, 503, 504}:
            unresolved = True
        row["answers"][arm] = answer
        row["correct"][arm] = None if unresolved else status == "ok" and answer == gold
        row["status"][arm] = "invalid_answer" if status == "ok" and answer is None else status
        usage = response.get("usage")
        row["usage"][arm] = as_count(usage.get("total_tokens") if isinstance(usage, dict) else usage)
        predicted_scope = response.get("scope_pages")
        row["scope_exact"][arm] = set(predicted_scope) == set(scope) if predicted_scope is not None else None
        predicted_ids = response.get("included_ids")
        row["ids"][arm] = None
        if predicted_ids is not None:
            predicted = [normalize_id(value) for value in predicted_ids]
            observed = set(predicted)
            extras = observed - gold_ids
            row["ids"][arm] = dict(
                exact=observed == gold_ids, misses=sorted(gold_ids - observed), extras=sorted(extras),
                extra_by_source=extra_object_causes(extras, sources),
                duplicates=len(predicted) - len(observed), answer_matches_unique_objects=answer == len(observed),
            )
    return row


def read_records(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    data = json.loads(path.read_text())
    return data["cases"] if isinstance(data, dict) else data


def score(cases, records):
    keys = {case["id"] for case in cases}
    if not cases or len(keys) != len(cases):
        raise ValueError("Each frozen case ID must occur exactly once")
    responses = {}
    for record in records:
        pair = record["id"], record["arm"]
        if pair in responses or pair[0] not in keys or pair[1] not in ARMS:
            raise ValueError(f"Unknown or duplicate response {pair!r}")
        responses[pair] = record
    rows = [score_row(case, responses) for case in cases]
    covered = [row for row in rows if row["candidate_coverage"]]
    overall = summarize_cohort(rows)
    covered_scores = overall if len(covered) == len(rows) else summarize_cohort(covered) if covered else None
    return {
        "overall": overall,
        "scope_covered": covered_scores,
        "covered_cases_recommendation": choose_direction(covered_scores),
        "coverage": {"covered": len(covered), "uncovered": len(rows) - len(covered)},
        "uncovered_ids": [row["id"] for row in rows if row["candidate_coverage"] is False],
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("responses", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = score(read_records(args.cases), read_records(args.responses))
    result["input_sha256"] = {str(path): sha256(path.read_bytes()).hexdigest() for path in (args.cases, args.responses)}
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
