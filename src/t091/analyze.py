"""Turn the T091 run outputs into headline metrics, failure audit, and risk curves."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics

from src.t091 import common

OUT = common.ROOT


def _rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def _bootstrap(values, seed=0, draws=2000):
    if not values:
        return None
    rng = random.Random(seed)
    samples = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return [round(samples[int(0.025 * (draws - 1))], 6), round(samples[int(0.975 * (draws - 1))], 6)]


def load(name):
    path = OUT / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    audit = load("identifiability.jsonl")
    policies = load("policy_scores.jsonl")
    stress_rows = load("stress_scores.jsonl")
    constraints = load("constraint_audit.jsonl")
    by_id = defaultdict(dict)
    for row in policies:
        by_id[row["id"]][row["policy"]] = row
    ids = sorted(by_id)

    def arm(name):
        return {ident: by_id[ident][name] for ident in ids if name in by_id[ident]}

    full = arm("full")
    cert = arm("cert_upstream@0.05")
    fixed1 = arm("fixed_1")
    fixed2 = arm("fixed_2")
    fixed4 = arm("fixed_4")
    oracle = arm("oracle_subset")

    levels = {}
    for level in ("empty", "local", "upstream", "before", "full"):
        profiles = [row["levels"][level] for row in audit]
        levels[level] = {
            "correspondence_unique": sum(profile["correspondence"] == 1 for profile in profiles),
            "correspondence_none": sum(profile["correspondence"] == 0 for profile in profiles),
            "correspondence_multi": sum(profile["correspondence"] > 1 for profile in profiles),
            "answer_unique": sum(profile["answer"] == 1 for profile in profiles),
            "answer_without_source": sum(profile["answer"] == 1 and profile["correspondence"] > 1
                                         for profile in profiles),
        }

    full_failures = [ident for ident in ids if not full[ident]["strict"]]
    certified_errors = [ident for ident in ids if cert[ident]["certified"] and not cert[ident]["strict"]]
    uncertified = [ident for ident in ids if not cert[ident]["certified"]]
    loss = [ident for ident in ids if full[ident]["strict"] and not cert[ident]["strict"]]
    wins = [ident for ident in ids if cert[ident]["strict"] and not full[ident]["strict"]]

    cost_ratios = [cert[ident]["cost"] / full[ident]["cost"] for ident in ids if full[ident]["cost"]]
    full_total = sum(full[ident]["cost"] for ident in ids)
    cert_total = sum(cert[ident]["cost"] for ident in ids)

    stress_by = defaultdict(list)
    for row in stress_rows:
        stress_by[(row.get("stress"), tuple(row.get("dropped") or ()) if row.get("dropped") is not None else None,
                   row["policy"])].append(row)
    stress_summary = []
    for (kind, dropped, policy), subset in sorted(stress_by.items(), key=lambda item: (item[0][0], item[0][1] or (), item[0][2])):
        stress_summary.append({
            "stress": kind, "dropped": list(dropped) if dropped is not None else None,
            "policy": policy, "n": len(subset),
            "strict": sum(row["strict"] for row in subset),
            "strict_rate": _rate(sum(row["strict"] for row in subset), len(subset)),
            "mean_cost": round(sum(row["cost"] for row in subset) / len(subset), 2),
        })

    constraint_summary = json.loads((OUT / "constraint_summary.json").read_text(encoding="utf-8")) \
        if (OUT / "constraint_summary.json").exists() else {}

    failures = []
    for ident in full_failures:
        row = next(item for item in audit if item["id"] == ident)
        profile = row["levels"]["full"]
        category = "no_observed_candidate" if profile["correspondence"] == 0 else "candidate_without_gold"
        failures.append({
            "id": ident, "stratum": row["stratum"], "category": category,
            "correspondence": profile["correspondence"], "margin": profile["margin"],
            "gold_pairs": profile["gold_pairs"], "n_parts": row["n_parts"],
            "parts": row["parts"], "full_value": row["full_value"], "full_heading": row["full_heading"],
            "cert_certified": cert[ident]["certified"], "cert_strict": cert[ident]["strict"],
            "cert_parts": cert[ident]["parts"], "cert_parts_n": cert[ident]["n_parts"],
        })
    common.write_rows(args.out / "failure_audit.jsonl", failures)

    curve = []
    ranked = sorted(ids, key=lambda ident: -(full[ident]["margin"] or 0))
    for coverage in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 1.0):
        keep = ranked[:max(1, int(round(coverage * len(ranked))))]
        curve.append({
            "coverage": coverage, "n": len(keep),
            "strict_rate": _rate(sum(full[ident]["strict"] for ident in keep), len(keep)),
        })
    common.write_json(args.out / "risk_coverage.json", curve)

    metrics = {
        "documents": len(ids),
        "levels": levels,
        "full": {
            "strict": sum(full[ident]["strict"] for ident in ids),
            "value": sum(full[ident]["value_hits"] for ident in ids),
            "heading": sum(full[ident]["heading_hits"] for ident in ids),
            "mean_cost": round(full_total / len(ids), 2),
            "mean_parts": round(sum(full[ident]["n_parts"] for ident in ids) / len(ids), 2),
        },
        "policy": {
            name: {
                "strict": sum(arm(name)[ident]["strict"] for ident in ids),
                "mean_cost": round(sum(arm(name)[ident]["cost"] for ident in ids) / len(ids), 2),
                "mean_parts": round(sum(arm(name)[ident]["n_parts"] for ident in ids) / len(ids), 2),
            }
            for name in ("fixed_1", "fixed_2", "fixed_4", "oracle_subset", "cert_upstream@0.05")
        },
        "cost": {
            "full_total": full_total, "cert_total": cert_total,
            "total_ratio": round(cert_total / full_total, 4),
            "mean_ratio": round(statistics.mean(cost_ratios), 4),
            "median_ratio": round(statistics.median(cost_ratios), 4),
            "mean_ratio_bootstrap95": _bootstrap(cost_ratios),
            "mean_words_saved": round(statistics.mean(full[ident]["cost"] - cert[ident]["cost"] for ident in ids), 2),
        },
        "certificate": {
            "certified": len(ids) - len(uncertified),
            "coverage": _rate(len(ids) - len(uncertified), len(ids)),
            "certified_error": len(certified_errors),
            "risk": _rate(len(certified_errors), len(ids) - len(uncertified)),
            "uncertified": len(uncertified),
            "uncertified_strict": sum(cert[ident]["strict"] for ident in uncertified),
            "wins_vs_full": len(wins), "losses_vs_full": len(loss),
        },
        "failures": {
            "full": len(full_failures),
            "no_observed_candidate": sum(item["category"] == "no_observed_candidate" for item in failures),
            "candidate_without_gold": sum(item["category"] == "candidate_without_gold" for item in failures),
            "gold_pairs_zero": sum(item["gold_pairs"] == 0 for item in failures),
        },
        "stress": stress_summary,
        "constraints": constraint_summary,
        "failure_ids": full_failures,
        "certified_error_ids": certified_errors,
    }
    common.write_json(args.out / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()