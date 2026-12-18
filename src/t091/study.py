"""Run the T091 identifiability audit, acquisition policies, and stress tests."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

from src.t087 import binding
from src.t091 import acquire, common, constraints, identify, stress

OUT = common.ROOT
TAUS = (0.01, 0.05, 0.1, 0.2, 0.5)
PRIMARY_TAU = 0.05
RANDOM_SEEDS = tuple(range(20))


def _rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def _bootstrap(differences, seed=0, draws=2000):
    if not differences:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        values.append(sum(rng.choice(differences) for _ in differences) / len(differences))
    values.sort()
    return [round(values[int(0.025 * (draws - 1))], 6), round(values[int(0.975 * (draws - 1))], 6)]


def paired(rows, reference):
    pairs = [(row["strict"], reference[row["id"]]) for row in rows if row["id"] in reference]
    wins = sum(a and not b for a, b in pairs)
    losses = sum(b and not a for a, b in pairs)
    differences = [int(a) - int(b) for a, b in pairs]
    return {
        "n": len(pairs),
        "wins": wins,
        "losses": losses,
        "delta_pp": round(100 * sum(differences) / len(pairs), 4) if pairs else None,
        "bootstrap95_pp": None if not differences else [round(100 * value, 4) for value in _bootstrap(differences)],
    }


def identify_profiles(docs):
    rows = []
    for doc in docs:
        entries = {
            "empty": identify.levels(doc["case"], doc["reference"], [], text="empty"),
            "local": identify.levels(doc["case"], doc["reference"],
                                     common.views_for(doc, identify.parts_by_kind(doc, "local_header")), text="local"),
            "upstream": identify.levels(doc["case"], doc["reference"],
                                        common.views_for(doc, identify.parts_by_kind(doc, "earlier_header")), text="upstream"),
            "before": identify.levels(doc["case"], doc["reference"],
                                      common.views_for(doc, identify.before_row_parts(doc)), text="before"),
            "full": identify.levels(doc["case"], doc["reference"],
                                    common.views_for(doc, doc["parts"]), text="full"),
        }
        prediction, result = common.score(doc, doc["parts"])
        witness = identify.minimal_witness(doc)
        rows.append({
            "id": doc["id"],
            "partition": doc["partition"],
            "stratum": doc["stratum"],
            "n_parts": len(doc["parts"]),
            "parts": [{"part_id": part, **doc["meta"][part]} for part in doc["parts"]],
            "levels": entries,
            "full_strict": result["strict_pair"],
            "full_value": all(result["value_source_hits"]),
            "full_heading": all(result["heading_source_hits"]),
            "wrong_source": all(result["value_source_hits"]) and not all(result["heading_source_hits"]),
            "minimal_witness": witness,
        })
    return rows


def summarize_identify(rows):
    summary = {"documents": len(rows), "by_stratum": {}}
    groups = {"all": rows}
    for stratum in ("missing_header", "repeated_header"):
        groups[stratum] = [row for row in rows if row["stratum"] == stratum]
    for name, subset in groups.items():
        if not subset:
            continue
        block = {"n": len(subset)}
        for level in ("empty", "local", "upstream", "before", "full"):
            profiles = [row["levels"][level] for row in subset]
            block[level] = {
                "correspondence_unique": sum(profile["correspondence"] == 1 for profile in profiles),
                "correspondence_none": sum(profile["correspondence"] == 0 for profile in profiles),
                "answer_unique": sum(profile["answer"] == 1 for profile in profiles),
                "source_unique": sum(profile["source"] == 1 for profile in profiles),
                "answer_without_source": sum(profile["answer"] == 1 and profile["correspondence"] > 1 for profile in profiles),
                "mean_correspondence": round(sum(profile["correspondence"] for profile in profiles) / len(profiles), 2),
                "mean_margin": round(sum(profile["margin"] for profile in profiles) / len(profiles), 4),
            }
        block["full_strict"] = sum(row["full_strict"] for row in subset)
        block["full_value"] = sum(row["full_value"] for row in subset)
        block["full_heading"] = sum(row["full_heading"] for row in subset)
        block["wrong_source"] = sum(row["wrong_source"] for row in subset)
        block["witness_size"] = dict(Counter(row["minimal_witness"]["size"] if row["minimal_witness"] else 0
                                            for row in subset))
        block["witness_cost"] = round(sum(row["minimal_witness"]["cost"] if row["minimal_witness"] else 0
                                         for row in subset) / len(subset), 2)
        summary["by_stratum"][name] = block
    return summary


def run_policies(docs):
    rows = []
    for doc in docs:
        full = acquire.full(doc)
        oracle_subset = acquire.oracle_subset(doc)
        oracle_order = acquire.oracle_order(doc, PRIMARY_TAU)
        row = {
            "id": doc["id"],
            "partition": doc["partition"],
            "stratum": doc["stratum"],
            "full": full,
            "oracle_subset": oracle_subset,
            "oracle_order": oracle_order,
            "fixed_1": acquire.fixed(doc, 1),
            "fixed_2": acquire.fixed(doc, 2),
            "fixed_4": acquire.fixed(doc, 4),
            "cert": {},
            "random": {},
        }
        for order in ("upstream", "local", "rank", "uniform"):
            for tau in TAUS:
                row["cert"][f"{order}@{tau}"] = acquire.certificate_stop(doc, tau, order)
        for seed in RANDOM_SEEDS:
            row["random"][str(seed)] = acquire.certificate_stop_random(doc, PRIMARY_TAU, seed)
        rows.append(row)
    return rows


def _policy_records(rows):
    records = []
    for row in rows:
        base = {
            "id": row["id"], "partition": row["partition"], "stratum": row["stratum"],
        }
        for name in ("full", "oracle_subset", "oracle_order", "fixed_1", "fixed_2", "fixed_4"):
            records.append(base | {"policy": name, **row[name]})
        for name, value in row["cert"].items():
            records.append(base | {"policy": f"cert_{name}", **value})
        for seed, value in row["random"].items():
            records.append(base | {"policy": f"random@{seed}", **value})
    return records


def summarize_policies(rows):
    records = _policy_records(rows)
    policies = sorted({record["policy"] for record in records})
    full = {row["id"]: row["full"]["strict"] for row in rows}
    summary = {"documents": len(rows), "policies": {}, "by_stratum": {}}
    for policy in policies:
        subset = [record for record in records if record["policy"] == policy]
        if policy.startswith("random@"):
            continue
        certified = [record for record in subset if record["certified"]]
        summary["policies"][policy] = {
            "n": len(subset),
            "strict": sum(record["strict"] for record in subset),
            "strict_rate": _rate(sum(record["strict"] for record in subset), len(subset)),
            "value": sum(record["value_hits"] for record in subset),
            "heading": sum(record["heading_hits"] for record in subset),
            "mean_cost": round(sum(record["cost"] for record in subset) / len(subset), 2),
            "mean_parts": round(sum(record["n_parts"] for record in subset) / len(subset), 2),
            "certified": len(certified),
            "certified_strict": sum(record["strict"] for record in certified),
            "certified_error": sum(not record["strict"] for record in certified),
            "certificate_risk": _rate(sum(not record["strict"] for record in certified), len(certified)),
            "uncertified": len(subset) - len(certified),
            "uncertified_strict": sum(record["strict"] for record in subset if not record["certified"]),
            "stopped": sum(record["stopped"] for record in subset),
            "paired_vs_full": paired(subset, full),
        }
    full_cost = summary["policies"].get("full", {}).get("mean_cost")
    if full_cost:
        for block in summary["policies"].values():
            block["cost_ratio_vs_full"] = round(block["mean_cost"] / full_cost, 3)
    for stratum in ("missing_header", "repeated_header"):
        block = {}
        ids = {row["id"] for row in rows if row["stratum"] == stratum}
        for policy in policies:
            if policy.startswith("random@"):
                continue
            subset = [record for record in records if record["policy"] == policy and record["id"] in ids]
            if not subset:
                continue
            block[policy] = {
                "n": len(subset),
                "strict": sum(record["strict"] for record in subset),
                "mean_cost": round(sum(record["cost"] for record in subset) / len(subset), 2),
            }
        summary["by_stratum"][stratum] = block
    random_rows = [record for record in records if record["policy"].startswith("random@")]
    if random_rows:
        by_id = {}
        for record in random_rows:
            by_id.setdefault(record["id"], []).append(record)
        summary["random_certificate"] = {
            "seeds": len(RANDOM_SEEDS),
            "mean_strict": round(sum(sum(item["strict"] for item in items) / len(items) for items in by_id.values()) / len(by_id), 4),
            "mean_cost": round(sum(sum(item["cost"] for item in items) / len(items) for items in by_id.values()) / len(by_id), 2),
            "max_strict": max(sum(item["strict"] for item in items) / len(items) for items in by_id.values()),
            "min_strict": min(sum(item["strict"] for item in items) / len(items) for items in by_id.values()),
        }
    return summary


def run_subsets(docs):
    rows = []
    for doc in docs:
        profiles = identify.subset_profiles(doc)
        for profile in profiles:
            rows.append({
                "id": doc["id"], "stratum": doc["stratum"], "partition": doc["partition"],
                **profile,
            })
    return rows


def summarize_subsets(rows):
    def bin_stats(key, edges):
        output = []
        for low, high in edges:
            subset = [row for row in rows if low <= row[key] < high]
            if subset:
                output.append({
                    "low": low, "high": high, "n": len(subset),
                    "strict_rate": _rate(sum(row["strict"] for row in subset), len(subset)),
                    "value_rate": _rate(sum(row["value_hits"] for row in subset), len(subset)),
                })
        return output

    return {
        "n": len(rows),
        "documents": len({row["id"] for row in rows}),
        "strict_rate": _rate(sum(row["strict"] for row in rows), len(rows)),
        "margin_bins": bin_stats("margin", ((0, 0.001), (0.001, 0.05), (0.05, 0.1), (0.1, 0.2),
                                            (0.2, 0.3), (0.3, 0.5), (0.5, 1.1), (1.1, 10))),
        "correspondence_bins": [
            {"value": value, "n": len([row for row in rows if row["correspondence"] == value]),
             "strict_rate": _rate(sum(row["strict"] for row in rows if row["correspondence"] == value),
                                 len([row for row in rows if row["correspondence"] == value]))}
            for value in (0, 1, 2, 3, 4, 6, 8)
        ],
        "parts_bins": [
            {"value": value,
             "n": len(subset),
             "strict_rate": _rate(sum(row["strict"] for row in subset), len(subset)),
             "mean_cost": round(sum(row["cost"] for row in subset) / len(subset), 2)}
            for value in range(1, 7)
            if (subset := [row for row in rows if row["n_parts"] == value])
        ],
        "oracle_subset_available": sum(row["strict"] and row["size"] == 1 for row in rows if row["size"] == 1),
    }


def run_stress(docs):
    rows = []
    for doc in docs:
        rows.extend(stress.run_natural(doc, PRIMARY_TAU))
        if doc["stratum"] != "repeated_header":
            continue
        rows.extend(stress.run_masked(doc, PRIMARY_TAU))
        rows.extend(stress.run_injection(doc, PRIMARY_TAU))
    return rows


def summarize_stress(rows):
    return stress.summarize(rows)


def run_constraints(docs):
    rows = []
    for doc in docs:
        try:
            signals = constraints.table_signals(doc)
        except Exception as error:  # keep the denominator; record the failure
            signals = {"error": str(error)}
        full_views = common.views_for(doc, doc["parts"])
        resolution = constraints.resolve(doc, full_views)
        upstream = constraints.resolve(doc, common.views_for(doc, identify.parts_by_kind(doc, "earlier_header")))
        rows.append({
            "id": doc["id"], "stratum": doc["stratum"], "partition": doc["partition"],
            "signals": signals,
            "roles": doc["case"]["roles"],
            "role_kinds": [constraints.role_kind(role) for role in doc["case"]["roles"]],
            "value_kinds": [constraints.value_kind(cell) for cell in doc["case"]["row"]["cells"] if cell.get("value") is not None],
            "full": resolution,
            "upstream": upstream,
        })
    return rows


def summarize_constraints(rows):
    def block(subset):
        return {
            "n": len(subset),
            "has_percent": sum(row["signals"].get("has_percent", False) for row in subset),
            "has_total": sum(row["signals"].get("has_total", False) for row in subset),
            "either": sum(row["signals"].get("has_percent", False) or row["signals"].get("has_total", False)
                          for row in subset),
            "type_prunes": sum(row["full"]["kept"] < row["full"]["feasible"] for row in subset),
            "resolved": sum(row["full"]["resolved"] for row in subset),
            "resolved_gold": sum(row["full"]["resolved_gold"] for row in subset),
            "upstream_resolved": sum(row["upstream"]["resolved"] for row in subset),
            "upstream_resolved_gold": sum(row["upstream"]["resolved_gold"] for row in subset),
        }

    return {
        "all": block(rows),
        "ambiguous_full": block([row for row in rows if row["full"]["feasible"] > 1]),
        "ambiguous_upstream": block([row for row in rows if row["upstream"]["feasible"] > 1]),
    }


def freeze(output, sources):
    return {
        "command": " ".join(sys.argv),
        "argv": sys.argv,
        "inputs": {str(path): binding.digest(path) for path in (
            common.OBSERVATION_PATH, common.SPAN_PATH, *common.REFERENCE_PATHS)},
        "sources": {str(path): binding.digest(path) for path in sources},
        "python": sys.version,
        "n": len(sources),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("audit", "policies", "subsets", "stress", "constraints", "all"))
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--limit", type=int, default=None)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    docs = common.load_documents(args.limit)
    print(f"loaded {len(docs)} documents", flush=True)
    sources = [Path(__file__), Path(common.__file__), Path(identify.__file__),
               Path(acquire.__file__), Path(stress.__file__), Path(constraints.__file__)]
    if args.stage in ("audit", "all"):
        rows = identify_profiles(docs)
        common.write_rows(args.out / "identifiability.jsonl", rows)
        common.write_json(args.out / "identifiability_summary.json", summarize_identify(rows))
        print("audit", summarize_identify(rows)["by_stratum"]["all"]["full_strict"], flush=True)
    if args.stage in ("policies", "all"):
        rows = run_policies(docs)
        common.write_rows(args.out / "policy_scores.jsonl", _policy_records(rows))
        common.write_json(args.out / "policy_summary.json", summarize_policies(rows))
        print("policies", summarize_policies(rows)["policies"]["cert_upstream@0.05"]["strict"], flush=True)
    if args.stage in ("subsets", "all"):
        rows = run_subsets(docs)
        common.write_rows(args.out / "subset_scores.jsonl", rows)
        common.write_json(args.out / "subset_summary.json", summarize_subsets(rows))
        print("subsets", len(rows), flush=True)
    if args.stage in ("stress", "all"):
        rows = run_stress(docs)
        common.write_rows(args.out / "stress_scores.jsonl", rows)
        common.write_json(args.out / "stress_summary.json", summarize_stress(rows))
        print("stress", len(rows), flush=True)
    if args.stage in ("constraints", "all"):
        rows = run_constraints(docs)
        common.write_rows(args.out / "constraint_audit.jsonl", rows)
        common.write_json(args.out / "constraint_summary.json", summarize_constraints(rows))
        print("constraints", summarize_constraints(rows)["ambiguous_full"], flush=True)
    common.write_json(args.out / "freeze.json", freeze(args.out, sources)
                      | {"seconds": round(perf_counter() - started, 2)})
    print(f"done in {perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()