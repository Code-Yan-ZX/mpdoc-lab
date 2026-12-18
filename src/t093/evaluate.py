"""Evaluate the frozen T091/T092 policies on the fresh T093 cohort."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

from src.t087 import binding
from src.t091 import acquire, common, identify
from src.t092 import study

OUT = Path("research/results/T093_fresh")


def load_documents(path=OUT):
    observations = common.read_rows(path / "observations.jsonl")
    references = common.keyed(common.read_rows(path / "cohort_reference.jsonl"))
    documents = []
    for observation in observations:
        ident = observation["id"]
        reference = references[ident]
        case = observation["case"]
        if not case.get("row") or not case.get("target_part"):
            continue
        views = observation["views"]
        groups = defaultdict(list)
        for view in views:
            if view.get("rows"):
                groups[view["part_id"]].append(view)
        parts = sorted(groups)
        meta = {part: common._part_meta(groups[part]) for part in parts}
        documents.append({
            "id": ident, "partition": "fresh", "stratum": reference["stratum"],
            "case": case, "reference": reference, "groups": {part: groups[part] for part in parts},
            "parts": parts, "meta": meta, "full_views": views,
        })
    return documents


def _bootstrap(values, seed=0, draws=2000):
    rng = random.Random(seed)
    samples = sorted(100 * sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return [round(samples[int(0.025 * (draws - 1))], 4), round(samples[int(0.975 * (draws - 1))], 4)]


def _summary(rows):
    summary = {"n": len(rows)}
    for name in ("full", "cert", "fixed_1", "fixed_2", "repair", "repair_tokens"):
        summary[name] = {
            "strict": sum(row[name]["strict"] for row in rows),
            "value": sum(row[name]["value_hits"] for row in rows),
            "heading": sum(row[name]["heading_hits"] for row in rows),
            "cost": round(sum(row[name]["cost"] for row in rows) / len(rows), 2),
        }
    base = [row["full"]["strict"] for row in rows]
    for name in ("cert", "repair", "repair_tokens"):
        values = [int(row[name]["strict"]) - int(row["full"]["strict"]) for row in rows]
        summary[name].update({
            "wins": sum(value > 0 for value in values),
            "losses": sum(value < 0 for value in values),
            "delta_pp": round(100 * sum(values) / len(values), 4),
            "bootstrap95_pp": _bootstrap(values),
        })
    summary["triggered"] = sum(bool(row["triggers"]) for row in rows)
    summary["trigger_counts"] = dict(Counter(trigger for row in rows for trigger in row["triggers"]))
    summary["added_words"] = sum(row["actions"]["added_words"] for row in rows)
    summary["scanned_words"] = sum(row["actions"]["scanned_words"] for row in rows)
    summary["by_stratum"] = {}
    for stratum in ("missing_header", "repeated_header"):
        subset = [row for row in rows if row["stratum"] == stratum]
        summary["by_stratum"][stratum] = {
            "n": len(subset),
            "full": sum(row["full"]["strict"] for row in subset),
            "cert": sum(row["cert"]["strict"] for row in subset),
            "repair": sum(row["repair"]["strict"] for row in subset),
            "repair_tokens": sum(row["repair_tokens"]["strict"] for row in subset),
            "triggered": sum(bool(row["triggers"]) for row in subset),
        }
    summary["failures"] = [
        {"id": row["id"], "stratum": row["stratum"],
         "full": row["full"]["strict"], "cert": row["cert"]["strict"],
         "repair": row["repair"]["strict"], "repair_tokens": row["repair_tokens"]["strict"],
         "triggers": row["triggers"], "value": row["repair_tokens"]["value_hits"],
         "heading": row["repair_tokens"]["heading_hits"]}
        for row in rows if not row["repair_tokens"]["strict"]
    ]
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    started = perf_counter()
    docs = load_documents(args.out)
    rows = []
    for doc in docs:
        full = acquire.full(doc)
        cert = acquire.certificate_stop(doc, 0.05, "upstream")
        repair = study.repair(doc)
        repair_tokens = study.repair(doc, {"tokens": True})
        rows.append({
            "id": doc["id"], "stratum": doc["stratum"],
            "full": {key: full[key] for key in ("strict", "value_hits", "heading_hits", "cost", "n_parts")},
            "cert": {key: cert[key] for key in ("strict", "value_hits", "heading_hits", "cost", "n_parts", "certified")},
            "fixed_1": {key: acquire.fixed(doc, 1)[key] for key in ("strict", "value_hits", "heading_hits", "cost")},
            "fixed_2": {key: acquire.fixed(doc, 2)[key] for key in ("strict", "value_hits", "heading_hits", "cost")},
            "triggers": repair["triggers"],
            "actions": repair["actions"],
            "repair": {key: repair["repaired"][key] for key in ("strict", "value_hits", "heading_hits", "cost", "correspondence", "margin", "certified")},
            "repair_tokens": {key: repair_tokens["repaired"][key] for key in ("strict", "value_hits", "heading_hits", "cost", "correspondence", "margin", "certified")},
        })
    common.write_rows(args.out / "scores.jsonl", rows)
    summary = _summary(rows)
    common.write_json(args.out / "summary.json", summary)
    common.write_json(args.out / "evaluation_freeze.json", {
        "command": " ".join(sys.argv),
        "sources": {str(path): binding.digest(path) for path in (
            Path(__file__), Path(study.__file__), Path(acquire.__file__), Path(identify.__file__),
            Path(common.__file__))},
        "inputs": {str(path): binding.digest(path) for path in (
            args.out / "observations.jsonl", args.out / "cohort_input.jsonl", args.out / "cohort_reference.jsonl")},
        "scores_sha256": binding.digest(args.out / "scores.jsonl"),
        "seconds": round(perf_counter() - started, 2),
    })
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:5000])


if __name__ == "__main__":
    main()