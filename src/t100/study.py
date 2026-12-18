"""Corrected identifiability measurement: retain all header alternatives per role."""

import argparse
from itertools import product
import json
from pathlib import Path

from src.t087 import binding
from src.t088 import reader
from src.t090 import followup, provenance
from src.t091 import common, identify

OUT = Path("research/results/T100")
TOLERANCES = (0.05, 0.15, 0.30)


def _norm_box(box):
    return tuple(round(value, 1) for value in box)


def all_edges(case, views, tolerance):
    previous = binding.MAX_DISTANCE
    binding.MAX_DISTANCE = tolerance
    try:
        groups = binding.links(case, header_views=views)
    finally:
        binding.MAX_DISTANCE = previous
    output = []
    for role_edges in groups:
        best = {}
        for edge in role_edges:
            key = (edge["header_page"], _norm_box(edge["header_box"]), edge["candidate_id"])
            if key not in best or edge["score"] > best[key]["score"]:
                best[key] = edge
        output.append(list(best.values()))
    return output


def before(edges, case):
    row = case["row"]
    end = provenance._pos(row["page"], row["bbox"])
    return [[edge for edge in group if provenance._pos(edge["header_page"], edge["header_box"]) < end]
            for group in edges]


def profile(case, reference, views, tolerance=0.15, row_prior=True):
    groups = all_edges(case, views, tolerance)
    if row_prior and case.get("row"):
        groups = before(groups, case)
    values = identify._cell_values(case)
    pairs = []
    for left in groups[0]:
        for right in groups[1]:
            if left["candidate_id"] != right["candidate_id"]:
                pairs.append((left, right))
    if not pairs:
        return {"correspondence": 0, "answer": 0, "value_source": 0, "header_source": 0,
                "margin": 0.0, "n_edges": [len(group) for group in groups], "gold_pairs": 0}

    def score(pair):
        return sum(edge["score"] for edge in pair)

    pairs.sort(key=lambda pair: -score(pair))
    scores = [score(pair) for pair in pairs]
    margin = scores[0] - scores[1] if len(scores) > 1 else 1.0

    def answer_key(pair):
        return tuple(values[edge["candidate_id"]] for edge in pair)

    def value_key(pair):
        return tuple((edge["cell_page"], _norm_box(edge["cell_box"])) for edge in pair)

    def header_key(pair):
        return tuple((edge["header_page"], _norm_box(edge["header_box"])) for edge in pair)

    def correspondence_key(pair):
        return tuple((edge["header_page"], _norm_box(edge["header_box"]),
                      edge["cell_page"], _norm_box(edge["cell_box"])) for edge in pair)

    gold = 0
    gold_rank = None
    for index, pair in enumerate(pairs):
        prediction = {"candidate_ids": [edge["candidate_id"] for edge in pair], "edges": list(pair)}
        if reader._strict_result(prediction, case, reference)["strict_pair"]:
            gold += 1
            if gold_rank is None:
                gold_rank = index
    return {
        "correspondence": len({correspondence_key(pair) for pair in pairs}),
        "answer": len({answer_key(pair) for pair in pairs}),
        "value_source": len({value_key(pair) for pair in pairs}),
        "header_source": len({header_key(pair) for pair in pairs}),
        "margin": round(margin, 8),
        "n_edges": [len(group) for group in groups],
        "gold_pairs": gold,
        "gold_rank": gold_rank,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--limit", type=int, default=None)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    docs = common.load_documents(args.limit)
    rows = []
    for doc in docs:
        views = common.views_for(doc, doc["parts"])
        full = {}
        for tolerance in TOLERANCES:
            for row_prior in (True, False):
                full[f"tol{tolerance}_prior{int(row_prior)}"] = profile(
                    doc["case"], doc["reference"], views, tolerance, row_prior)
        local = profile(doc["case"], doc["reference"],
                        common.views_for(doc, identify.parts_by_kind(doc, "local_header")), 0.15, True)
        upstream = profile(doc["case"], doc["reference"],
                           common.views_for(doc, identify.parts_by_kind(doc, "earlier_header")), 0.15, True)
        base_strict = reader._strict_result(
            followup.nearest_before_row(doc["case"], views), doc["case"], doc["reference"])["strict_pair"]
        rows.append({
            "id": doc["id"], "stratum": doc["stratum"], "partition": doc["partition"],
            "n_parts": len(doc["parts"]), "base_strict": base_strict,
            "local": local, "upstream": upstream, "full": full,
        })
    common.write_rows(args.out / "identifiability_v2.jsonl", rows)
    summary = {"n": len(rows)}
    for key in ("tol0.05_prior1", "tol0.15_prior1", "tol0.3_prior1", "tol0.15_prior0"):
        for level in ("answer", "value_source", "header_source", "correspondence"):
            summary[f"{key}_{level}_unique"] = sum(
                row["full"][key][level] == 1 for row in rows)
            summary[f"{key}_{level}_none"] = sum(
                row["full"][key][level] == 0 for row in rows)
    summary["gold_pairs_zero"] = sum(row["full"]["tol0.15_prior1"]["gold_pairs"] == 0 for row in rows)
    summary["base_strict"] = sum(row["base_strict"] for row in rows)
    for stratum in ("missing_header", "repeated_header"):
        subset = [row for row in rows if row["stratum"] == stratum]
        summary[stratum] = {
            "n": len(subset),
            "correspondence_unique": sum(row["full"]["tol0.15_prior1"]["correspondence"] == 1 for row in subset),
            "header_source_unique": sum(row["full"]["tol0.15_prior1"]["header_source"] == 1 for row in subset),
            "value_source_unique": sum(row["full"]["tol0.15_prior1"]["value_source"] == 1 for row in subset),
            "base_strict": sum(row["base_strict"] for row in subset),
        }
    common.write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()