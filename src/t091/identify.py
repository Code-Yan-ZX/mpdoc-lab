"""Candidate correspondences, identifiability classes, and certificates."""

from itertools import combinations, product

from src.t087 import binding
from src.t090 import provenance


def _cell_values(case):
    return {cell["id"]: cell["value"][0] for cell in case["row"]["cells"]
            if cell and isinstance(cell.get("value"), list) and cell["value"]}


def candidate_options(case, views):
    """Best edge per (role, numeric cell), from all observed headers."""
    groups = binding.links(case, header_views=views)
    options = []
    for edges in groups:
        best = {}
        for edge in reversed(edges):
            best[edge["candidate_id"]] = edge
        options.append(best)
    return groups, options


def feasible_pairs(options):
    if len(options) != 2 or not all(options):
        return []
    return [
        pair for pair in product(options[0].values(), options[1].values())
        if pair[0]["candidate_id"] != pair[1]["candidate_id"]
    ]


def _pair_score(pair):
    return sum(edge["score"] for edge in pair)


def _source_key(pair):
    return tuple(
        (edge["header_page"], tuple(round(value, 2) for value in edge["header_box"]),
         edge["cell_page"], tuple(round(value, 2) for value in edge["cell_box"]))
        for edge in pair
    )


def _answer_key(pair, values):
    return tuple(values[edge["candidate_id"]] for edge in pair)


def _gold_rank(case, reference, pairs):
    from src.t088 import reader
    ranked = sorted(pairs, key=lambda pair: -_pair_score(pair))
    gold = []
    for index, pair in enumerate(ranked):
        prediction = {"candidate_ids": [edge["candidate_id"] for edge in pair], "edges": list(pair)}
        if reader._strict_result(prediction, case, reference)["strict_pair"]:
            gold.append(index)
    return ranked, gold


def levels(case, reference, views, *, text="all"):
    """Return the identifiability profile for one observation set."""
    groups, options = candidate_options(case, views)
    pairs = feasible_pairs(options)
    values = _cell_values(case)
    if pairs:
        ranked, gold = _gold_rank(case, reference, pairs)
        scores = [_pair_score(pair) for pair in ranked]
        margin = scores[0] - scores[1] if len(scores) > 1 else 1.0
        answer = len({_answer_key(pair, values) for pair in pairs})
        source = len({_source_key(pair) for pair in pairs})
        correspondence = len(pairs)
        best = {
            "candidate_ids": [edge["candidate_id"] for edge in ranked[0]],
            "score": round(scores[0], 8),
            "margin": round(margin, 8),
            "gold": bool(gold and gold[0] == 0),
            "gold_rank": gold[0] if gold else None,
        }
    else:
        scores, gold, ranked = [], [], []
        margin = 0.0
        answer = source = correspondence = 0
        best = {"candidate_ids": [None, None], "score": None, "margin": 0.0,
                "gold": False, "gold_rank": None}
    return {
        "n_edges": [len(group) for group in groups],
        "n_cells": [len(option) for option in options],
        "correspondence": correspondence,
        "answer": answer,
        "source": source,
        "margin": round(margin, 8),
        "gold_pairs": len(gold),
        "best": best,
        "text": text,
    }


def before_row_parts(doc):
    row = doc["case"]["row"]
    end = provenance._pos(row["page"], row["bbox"])
    kept = []
    for part in doc["parts"]:
        view = doc["groups"][part][0]
        boxes = [cell["box"] for row_cells in view.get("rows") or [] for cell in row_cells.get("cells", [])]
        if boxes and provenance._pos(view["page"], boxes[0]) < end:
            kept.append(part)
    return kept


def parts_by_kind(doc, kind):
    return [part for part in doc["parts"] if doc["meta"][part]["kind"] == kind]


def certificate(profile, tau):
    return profile["correspondence"] > 0 and profile["margin"] >= tau


def minimal_witness(doc, tau=None):
    """Smallest subset of readable parts that yields a strict hit, with its cost."""
    from src.t091 import common
    best = None
    for size in range(1, len(doc["parts"]) + 1):
        for parts in combinations(doc["parts"], size):
            _, result = common.score(doc, list(parts))
            if result["strict_pair"]:
                record = {"parts": list(parts), "size": size, "cost": common.cost(doc, parts)}
                if best is None or record["cost"] < best["cost"]:
                    best = record
        if best is not None:
            break
    return best


def subset_profiles(doc):
    """All non-empty readable-part subsets, for oracle bounds and calibration."""
    from src.t091 import common
    from src.t088 import reader
    rows = []
    for size in range(1, len(doc["parts"]) + 1):
        for parts in combinations(doc["parts"], size):
            prediction, result = common.score(doc, list(parts))
            profile = levels(doc["case"], doc["reference"], common.views_for(doc, list(parts)), text="subset")
            profile.update({
                "parts": list(parts),
                "size": size,
                "n_parts": size,
                "cost": common.cost(doc, parts),
                "strict": result["strict_pair"],
                "value_hits": all(result["value_source_hits"]),
                "heading_hits": all(result["heading_source_hits"]),
                "candidate_ids": prediction["candidate_ids"],
            })
            rows.append(profile)
    return rows