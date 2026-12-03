"""Compare same-view center and landmark column alignment on frozen rows."""

import argparse
from collections import Counter
from itertools import product
import math
from pathlib import Path
from time import perf_counter

from src.t087 import binding
from src.t088.reader import _strict_result
from src.t090.attribution import read_frozen


OUT = Path("research/results/T090")
MODES = ("center", "left", "landmark")
EDGE_PENALTY = .015


def _coordinates(box, frame):
    left, right = frame[0], frame[2]
    if right <= left:
        raise ValueError("Invalid physical table width")
    return [(x - left) / (right - left) for x in (box[0], (box[0] + box[2]) / 2, box[2])]


def _distance(title, cell, mode):
    left, center, right = [abs(h - c) for h, c in zip(title, cell, strict=True)]
    return left if mode == "left" else min(center, left + EDGE_PENALTY, right + EDGE_PENALTY)


def _edges(case, views, mode):
    target = case.get("target_part")
    cells = binding._numeric_cells(case)
    roles = case["roles"]
    proposals = [{} for _ in roles]
    if not target or not cells:
        return proposals
    row_page = case["row"]["page"]
    cell_positions = {cell_id: _coordinates(cell["box"], target["bbox"]) for cell_id,cell in cells.items()}
    for view in views:
        if view.get("caption_number") is not None and view.get("table_match") is False:
            continue
        frame = view.get("part_bbox")
        if frame is None and view["page"] == target["page"]:
            frame = target["bbox"]
        if frame is None:
            continue
        for title in binding._header_texts(view, frame):
            title_position = _coordinates(title["box"], frame)
            for index, role in enumerate(roles):
                match = binding._label_match(role, title["text"])
                if match <= 0:
                    continue
                for cell_id, position in cell_positions.items():
                    distance = _distance(title_position, position, mode)
                    if distance > binding.MAX_DISTANCE:
                        continue
                    score = round(2 * match - 4 * distance + .05 * (view["page"] == row_page), 8)
                    edge = {"candidate_id": cell_id, "header_id": view["id"], "header_cell_id": title["id"],
                            "header_page": view["page"], "header_box": title["box"], "cell_page": row_page,
                            "cell_box": cells[cell_id]["box"], "distance": round(distance, 8), "match": match,
                            "score": score}
                    existing = proposals[index].get(cell_id)
                    if existing is None or _tie(edge) < _tie(existing):
                        proposals[index][cell_id] = edge
    return proposals


def _tie(edge):
    return (-edge["score"], edge["header_page"], edge["header_box"], edge["header_id"], edge["header_cell_id"])


def select(case, views, mode="landmark"):
    """Bind the two role IDs to distinct, physically observed candidate cells."""
    if mode not in MODES:
        raise ValueError(f"Unknown geometry arm {mode}")
    if mode == "center":
        return binding.select(case, header_views=views)
    proposals = _edges(case, views, mode)
    order = sorted(range(len(case["roles"])), key=lambda index: case["roles"][index])

    def pair_key(edges):
        return (-sum(edge is not None for edge in edges), -math.fsum(edge["score"] for edge in edges if edge),
                tuple(edges[index]["candidate_id"] if edges[index] else "" for index in order))

    pairs = product(*(list(items.values()) + [None] for items in proposals))
    best = min((pair for pair in pairs if not all(pair) or pair[0]["candidate_id"] != pair[1]["candidate_id"]),
               key=pair_key)
    return {"candidate_ids": [edge["candidate_id"] if edge else None for edge in best], "edges": list(best)}


def variants(case, views):
    """Return frozen center control and two public-only geometry alternatives."""
    return {mode: select(case, views, mode) for mode in MODES}


def _verify_roles(case, views, output):
    reverse = variants(case | {"roles": case["roles"][::-1]}, views)
    for mode, selected in output.items():
        swapped = reverse[mode]
        if selected["edges"] != swapped["edges"][::-1] or selected["candidate_ids"] != swapped["candidate_ids"][::-1]:
            raise ValueError(f"Role-order equivariance failed for {case['id']}: {mode}")


def run(observations):
    records = binding.keyed(binding.read_rows(observations))
    prefix = "geometry_full" if len(records) == 456 else "geometry_development"
    OUT.mkdir(parents=True, exist_ok=True)
    binding.write_json(OUT / f"{prefix}_freeze.json", {
        "method_sha256": binding.digest(Path(__file__)), "observations_sha256": binding.digest(observations),
        "arms": MODES, "edge_penalty": EDGE_PENALTY,
        "changes": "same cropped source, literal role label score and two distinct numeric cells; normalized left or a penalized left/right landmark",
    })
    started = perf_counter()
    raw = []
    for ident, record in records.items():
        case, views = record["case"], record["views"]
        outcomes = variants(case, views)
        _verify_roles(case, views, outcomes)
        baseline = record["baseline"]
        if baseline != outcomes["center"]:
            raise ValueError(f"Public observation does not replay the frozen center baseline: {ident}")
        raw.append({"id": ident, "variants": outcomes})
    output = OUT / f"{prefix}_predictions.jsonl"
    binding.write_rows(output, raw)
    _, _, refs = read_frozen()
    tally = {mode: Counter() for mode in MODES}
    by_id = []
    for item in raw:
        ident = item["id"]
        controls = {mode: _strict_result(result, records[ident]["case"], refs[ident])
                    for mode, result in item["variants"].items()}
        for mode, result in controls.items():
            exact = result["strict_pair"]
            base = controls["center"]["strict_pair"]
            tally[mode].update(strict_pairs=exact, value_pairs=all(result["value_source_hits"]),
                               heading_pairs=all(result["heading_source_hits"]), wins=exact and not base,
                               losses=base and not exact)
        by_id.append({"id": ident, "stratum": refs[ident]["stratum"], "arms": controls})
    binding.write_rows(OUT / f"{prefix}_scores.jsonl", by_id)
    binding.write_json(OUT / f"{prefix}_summary.json", {
        "documents": len(raw), "arms": tally, "model_calls": 0,
        "seconds": perf_counter() - started, "prediction_sha256": binding.digest(output),
        "unchanged_crop_area": True, "role_swap_verified": True,
    })
    print(tally)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    run(parser.parse_args().observations)
