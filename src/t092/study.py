"""T092: targeted coverage repair when provenance-order binding lacks evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import pymupdf

from src.t087 import binding
from src.t088 import reader
from src.t090 import followup
from src.t091 import common, identify

OUT = Path("research/results/T092")
DEFAULT = {"triggers": ("abstain", "page_gap"), "delta": 24, "search_back": 1,
           "expand": True, "search": True, "tokens": False, "group_search": True}


def _group_rects(rects, gap=8.0):
    """Merge wrapped/rotated literal matches that belong to one header cell."""
    groups = []
    for rect in sorted(rects, key=lambda item: (item.y0, item.x0)):
        placed = False
        for group in groups:
            last = group[-1]
            overlap = max(0.0, min(last.x1, rect.x1) - max(last.x0, rect.x0))
            vertical = max(0.0, max(last.y0, rect.y0) - min(last.y1, rect.y1))
            if overlap > 0.2 * min(last.width, rect.width) and vertical <= gap:
                group.append(rect)
                placed = True
                break
        if not placed:
            groups.append([rect])
    output = []
    for group in groups:
        box = pymupdf.Rect(group[0])
        for rect in group[1:]:
            box |= rect
        output.append(box)
    return output


def _rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def _bootstrap(values, seed=0, draws=2000):
    if not values:
        return None
    rng = random.Random(seed)
    samples = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return [round(100 * samples[int(0.025 * (draws - 1))], 4),
            round(100 * samples[int(0.975 * (draws - 1))], 4)]


def _cost(doc, parts):
    return sum(doc["meta"][part]["words"] for part in parts)


def _profile(doc, views, tau=0.05):
    profile = identify.levels(doc["case"], doc["reference"], views)
    profile["certified"] = identify.certificate(profile, tau)
    return profile


def _prediction(doc, views):
    prediction = followup.nearest_before_row(doc["case"], views)
    result = reader._strict_result(prediction, doc["case"], doc["reference"])
    return prediction, result


def _expand(document, doc, delta):
    output = []
    for part in doc["parts"]:
        for view in doc["groups"][part]:
            box = pymupdf.Rect(view["read_bbox"])
            page = document[view["page"] - 1]
            top = max(page.rect.y0, box.y0 - delta)
            if view["page"] == doc["case"]["row"]["page"]:
                top = min(top, doc["case"]["row"]["bbox"][1] - 0.25)
            if top >= box.y0 - 0.1:
                continue
            probe = view | {"id": f"{view['id']}-up{delta}", "bbox": [box.x0, top, box.x1, box.y1],
                            "read_bbox": [box.x0, top, box.x1, box.y1]}
            got = reader.read_spans(document, probe, doc["case"]["roles"], multiline=True)
            if got["rows"]:
                got["words"] = max(0, got.get("words", 0) - view.get("words", 0))
                output.append(got)
    return output


def _search(document, doc, pages, tokens=False, group_search=True):
    output, scanned = [], 0
    part_bbox = list(doc["case"]["target_part"]["bbox"])
    for page_no in pages:
        if page_no < 1 or page_no > len(document):
            continue
        page = document[page_no - 1]
        scanned += len(page.get_text("words"))
        cells = []
        for index, role in enumerate(doc["case"]["roles"]):
            rects = page.search_for(role)
            if not rects and tokens:
                for token in role.split():
                    if len(token) >= 3:
                        rects += page.search_for(token)
            if group_search:
                grouped = _group_rects(rects)
                rects = grouped or rects
            for match, rect in enumerate(rects):
                cells.append({"id": f"SRCH-{page_no}-{index}-{match}", "text": role, "box": list(rect)})
        if not cells:
            continue
        x0 = min(cell["box"][0] for cell in cells)
        y0 = min(cell["box"][1] for cell in cells)
        x1 = max(cell["box"][2] for cell in cells)
        y1 = max(cell["box"][3] for cell in cells)
        output.append({
            "id": f"SEARCH-P{page_no}", "part_id": f"SEARCH-P{page_no}", "page": page_no,
            "kind": "literal_search", "table_match": None, "caption_number": None,
            "part_bbox": part_bbox, "bbox": [x0, y0, x1, y1], "read_bbox": [x0, y0, x1, y1],
            "words": sum(len(cell["text"].split()) for cell in cells),
            "rows": [{"bbox": cell["box"], "cells": [cell]} for cell in cells],
            "reader_mode": "literal_search",
        })
    return output, scanned


def repair(doc, config=None):
    config = DEFAULT | (config or {})
    views = common.views_for(doc, doc["parts"])
    base_prediction, base_result = _prediction(doc, views)
    base_profile = _profile(doc, views)
    triggers = []
    pages = []
    if "abstain" in config["triggers"] and any(edge is None for edge in base_prediction["edges"]):
        triggers.append("abstain")
        pages = [doc["case"]["row"]["page"] - back for back in range(1, config["search_back"] + 1)]
    elif "page_gap" in config["triggers"]:
        selected = [edge["header_page"] for edge in base_prediction["edges"] if edge]
        if selected and min(selected) <= doc["case"]["row"]["page"] - 2:
            triggers.append("page_gap")
            pages = list(range(min(selected) + 1, doc["case"]["row"]["page"]))
    added, expanded, searched, scanned = [], [], [], 0
    if triggers:
        with pymupdf.open(doc["case"]["pdf"]) as document:
            if config["expand"]:
                expanded = _expand(document, doc, config["delta"])
            if config["search"] and pages:
                searched, scanned = _search(document, doc, pages, config["tokens"], config["group_search"])
        added = expanded + searched
    rewritten = views + added
    repaired_prediction, repaired_result = _prediction(doc, rewritten)
    repaired_profile = _profile(doc, rewritten)
    return {
        "id": doc["id"],
        "partition": doc["partition"],
        "stratum": doc["stratum"],
        "triggers": triggers,
        "pages_searched": pages,
        "base": {
            "strict": base_result["strict_pair"],
            "value_hits": all(base_result["value_source_hits"]),
            "heading_hits": all(base_result["heading_source_hits"]),
            "correspondence": base_profile["correspondence"],
            "margin": base_profile["margin"],
            "certified": base_profile["certified"],
            "cost": _cost(doc, doc["parts"]),
            "prediction": base_prediction,
        },
        "repaired": {
            "strict": repaired_result["strict_pair"],
            "value_hits": all(repaired_result["value_source_hits"]),
            "heading_hits": all(repaired_result["heading_source_hits"]),
            "correspondence": repaired_profile["correspondence"],
            "margin": repaired_profile["margin"],
            "certified": repaired_profile["certified"],
            "cost": _cost(doc, doc["parts"]) + sum(view["words"] for view in added),
            "prediction": repaired_prediction,
        },
        "actions": {
            "expanded_views": len(expanded),
            "searched_views": len(searched),
            "added_words": sum(view["words"] for view in added),
            "expansion_words": sum(view["words"] for view in expanded),
            "search_words": sum(view["words"] for view in searched),
            "scanned_words": scanned,
        },
        "added_views": [{key: view[key] for key in ("id", "page", "kind", "words", "rows")} for view in added],
    }


def summarize(rows):
    summary = {
        "n": len(rows),
        "base_strict": sum(row["base"]["strict"] for row in rows),
        "repaired_strict": sum(row["repaired"]["strict"] for row in rows),
        "wins": sum(row["repaired"]["strict"] and not row["base"]["strict"] for row in rows),
        "losses": sum(row["base"]["strict"] and not row["repaired"]["strict"] for row in rows),
        "triggered": sum(bool(row["triggers"]) for row in rows),
        "trigger_counts": dict(Counter(trigger for row in rows for trigger in row["triggers"])),
        "added_words": sum(row["actions"]["added_words"] for row in rows),
        "scanned_words": sum(row["actions"]["scanned_words"] for row in rows),
        "base_certificate": {
            "certified": sum(row["base"]["certified"] for row in rows),
            "errors": sum(row["base"]["certified"] and not row["base"]["strict"] for row in rows),
            "uncertified": sum(not row["base"]["certified"] for row in rows),
        },
        "repaired_certificate": {
            "certified": sum(row["repaired"]["certified"] for row in rows),
            "errors": sum(row["repaired"]["certified"] and not row["repaired"]["strict"] for row in rows),
            "uncertified": sum(not row["repaired"]["certified"] for row in rows),
        },
    }
    differences = [int(row["repaired"]["strict"]) - int(row["base"]["strict"]) for row in rows]
    summary["delta_pp"] = round(100 * sum(differences) / len(rows), 4)
    summary["bootstrap95_pp"] = _bootstrap(differences)
    by_stratum = {}
    for stratum in ("missing_header", "repeated_header"):
        subset = [row for row in rows if row["stratum"] == stratum]
        by_stratum[stratum] = {
            "n": len(subset),
            "base": sum(row["base"]["strict"] for row in subset),
            "repaired": sum(row["repaired"]["strict"] for row in subset),
            "wins": sum(row["repaired"]["strict"] and not row["base"]["strict"] for row in subset),
            "losses": sum(row["base"]["strict"] and not row["repaired"]["strict"] for row in subset),
            "triggered": sum(bool(row["triggers"]) for row in subset),
            "added_words": sum(row["actions"]["added_words"] for row in subset),
        }
    summary["by_stratum"] = by_stratum
    summary["remaining_failures"] = [
        {"id": row["id"], "stratum": row["stratum"], "triggers": row["triggers"],
         "correspondence": row["repaired"]["correspondence"], "margin": row["repaired"]["margin"],
         "certified": row["repaired"]["certified"], "value_hits": row["repaired"]["value_hits"],
         "heading_hits": row["repaired"]["heading_hits"]}
        for row in rows if not row["repaired"]["strict"]
    ]
    return summary


def _hash_sources():
    sources = [Path(__file__), Path(common.__file__), Path(identify.__file__), Path(reader.__file__),
               Path(followup.__file__), Path(binding.__file__)]
    return {str(path): binding.digest(path) for path in sources}


def predict(output, docs, config=None):
    started = perf_counter()
    rows = [repair(doc, config) for doc in docs]
    common.write_rows(output / "repairs.jsonl", rows)
    common.write_json(output / "summary.json", summarize(rows))
    common.write_json(output / "freeze.json", {
        "command": " ".join(sys.argv), "config": DEFAULT | (config or {}),
        "sources": _hash_sources(),
        "inputs": {str(path): binding.digest(path) for path in (
            common.OBSERVATION_PATH, common.SPAN_PATH, *common.REFERENCE_PATHS)},
        "repairs_sha256": binding.digest(output / "repairs.jsonl"),
        "n": len(rows), "seconds": round(perf_counter() - started, 2),
    })
    return rows


def ablate(output, docs):
    configs = {
        "both": {},
        "abstain_only": {"triggers": ("abstain",)},
        "page_gap_only": {"triggers": ("page_gap",)},
        "expand_only": {"search": False},
        "search_only": {"expand": False},
        "delta12": {"delta": 12},
        "delta48": {"delta": 48},
        "search_back2": {"search_back": 2},
        "tokens": {"tokens": True},
    }
    result = {}
    for name, config in configs.items():
        rows = [repair(doc, config) for doc in docs]
        result[name] = summarize(rows)
        if name == "tokens":
            common.write_rows(output / "token_repairs.jsonl", rows)
            common.write_json(output / "token_summary.json", result[name])
    common.write_json(output / "ablations.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "ablate"))
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--limit", type=int, default=None)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    docs = common.load_documents(args.limit)
    print(f"loaded {len(docs)} documents", flush=True)
    if args.stage == "predict":
        rows = predict(args.out, docs)
        summary = summarize(rows)
        print(json.dumps({key: summary[key] for key in ("base_strict", "repaired_strict", "wins", "losses",
                                                        "triggered", "added_words", "scanned_words")},
                         ensure_ascii=False), flush=True)
    else:
        result = ablate(args.out, docs)
        for name, summary in result.items():
            print(name, summary["repaired_strict"], summary["wins"], summary["losses"],
                  summary["added_words"], summary["scanned_words"], flush=True)


if __name__ == "__main__":
    main()