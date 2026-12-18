"""Count qualified rows in caption-anchored table chains without a model response."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import pymupdf

from src.t053.runtime import save, sha
from src.t079.score import read_records
from src.t080 import score
from src.t081.pair_rules import CAPTION, PROSE_VERB, features, normalize, ranked_target, visible_slot
from src.t081.replay import TABLE_NUMBER


ARMS = ("structural_position", "structural_caption", "structural_caption_geometry")
VISIBLE_SLOT = ("id", "page", "index", "bbox")
VISIBLE_ROW = ("id", "page", "bbox", "qualifies")


def public_case(case):
    """Project out the source annotation before any predictions are made."""
    return {key: case[key] for key in ("id", "pdf", "pdf_sha256", "pages", "question")} | {
        "candidate_slots": [{key: slot[key] for key in VISIBLE_SLOT} for slot in case["candidate_slots"]],
        "rows": [{key: row[key] for key in VISIBLE_ROW} for row in case["rows"]],
    }


def parent_slot(row, options):
    x0, y0, x1, y1 = row["bbox"]
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    matches = [slot.id for slot in options if slot.box[0] <= center_x <= slot.box[2] and
               slot.box[1] <= center_y <= slot.box[3]]
    return matches[0] if len(matches) == 1 else None


def caption_choice(options, target):
    explicit = next((slot for slot in options if slot.caption and slot.caption["number"] == target), None)
    return explicit or next((slot for slot in options if slot.caption is None), None)


def follow(anchor_page, anchor, by_page, target, arm):
    page, current = anchor_page, anchor
    selected = [anchor.id]
    trace = []
    while options := by_page.get(page + 1):
        cues = [features(current, slot) for slot in options]
        if arm == "structural_position":
            winner = options[0].id
        elif arm == "structural_caption":
            candidate = caption_choice(options, target)
            winner = candidate.id if candidate else None
        else:
            winner = ranked_target(cues, "caption_score", True)
        trace.append({"source_slot": current.id, "candidate_page": page + 1,
                      "chosen_slot": winner, "candidates": cues})
        if winner is None:
            break
        current = next(slot for slot in options if slot.id == winner)
        page += 1
        selected.append(current.id)
    return selected, trace


def page_target_mentions(cache, target):
    hits = []
    for page, (_, lines) in sorted(cache.items()):
        for line in lines:
            text = normalize(line.text)
            match = CAPTION.match(text)
            if match and match[1] == target and not PROSE_VERB.match(text[match.end(1):]):
                hits.append({"page": page, "bbox": [round(coordinate, 3) for coordinate in line.box]})
    return hits


def predict(case):
    started = perf_counter()
    match = TABLE_NUMBER.search(case["question"])
    target = match[1].casefold() if match else None
    location, cache = {}, {}
    by_page = defaultdict(list)
    path = Path(case["pdf"])
    if sha(path) != case["pdf_sha256"]:
        raise ValueError(f"Original PDF changed: {case['id']}")
    with pymupdf.open(path) as pdf:
        for raw in case["candidate_slots"]:
            if raw["page"] in case["pages"]:
                slot = visible_slot(raw, pdf, cache)
                by_page[raw["page"]].append(slot)
                location[slot.id] = {"page": raw["page"], "caption": slot.caption}
    for options in by_page.values():
        options.sort(key=lambda slot: slot.index)
    anchors = [(page, slot) for page, options in sorted(by_page.items()) for slot in options
               if slot.caption and slot.caption["number"] == target]
    alone = page_target_mentions(cache, target)
    membership = {row["id"]: parent_slot(row, by_page.get(row["page"], ())) for row in case["rows"]}
    common = {"id": case["id"], "question_table_number": target,
              "anchor_slot": anchors[0][1].id if anchors else None,
              "target_caption_text_lines": alone, "candidate_slot_evidence": location,
              "unmapped_row_ids": [key for key, slot in membership.items() if slot is None]}
    records = []
    for arm in ARMS:
        if anchors:
            accepted, links = follow(*anchors[0], by_page, target, arm)
            accepted_set = set(accepted)
            in_range = [row for row in case["rows"] if membership[row["id"]] in accepted_set]
            counts = [row["id"] for row in in_range if row["qualifies"]]
            record = {"status": "ok", "answer": len(counts), "included_ids": counts,
                      "scope_ids": [row["id"] for row in in_range], "active_slots": accepted,
                      "links": links}
        else:
            record = {"status": "no_anchor" if target else "unrecognized_target",
                      "answer": None, "included_ids": None, "scope_ids": None,
                      "active_slots": None, "links": []}
        records.append(common | record | {"arm": arm})
    elapsed = round(perf_counter() - started, 6)
    return [record | {"cpu_seconds_shared": elapsed} for record in records]


def score_predictions(cases, predictions):
    case_rows = {case["id"]: case for case in cases}
    indexed = {(record["id"], record["arm"]): record for record in predictions}
    if not cases or len(case_rows) != len(cases) or len(indexed) != len(predictions) or set(indexed) != {
            (case["id"], arm) for case in cases for arm in ARMS}:
        raise ValueError("Expected one full group of structural predictions per original PDF")
    rows = [score.score_case(case, indexed, ARMS) for case in cases]
    diagnostics = {arm: Counter() for arm in ARMS}
    missing_anchors = []
    for case in cases:
        gold_slots = set(case["gold_active_slot_ids"])
        gold_rows = {row["id"] for row in case["rows"] if row["in_scope"] and row["qualifies"]}
        position = indexed[case["id"], ARMS[0]]
        if position["anchor_slot"] is None:
            target_pages = {position["candidate_slot_evidence"][slot]["page"] for slot in gold_slots}
            line_pages = {line["page"] for line in position["target_caption_text_lines"]}
            missing_anchors.append({"id": case["id"], "gold_qualified_rows": len(gold_rows),
                                    "target_number_text_pages": sorted(line_pages),
                                    "target_number_text_on_gold_page": bool(line_pages & target_pages)})
        for arm in ARMS:
            recorded = indexed[case["id"], arm]
            counters = diagnostics[arm]
            chosen = set(recorded["active_slots"] or ())
            items = set(recorded["included_ids"] or ())
            counters["exact_slot_sets"] += chosen == gold_slots
            counters["extra_slots_all_cases"] += len(chosen - gold_slots)
            counters["missed_slots_all_cases"] += len(gold_slots - chosen)
            counters["qualified_row_misses_counting_abstention_as_empty"] += len(gold_rows - items)
            counters["unmapped_gold_qualified_rows"] += len(gold_rows & set(recorded["unmapped_row_ids"]))
            counters["no_anchor"] += recorded["anchor_slot"] is None
            counters["wrong_anchor"] += recorded["anchor_slot"] is not None and recorded["anchor_slot"] not in gold_slots
            for slot in chosen - {recorded["anchor_slot"]}:
                if recorded["candidate_slot_evidence"][slot]["caption"] is None:
                    counters["caption_missing_true_links" if slot in gold_slots else "caption_missing_false_links"] += 1
    return {
        "n": len(cases), "arms": {arm: score.summarize_arm(rows, arm) | {"slots": dict(diagnostics[arm])} for arm in ARMS},
        "paired": {f"{arm}_vs_{base}": {"exact": score.paired(rows, arm, base),
                                          "objects": score.object_pairs(rows, arm, base)}
                   for arm, base in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]))},
        "missing_anchors": missing_anchors,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "predictions", "summary"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = read_records(args.cohort)
    predictions = [record for case in cases for record in predict(public_case(case))]
    staged = args.predictions.with_suffix(args.predictions.suffix + ".tmp")
    staged.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions))
    staged.replace(args.predictions)
    result = score_predictions(cases, predictions)
    result["inputs"] = {"cohort_sha256": sha(args.cohort), "predictions_sha256": sha(args.predictions),
                        "code_sha256": sha(Path(__file__)),
                        "pair_rules_sha256": sha(Path(__file__).with_name("pair_rules.py"))}
    save(args.summary, result)
    print(f"Scored {len(predictions)} CPU-only structural counts across {len(cases)} original PDFs")


if __name__ == "__main__":
    main()
