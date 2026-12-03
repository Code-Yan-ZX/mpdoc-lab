"""Compare original caption anchoring with a conservative below-table fallback."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import pymupdf

from src.t053.runtime import save, sha
from src.t079.score import read_records
from src.t079.study import write_atomic
from src.t080 import score
from src.t081.count_structural import ARMS, follow, parent_slot, predict, public_case
from src.t081.pair_rules import CAPTION, PROSE_VERB, SCORE_MINIMUM, features, horizontal_intersection, normalize, visible_slot


BASE = ARMS[1]
AUGMENTED = "structural_below_caption"
BACKWARD = "structural_trailing_caption"


def below_caption(slot, lines, target):
    hits = []
    for line in lines:
        text = normalize(line.text)
        match = CAPTION.match(text)
        if not match or PROSE_VERB.match(text[match.end(1):]):
            continue
        width = line.box[2] - line.box[0]
        gap = line.box[1] - slot.box[3]
        if width > 0 and 0 <= gap <= 30 and horizontal_intersection(slot.box, line.box) >= .9 * width:
            hits.append((gap, match[1].casefold(), line.box))
    if not hits or {number for _, number, _ in hits} != {target}:
        return None
    gap, _, box = min(hits)
    return {"gap_points": round(gap, 3), "caption_bbox": list(box)}


def preceding_chain(page, anchor, by_page, target):
    """A caption printed after the table anchors the end of the proposed chain."""
    active = [anchor.id]
    trace = []
    current = replace(anchor, caption={"number": target, "continued": False})
    while options := by_page.get(page - 1):
        candidates = [(slot, features(slot, current)) for slot in options]
        eligible = [(s, f) for s, f in candidates if not f["caption_conflict"]
                    and (s.caption is None or s.caption["number"] == target)]
        best = max(eligible, key=lambda entry: entry[1]["caption_score"], default=None)
        winner = best[0] if best and best[1]["caption_score"] >= SCORE_MINIMUM else None
        trace.append({"source_slot": current.id, "candidate_page": page - 1,
                      "chosen_slot": winner.id if winner else None,
                      "candidates": [item | {"preceding_slot": slot.id} for slot, item in candidates]})
        if winner is None:
            break
        active.insert(0, winner.id)
        current = winner
        page -= 1
    return active, trace


def augment(case, baseline):
    result = {"below_caption_evidence": None} | baseline
    variants = [result | {"arm": key} for key in (AUGMENTED, BACKWARD)]
    target = baseline["question_table_number"]
    if baseline["anchor_slot"] or target is None:
        return variants
    started = perf_counter()
    by_page = defaultdict(list)
    cache = {}
    with pymupdf.open(case["pdf"]) as pdf:
        for slot in case["candidate_slots"]:
            if slot["page"] in case["pages"]:
                by_page[slot["page"]].append(visible_slot(slot, pdf, cache))
    for options in by_page.values():
        options.sort(key=lambda s: s.index)
    candidates = []
    for page, options in sorted(by_page.items()):
        if len(options) == 1 and options[0].caption is None:
            proof = below_caption(options[0], cache[page][1], target)
            if proof is not None:
                candidates.append((page, options[0], proof))
    if not candidates:
        return variants
    page, anchor, proof = candidates[0]
    for row, (active, links) in zip(variants, (follow(page, anchor, by_page, target, BASE),
                                               preceding_chain(page, anchor, by_page, target)), strict=True):
        active_set = set(active)
        scoped = [r for r in case["rows"] if parent_slot(r, by_page.get(r["page"], ())) in active_set]
        included = [r["id"] for r in scoped if r["qualifies"]]
        row.update(status="ok", answer=len(included), included_ids=included, scope_ids=[r["id"] for r in scoped],
                   active_slots=active, anchor_slot=anchor.id, links=links, below_caption_evidence=proof | {"page": page},
                   cpu_seconds_extra=round(perf_counter() - started, 6))
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "predictions", "summary"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = read_records(args.cohort)
    predictions = {}
    arms = (BASE, AUGMENTED, BACKWARD)
    for source in cases:
        case = public_case(source)
        baseline = next(r for r in predict(case) if r["arm"] == BASE)
        predictions[case["id"], BASE] = baseline
        for result in augment(case, baseline):
            predictions[case["id"], result["arm"]] = result
    scored = [score.score_case(case, predictions, arms) for case in cases]
    rows = [{"id": case["id"], "answer": case["answer"], "gold_slots": case["gold_active_slot_ids"],
             "predictions": {key: predictions[case["id"], key] for key in arms}} for case in cases]
    pairs = {key: score.paired(scored, key, BASE) for key in (AUGMENTED, BACKWARD)}
    recovered = [r for (_, arm), r in predictions.items() if arm == BACKWARD and r["below_caption_evidence"]]
    by_id = {case["id"]: case for case in cases}
    write_atomic(args.predictions, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
    save(args.summary, {"pdfs": len(cases), "source_sha256": sha(args.cohort), "code_sha256": sha(Path(__file__)),
                        "predictions_sha256": sha(args.predictions),
                        "arms": {key: score.summarize_arm(scored, key) for key in arms}, "paired": pairs,
                        "new_anchors": [{"id": r["id"], "belongs_to_target": r["anchor_slot"] in by_id[r["id"]]["gold_active_slot_ids"],
                                         "answer_correct": r["answer"] == by_id[r["id"]]["answer"]} for r in recovered]})
    comparison = pairs[BACKWARD]
    print(f"{len(cases)} PDFs, {len(recovered)} new anchors, backwards {comparison['wins']}/{comparison['losses']} wins/losses", flush=True)


if __name__ == "__main__":
    main()
