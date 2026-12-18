"""Replay T080 continuations with fixed outputs and individual scope interventions."""

import argparse
from pathlib import Path
import re

import pymupdf

from src.t053.runtime import save, sha
from src.t079.score import read_records
from src.t080.study import apply_ranges


VARIANTS = (
    "archived",
    "caption_veto",
    "keep_valid_spans",
    "verified_pages_remove_only",
    "verified_table_rows_remove_only",
    "verified_found_page_rows",
    "verified_pages_and_found_page_rows",
    "verified_pages_and_recover_missed_pages",
)
TABLE_NUMBER = re.compile(r"\bTable\s+(\d+[A-Za-z]?)\b", re.IGNORECASE)
CAPTION_PREFIX = re.compile(r"^\s*Table\s+(\d+[A-Za-z]?)\b", re.IGNORECASE)


def valid_span_rows(case, spans):
    if not isinstance(spans, list):
        return None
    accepted = []
    for span in spans:
        try:
            rows, _ = apply_ranges(case, [span])
        except ValueError:
            continue
        accepted.extend(rows)
    return set(accepted) if accepted else None


def table_cues(case):
    target = TABLE_NUMBER.search(case["question"])
    if target is None:
        return None, {}
    path = Path(case["pdf"])
    if sha(path) != case["pdf_sha256"]:
        raise ValueError(f"Original PDF changed on {case['id']}")
    with pymupdf.open(path) as pdf:
        cues = {page: sorted({match[1].casefold() for line in pdf[page - 1].get_text().splitlines()
                              if (match := CAPTION_PREFIX.match(line))}) for page in case["pages"]}
    return target[1].casefold(), cues


def case_variants(case, response):
    source = {row["id"]: row for row in case["rows"]}
    scope = {k for k, row in source.items() if row["in_scope"]}
    qualified = {k for k, row in source.items() if row["qualifies"]}
    expected = scope & qualified
    if len(expected) != case["answer"]:
        raise ValueError(f"Frozen truth mismatch on {case['id']}")
    target_number, cues = table_cues(case)
    predicted = response["scope_ids"]
    caption_removed = []
    if predicted is None:
        raw_variants = {name: None for name in VARIANTS}
        raw_variants["keep_valid_spans"] = valid_span_rows(case, response["bounds"])
    else:
        predicted = set(predicted)
        if set(response["included_ids"]) != predicted & qualified or response["answer"] != len(predicted & qualified):
            raise ValueError(f"Archived answer mismatch on {case['id']}")
        target_pages = set(case["scope"]["pages"])
        model_pages = {source[k]["page"] for k in predicted}
        caption_removed = sorted(page for page in model_pages if cues.get(page) and target_number not in cues[page])
        on_right_pages = {k for k in predicted if source[k]["page"] in target_pages}
        truth_on_found = {k for k in scope if source[k]["page"] in model_pages}
        truth_on_missing = scope - truth_on_found
        raw_variants = {
            "archived": predicted,
            "caption_veto": {k for k in predicted if source[k]["page"] not in caption_removed},
            "keep_valid_spans": predicted,
            "verified_pages_remove_only": on_right_pages,
            "verified_table_rows_remove_only": predicted & scope,
            "verified_found_page_rows": truth_on_found | (predicted - on_right_pages),
            "verified_pages_and_found_page_rows": truth_on_found,
            "verified_pages_and_recover_missed_pages": on_right_pages | truth_on_missing,
        }
    variants = {}
    for name, selected in raw_variants.items():
        kept = None if selected is None else selected & qualified
        variants[name] = {"count": None if kept is None else len(kept), "count_exact": kept is not None and len(kept) == len(expected),
                          "set_exact": kept == expected, "outside": None if kept is None else sorted(kept - expected),
                          "missed": None if kept is None else sorted(expected - kept)}
    return {"id": case["id"], "expected": len(expected), "scope_spans_valid": response["scope_ids"] is not None,
            "line_prefix_table_numbers": cues, "caption_veto_removed_pages": caption_removed,
            "caption_veto_removed_target_pages": sorted(set(caption_removed) & set(case["scope"]["pages"])),
            "same_page_distractor": any(row["qualifies"] and not row["in_scope"] and row["page"] in case["scope"]["pages"]
                                        for row in source.values()), "variants": variants}


def summarize(rows):
    result = {}
    for arm in VARIANTS:
        scored = [row["variants"][arm] for row in rows]
        baseline = [row["variants"]["archived"] for row in rows]
        complete = [item for item in scored if item["count"] is not None]
        matched = [(a, b) for a, b in zip(scored, baseline, strict=True) if a["count"] is not None and b["count"] is not None]
        result[arm] = {
            "n": len(rows), "valid": len(complete), "correct_count": sum(item["count_exact"] for item in scored),
            "correct_set": sum(item["set_exact"] for item in scored),
            "count_rescued": sum(a["count_exact"] and not b["count_exact"] for a, b in zip(scored, baseline, strict=True)),
            "count_harmed": sum(b["count_exact"] and not a["count_exact"] for a, b in zip(scored, baseline, strict=True)),
            "lists_paired_with_archived": len(matched), "outside_on_paired_lists": sum(len(a["outside"]) for a, _ in matched),
            "missed_on_paired_lists": sum(len(a["missed"]) for a, _ in matched),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "responses", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = read_records(args.plan)
    responses = {r["id"]: r for r in read_records(args.responses) if r["arm"] == "auto"}
    if len(responses) != len(cases) or set(responses) != {case["id"] for case in cases}:
        raise ValueError("Expected one settled automatic output per frozen PDF")
    rows = [case_variants(case, responses[case["id"]]) for case in cases]
    save(args.output, {"source_plan_sha256": sha(args.plan), "responses_sha256": sha(args.responses),
                       "replay_code_sha256": sha(Path(__file__)),
                       "all": summarize(rows), "same_page_distractor": summarize([r for r in rows if r["same_page_distractor"]]),
                       "rows": rows})


if __name__ == "__main__":
    main()
