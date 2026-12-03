"""Freeze a source-only Phase C count cohort, disjoint from Phase B originals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import pymupdf

from src.t079.cohort import Table, normalized
from src.t080.cohort import pdf_identity, scope_ranges
from src.t081.pair_candidates import digest, prior_pmcids
from src.t081.verify_sources import RESULTS, STUDY, history, observed_slot, read_jsonl, write_text


AGGREGATE = re.compile(r"(?:(?:grand|sub|overall)\s+)?total|aggregate|composite score", re.I)


def check_count(case):
    """Attach visible slot geometry without treating published linkage as visible evidence."""
    data_path = Path(case["annotation_source"])
    if digest(data_path) != case["annotation_sha256"]:
        raise ValueError("published source changed")
    data = json.loads(data_path.read_text())
    usable = {table.name: table for raw in data if (table := Table.read(raw)) is not None}
    exact = [row for row in case["rows"] if row["in_scope"] and row["qualifies"]]
    for row in exact:
        body = usable[row["table"]].grid[row["published_row"] - 1]
        if any(AGGREGATE.fullmatch(normalized(value)) for value in body):
            raise ValueError("possible aggregate body row qualifies")
    if len(exact) != case["answer"]:
        raise ValueError("source qualifying rows disagree with frozen answer")
    scope_pages = case["scope"]["pages"]
    if scope_pages != list(range(scope_pages[0], scope_pages[-1] + 1)):
        raise ValueError("target has a physical gap between continuation pages")
    case["scope"]["ranges"] = scope_ranges(case)

    pdf = Path(case["pdf"])
    pdf_hash, first = pdf_identity(pdf)
    if pdf_hash != case["pdf_sha256"] or first != case["first_page_sha256"]:
        raise ValueError("archived original PDF changed")

    slots = {}
    with pymupdf.open(pdf) as document:
        for raw in data:
            for part in raw["parts"]:
                page, part_number = part["page_num"] + 1, part["page_object_num"]
                if page not in case["pages"]:
                    continue
                key = f"P{page:03d}S{part_number:02d}"
                if key in slots:
                    raise ValueError("duplicate visible physical table slot")
                slot = {"id": key, "page": page, "index": part_number, "bbox": part["pdf_bbox"]}
                native = observed_slot(document[page - 1], slot, raw)
                # Only literal PDF evidence and geometry enter the public slot list.
                visible = {field: native[field] for field in ("fractional_bbox", "visible_caption_candidates", "visible_top_lines")}
                slots[key] = slot | visible
    gold = [f"P{part['page']:03d}S{part['table_part']:02d}" for part in case["scope"]["table_parts"]]
    if not set(gold) <= slots.keys():
        raise ValueError("one or more target table parts are missing from public candidate slots")
    row_slots = {f"P{row['page']:03d}S{row['table_part']:02d}" for row in case["rows"]}
    if not row_slots <= slots.keys():
        raise ValueError("row packet references absent visible table parts")
    return dict(case, candidate_slots=sorted(slots.values(), key=lambda slot: (slot["page"], slot["index"])),
                gold_active_slot_ids=gold, source_verification={
                    "method": "original PDF slot geometry and native cell correspondence checked against published table parts",
                    "label_only_fields": ["answer", "gold_active_slot_ids", "scope", "in_scope", "table", "table_part"],
                })


def build(pool, pair_manifest, output, receipt, target):
    if output.exists() or receipt.exists():
        raise FileExistsError("Phase C cohort is already frozen")
    sources = read_jsonl(pool)
    initial = prior_pmcids()
    pairs = read_jsonl(pair_manifest)
    used, first_pages, history_counts = history()
    initial.update(row["id"] for row in pairs)
    used.update(row["pdf_sha256"] for row in pairs)
    first_pages.update(row["first_page_sha256"] for row in pairs if row.get("first_page_sha256"))
    selected, exclusions = [], []
    for case in sources:
        if case["id"] in initial or case["pdf_sha256"] in used or case["first_page_sha256"] in first_pages:
            exclusions.append({"id": case["id"], "reason": "prior, B or duplicate physical identity"})
            continue
        try:
            checked = check_count(case)
        except (IndexError, OSError, ValueError, RuntimeError) as error:
            exclusions.append({"id": case["id"], "reason": str(error)})
            continue
        selected.append(checked)
        initial.add(case["id"])
        used.add(case["pdf_sha256"])
        if case.get("first_page_sha256"):
            first_pages.add(case["first_page_sha256"])
        if len(selected) == target:
            break
    if len(selected) != target:
        raise ValueError(f"Need {target} counts, currently {len(selected)}/{len(sources)} valid, exclusions {exclusions}")
    write_text(output, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected))
    grouped = Counter(tuple(row["scope"]["pages"]) for row in selected)
    stats = {
        "count": len(selected), "cohort_sha256": digest(output), "pools": [{"path": str(pool), "sha256": digest(pool)}],
        "pair_manifest_sha256": digest(pair_manifest), "separation": "No shared PMCID, file or first-page digest with B or checked prior inputs",
        "checked_history": history_counts, "cohort_composition": Counter(row["scope_kind"] for row in selected),
        "annotation_splits": Counter(row["annotation_split"] for row in selected), "candidate_page_counts": Counter(len(row["pages"]) for row in selected),
        "candidate_slots": sum(len(row["candidate_slots"]) for row in selected),
        "data_rows": sum(len(row["rows"]) for row in selected), "unique_scope_page_sequences": len(grouped),
        "eligible_distractors_off_scope_pages": sum(any(row["qualifies"] and not row["in_scope"] and row["page"] not in case["scope"]["pages"] for row in case["rows"]) for case in selected),
        "eligible_distractors_on_scope_pages": sum(any(row["qualifies"] and not row["in_scope"] and row["page"] in case["scope"]["pages"] for row in case["rows"]) for case in selected),
        "exclusions": exclusions,
        "selection": "First adequate whole-table candidates in deterministic annotation source order after source-only screening",
    }
    write_text(receipt, json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=STUDY / "count_source_candidates.jsonl")
    parser.add_argument("--pair-manifest", type=Path, default=RESULTS / "verified_pair_cases.jsonl")
    parser.add_argument("--output", type=Path, default=RESULTS / "count_cohort.jsonl")
    parser.add_argument("--receipt", type=Path, default=RESULTS / "count_cohort_receipt.json")
    parser.add_argument("--target", type=int, default=24)
    args = parser.parse_args()
    build(args.pool, args.pair_manifest, args.output, args.receipt, args.target)


if __name__ == "__main__":
    main()
