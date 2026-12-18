"""Inventory, verify and freeze T082 whole-table count documents by source order."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path

import pymupdf

from src.t079.cohort import Table
from src.t080.cohort import ANNOTATIONS, collect, pdf_identity, whole_proposals
from src.t081.count_sources import check_count
from src.t081.pair_candidates import ART, ROOT, digest, prior_pmcids
from src.t081.verify_sources import STUDY as T081, read_jsonl, write_text


OUT = ROOT / "research/results/T082"
STUDY = ART / "T082"
SPLIT_ORDER = ("test", "val", "train")
PROPOSAL_ORDER = ("shared_header", "categorical")
SEED = "t082-whole-table-source-v1"
T081_FORMAL = ("verified_pair_cases.jsonl", "count_cohort.jsonl", "count_anchor_holdout.jsonl")
T081_CACHES = ("pair_source_pdfs", "count_source_pdfs", "count_anchor_source_pdfs")
T080_CACHES = ("source_pdfs", "source_pdfs_categorical")


def source_id(path):
    return path.name.partition("_")[0]


def source_order():
    return [path for split in SPLIT_ORDER for path in sorted((ANNOTATIONS / split / "tables").glob("PMC*_tables.json"),
            key=lambda item: hashlib.sha256(f"{SEED}|{item.name}".encode()).digest())]


def own_history(workers):
    ids = prior_pmcids()
    old_history = ANNOTATIONS.parent.parent / "historical_pdf_index.jsonl"
    rows = read_jsonl(old_history)
    prior = {"byte": {row["sha256"] for row in rows},
             "first": {row["firstpage_sha256"] for row in rows if row.get("firstpage_sha256")}}
    t081_results = OUT.parent / "T081"
    manifests = [OUT.parent / run / "cohort.jsonl" for run in ("T079", "T080")]
    manifests.extend(t081_results / basename for basename in T081_FORMAL)
    for path in manifests:
        for row in read_jsonl(path):
            ids.add(row["id"])
            prior["byte"].add(row["pdf_sha256"])
            if row.get("first_page_sha256"):
                prior["first"].add(row["first_page_sha256"])
    v2 = ANNOTATIONS.parent / "pdfs"
    cache = [v2, *(ART / "T080" / name for name in T080_CACHES), *(T081 / name for name in T081_CACHES)]
    paths = [path for folder in cache for path in folder.glob("PMC*.pdf")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path, (identity, first) in zip(paths, pool.map(pdf_identity, paths, chunksize=2)):
            ids.add(path.stem)
            prior["byte"].add(identity)
            if first:
                prior["first"].add(first)
    source_info = {"history_rows": len(rows), "cached_pdf_paths": len(paths), "prior_manifests": [str(p) for p in manifests],
                   "prior_manifest_sha256": {str(p): digest(p) for p in manifests}, "known_pmcids": len(ids),
                   "unique_byte_sha256": len(prior["byte"]), "unique_normalized_first_page_sha256": len(prior["first"])}
    return ids, prior, source_info


def preflight(path):
    try:
        raw = path.read_bytes()
        tables = [table for item in json.loads(raw) if (table := Table.read(item))]
        modes = [mode for mode in PROPOSAL_ORDER if next(whole_proposals(tables, mode), None) is not None]
        return {"id": source_id(path), "annotation_split": path.parent.parent.name,
                "annotation_source": str(path), "annotation_sha256": hashlib.sha256(raw).hexdigest(),
                "candidate_recipes": modes, "inventory_status": "projected" if modes else "not_projected"}
    except (OSError, ValueError, IndexError, TypeError, KeyError) as error:
        return {"id": source_id(path), "annotation_source": str(path), "annotation_split": path.parent.parent.name,
                "candidate_recipes": [], "inventory_status": "annotation_unreadable", "detail": str(error)}


def verify_projected(preview, pdf_dir):
    path = Path(preview["annotation_source"])
    if digest(path) != preview["annotation_sha256"]:
        return None, "annotation_fingerprint_changed"
    failures = []
    for mode in preview["candidate_recipes"]:
        try:
            candidate = collect(path, pdf_dir, "table", mode)
            if candidate is not None:
                checked = check_count(candidate)
                checked["source_recipe"] = mode
                checked["source_order"] = preview["source_order"]
                checked["source_provenance_status"] = "original_pdf_verified"
                return checked, "original_pdf_verified"
        except (IndexError, OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
            failures.append(f"{mode}:{error}")
    original = pdf_dir / f"{preview['id']}.pdf"
    outcome = "native_table_or_row_verification_failed" if original.is_file() else "original_pdf_unavailable"
    if failures:
        outcome += ":" + " | ".join(failures)
    return None, outcome


def as_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def mark_history(case, allowed):
    if case["pdf_sha256"] in allowed["byte"] or case["first_page_sha256"] in allowed["first"]:
        return False
    allowed["byte"].add(case["pdf_sha256"])
    if case["first_page_sha256"]:
        allowed["first"].add(case["first_page_sha256"])
    return True


def scan(args):
    paths = source_order()
    ids, identities, history = own_history(min(args.workers, 12))
    unknown = [(i, path) for i, path in enumerate(paths, 1) if source_id(path) not in ids]
    count_prior_ids = len(paths) - len(unknown)
    Study_pdfs = STUDY / "source_pdfs"
    STUDY.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    universe = OUT / "full_source_inventory.jsonl"
    journal = OUT / "validation_source_attempts.jsonl"
    smoke, standard = [], []
    counters = Counter()
    projected = Counter()
    projected_by_recipe = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, universe.open("w") as inventory, journal.open("w") as attempts:
        for start in range(0, len(unknown), args.batch):
            batch = unknown[start:start + args.batch]
            proposals = []
            for (index, source), preview in zip(batch, pool.map(preflight, (row[1] for row in batch))):
                preview["source_order"] = index
                counters[(preview["annotation_split"], preview["inventory_status"])] += 1
                if preview["candidate_recipes"]:
                    projected[preview["annotation_split"]] += 1
                    projected_by_recipe["+".join(preview["candidate_recipes"])] += 1
                    proposals.append(preview)
                inventory.write(as_lines([preview]))
            inventory.flush()
            if args.mode == "validation" and len(standard) < args.validation:
                result = pool.map(verify_projected, proposals, repeat(Study_pdfs))
                for preview, (case, status) in zip(proposals, result):
                    if len(standard) == args.validation:
                        break
                    if case and not mark_history(case, identities):
                        case, status = None, "known_or_duplicate_pdf_fingerprint"
                    attempts.write(as_lines([preview | {"source_provenance_status": status}]))
                    attempts.flush()
                    if not case:
                        continue
                    if len(smoke) < args.smoke:
                        smoke.append(case)
                        if len(smoke) == args.smoke:
                            write_text(OUT / "count_smoke.jsonl", as_lines(smoke))
                            print(f"Smoke frozen {len(smoke)} sources", flush=True)
                    else:
                        standard.append(case)
                    print(f"seen={start + len(batch)}, id={case['id']}, smoke={len(smoke)}, validation={len(standard)}", flush=True)
                    if len(standard) == args.validation:
                        write_text(OUT / "count_validation.jsonl", as_lines(standard))
                        write_text(OUT / "count_validation_receipt.json", json.dumps({
                            "validation_sources": len(standard), "smoke_sources": len(smoke), "source_order_seed": SEED,
                            "first_eligible_rule": "First two source-verified eligible papers reserved for disjoint smoke, followed by first forty for validation",
                            "history": history, "validation_official_annotation_splits": Counter(row["annotation_split"] for row in standard),
                            "validation_recipes": Counter(row["source_recipe"] for row in standard),
                            "validation_source_sha256": digest(OUT / "count_validation.jsonl"),
                            "smoke_source_sha256": digest(OUT / "count_smoke.jsonl"),
                            "source_attempts_sha256": digest(journal),
                        }, indent=2, sort_keys=True) + "\n")
                        print("Validation frozen; continuing annotation-only full inventory", flush=True)
            if args.inventory_limit and start + len(batch) >= args.inventory_limit:
                break
    receipt = {"universe_paths": len(paths), "prior_pmcid_exclusions": count_prior_ids,
               "annotation_screen_rows": sum(counters.values()), "history": history, "source_order_seed": SEED,
               "projection_by_official_split": projected, "projection_by_recipe": projected_by_recipe,
               "status_counts": {f"{split}:{status}": n for (split, status), n in sorted(counters.items())},
               "full_cohort_readiness": "candidate_metadata_inventory_only; original PDF and native row checks pending for remaining projected sources",
               "full_source_inventory_sha256": digest(universe)}
    write_text(OUT / "full_source_inventory_receipt.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validation", "inventory"), default="validation")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=120)
    parser.add_argument("--smoke", type=int, default=2)
    parser.add_argument("--validation", type=int, default=40)
    parser.add_argument("--inventory-limit", type=int, default=0)
    args = parser.parse_args()
    scan(args)


if __name__ == "__main__":
    main()
