"""Prepare and verify a new, history-disjoint source cohort for T088."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pymupdf

from src.t079.cohort import PUBTABLES, digest, open_source
from src.t087 import cohort as reference


OUT = reference.ROOT / "research/results/T088"
ARTIFACTS = reference.ART / "T088/cohort"
PDFS = ARTIFACTS / "pdfs"
HISTORY = ARTIFACTS / "history_exclusions.json"
INVENTORY = OUT / "cohort_inventory.jsonl"
PREPARATION = OUT / "cohort_preparation.json"
SEED = "t088-independent-column-sources-20261203-v1"
SPLITS = ("test", "val", "train")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    reference.write_jsonl(temporary, rows)
    temporary.replace(path)


def source_order(path):
    return hashlib.sha256(f"{SEED}|{reference.doc_id(path)}".encode()).digest()


def blocked_history(workers):
    ids, fingerprints, details = reference.previous(workers)
    t087 = reference.OUT
    prior_manifests = [t087 / f"cohort_{suffix}.jsonl" for suffix in ("sources", "input", "reference")]
    prior_ids = set()
    for path in prior_manifests:
        for row in reference.read_jsonl(path):
            prior_ids.add(row["id"])
            for field, identity_group in (("pdf_sha256", "byte"), ("first_page_sha256", "first")):
                if row.get(field):
                    fingerprints[identity_group].add(row[field])
    pdf_paths = sorted(reference.ARCHIVE.glob("PMC*.pdf"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for binary, first_page in pool.map(reference.read_identity, pdf_paths, chunksize=2):
            if binary:
                fingerprints["byte"].add(binary)
            if first_page:
                fingerprints["first"].add(first_page)
    prior_ids.update(path.stem for path in pdf_paths)
    ids.update(prior_ids)
    details.update(previous_t087_ids=len(prior_ids), previous_t087_downloads=len(pdf_paths),
                   complete_prior_ids=len(ids), complete_prior_pdf_hashes=len(fingerprints["byte"]),
                   complete_prior_first_page_hashes=len(fingerprints["first"]),
                   t087_manifest_sha256={str(path): digest(path) for path in prior_manifests})
    return ids, fingerprints, details


def annotate(path):
    proposals = reference.projection(path)
    return bool(proposals), len(proposals)


def prepare(args):
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    ids, fingerprints, details = blocked_history(args.workers)
    write_json(HISTORY, {"ids": sorted(ids), **{key: sorted(values) for key, values in fingerprints.items()}})
    rows, splits = [], {}
    for split in SPLITS:
        source = reference.ANNOTATIONS / split / "tables"
        paths = sorted(source.glob("PMC*_tables.json"), key=source_order)
        eligible = [path for path in paths if reference.doc_id(path) not in ids]
        stats = {"archive_annotations": len(paths), "past_id_exclusions": len(paths) - len(eligible),
                 "scanned_annotations": 0, "projected_pdfs": 0}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, len(eligible), 64):
                batch = eligible[start:start + 64]
                for path, (candidate, tables) in zip(batch, pool.map(annotate, batch, chunksize=4), strict=True):
                    stats["scanned_annotations"] += 1
                    if candidate:
                        stats["projected_pdfs"] += 1
                        rows.append({"id": reference.doc_id(path), "split": split, "annotation_path": str(path),
                                     "annotation_sha256": digest(path), "projected_tables": tables})
                if split == "train" and stats["projected_pdfs"] >= args.train_candidates:
                    break
        splits[split] = stats
        print(f"{split}: {stats}", flush=True)
    write_jsonl(INVENTORY, rows)
    preparation = {"dataset": PUBTABLES, "precedence": SPLITS, "seed": SEED,
                   "annotation_only": True, "originals_opened_or_fetched_for_t088": 0,
                   "historical_exclusion": details, "split_screening": splits,
                   "inventory_sha256": digest(INVENTORY), "history_sha256": digest(HISTORY),
                   "projection_source_sha256": digest(Path(reference.__file__)),
                   "elapsed_seconds": perf_counter() - started}
    write_json(PREPARATION, preparation)
    print(f"Staged {len(rows)} projected source documents. Physical acquisition awaits the development gate.", flush=True)


def source_attempt(record):
    path = Path(record["annotation_path"])
    if digest(path) != record["annotation_sha256"]:
        return record | {"status": "annotation_hash_mismatch"}, None, None
    ident = record["id"]
    pdf_path, original_url = open_source(ident, PDFS)
    record = record | {"original_url": original_url}
    if pdf_path is None:
        return record | {"status": "original_unavailable"}, None, None
    try:
        with pymupdf.open(pdf_path) as pdf:
            for table, proposals in reference.projection(path):
                result = reference.ground_table(pdf, table, proposals)
                if result:
                    pub, gold = result
                    pdf_hash, first_page = reference.pdf_identity(pdf_path)
                    public = {"id": ident, "pdf": str(pdf_path), "pdf_sha256": pdf_hash} | pub
                    private = {"id": ident, "first_page_sha256": first_page, "annotation_path": str(path),
                               "annotation_split": record["split"], "annotation_sha256": record["annotation_sha256"],
                               "source_url": original_url} | gold
                    return record | {"status": "verified", "stratum": gold["stratum"]}, public, private
    except (OSError, RuntimeError, ValueError, IndexError, TypeError) as error:
        return record | {"status": "source_error", "detail": str(error)}, None, None
    return record | {"status": "no_verified_pair"}, None, None


def bind(args):
    started = perf_counter()
    preparation = read_json(PREPARATION)
    for path, key in ((INVENTORY, "inventory_sha256"), (HISTORY, "history_sha256"),
                      (Path(reference.__file__), "projection_source_sha256")):
        if digest(path) != preparation[key]:
            raise ValueError(f"Prepared source fingerprint changed: {path}")
    exclusions = {key: set(values) for key, values in read_json(HISTORY).items()}
    candidates = [row for row in reference.read_jsonl(INVENTORY) if row["id"] not in exclusions["ids"]]
    public, private, source_records = [], [], []
    strata, statuses = Counter(), Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, min(args.max_sources, len(candidates)), args.batch):
            batch = candidates[start:min(start + args.batch, args.max_sources)]
            for attempted, pub, truth in pool.map(source_attempt, batch):
                if pub is not None:
                    if (pub["pdf_sha256"] in exclusions["byte"] or truth["first_page_sha256"] in exclusions["first"]
                            or pub["id"] in exclusions["ids"]):
                        attempted["status"] = "historical_or_current_duplicate"
                    elif strata[truth["stratum"]] < args.per_stratum:
                        exclusions["ids"].add(pub["id"])
                        exclusions["byte"].add(pub["pdf_sha256"])
                        if truth["first_page_sha256"]:
                            exclusions["first"].add(truth["first_page_sha256"])
                        strata[truth["stratum"]] += 1
                        public.append(pub)
                        private.append(truth)
                        attempted["status"] = "admitted"
                    else:
                        attempted["status"] = "stratum_quota_filled"
                statuses[attempted["status"]] += 1
                source_records.append(attempted)
            print(f"Checked {len(source_records)} physical-source attempts; admitted {dict(strata)}.", flush=True)
            if len(public) == 2 * args.per_stratum:
                break
    paths = {"public": OUT / "cohort_input.jsonl", "reference": OUT / "cohort_reference.jsonl",
             "sources": OUT / "cohort_sources.jsonl"}
    for name, data in (("public", public), ("reference", private), ("sources", source_records)):
        write_jsonl(paths[name], data)
    counts = {"missing_header": strata["missing_header"], "repeated_header": strata["repeated_header"]}
    receipt = {"preparation_sha256": digest(PREPARATION), "runner_sha256": digest(Path(__file__)),
               "prior_exclusions": preparation["historical_exclusion"], "max_physical_source_attempts": args.max_sources,
               "target_per_stratum": args.per_stratum, "result": counts, "shortage": {key: args.per_stratum - value for key, value in counts.items()},
               "original_statuses": statuses, "selected_annotation_split": Counter(row["annotation_split"] for row in private),
               "same_row_two_numeric_cells": Counter(row["stratum"] for row in private
                                                      if row["row_numeric_word_count"] == row["row_annotated_numeric_cell_count"] == 2),
               "files_sha256": {str(path): digest(path) for path in paths.values()}, "elapsed_seconds": perf_counter() - started}
    write_json(OUT / "cohort_receipt.json", receipt)
    print(f"Frozen new cohort of {len(public)} originals. Strata {counts}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "bind"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--train-candidates", type=int, default=96)
    parser.add_argument("--max-sources", type=int, default=144)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--per-stratum", type=int, default=12)
    args = parser.parse_args()
    if min(args.workers, args.train_candidates, args.max_sources, args.batch, args.per_stratum) < 1 or args.per_stratum > 12:
        parser.error("use positive limits and at most 12 originals per stratum")
    {"prepare": prepare, "bind": bind}[args.phase](args)


if __name__ == "__main__":
    main()
