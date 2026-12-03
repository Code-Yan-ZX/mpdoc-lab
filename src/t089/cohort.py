"""Freeze all unexposed PubTables-v2 source candidates and partition source-eligible PDFs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
from pathlib import Path
import re
from time import perf_counter
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import pymupdf

from src.t079.cohort import PMC, PUBTABLES, digest, open_source
from src.t087 import cohort as source
from src.t088 import cohort as previous
from src.t088.cohort import annotate, read_json, write_json, write_jsonl


OUT = source.ROOT / "research/results/T089"
ARTIFACTS = source.ART / "T089/cohort"
PDFS = ARTIFACTS / "pdfs"
WITNESSES = ARTIFACTS / "source_witnesses"
HISTORY = ARTIFACTS / "history_exclusions.json"
INVENTORY = OUT / "cohort_inventory.jsonl"
PREPARATION = OUT / "cohort_preparation.json"
SEED = "t089-independent-full-column-sources-20261203-v1"
SPLITS = ("test", "val", "train")


def seeded_order(path):
    return hashlib.sha256(f"{SEED}|{source.doc_id(path)}".encode()).digest()


def historical_exclusions():
    # Reuse the frozen T088 ledger that already reconciles all earlier canonical caches,
    # including every T087 attempt, then add every T088 attempt and fetched original.
    preparation = read_json(previous.PREPARATION)
    if digest(previous.HISTORY) != preparation["history_sha256"]:
        raise ValueError("T088 prior-history fingerprint changed")
    groups = {key: set(values) for key, values in read_json(previous.HISTORY).items()}
    manifests = [previous.OUT / f"cohort_{suffix}.jsonl" for suffix in ("sources", "input", "reference")]
    latest_ids = set()
    for path in manifests:
        for row in source.read_jsonl(path):
            latest_ids.add(row["id"])
            if row.get("pdf_sha256"):
                groups["byte"].add(row["pdf_sha256"])
            if row.get("first_page_sha256"):
                groups["first"].add(row["first_page_sha256"])
    pdfs = sorted(previous.PDFS.glob("PMC*.pdf"))
    for path in pdfs:
        latest_ids.add(path.stem)
        binary, first = source.read_identity(path)
        if binary:
            groups["byte"].add(binary)
        if first:
            groups["first"].add(first)
    groups["ids"].update(latest_ids)
    details = preparation["historical_exclusion"] | {"t088_ids": len(latest_ids), "t088_downloads": len(pdfs),
                   "final_id_exclusions": len(groups["ids"]), "final_pdf_hash_exclusions": len(groups["byte"]),
                   "final_first_page_hash_exclusions": len(groups["first"]),
                   "t088_manifest_sha256": {str(path): digest(path) for path in manifests}}
    return groups, details


def prepare(args):
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    groups, history = historical_exclusions()
    write_json(HISTORY, {key: sorted(values) for key, values in groups.items()})
    stats, candidates = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in SPLITS:
            annotation_dir = source.ANNOTATIONS / split / "tables"
            paths = sorted(annotation_dir.glob("PMC*_tables.json"), key=seeded_order)
            assert paths, f"Official archive split unavailable: {split}"
            unknown_paths = [path for path in paths if source.doc_id(path) not in groups["ids"]]
            rows = [{"id": source.doc_id(path), "split": split, "annotation_path": str(path),
                     "annotation_sha256": digest(path), "projected_tables": tables}
                    for path, (eligible, tables) in zip(unknown_paths, pool.map(annotate, unknown_paths, chunksize=8), strict=True)
                    if eligible]
            candidates.extend(rows)
            stats[split] = {"archive_annotations": len(paths), "previous_id_exclusions": len(paths) - len(unknown_paths),
                            "scanned_annotations": len(unknown_paths), "projected_pdf_candidates": len(rows)}
            print(f"{split}: {stats[split]}", flush=True)
    if len(candidates) != len({row["id"] for row in candidates}):
        raise ValueError("Official annotation splits contain duplicate projected article IDs")
    write_jsonl(INVENTORY, candidates)
    receipt = {"dataset": PUBTABLES, "split_order": SPLITS, "seed": SEED,
               "selection_domain": "all locally archived official Full Documents test, validation, and train annotations with the exact T087 projection predicate",
               "projected_candidate_count": len(candidates), "split_inventory": stats,
               "past_exclusions": history, "history_sha256": digest(HISTORY), "inventory_sha256": digest(INVENTORY),
               "projection_source_sha256": digest(Path(source.__file__)), "runner_sha256": digest(Path(__file__)),
               "t089_originals_opened_or_fetched": 0, "elapsed_seconds": perf_counter() - started}
    write_json(PREPARATION, receipt)
    print(f"Complete annotation inventory: {len(candidates)} source candidates, no T089 originals acquired.", flush=True)


def recover_original(ident, default_url):
    """Look up an official version once when the default PMC PDF URL fails."""
    index = f"{PMC}/?list-type=2&prefix={ident}."
    verification = {"index_url": index, "status": "unavailable"}
    try:
        with urllib.request.urlopen(index, timeout=12) as response:
            result = ET.fromstring(response.read(1024 * 1024))
    except (OSError, TimeoutError, ET.ParseError) as error:
        verification.update(status="archive_index_unavailable", detail=str(error))
        return None, default_url, verification
    archives = []
    for tag in result.findall(".//{*}Key"):
        key = tag.text or ""
        match = re.fullmatch(rf"{ident}\.(\d+)/{ident}\.\1\.pdf", key)
        if match:
            archives.append((int(match[1]), key))
    if not archives:
        verification["status"] = "official_archive_has_no_pdf"
        return None, default_url, verification
    version, key = max(archives)
    url = f"{PMC}/{key}"
    verification.update(selected_version=version, recovery_url=url)
    try:
        with urllib.request.urlopen(url, timeout=12) as response:
            content = response.read()
    except (urllib.error.URLError, TimeoutError) as error:
        verification.update(status="archive_pdf_request_failed", detail=str(error))
        return None, url, verification
    if not content.startswith(b"%PDF-"):
        verification["status"] = "archive_response_not_pdf"
        return None, url, verification
    path = PDFS / f"{ident}.pdf"
    staging = path.with_suffix(".tmp")
    staging.write_bytes(content)
    staging.replace(path)
    verification["status"] = "recovered_official_pdf"
    return path, url, verification


def get_source(record, allow_recovery=False):
    path = Path(record["annotation_path"])
    if digest(path) != record["annotation_sha256"]:
        return {"candidate": record, "status": "annotation_fingerprint_changed"}
    original, url = open_source(record["id"], PDFS)
    outcome = {"candidate": record, "source_url": url}
    if original is None and allow_recovery:
        original, url, verification = recover_original(record["id"], url)
        outcome.update(source_url=url, recovery=verification)
    if original is None:
        return outcome | {"status": "original_unavailable"}
    try:
        public, private = None, None
        with pymupdf.open(original) as pdf:
            for table, proposals in source.projection(path):
                pair = source.ground_table(pdf, table, proposals)
                if pair:
                    public, private = pair
                    break
        if public is None:
            return outcome | {"status": "no_verified_pair"}
        identity, first_page = source.pdf_identity(original)
        public = {"id": record["id"], "pdf": str(original), "pdf_sha256": identity} | public
        private = {"id": record["id"], "first_page_sha256": first_page, "annotation_split": record["split"],
                   "annotation_path": str(path), "annotation_sha256": record["annotation_sha256"], "source_url": url} | private
        return outcome | {"status": "verified", "public": public, "private": private}
    except (OSError, RuntimeError, ValueError, IndexError, TypeError) as error:
        return outcome | {"status": "source_error", "detail": str(error)}


def load_or_acquire(record, allow_recovery):
    receipt = WITNESSES / f"{record['id']}.json"
    if receipt.exists():
        outcome = read_json(receipt)
        if outcome["candidate"] != record:
            raise ValueError(f"Source receipt scope changed for {record['id']}")
        if outcome.get("public") and digest(Path(outcome["public"]["pdf"])) != outcome["public"]["pdf_sha256"]:
            raise ValueError(f"Previously verified PDF changed: {record['id']}")
        if outcome["status"] != "original_unavailable" or not allow_recovery or outcome.get("recovery"):
            return outcome
    outcome = get_source(record, allow_recovery)
    write_json(receipt, outcome)
    return outcome


def expose(root, cohort):
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "public": root / "cohort_input.jsonl",
        "reference": root / "cohort_reference.jsonl",
    }
    for name, index in (("public", 0), ("reference", 1)):
        write_jsonl(paths[name], (entry[index] for entry in cohort))
    return {"pdfs": len(cohort), "by_stratum": Counter(entry[1]["stratum"] for entry in cohort),
            "by_annotation_split": Counter(entry[1]["annotation_split"] for entry in cohort),
            "files_sha256": {str(path): digest(path) for path in paths.values()}}


def bind(args):
    started = perf_counter()
    preparation = read_json(PREPARATION)
    for path, key in ((INVENTORY, "inventory_sha256"), (HISTORY, "history_sha256"),
                      (Path(source.__file__), "projection_source_sha256")):
        if digest(path) != preparation[key]:
            raise ValueError(f"Frozen source inputs changed: {path}")
    WITNESSES.mkdir(parents=True, exist_ok=True)
    groups = {key: set(values) for key, values in read_json(HISTORY).items()}
    candidates = list(source.read_jsonl(INVENTORY))
    frozen_paths = [OUT / name for name in ("cohort_input.jsonl", "cohort_reference.jsonl")]
    frozen = None
    if args.full and all(path.is_file() for path in frozen_paths):
        frozen = list(zip(*(source.read_jsonl(path) for path in frozen_paths), strict=True))
    frozen_ids = {entry[0]["id"] for entry in frozen or ()}
    if args.limit is not None:
        selected = candidates[:args.limit]
    else:
        selected = candidates
    confirmation, remainder, journal = [], [], []
    diagnostics, quotas, recoveries = Counter(), Counter(), Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(selected), args.batch):
            for outcome in pool.map(load_or_acquire, selected[start:start + args.batch], repeat(args.full)):
                record = outcome["candidate"] | {"status": outcome["status"], "source_url": outcome.get("source_url")}
                if outcome.get("recovery"):
                    record["recovery"] = outcome["recovery"]
                    recoveries[record["recovery"]["status"]] += 1
                if outcome["status"] == "verified":
                    pub, gold = outcome["public"], outcome["private"]
                    if (pub["id"] in groups["ids"] or pub["pdf_sha256"] in groups["byte"]
                            or gold["first_page_sha256"] in groups["first"]):
                        record["status"] = "historical_or_current_duplicate"
                    else:
                        groups["ids"].add(pub["id"])
                        groups["byte"].add(pub["pdf_sha256"])
                        if gold["first_page_sha256"]:
                            groups["first"].add(gold["first_page_sha256"])
                        stratum = gold["stratum"]
                        record["stratum"] = stratum
                        chosen = pub["id"] in frozen_ids if frozen is not None else quotas[stratum] < args.per_stratum
                        if chosen:
                            record["status"] = "confirmation"
                            quotas[stratum] += 1
                            confirmation.append((pub, gold))
                        else:
                            record["status"] = "remainder"
                            remainder.append((pub, gold))
                diagnostics[record["status"]] += 1
                journal.append(record)
            print(f"Checked {len(journal)}/{len(candidates)}; confirmation {dict(quotas)}; {len(remainder)} remainder.", flush=True)
            if not args.full and len(confirmation) == 2 * args.per_stratum:
                break
    source_records = OUT / "cohort_sources.jsonl"
    write_jsonl(source_records, journal)
    if frozen is None:
        confirmation_receipt = expose(OUT, confirmation)
    else:
        if confirmation != frozen:
            raise ValueError("Full source verification would change previously frozen confirmation data")
        confirmation_receipt = {"pdfs": len(confirmation), "by_stratum": quotas,
                                "by_annotation_split": Counter(row[1]["annotation_split"] for row in confirmation),
                                "files_sha256": {str(path): digest(path) for path in frozen_paths}}
    receipt = {"projected_candidates": len(candidates), "attempted_originals": len(journal), "attempt_statuses": diagnostics,
               "all_projected_candidates_attempted": len(journal) == len(candidates),
               "partition_rule": "retain the frozen confirmation membership when present; otherwise take the first unique eligible PDFs per stratum up to its quota; place all other eligible identities into remainder",
               "confirmation": confirmation_receipt, "unexposed_remainder_count": len(remainder) if not args.full else 0,
               "source_recovery_statuses": recoveries,
               "source_attempts_sha256": digest(source_records), "inventory_sha256": digest(INVENTORY),
               "runner_sha256": digest(Path(__file__)), "elapsed_seconds": perf_counter() - started}
    if args.full:
        receipt["remainder"] = expose(OUT / "cohort_remainder", remainder)
        if len({row[0]["id"] for row in confirmation + remainder}) != len(confirmation) + len(remainder):
            raise ValueError("Cohort partitions overlap")
    write_json(OUT / "cohort_receipt.json", receipt)
    print(f"Frozen {len(confirmation)} confirmation and {len(remainder) if args.full else 0} remainder PDFs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "bind"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--per-stratum", type=int, default=12)
    parser.add_argument("--limit", type=int, help="Bound source attempts to the given frozen source prefix")
    parser.add_argument("--full", action="store_true", help="Include a separate remainder instead of stopping after confirmation")
    args = parser.parse_args()
    if min(args.workers, args.batch, args.per_stratum) < 1 or args.per_stratum > 12 or (args.limit is not None and args.limit < 1):
        parser.error("use positive limits and at most 12 confirmation PDFs per stratum")
    {"prepare": prepare, "bind": bind}[args.phase](args)


if __name__ == "__main__":
    main()
