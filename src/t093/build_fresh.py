"""Build a fresh binding cohort from PubTables-v2 test-split PDFs not used by T083/T089/T090/T092."""

import argparse
from collections import Counter
import json
from pathlib import Path

import pymupdf

from src.t080.cohort import pdf_identity
from src.t087 import cohort as source
from src.t091 import common

ANNOTATIONS = Path("/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents/test/tables")
PDFS = Path("/DataDisk2/yzx/doct/artifacts/T093/pdfs")
SPLIT_ROOT = Path("/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents")
T083 = Path("/DataDisk2/yzx/doct/artifacts/T083/scope_full_reference.jsonl")
OUT = Path("research/results/T093_fresh")


def excluded_ids():
    ids = set()
    if T083.exists():
        ids |= {row["id"] for row in common.read_rows(T083)}
    for path in (
        Path("research/results/T089/cohort_input.jsonl"),
        Path("research/results/T089/cohort_remainder/cohort_input.jsonl"),
        Path("research/results/T090/upstream_budget_validation/cohort_input.jsonl"),
        Path("research/results/T090/transfer_missing/cohort_input.jsonl"),
        Path("research/results/T093_fresh/cohort_input.jsonl"),
        Path("research/results/T093/cohort_input.jsonl"),
    ):
        if path.exists():
            ids |= {row["id"] for row in common.read_rows(path)}
    return ids


def build(limit=None, split="test", pdfs=PDFS, annotations=ANNOTATIONS):
    excluded = excluded_ids()
    public, reference, audit = [], [], []
    for annotation in sorted(annotations.glob("*_tables.json")):
        ident = annotation.stem.replace("_tables", "")
        if ident in excluded:
            continue
        pdf_path = pdfs / f"{ident}.pdf"
        if not pdf_path.exists():
            continue
        try:
            projected = source.projection(annotation)
        except Exception as error:
            audit.append({"id": ident, "status": "projection_error", "detail": str(error)})
            continue
        if not projected:
            audit.append({"id": ident, "status": "no_projected_table"})
            continue
        admitted = None
        with pymupdf.open(pdf_path) as pdf:
            for table, proposals in projected:
                pair = source.ground_table(pdf, table, proposals)
                if pair:
                    admitted = pair
                    break
        if admitted is None:
            audit.append({"id": ident, "status": "no_verified_pair",
                          "tables": [table.name for table, _ in projected]})
            continue
        public_case, gold = admitted
        binary, first_page = pdf_identity(pdf_path)
        public.append({"id": ident, "pdf": str(pdf_path), "pdf_sha256": binary} | public_case)
        reference.append({"id": ident, "first_page_sha256": first_page, "annotation_split": split,
                          "annotation_path": str(annotation), "annotation_sha256": source.digest(annotation),
                          "source_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{ident}/"} | gold)
        audit.append({"id": ident, "status": "admitted", "stratum": gold["stratum"],
                      "table": public_case["table"], "roles": public_case["roles"]})
        if limit is not None and len(public) >= limit:
            break
    return public, reference, audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--limit", type=int, default=None)
    cli.add_argument("--split", default="test")
    cli.add_argument("--pdfs", type=Path, default=PDFS)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    annotations = SPLIT_ROOT / args.split / "tables"
    public, reference, audit = build(args.limit, args.split, args.pdfs, annotations)
    common.write_rows(args.out / "cohort_input.jsonl", public)
    common.write_rows(args.out / "cohort_reference.jsonl", reference)
    common.write_json(args.out / "cohort_audit.json", {
        "n": len(public), "strata": dict(Counter(row["stratum"] for row in reference)),
        "status": dict(Counter(row["status"] for row in audit)), "audit": audit,
        "excluded_ids": len(excluded_ids()),
        "note": "PubTables-v2 test-split binding cohort; PDFs downloaded from PMC OA; annotations from the official PubTables-v2 Full Documents test tables archive. No T083/T089/T090/T092 document IDs admitted.",
    })
    print({"n": len(public), "strata": dict(Counter(row["stratum"] for row in reference)),
           "status": dict(Counter(row["status"] for row in audit))})


if __name__ == "__main__":
    main()