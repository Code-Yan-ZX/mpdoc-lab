"""Build a fresh binding cohort from the PubTables-v2 test split used by T083."""

import argparse
from collections import Counter
import json
from pathlib import Path

import pymupdf

from src.t080.cohort import pdf_identity
from src.t087 import cohort as source
from src.t091 import common

T083 = Path("/DataDisk2/yzx/doct/artifacts/T083/scope_full_reference.jsonl")
OUT = Path("research/results/T093")


def build(limit=None):
    references = common.read_rows(T083)
    public, private, audit = [], [], []
    for record in references:
        annotation = Path("/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents/test/tables") / f"{record['id']}_tables.json"
        pdf_path = Path(record["pdf"])
        if not annotation.exists() or not pdf_path.exists():
            audit.append({"id": record["id"], "status": "missing_source"})
            continue
        try:
            projected = source.projection(annotation)
        except Exception as error:
            audit.append({"id": record["id"], "status": "projection_error", "detail": str(error)})
            continue
        if not projected:
            audit.append({"id": record["id"], "status": "no_projected_table"})
            continue
        admitted = None
        with pymupdf.open(pdf_path) as pdf:
            for table, proposals in projected:
                pair = source.ground_table(pdf, table, proposals)
                if pair:
                    admitted = pair
                    break
        if admitted is None:
            audit.append({"id": record["id"], "status": "no_verified_pair",
                          "tables": [table.name for table, _ in projected]})
            continue
        public_case, gold = admitted
        pdf_hash, first_page = pdf_identity(pdf_path)
        public.append({"id": record["id"], "pdf": str(pdf_path), "pdf_sha256": pdf_hash} | public_case)
        private.append({"id": record["id"], "first_page_sha256": first_page,
                        "annotation_split": "test", "annotation_path": str(annotation),
                        "annotation_sha256": source.digest(annotation),
                        "source_url": record.get("publisher_archive", "")} | gold)
        audit.append({"id": record["id"], "status": "admitted", "stratum": gold["stratum"],
                      "table": public_case["table"], "roles": public_case["roles"]})
        if limit is not None and len(public) >= limit:
            break
    return public, private, audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--limit", type=int, default=None)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    public, private, audit = build(args.limit)
    common.write_rows(args.out / "cohort_input.jsonl", public)
    common.write_rows(args.out / "cohort_reference.jsonl", private)
    common.write_json(args.out / "cohort_audit.json", {
        "source": str(T083), "n": len(public),
        "strata": dict(Counter(row["stratum"] for row in private)),
        "status": dict(Counter(row["status"] for row in audit)),
        "audit": audit,
        "note": "PubTables-v2 test-split PDFs previously used only for T083 counting; binding annotations newly projected with the frozen T087 predicate.",
    })
    print({"n": len(public), "strata": dict(Counter(row["stratum"] for row in private))})


if __name__ == "__main__":
    main()