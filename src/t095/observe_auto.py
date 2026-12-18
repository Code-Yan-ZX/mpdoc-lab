"""Generate T090-style observations around the automatic row from the T087 front end."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import pymupdf
import torch

from src.t087 import binding, evidence
from src.t088 import study as header_study
from src.t089 import anchor, study
from src.t090 import assessment, transfer_oracles
from src.t091 import common

EVIDENCE = Path("/DataDisk2/yzx/doct/artifacts/T095/evidence_auto")
OUT = Path("research/results/T095/auto_observations")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--limit", type=int, default=None)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = common.keyed(common.read_rows(EVIDENCE / "evidence.jsonl"))
    refs = common.keyed(row for path in (
        Path("research/results/T093_fresh/cohort_reference.jsonl"),
        Path("research/results/T094_val/cohort_reference.jsonl")) for row in common.read_rows(path))
    ids = list(cases)[:args.limit] if args.limit else list(cases)
    torch.set_num_threads(4)
    span_reader = assessment.interleaved_module()
    started = perf_counter()
    detector = evidence.load_model(evidence.DETECT, evidence.WEIGHTS_SHA256)
    structure = evidence.load_model(evidence.STRUCTURE)
    rows = []
    with torch.inference_mode():
        for index, ident in enumerate(ids, 1):
            case = cases[ident]
            row = case.get("row")
            if not row or not case.get("target_part"):
                rows.append({"id": ident, "source_partition": "fresh_auto", "case": case, "views": [],
                             "stratum": refs[ident]["stratum"], "status": "no_auto_row"})
                continue
            with pymupdf.open(case["pdf"]) as document:
                page = row["page"]
                pages = list(range(max(1, page - 2), min(len(document), page + 1) + 1))
                number = case["table"].split()[-1].casefold()
                slots, diagnostics = evidence.boxes_for_case({"pdf": case["pdf"], "pages": pages}, *detector)
                lines = {position: evidence.page_lines(document[position - 1]) for position in pages}
                for slot in slots:
                    caption, basis = evidence.table_id(slot, document[slot["page"] - 1], lines[slot["page"]], number)
                    slot.update(caption_number=caption, table_match=caption == number, relation_basis=basis)
                fixed = case | {"common": case.get("common", {}) | {"detected_slots": slots}}
                frame, basis = anchor._frame(anchor._all_slots(fixed), document[page - 1], page,
                                             row["label_box"], row["bbox"])
                contextual, _ = study.HeaderPolicy(structure).reseed(fixed, document, (frame, row, basis))
                result = header_study.predict(contextual, ("baseline", study.HEADER_ARM))
                views = binding._header_views(contextual) + result["supplemental"][study.HEADER_ARM]["views"]
                expanded, _ = assessment.observed_spans(contextual, views, document, span_reader)
            rows.append({"id": ident, "source_partition": "fresh_auto", "case": contextual,
                         "row": row, "views": views + expanded, "stratum": refs[ident]["stratum"],
                         "status": "ready", "pages": pages})
            print(index, ident, len(views + expanded), flush=True)
    common.write_rows(args.out / "observations.jsonl", rows)
    refs_all = [refs[row["id"]] for row in rows]
    common.write_rows(args.out / "cohort_reference.jsonl", refs_all)
    public = [{key: cases[row["id"]][key] for key in ("id", "pdf", "pdf_sha256", "table", "row_label", "roles")}
              for row in rows]
    common.write_rows(args.out / "cohort_input.jsonl", public)
    common.write_json(args.out / "observation_receipt.json", {
        "n": len(rows), "ready": sum(row["status"] == "ready" for row in rows),
        "seconds": round(perf_counter() - started, 2),
        "observation_sha256": binding.digest(args.out / "observations.jsonl"),
    })
    print("done", len(rows), Counter(row["status"] for row in rows), flush=True)


if __name__ == "__main__":
    main()