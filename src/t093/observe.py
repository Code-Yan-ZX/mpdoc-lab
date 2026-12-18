"""Generate T090-style evidence observations for the fresh T093 cohort, conditional on the reference row."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import pymupdf
import torch

from src.t080.cohort import pdf_identity
from src.t087 import binding, evidence
from src.t088 import study as header_study
from src.t089 import anchor, study
from src.t090 import assessment, transfer_oracles
from src.t091 import common

OUT = Path("research/results/T093_fresh")


def reference_window(document, case, row, span_reader, detector, structure):
    page = row["page"]
    pages = list(range(max(1, page - 2), min(len(document), page + 1) + 1))
    number = case["table"].split()[-1].casefold()
    slots, diagnostics = evidence.boxes_for_case({"pdf": case["pdf"], "pages": pages}, *detector)
    lines = {position: evidence.page_lines(document[position - 1]) for position in pages}
    for slot in slots:
        caption, basis = evidence.table_id(slot, document[slot["page"] - 1], lines[slot["page"]], number)
        slot.update(caption_number=caption, table_match=caption == number, relation_basis=basis)
    fixed = case | {"common": case.get("common", {}) | {"detected_slots": slots}}
    frame, basis = anchor._frame(anchor._all_slots(fixed), document[page - 1], page, row["label_box"], row["bbox"])
    contextual, _ = study.HeaderPolicy(structure).reseed(fixed, document, (frame, row, basis))
    result = header_study.predict(contextual, ("baseline", study.HEADER_ARM))
    views = binding._header_views(contextual) + result["supplemental"][study.HEADER_ARM]["views"]
    expanded, _ = assessment.observed_spans(contextual, views, document, span_reader)
    return contextual, row, views + expanded, pages, {"detections": slots, "pages": diagnostics}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--limit", type=int, default=None)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    public = common.read_rows(args.out / "cohort_input.jsonl")
    references = common.keyed(common.read_rows(args.out / "cohort_reference.jsonl"))
    if args.limit:
        public = public[:args.limit]
    torch.set_num_threads(4)
    span_reader = assessment.interleaved_module()
    started = perf_counter()
    detector = evidence.load_model(evidence.DETECT, evidence.WEIGHTS_SHA256)
    structure = evidence.load_model(evidence.STRUCTURE)
    rows = []
    with torch.inference_mode():
        for index, case in enumerate(public, 1):
            reference = references[case["id"]]
            with pymupdf.open(case["pdf"]) as document:
                row = transfer_oracles.true_row(document, reference)
                contextual, row, views, pages, diagnostics = reference_window(
                    document, case, row, span_reader, detector, structure)
            rows.append({
                "id": case["id"], "source_partition": "fresh", "case": contextual,
                "row": row, "views": views, "pages": pages,
                "diagnostics": {key: (value if key == "pages" else len(value)) for key, value in diagnostics.items()},
                "stratum": reference["stratum"],
            })
            print(index, case["id"], len(views), flush=True)
    common.write_rows(args.out / "observations.jsonl", rows)
    common.write_json(args.out / "observation_receipt.json", {
        "n": len(rows), "seconds": round(perf_counter() - started, 2),
        "strata": dict(Counter(row["stratum"] for row in rows)),
        "observation_sha256": binding.digest(args.out / "observations.jsonl"),
        "detector_weights_sha256": evidence.WEIGHTS_SHA256,
        "structure_weights_sha256": evidence.sha(evidence.STRUCTURE / "model.safetensors"),
        "source_sha256": binding.digest(Path(__file__)),
    })
    print("done", len(rows), round(perf_counter() - started, 1), "s", flush=True)


if __name__ == "__main__":
    main()