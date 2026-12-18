"""Run official POTATR v1.1-Pub on the shared page window and score physical sources."""

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from PIL import Image
import pymupdf

from src.t081.pair_rules import page_lines
from src.t087 import binding, evidence
from src.t090 import pymupdf_baseline, transfer_missing


VENDOR_REVISION = "fdb8f57c5124ff27ad7c12bcb976b48a615f1131"
WEIGHTS_REVISION = "4f853618bb4393a191ac1cd45ae86e2774b37c3a"
WEIGHTS_SHA = "f0716f677b15122a37a82c527eec6e5c9866cc9ca55f6e7bdc3d5a456406a10d"
CONFIG_SHA = "e1d23c30f6fd6c7c117448d60e8b744033d77623ff9564b3a2001c11f973cbfa"
DPI = 100
CASE_KEYS = ("id", "row", "target_part")


def visual_tables(page, infer, number, target):
    words = page.get_text("words")
    pixels = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
    image = Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples)
    scale = DPI / 72
    to_image = page.rotation_matrix * pymupdf.Matrix(scale, scale)
    to_pdf = ~to_image
    tokens = [
        {"bbox": list(pymupdf.Rect(word[:4]) * to_image), "text": word[4],
         "block_num": word[5], "line_num": word[6], "span_num": word[7]}
        for word in words
    ]
    parsed, timing = infer(image, tokens)
    records = []
    lines = page_lines(page)
    for index, table in enumerate(parsed):
        page_number = page.number + 1
        prefix = f"P{page_number:03d}T{index + 1:02d}"
        part_box = list(pymupdf.Rect(table["bbox"]) * to_pdf)
        slot = {"id": prefix, "index": index, "bbox": part_box}
        visible_number, reason = evidence.table_id(slot, page, lines, number)
        if visible_number is not None and visible_number != number:
            continue
        grid = defaultdict(list)
        headers = set()
        for cell_index, cell in enumerate(table["cells"]):
            grid_box = list(pymupdf.Rect(cell["bbox"]) * to_pdf)
            item = pymupdf_baseline.cell_words(words, grid_box, f"{prefix}C{cell_index:04d}")
            if item is None:
                continue
            row_index = min(cell["row_nums"])
            grid[row_index].append(item)
            if cell["header"]:
                headers.add(row_index)
        upper, data = [], []
        for row_index, cells in sorted(grid.items()):
            row_box = pymupdf_baseline.enclosing([cell["box"] for cell in cells])
            row = {"bbox": row_box, "cells": cells}
            data.append(row)
            overlaps_target = page_number == target["page"] and (
                pymupdf.Rect(row_box) & pymupdf.Rect(target["bbox"])
            ).get_area() > 0
            if (row_index in headers or row_index < 3) and not overlaps_target:
                upper.append(row)
        records.append({"id": prefix, "page": page_number, "part_bbox": part_box,
                        "caption_number": visible_number, "table_match": visible_number == number,
                        "relation_basis": reason, "rows": upper, "data": data})
    parse = {"page": page.number + 1, "pdf_to_image": list(to_image), "tables": parsed}
    return records, {"pages": 1, "words": len(words), "tables": len(parsed), **timing}, parse


def predict_document(observation, infer):
    case, pages = observation["case"], observation["pages"]
    target = case["row"]
    records, cost, raw = [], Counter(), []
    candidate, views = case, []
    if target:
        with pymupdf.open(case["pdf"]) as document:
            anchor = target["page"]
            expected = list(range(max(1, anchor - 2), min(len(document), anchor + 1) + 1))
            if pages != expected:
                raise ValueError(f"POTATR received a different page window for {case['id']}")
            if binding.digest(Path(case["pdf"])) != case["pdf_sha256"]:
                raise ValueError(f"PDF changed for {case['id']}")
            number = case["table"].split()[-1].casefold()
            for page in pages:
                tables, resources, parsed = visual_tables(document[page - 1], infer, number, target)
                records.extend(tables)
                cost.update(resources)
                raw.append(parsed)
        placed = pymupdf_baseline.place(case, records)
        if placed is not None:
            candidate = placed
            cut = candidate["row"]["bbox"][1]
            for item in records:
                if item["page"] < anchor:
                    views.append(item)
                if item["page"] == anchor:
                    views.append(item | {"rows": [row for row in item["rows"] if row["bbox"][3] <= cut + .25]})
    elif pages:
        raise ValueError(f"Unexpected window without an automatic anchor for {case['id']}")
    decision = binding.select(candidate, header_views=views)
    return {"id": case["id"], "pages": pages, "case": {key: candidate[key] for key in CASE_KEYS},
            "decision": decision, "cost": dict(cost), "raw_page_parses": raw,
            "parsed_row_found": bool(views)}


def predict(observations, output, vendor, weights, threads):
    import torch
    from potatr import inference

    installed_vendor = Path(inference.__file__).resolve().parents[2]
    if installed_vendor != vendor.resolve():
        raise ValueError("Place the requested POTATR vendor checkout's src directory on PYTHONPATH")
    revision = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    config = vendor / "configs/model/potatr_v1.json"
    if revision != VENDOR_REVISION or binding.digest(weights) != WEIGHTS_SHA or binding.digest(config) != CONFIG_SHA:
        raise ValueError("POTATR vendor, weights, or config differs from the frozen comparison")
    if subprocess.check_output(["git", "-C", str(vendor), "diff", "HEAD", "--", "src/potatr"], text=True):
        raise ValueError("POTATR vendor source must match the pinned revision")
    records = binding.read_rows(observations)
    binding.keyed(records)
    if not records:
        raise ValueError("No documents in matched observations")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "predictions.jsonl"
    wall_start = perf_counter()
    torch.set_num_threads(threads)
    model, args = inference.load_model([str(config)], str(weights), "cpu")

    def infer(image, words):
        return inference.run_on_page(model, args, image, words)

    with destination.open("x", encoding="utf-8") as stream:
        for index, observation in enumerate(records, 1):
            result = predict_document(observation, infer)
            evidence.append(stream, result)
            print(f"{index}/{len(records)} {result['id']} ({len(result['pages'])} pages)", flush=True)
    binding.write_json(output / "freeze.json", {
        "sources": {str(p): binding.digest(p) for p in (
            observations, Path(__file__), Path(pymupdf_baseline.__file__), Path(binding.__file__),
            Path(transfer_missing.__file__), config, weights,
        )},
        "vendor_revision": revision, "weights_revision": WEIGHTS_REVISION,
        "parameters": sum(p.numel() for p in model.parameters()), "device": "cpu",
        "threads": threads, "torch": torch.__version__, "python": sys.version, "dpi": DPI,
        "dependencies": {name: version(name) for name in (
            "torchvision", "numpy", "scipy", "pillow", "safetensors", "grits-metric",
            "pycocotools", "rapidfuzz", "apted", "pylcs", "lxml",
        )},
        "pymupdf": pymupdf.__version__, "predictions_sha256": binding.digest(destination),
        "seconds": perf_counter() - wall_start,
        "adapter": "official POTATR page inference, native word unions inside parsed cell boxes, "
                   "shared row anchor and geometric binder",
    })


def score(reference, output):
    source = output / "predictions.jsonl"
    freeze = json.loads((output / "freeze.json").read_text(encoding="utf-8"))
    if freeze["predictions_sha256"] != binding.digest(source):
        raise ValueError("Changed POTATR predictions")
    predictions = binding.keyed(binding.read_rows(source))
    truth = binding.keyed(binding.read_rows(reference))
    if predictions.keys() != truth.keys():
        raise ValueError("POTATR and matched reference denominators differ")
    scores = []
    for key, prediction in predictions.items():
        reference_row = truth[key]
        scores.append({"id": key, "stratum": reference_row["stratum"], "pages": prediction["pages"],
                       "parsed_row_found": prediction["parsed_row_found"],
                       **transfer_missing.score_arm(prediction, reference_row)})
    summary = {}
    for group in ("all", *sorted({row["stratum"] for row in scores})):
        rows = [row for row in scores if group in ("all", row["stratum"])]
        cost = Counter()
        for row in rows:
            cost.update(row["cost"])
        summary[group] = {
            "n": len(rows), "parsed_row_found": sum(row["parsed_row_found"] for row in rows),
            "both_values": sum(row["both_values"] for row in rows),
            "four_boxes": sum(row["four_boxes"] for row in rows),
            "both_value_sources": sum(row["both_values_and_sources"] for row in rows),
            "both_heading_sources": sum(row["both_header_boxes"] for row in rows),
            "strict": sum(row["strict_pair"] for row in rows), "cost": cost,
        }
    binding.write_rows(output / "scores.jsonl", scores)
    binding.write_json(output / "summary.json", {"groups": summary, "reference_sha256": binding.digest(reference)})
    print(json.dumps(summary, ensure_ascii=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("predict")
    fit.add_argument("observations", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--vendor", type=Path, required=True)
    fit.add_argument("--weights", type=Path, required=True)
    fit.add_argument("--threads", type=int, default=4)
    grade = commands.add_parser("score")
    grade.add_argument("reference", type=Path)
    grade.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.command == "predict":
        predict(args.observations, args.output, args.vendor, args.weights, args.threads)
    else:
        score(args.reference, args.output)


if __name__ == "__main__":
    main()
