"""Probe published Table Transformer boxes as inputs for the frozen CPU methods."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import pymupdf
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from src.t053.runtime import save, sha
from src.t079.score import read_records
from src.t080 import score
from src.t081 import count_structural
from src.t082.parser_probe import THRESHOLD, matched_boxes


REVISION = "2357cbe2b5a5d1c03e54f32764f06058933b65ab"
WEIGHTS_SHA256 = "8f1aa73170102c038d40155e2734b343bf07e0fe12594228a8590943b01dccf7"
DETECT_THRESHOLD = .70
ARMS = count_structural.ARMS[:2]


def boxes_for_case(case, processor, detector):
    slots, diagnostics = [], []
    with pymupdf.open(case["pdf"]) as document:
        for number in case["pages"]:
            page = document[number - 1]
            start = perf_counter()
            pixmap = page.get_pixmap(dpi=100, alpha=False, colorspace=pymupdf.csRGB)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            batch = processor(images=image, return_tensors="pt")
            results = processor.post_process_object_detection(detector(**batch), threshold=DETECT_THRESHOLD,
                                                               target_sizes=[(page.rect.height, page.rect.width)])[0]
            filtered = []
            for confidence, label, box in zip(results["scores"], results["labels"], results["boxes"], strict=True):
                coordinates = pymupdf.Rect(box.tolist()) & page.rect
                if not coordinates.is_empty:
                    coordinates *= page.derotation_matrix
                    filtered.append((tuple(coordinates), round(confidence.item(), 6), detector.config.id2label[label.item()]))
            filtered.sort(key=lambda item: (item[0][1], item[0][0]))
            slots.extend({"id": f"P{number:03d}S{index:02d}", "page": number, "bbox": list(box), "index": index,
                          "score": confidence, "classification": label}
                         for index, (box, confidence, label) in enumerate(filtered))
            diagnostics.append({"page": number, "seconds": round(perf_counter() - start, 6), "boxes": len(filtered)})
    return slots, diagnostics


def observe(case, processor, detector):
    boxes, diagnostics = boxes_for_case(case, processor, detector)
    matches = matched_boxes(case["candidate_slots"], boxes)
    target = set(case["gold_active_slot_ids"])
    visible = count_structural.public_case(case)
    predictions = count_structural.predict(visible | {"candidate_slots": boxes})
    scored = score.score_case(case, {(case["id"], row["arm"]): row for row in predictions}, ARMS)
    return {"id": case["id"], "detections": boxes, "detection_diagnostics": diagnostics, "matches": matches,
            "target_covered": sorted(target & matches.keys()), "total_target": len(target), "scored": scored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    files = ("model.safetensors", "config.json", "preprocessor_config.json")
    identity = {file: sha(arguments.checkpoint / file) for file in files}
    if identity[files[0]] != WEIGHTS_SHA256:
        raise ValueError("Unexpected Table Transformer revision")
    cases = [row for source in arguments.sources for row in read_records(source)]
    if not cases or len({case["pdf_sha256"] for case in cases}) != len(cases):
        raise ValueError("Expected separate document identities")
    torch.set_num_threads(arguments.threads)
    processor = AutoImageProcessor.from_pretrained(arguments.checkpoint, local_files_only=True)
    detector = AutoModelForObjectDetection.from_pretrained(arguments.checkpoint, local_files_only=True,
                                                            use_safetensors=True).eval()
    rows = []
    table_predictions = arguments.output.with_suffix(".jsonl")
    with torch.inference_mode(), table_predictions.open("x", encoding="utf-8") as output:
        for index, case in enumerate(cases, 1):
            row = observe(case, processor, detector)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            rows.append(row)
            if index % 5 == 0 or index == len(cases):
                print(f"{index}/{len(cases)} documents", flush=True)
    counts = Counter(associated["classification"] for row in rows for associated in row["detections"])
    measured = [row["scored"] for row in rows]
    save(arguments.output, {"pdfs": len(rows), "checkpoint": {"model": "microsoft/table-transformer-detection",
                                                               "revision": REVISION, "files": identity},
                            "runtime": {"device": "cpu", "threads": arguments.threads, "version": torch.__version__},
                            "detection_threshold": DETECT_THRESHOLD, "match_iou": THRESHOLD, "dpi": 100,
                            "detection_classes": counts, "one_to_one_matches": sum(len(row["matches"]) for row in rows),
                            "target_slots_found": sum(len(row["target_covered"]) for row in rows),
                            "total_target_slots": sum(row["total_target"] for row in rows),
                            "pdfs_with_all_target_slots": sum(len(row["target_covered"]) == row["total_target"] for row in rows),
                            "detection_seconds": sum(page["seconds"] for row in rows for page in row["detection_diagnostics"]),
                            "arms": {arm: score.summarize_arm(measured, arm) for arm in ARMS},
                            "paired_exact": score.paired(measured, ARMS[1], ARMS[0]),
                            "source_sha256": {str(path): sha(path) for path in arguments.sources},
                            "predictions_sha256": sha(table_predictions)})


if __name__ == "__main__":
    main()
