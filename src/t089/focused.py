"""Find missing table frames by rerunning the frozen detector near exact row mentions."""
from time import perf_counter

from PIL import Image
import pymupdf

from src.t081.pair_rules import page_lines
from src.t087 import evidence


DPI = 100
MAX_MENTIONS = 3
MIN_SCORE = .55
ROW_TOP_BAND = 120
ROW_BOTTOM_BAND = 310
NEAR_TOP = 10


def frames(document, case, detector):
    processor, model = detector
    quality = {"line_exact": 0, "native_search": 1, "line_prefix": 2}
    mentions = sorted(case["common"].get("row_mentions", ()),
                      key=lambda hit: (quality.get(hit[2], 3), hit[0], hit[1][1]))
    emitted = []
    for index, (number, anchor, mode) in enumerate(mentions[:MAX_MENTIONS]):
        page = document[number - 1]
        if page.rotation:
            continue
        if mode == "line_prefix":
            continue
        candidates = [item for item in case["common"]["detected_slots"] if item["page"] == number]
        accepted = [item for item in candidates if item["classification"] == "table"
                    and evidence.contains_center(item["bbox"], anchor)]
        if len(mentions) == 1 and accepted:
            continue
        for slot in candidates:
            if slot["classification"] != "table rotated" or not evidence.contains_center(slot["bbox"], anchor):
                continue
            if mode == "line_exact":
                # The label came from a horizontal native PDF line, despite the
                # detector's semantic rotated-table label.
                emitted.append((slot | {"classification": "table", "id": slot["id"] + "-upright",
                                        "relation_basis": "horizontal_native_anchor"}, anchor,
                                {"seconds": 0., "pixels": 0, "attempted": False}))
        if any(item[0]["page"] == number for item in emitted) and len(mentions) == 1:
            continue
        started = perf_counter()
        y = evidence.center(anchor)[1]
        crop = pymupdf.Rect(page.rect.x0, max(page.rect.y0, y - ROW_TOP_BAND), page.rect.x1,
                            min(page.rect.y1, y + ROW_BOTTOM_BAND))
        pixmap = page.get_pixmap(dpi=DPI, clip=crop, colorspace=pymupdf.csRGB, alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        features = processor(images=image, return_tensors="pt")
        found = processor.post_process_object_detection(model(**features), threshold=MIN_SCORE,
                                                          target_sizes=[(image.height, image.width)])[0]
        items = []
        for score, label, coords in zip(found["scores"], found["labels"], found["boxes"], strict=True):
            if model.config.id2label[label.item()] != "table":
                continue
            box = pymupdf.Rect([(item + (pixmap.x if i % 2 == 0 else pixmap.y)) * 72 / DPI
                                 for i, item in enumerate(coords.tolist())]) & page.rect
            x, y = evidence.center(anchor)
            if box.is_empty or not (box.x0 - 2 <= x <= box.x1 + 2 and box.y0 - NEAR_TOP <= y <= box.y1):
                continue
            box.y0 = min(box.y0, anchor[1] - 1)
            box.x0 = min(box.x0, anchor[0])
            items.append((score.item(), list(box)))
        for j, (score, box) in enumerate(sorted(items, reverse=True)[:2]):
            slot = {"id": f"P{number:03d}F{index:02d}-{j}", "index": 20 + index + j,
                    "page": number, "bbox": box, "score": score,
                    "classification": "table"}
            title, basis = evidence.table_id(slot, page, page_lines(page), case["table"].split()[-1].casefold())
            slot.update(table_match=title == case["table"].split()[-1].casefold(), caption_number=title, relation_basis=basis)
            emitted.append((slot, anchor, {"seconds": perf_counter() - started if j == 0 else 0.,
                                          "pixels": pixmap.width * pixmap.height if j == 0 else 0,
                                          "attempted": j == 0}))
        if not items:
            emitted.append((None, anchor, {"seconds": perf_counter() - started, "pixels": pixmap.width * pixmap.height,
                                           "attempted": True, "page": number}))
    return emitted


def locate(case, document, detector):
    additions, measurement = [], []
    for slot, anchor, metrics in frames(document, case, detector):
        measurement.append(metrics)
        if slot is None:
            continue
        selected, words = evidence.anchor_candidates(
            document, [(slot["page"], anchor, "line_exact")], [slot], evidence.key(case["row_label"])
        )
        metrics["row_words"] = words
        if selected:
            _, _, row = selected
            additions.append((slot, row, "focused_table_detection"))
    return additions, measurement
