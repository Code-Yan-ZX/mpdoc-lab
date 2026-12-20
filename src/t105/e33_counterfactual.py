"""T105 E33: counterfactual cell deletion on natural row-cell images.

For the 20 questions with clean gold cells, mask either the two **support** cells or two
**control** cells (same table, different rows/columns) in the released page images, then run
the 8B-900 reader. If the reader's answer depends on the necessary cells and not on
irrelevant ones, support masking should change the answer while control masking should not.

This is a natural counterfactual intervention, not a parser change.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, ".")
from src.t105.e21_vlm_images import IMG, PROMPT, crop_table  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
MASK = OUT / "cf_images"
ANN = "/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl"
MODEL_3B = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
MODEL_8B = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def match(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.8
    ta, tb = set(a.split()), set(b.split())
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def targets():
    out = {}
    for name in ("natural_rowcell_train.jsonl", "natural_rowcell_test.jsonl"):
        path = ROOT / name
        if path.exists():
            for line in open(path):
                row = json.loads(line)
                out[row["qid"]] = row
    return out


def annotation_cells():
    data = {}
    for line in open(ANN):
        row = json.loads(line)
        data[row["qid"]] = row["annotation"].get("cell_values") or []
    return data


def pick_cells(cells, target, condition):
    support = []
    for label in (target["row_a"], target["row_b"]):
        best = (0.0, None)
        for cell in cells:
            score = 0.6 * match(label, cell.get("row_label", "")) + 0.4 * match(
                target["column"], cell.get("column_header", ""))
            if score > best[0]:
                best = (score, cell)
        if best[1] is not None and best[0] >= 0.5:
            support.append(best[1])
    support_ids = {id(c) for c in support}
    controls = []
    for cell in cells:
        if id(cell) in support_ids:
            continue
        if cell.get("row_label") in (target["row_a"], target["row_b"]):
            continue
        if match(target["column"], cell.get("column_header", "")) >= 0.8:
            continue
        controls.append(cell)
    return (support if condition == "support" else controls[:2])


def make_masks():
    MASK.mkdir(parents=True, exist_ok=True)
    t = targets()
    ann = annotation_cells()
    qmap = {json.loads(line)["qid"]: json.loads(line)
            for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    manifest = {}
    for qid, row in t.items():
        cells = ann.get(qid) or []
        if not cells:
            continue
        manifest[qid] = {}
        for condition in ("support", "control"):
            chosen = pick_cells(cells, row["target"], condition)
            if condition == "control" and len(chosen) < 1:
                # Fallback: mask the cell directly below each support cell (same column,
                # neighboring row), which is non-support evidence.
                support = pick_cells(cells, row["target"], "support")
                chosen = []
                for cell in support:
                    bbox = cell.get("bbox")
                    if not bbox:
                        continue
                    x0, y0, x1, y1 = bbox
                    h = max(4.0, y1 - y0)
                    chosen.append({"page_index": cell.get("page_index"),
                                   "bbox": [x0, y0 + 1.6 * h, x1, y1 + 1.6 * h]})
            if len(chosen) < 1:
                continue
            pages = {}
            for cell in chosen:
                page = cell.get("page_index")
                bbox = cell.get("bbox")
                if page is None or not bbox:
                    continue
                pages.setdefault(int(page), []).append(bbox)
            q = qmap.get(qid) or {}
            evidence = set()
            for pid in q.get("evidence_pages") or []:
                match_page = re.search(r"_page_(\d+)$", pid)
                if match_page:
                    evidence.add(int(match_page.group(1)))
            evidence |= set(pages)
            out = {}
            for page in sorted(evidence):
                path = IMG / row["doc_id"] / f"page_{page}.jpg"
                if not path.exists():
                    continue
                if page in pages:
                    image = Image.open(path).convert("RGB")
                    draw = ImageDraw.Draw(image)
                    for bbox in pages[page]:
                        pad = 3
                        draw.rectangle([max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                                        min(image.width, bbox[2] + pad),
                                        min(image.height, bbox[3] + pad)], fill="white")
                    out_path = MASK / f"{qid}__{condition}__{page}.jpg"
                    image.save(out_path, quality=95)
                    out[page] = str(out_path)
                else:
                    out[page] = str(path)
            manifest[qid][condition] = out
    (OUT / "e33_masks.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("masked", len(manifest))


def run(model_name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model_path = MODEL_8B if model_name == "8b" else MODEL_3B
    max_width = 900 if model_name == "8b" else 700
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda:2")
    processor = AutoProcessor.from_pretrained(model_path)
    questions = {json.loads(line)["qid"]: json.loads(line)
                 for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    manifest = json.loads((OUT / "e33_masks.json").read_text())
    from src.t105.e21_vlm_images import parse_values
    out_rows = []
    for qid, conditions in manifest.items():
        q = questions.get(qid)
        if not q:
            continue
        for condition, pages in conditions.items():
            images = []
            for page, path in sorted(pages.items(), key=lambda x: int(x[0])):
                image = crop_table(Image.open(path).convert("RGB"), qid, int(page), pad=40)
                if image.width > max_width:
                    image = image.resize((max_width, int(image.height * max_width / image.width)))
                images.append(image)
            if not images:
                continue
            content = [{"type": "image", "image": im} for im in images]
            content.append({"type": "text", "text": PROMPT.format(q=q["question"])})
            message = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False,
                add_generation_prompt=True)
            inputs = processor(text=message, images=images,
                               return_tensors="pt").to(model.device)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=80, do_sample=False)
            raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                             skip_special_tokens=True)
            first, second = parse_values(raw)
            target = (targets().get(qid) or {}).get("target") or {}
            op = target.get("op") or "diff"
            value = None
            if first is not None and second is not None:
                value = first / second if op == "ratio" and second else abs(first - second)
            out_rows.append({"qid": qid, "condition": condition, "first": first,
                             "second": second, "value": value, "op": op,
                             "raw": raw[:300]})
    (OUT / f"e33_{model_name}.json").write_text(json.dumps(out_rows, indent=1) + "\n")
    print("rows", len(out_rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-masks", action="store_true")
    parser.add_argument("--run", choices=("3b", "8b"))
    args = parser.parse_args()
    if args.make_masks:
        make_masks()
    if args.run:
        run(args.run)


if __name__ == "__main__":
    main()