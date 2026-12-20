"""T105 E27: learned-schema-guided extraction on QA images.

The T104 3B role model predicts (row_a, row_b, column, op) for row-cell questions. E21
prompts the VLM with the raw question; this experiment gives the VLM the learned schema
explicitly and asks for the two cell values. This tests whether the learned compiler adds
end-to-end value once the evidence images are correct.

Comparison: E21 8B crop with the raw question (22/46).
"""
from __future__ import annotations

import json
import re
import sys
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, ".")
from src.t105.e21_vlm_images import crop_table, IMG

ROOT = "research/results/T105"
MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"
PROMPT = """This image is a table. Read two numeric cell values:
- Row A: {row_a}
- Row B: {row_b}
- Column: {column}
Return only JSON: {{"row_a_value": <number>, "row_b_value": <number>}}"""


def main():
    preds = json.load(open("research/results/T104/synth_rowcell_transfer.json"))
    qmap = {json.loads(line)["qid"]: json.loads(line)
            for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:2")
    processor = AutoProcessor.from_pretrained(MODEL)
    out = []
    for item in preds:
        pred = item.get("pred") or {}
        q = qmap.get(item["qid"])
        if not q or not pred:
            continue
        images = []
        for pid in q.get("evidence_pages") or []:
            match = re.search(r"_page_(\d+)$", pid)
            if not match:
                continue
            idx = int(match.group(1))
            path = IMG / q["doc_id"] / f"page_{idx}.jpg"
            if not path.exists():
                continue
            image = crop_table(Image.open(path).convert("RGB"), item["qid"], idx, pad=40)
            if image.width > 700:
                image = image.resize((700, int(image.height * 700 / image.width)))
            images.append(image)
        if not images:
            continue
        text = PROMPT.format(row_a=pred.get("row_a", ""), row_b=pred.get("row_b", ""),
                             column=pred.get("column", ""))
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": text})
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        match = re.search(r"\{.*\}", raw, re.S)
        value = None
        detail = {}
        if match:
            try:
                data = json.loads(match.group(0))
                a = float(str(data.get("row_a_value")).replace(",", ""))
                b = float(str(data.get("row_b_value")).replace(",", ""))
                op = pred.get("op") or "diff"
                value = a / b if op == "ratio" and b else abs(a - b)
                detail = {"a": a, "b": b}
            except Exception:
                value = None
        out.append({"qid": item["qid"], "gold": item.get("gold"), "pred": pred,
                    "value": value, **detail})

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {"n": len(out), "answered": sum(1 for r in out if r["value"] is not None),
               "correct": sum(1 for r in out if correct(r["value"], r["gold"]))}
    summary["accuracy"] = round(summary["correct"] / summary["n"], 4) if summary["n"] else None
    (open(f"{ROOT}/e27_learned_schema.json", "w")
     .write(json.dumps(out, indent=1)))
    (open(f"{ROOT}/e27_learned_schema_summary.json", "w")
     .write(json.dumps(summary, indent=2) + "\n"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()