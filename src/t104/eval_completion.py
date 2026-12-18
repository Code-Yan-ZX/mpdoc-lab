"""Evaluate the deletion-trained completion model on held-out documents."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path("research/results/T104")
MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
ADAPTER = ROOT / "completion_lora"
VER = "eval_v1"


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def main():
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    proc = AutoProcessor.from_pretrained(ADAPTER)
    base = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    rows = [json.loads(l) for l in open(ROOT / f"completion_{split}.jsonl")]
    rows = [r for r in rows if r["variant"] == "top3"]
    out = ROOT / f"completion_eval_{split}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.open()}
    with out.open("a") as f:
        for r in rows:
            key = f"{r['doc_id']}|{r['question']}|{r['variant']}|{VER}"
            if key in done:
                continue
            msgs = [{"role": "user", "content": [{"type": "text", "text": r["prompt"]}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=text, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                o = model.generate(**inp, max_new_tokens=80, do_sample=False)
            raw = proc.tokenizer.decode(o[0][inp["input_ids"].shape[1]:],
                                        skip_special_tokens=True)
            rec = {"key": key, "doc_id": r["doc_id"], "question": r["question"],
                   "task": r["task"], "gold": r["gold"], "observed": r["observed"],
                   "missing": r["missing"], "target": r["target"], "raw": raw,
                   "parsed": parse_json(raw)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(r["task"], "miss", r["missing"][:3], "->", raw.strip()[:80], flush=True)


if __name__ == "__main__":
    main()