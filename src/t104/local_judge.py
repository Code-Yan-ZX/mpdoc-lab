"""Pilot local judge (NOT the standing judge).

Uses the standing judge prompt verbatim with a local Qwen3.5-9B, only to make internal
pilot decisions. Any number produced with this judge is labelled `local_qwen35_9b` and
must not be mixed with gpt-6-luna results.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import torch

MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
JUDGE_NAME = "local_qwen35_9b"
ROOT = Path("research/results/T104")


def prompt_for(question, pred, gold):
    return f"""Question: {question}
Predicted Answer: {pred}
Ground Truth Answer: {gold}

Please evaluate if the predicted answer is correct compared to the ground truth.
Score the answer on:
Binary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect

Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {{"binary_correctness": 1}}"""


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "reader_oracle2.jsonl"
    ref = {r["doc_id"] + "::" + r["question"]: r
           for r in map(json.loads, open(ROOT / "phase1_reference.jsonl"))}
    rows = [json.loads(l) for l in open(ROOT / src)]
    out_path = ROOT / (src.replace(".jsonl", "") + f"_{JUDGE_NAME}.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in out_path.open()}
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
    proc = AutoProcessor.from_pretrained(MODEL)
    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            key = hashlib.sha256((r["key"] + JUDGE_NAME).encode()).hexdigest()
            if key in done:
                continue
            gold = ref[r["doc_id"] + "::" + r["question"]]["answer"]
            pred = (r.get("parsed") or {}).get("answer", r.get("raw", ""))
            msgs = [{"role": "user", "content": [{"type": "text",
                     "text": prompt_for(r["question"], pred, gold)}]}]
            text = proc.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True,
                                            enable_thinking=False)
            inputs = proc(text=text, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
            raw = proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                        skip_special_tokens=True)
            m = re.search(r'"binary_correctness"\s*:\s*([01])', raw)
            score = int(m.group(1)) if m else None
            rec = {"key": key, "judge": JUDGE_NAME, "doc_id": r["doc_id"],
                   "question": r["question"], "task": r["task"],
                   "predicted": pred, "gold": gold, "score": score, "raw": raw}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(r["task"], score, repr(pred)[:60], "|", repr(gold)[:40], flush=True)


if __name__ == "__main__":
    main()