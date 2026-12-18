"""T104 deletion probe: can a model infer missing evidence from a partial observation?

For each question, observed = frozen ColPali top-3 pages. Withheld = gold pages not in
observed. The model sees the question, the observed page text, and a directory of all
pages (first lines); it must judge sufficiency and name the next pages to read.
No gold pages are shown. Judge-free: sufficiency label and localization are deterministic.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import torch

MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
PROMPT_VERSION = "delprobe_v1"
ROOT = Path("research/results/T104")

PROMPT = """You are reading a {n}-page document. You have already read {k} pages (their text is below).
Question: {q}
Task type: {task}

Here is a directory of every page in the document, with page number and the first text on it:
{directory}

The pages you have read:
{observed}

Decide:
1. Is the evidence you have read SUFFICIENT to answer the question completely? Say false if a
   needed operand, member of a set, column header, continuation, chart or section page is missing.
2. If not sufficient, name the TYPE of missing evidence and the page number(s) you would read next.
3. Give one literal search string that would appear on the missing page.

Return only JSON: {{"sufficient": true/false,
"missing_type": "operand|set_member|column_header|continuation|chart|table|section|none",
"pages": [page numbers], "search": "short literal string", "reason": "one sentence"}}"""


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def clean(t, n=150):
    t = re.sub(r"\s+", " ", t).strip()
    return t[:n]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    sample = [json.loads(l) for l in open(ROOT / "phase1_sample.jsonl")]
    ref = {r["doc_id"] + "::" + r["question"]: r
           for r in map(json.loads, open(ROOT / "phase1_reference.jsonl"))}
    text = {}
    for line in open(ROOT / "page_text.jsonl"):
        r = json.loads(line)
        text.setdefault(r["doc_id"], {})[r["page"]] = r["text"]
    col = {(r["doc_id"], r["question"]): r["pages_ranking"]
           for r in map(json.loads, open("research/results/T008/retrieved/base_shard0.jsonl"))}
    if mode == "smoke":
        sel = [s for s in sample if s["split"] == "dev"][:40]
    else:
        sel = [s for s in sample if s["split"] == "dev"]
    out_path = ROOT / f"delprobe_{mode}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in out_path.open()}
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
    proc = AutoProcessor.from_pretrained(MODEL)
    with out_path.open("a", encoding="utf-8") as f:
        for s in sel:
            key = digest({"doc": s["doc_id"], "q": s["question"], "obs": col.get(
                (s["doc_id"], s["question"]), [])[:3], "prompt": PROMPT_VERSION})
            if key in done:
                continue
            n = max(text[s["doc_id"]])
            obs = [p for p in col.get((s["doc_id"], s["question"]), [])[:3] if p <= n]
            withheld = sorted(set(s["gold"]) - set(obs))
            directory = "\n".join(f"p{p}: {clean(text[s['doc_id']][p])}"
                                  for p in range(1, n + 1))
            observed = "\n\n".join(f"[page {p}]\n{clean(text[s['doc_id']][p], 1200)}"
                                   for p in obs)
            prompt = PROMPT.format(n=n, k=len(obs), q=s["question"], task=s["task"],
                                   directory=directory, observed=observed)
            msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            tmpl = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
            inputs = proc(text=tmpl, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=220, do_sample=False)
            raw = proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                        skip_special_tokens=True)
            m = re.search(r"\{.*\}", raw, re.S)
            parsed = None
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = None
            rec = {"key": key, "doc_id": s["doc_id"], "question": s["question"],
                   "task": s["task"], "gold": s["gold"], "observed": obs,
                   "withheld": withheld, "n_pages": n, "raw": raw, "parsed": parsed}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{s['task']} obs={obs} withheld={withheld} -> "
                  f"{(parsed or {}).get('sufficient')} {(parsed or {}).get('pages')}",
                  flush=True)


if __name__ == "__main__":
    main()