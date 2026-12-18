"""T104 Phase 1: obligation-typed vs generic query planning.

Frozen prompts. One JSON line per (question, arm) generation, keyed by sha256 of inputs.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import torch

MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"

TYPED = """You are an evidence localization expert for long visually rich documents.
A {n}-page document will be searched page-by-page by text.
Question: {q}
Task type: {task}
Answer format: {fmt}

Write exactly one JSON object with these fields:
"obligation": one sentence naming the evidence that must exist for the question to be answerable.
"evidence_kind": one of table, chart, figure, text, list.
"scope": where in the document the evidence most likely is (e.g. "section about X", "document-wide", "page next to a table", "appendix").
"queries": exactly 3 short literal search strings that are likely to appear on the evidence page.
Use category nouns, section titles, column headers, units or list markers from the question.
Do not copy the question sentence. Return only the JSON object, no explanation."""

GENERIC = """You are a search assistant. A {n}-page document will be searched page-by-page by text.
Question: {q}

Write exactly one JSON object with field "queries": exactly 3 short search strings that
would find the page containing the answer. Each string must be 2 to 6 words, likely to
appear verbatim on the page, not a sentence or a paraphrase of the question.
Return only the JSON object, no explanation."""


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def load_model():
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
    proc = AutoProcessor.from_pretrained(MODEL)
    return model, proc


def generate(proc, model, prompt, max_new_tokens=220):
    msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    try:
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
    except Exception:
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=proc.tokenizer.eos_token_id)
    return proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    sys.path.insert(0, ".")
    from src.t104.diagnose import load_pages
    from src.t104.textret import bm25_rank

    samples = json.load(open("/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/samples.json"))
    qt = {(x["doc_id"], x["question"]): x for x in json.load(
        open("/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/question_types.json"))}
    pages = load_pages()
    out_path = Path("research/results/T104/plans.jsonl")
    if mode == "smoke":
        out_path = Path("research/results/T104/plans_smoke.jsonl")
    done = set()
    if out_path.exists():
        for line in out_path.open():
            r = json.loads(line)
            done.add(r["key"])
    rows = []
    for s in samples:
        k = (s["doc_id"], s["question"])
        if k not in qt:
            continue
        n_pages = max(pages[s["doc_id"]])
        gp = s["evidence_pages"]
        if isinstance(gp, str):
            import ast
            try:
                gp = ast.literal_eval(gp)
            except Exception:
                gp = []
        gold = [p for p in gp if isinstance(p, int) and 1 <= p <= n_pages]
        if not gold:
            continue
        rows.append(dict(s=s, k=k, gold=gold, n=n_pages, task=qt[k]["task_type"]))
    if mode == "smoke":
        import random
        random.seed(3)
        by = {}
        for r in rows:
            by.setdefault(r["task"], []).append(r)
        sel = []
        for t, want in [("count", 3), ("enumerate", 2), ("lookup", 2), ("compare", 1)]:
            sel += by.get(t, [])[:want]
    elif mode == "phase1":
        frozen = [json.loads(line) for line in
                  open("research/results/T104/phase1_sample.jsonl")]
        sel = [dict(s={"doc_id": r["doc_id"], "question": r["question"],
                       "answer_format": r["fmt"]},
                    k=(r["doc_id"], r["question"]), gold=r["gold"],
                    n=r["n_pages"], task=r["task"], split=r["split"]) for r in frozen]
    else:
        sel = rows[:n]
    model, proc = load_model()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for r in sel:
            s = r["s"]
            for arm, tmpl in [("generic", GENERIC), ("typed", TYPED)]:
                key = digest({"doc": s["doc_id"], "q": s["question"], "arm": arm, "tmpl": tmpl})
                if key in done:
                    continue
                prompt = tmpl.format(n=r["n"], q=s["question"], task=r["task"],
                                     fmt=s.get("answer_format"))
                raw = generate(proc, model, prompt)
                parsed = parse_json(raw)
                rec = {"key": key, "doc_id": s["doc_id"], "question": s["question"],
                       "arm": arm, "task": r["task"], "fmt": s.get("answer_format"),
                       "split": r.get("split"), "gold": r["gold"], "n_pages": r["n"],
                       "raw": raw, "parsed": parsed, "prompt": prompt}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(arm, "|", s["question"][:70], "|", (parsed or {}).get("queries"), flush=True)
    print("done", len(sel))


if __name__ == "__main__":
    main()