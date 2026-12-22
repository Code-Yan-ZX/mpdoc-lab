"""T107 E5: cross-domain financial program compiler + deterministic execution.

Applies the typed-program interface to the 25 pre-registered unseen-company 10-K blind
questions (T106). The model reads the company's statement page text and returns operands
(label + value) and a Python formula; the executor evaluates it and checks the cited
labels/values against the page text. Compared with the frozen compiler (8/25) and the T106
structured baseline (7/25).

Run (GPU 2):
  PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 CUDA_VISIBLE_DEVICES=2 \
    python -m src.t107.e5_fin_program --limit 25
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from src.t105.e40_fin_scale import agrees  # noqa: E402
from src.t107.common_rescore import full_answer_ok  # noqa: E402
from src.t104.fin_statements import TEXT as FIN_TEXT  # noqa: E402

T107 = Path("research/results/T107")
T106 = Path("research/results/T106")
PAGES = Path("/DataDisk1/yzx/doct/artifacts/T106/page_text")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"

DIRECT_PROMPT = """You are given pages from a 10-K annual report.

{pages}

Question: {q}

Answer using only these pages. Return ONLY JSON:
{{"answer": <number or string>}}"""

PROMPT = """You are given pages from a 10-K annual report.

{pages}

Question: {q}

Return ONLY JSON. Use exact line-item labels copied from the pages:
{{"operands": [{{"name": "a", "label": "<line item>", "value": <number>}}, ...],
 "formula": "<python expression over a, b, ...>"}}"""


def load_pages(doc):
    out = {}
    path = PAGES / f"{doc[:-4]}.jsonl"
    if not path.exists():
        return out
    for line in open(path):
        row = json.loads(line)
        out[row["page"]] = row["text"]
    return out


def parse_output(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None, "no_json"
    try:
        return json.loads(m.group(0)), "ok"
    except Exception:
        return None, "bad_json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-new", type=int, default=300)
    parser.add_argument("--mode", default="program", choices=["program", "direct"])
    args = parser.parse_args()

    spec = json.load(open(T106 / "blind_fin_questions.json"))
    companies = spec["companies"]
    questions = spec["questions"][: args.limit]
    if args.out is None:
        args.out = "e5_fin_program" if args.mode == "program" else "e6_fin_direct"
    out_path = T107 / f"{args.out}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    questions = [q for q in questions if q["id"] not in done]
    print(f"todo {len(questions)} (done {len(done)})", flush=True)
    if not questions:
        return

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    kwargs = {"dtype": torch.bfloat16, "device_map": args.device}
    if "Qwen3.5" in args.model:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    print("loaded", flush=True)
    cache = {}

    with out_path.open("a") as fh:
        for i, q in enumerate(questions):
            doc = q["doc"]
            if doc not in cache:
                cache[doc] = load_pages(doc)
                FIN_TEXT[doc] = cache[doc]
            pages = cache[doc]
            comp = companies.get(doc, {})
            page_ids = [p for p in (comp.get("income_page"), comp.get("balance_page"),
                                    comp.get("adv_page"), q.get("gold_source_page"))
                        if p in pages]
            page_ids = sorted(set(page_ids))
            text = "\n\n".join(f"[page {p}]\n{pages[p]}" for p in page_ids)[:14000]
            prompt = (PROMPT if args.mode == "program" else DIRECT_PROMPT).format(
                pages=text, q=q["question"])
            message = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = processor(text=message, return_tensors="pt").to(model.device)
            t0 = time.time()
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=args.max_new,
                                           do_sample=False)
            raw = processor.tokenizer.decode(
                generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            parsed, status = parse_output(raw)
            value, formula, env, detail, labels_ok = None, None, {}, {}, {}
            if args.mode == "direct":
                if parsed and parsed.get("answer") is not None:
                    value = parsed.get("answer")
                    try:
                        value = float(str(value).replace(",", "").replace("%", "").strip())
                    except Exception:
                        pass
                    status = "ok_direct"
                rec = {
                    "id": q["id"], "doc": doc, "type": q.get("type"),
                    "question": q["question"], "gold": q["gold"], "mode": "direct",
                    "value": value, "status": status,
                    "answer_ok": full_answer_ok(value, q["gold"])
                    if value is not None else False,
                    "seconds": round(time.time() - t0, 1), "raw": raw[:400],
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"{i+1}/{len(questions)} {q['id']} direct ans_ok={rec['answer_ok']} "
                      f"val={value} gold={q['gold']} {rec['seconds']}s", flush=True)
                continue
            if parsed and isinstance(parsed.get("operands"), list) and parsed.get("formula"):
                formula = str(parsed["formula"])
                ok = True
                for op in parsed["operands"]:
                    if not isinstance(op, dict):
                        ok = False
                        break
                    name = str(op.get("name", ""))
                    label = str(op.get("label", ""))
                    try:
                        val = float(str(op.get("value")).replace(",", "").strip())
                    except Exception:
                        ok = False
                        break
                    label_norm = re.sub(r"\s+", " ", label).strip().lower()
                    page_text = " ".join(pages.get(p, "") for p in page_ids).lower()
                    labels_ok[name] = label_norm in re.sub(r"\s+", " ", page_text)
                    env[name] = val
                    detail[name] = {"label": label, "value": val, "page": q.get("gold_source_page")}
                if ok and env and not re.search(r"[^a-zA-Z0-9_+\-*/(). ]", formula):
                    try:
                        value = eval(formula, {"__builtins__": {"abs": abs}}, env)
                    except Exception:
                        value = None
                else:
                    status = "exec_error"
            rec = {
                "id": q["id"], "doc": doc, "type": q.get("type"),
                "question": q["question"], "gold": q["gold"],
                "program": parsed, "status": status, "formula": formula,
                "env": env, "value": value,
                "answer_ok": agrees(value, q["gold"], q["question"], detail, doc)
                if value is not None else False,
                "labels_in_page": labels_ok,
                "seconds": round(time.time() - t0, 1), "raw": raw[:400],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{i+1}/{len(questions)} {q['id']} {status} ans_ok={rec['answer_ok']} "
                  f"val={value} gold={q['gold']} {rec['seconds']}s", flush=True)

    rows = [json.loads(line) for line in open(out_path)]
    summary = {
        "n": len(rows),
        "answer_ok": sum(r["answer_ok"] is True for r in rows),
        "parsed": sum(r["status"] == "ok" for r in rows),
    }
    (T107 / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()