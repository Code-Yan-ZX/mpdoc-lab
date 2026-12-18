"""Compile -> locate -> verify -> repair with the document's own line items -> execute."""
import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path("research/results/T104")
MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
sys.path.insert(0, ".")
from src.t104.fin_statements import TEXT, block_numbers, locate, year_order
from src.t104.fin_compiler import TITLES, PROMPT

REPAIR = """A financial question was compiled into an evidence program, but some operands were not
found in the document. Question: {q}

Current program: {schema}

The actual line items printed on each statement page are:
{candidates}

Revise the program so that:
- every operand label is EXACTLY one of the listed line items (copy it verbatim),
- the formula is a valid arithmetic expression over the operand names,
- year_offset 0 is the fiscal year in the question and -1 is the prior year.
Return only the same JSON schema."""


def snake(s):
    return re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower() or "x"


def infer_year(q):
    m = re.search(r"(20\d{2})", q)
    return int(m.group(1)) if m else 2021


def page_for(doc, statement, year):
    for t in TITLES.get(statement, []):
        p = locate(doc, t, year)
        if p:
            return p
    return None


def candidates(doc, page, limit=70):
    lines = [re.sub(r"\s+", " ", l).strip() for l in TEXT[doc][page].splitlines()]
    out = []
    for i, line in enumerate(lines):
        if not (3 <= len(line) <= 90):
            continue
        letters = sum(c.isalpha() for c in line)
        if letters < 3 or letters < sum(c.isdigit() for c in line):
            continue
        # followed by a number within the next 3 non-empty lines
        nxt = [x for x in lines[i + 1:i + 4] if x]
        if not any(re.fullmatch(r"\(?-?\$?\s*[\d,]+(?:\.\d+)?\)?", x.replace("$", "").strip()) for x in nxt):
            continue
        if line.lower() in ("table of contents",):
            continue
        out.append(line)
    dedup = []
    for x in out:
        if x not in dedup:
            dedup.append(x)
    return dedup[:limit]


def execute(doc, q, schema):
    ops = schema.get("operands") or []
    env, detail, missing = {}, [], []
    year = infer_year(q)
    for o in ops:
        stmt = o.get("statement")
        label = o.get("label") or o.get("name")
        off = int(o.get("year_offset", 0) or 0)
        page = page_for(doc, stmt, year)
        nums, _ = block_numbers(doc, page, label) if page else ([], None)
        idx = year_order(doc, page, year + off) if page else 0
        val = nums[idx] if len(nums) > idx else None
        key = snake(o.get("name") or label or "x")
        env[key] = val
        detail.append({"name": key, "label": label, "page": page, "value": val})
        if val is None:
            missing.append(label)
    f = str(schema.get("formula", ""))
    for o in ops:
        f = f.replace(str(o.get("name")), snake(o.get("name") or o.get("label") or "x"))
    f = re.sub(r"operands\[0\]\.value", next(iter(env), "None"), f)
    val = None
    if not missing:
        try:
            val = eval(f, {"__builtins__": {}}, env)
        except Exception:
            val = None
    return val, detail, missing


def main():
    rows = [json.loads(l) for l in open(ROOT / "fin_compiler.jsonl")]
    out_path = ROOT / "fin_repair.jsonl"
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
    proc = AutoProcessor.from_pretrained(MODEL)
    with out_path.open("a") as f:
        for r in rows:
            schema = r.get("schema")
            doc, q = r["doc_id"], r["question"]
            if not schema:
                f.write(json.dumps({"doc_id": doc, "question": q, "repaired": None,
                                    "value": None, "stage": "no_schema"}, ensure_ascii=False) + "\n")
                continue
            val, detail, missing = execute(doc, q, schema)
            stage = "initial"
            if missing:
                year = infer_year(q)
                cand = {}
                for stmt in {o.get("statement") for o in schema.get("operands", [])}:
                    p = page_for(doc, stmt, year)
                    if p:
                        cand[stmt] = candidates(doc, p)
                prompt = REPAIR.format(q=q, schema=json.dumps(schema, ensure_ascii=False),
                                       candidates=json.dumps(cand, ensure_ascii=False))
                text = proc.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inp = proc(text=text, return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    o = model.generate(**inp, max_new_tokens=260, do_sample=False)
                raw = proc.tokenizer.decode(o[0][inp["input_ids"].shape[1]:],
                                            skip_special_tokens=True)
                m = re.search(r"\{.*\}", raw, re.S)
                repaired = None
                if m:
                    try:
                        repaired = json.loads(m.group(0))
                    except Exception:
                        repaired = None
                if repaired:
                    val, detail, missing = execute(doc, q, repaired)
                    schema = repaired
                    stage = "repaired"
            rec = {"doc_id": doc, "question": q, "schema": schema, "missing": missing,
                   "detail": detail, "value": val, "stage": stage}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(q[:45], stage, missing, val, flush=True)


if __name__ == "__main__":
    main()