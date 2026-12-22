"""T107 E1: strong-LLM binding on gold PubTables grid (dev split).

Input to the model: question + the question's gold table(s) rendered with explicit row and
column indices (full candidate grid, no truncation). Output: evidence cell set + answer.
Gold cells/tables are an *interface oracle* for this diagnostic: the model receives the
table(s) the annotation refers to, so parsing/page-retrieval are not being tested. The
answer and the binding are both scored; gold is never given to the model.

Resumable: appends one jsonl row per qid and skips qids already present.

Run (GPU 2):
  PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 CUDA_VISIBLE_DEVICES=2 \
    python -m src.t107.e1_llm_binding --split dev --limit 120
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")

from src.t105.common import parse_number  # noqa: E402

T107 = Path("research/results/T107")
CORPUS = "/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents"
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"

PROMPT = """You are given a question and table(s) from a scientific document. Cells are indexed [table, row, column]; the row and column indices are shown in the listing.

Question: {q}

{tables}

Select only the minimal set of cells whose values are actually used to compute the answer (do not list all candidates). Then compute the answer.
Return ONLY JSON with this exact shape:
{{"cells": [[table, row, column], ...], "answer": <number or string>}}"""


def tables_for(doc):
    for split in ("test", "val"):
        path = f"{CORPUS}/{split}/tables/{doc}_tables.json"
        if os.path.exists(path):
            return json.load(open(path))
    return []


def header_rows(grid):
    k = 0
    for r in range(min(5, len(grid))):
        if any(parse_number(x) is not None for x in grid[r][1:]):
            break
        k = r + 1
    return list(range(max(1, k)))


def render_tables(doc, table_ids, max_chars=30000):
    tables = tables_for(doc)
    blocks = []
    for ti in sorted(table_ids):
        tables_ = tables[ti - 1]
        grid = tables_.get("grid_con") or []
        hrows = header_rows(grid)
        ncols = max(len(row) for row in grid)
        paths = []
        for c in range(ncols):
            path = []
            for r in hrows:
                value = grid[r][c] if c < len(grid[r]) else ""
                if value and (not path or path[-1] != str(value)):
                    path.append(str(value))
            paths.append(" ".join(path))
        lines = [f"Table {ti} (columns: " + " | ".join(
            f"c{c}={paths[c]}" for c in range(ncols)) + ")"]
        for r in range(max(hrows) + 1, len(grid)):
            row = grid[r]
            cells = " | ".join(
                f"c{c}={str(row[c])[:80] if c < len(row) else ''}" for c in range(min(len(row), ncols)))
            lines.append(f"r{r}: {cells}")
        blocks.append("\n".join(lines))
    text = "\n\n".join(blocks)
    return text[:max_chars], len(text)


def parse_output(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    obj = None
    if match:
        try:
            obj = json.loads(match.group(0))
        except Exception:
            obj = None
    if obj is None:
        # Tolerate truncated JSON: recover cell triples and a trailing answer.
        triples = re.findall(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", raw)
        if not triples:
            return None, None, "no_json"
        cells = [(int(a), int(b), int(c)) for a, b, c in triples]
        ans = re.search(r'"answer"\s*:\s*"?([^",}\s]+)', raw)
        return cells, (ans.group(1) if ans else None), "truncated_json"
    cells = obj.get("cells")
    answer = obj.get("answer")
    parsed_cells = []
    if isinstance(cells, list):
        for c in cells:
            if (isinstance(c, (list, tuple)) and len(c) >= 3
                    and all(isinstance(x, (int, float)) for x in c[:3])):
                parsed_cells.append((int(c[0]), int(c[1]), int(c[2])))
    return parsed_cells, answer, "ok"


def answer_ok(pred, gold):
    g = parse_number(gold)
    if g is None or pred is None:
        return None
    p = parse_number(pred)
    if p is None:
        return False
    raw = str(gold).strip()
    decimals = len(raw.split(".")[1].rstrip("%").strip()) if "." in raw else 0
    tol = (0.5001 * 10 ** (-decimals) + 1e-9) if abs(g) < 100 else max(
        0.5001 * 10 ** (-decimals), 1e-4 * abs(g))
    return abs(p - g) <= tol


def classify(pred_cells, gold_cells):
    if pred_cells is None:
        return "parse_error"
    gold_tuples = [tuple(x) for x in gold_cells]
    pred, gold = set(pred_cells), set(gold_tuples)
    if not pred:
        return "no_cells"
    if pred == gold:
        return "cell_exact"
    gold_cols = {(t, c) for t, _, c in gold}
    pred_cols = {(t, c) for t, _, c in pred}
    if not (pred_cols & gold_cols):
        return "column_wrong"
    if len(gold_cols) == 1 and len(pred_cols) > 1:
        return "mixed_columns"
    if pred < gold:
        return "omission"
    if pred > gold:
        return "extra"
    return "row_mix"


def select_sample(split, limit, seed=20261222):
    import random
    rng = random.Random(seed)
    rows = [json.loads(line) for line in open(T107 / "s1_binding_rows.jsonl")]
    rows = [r for r in rows if r.get("clean")]
    split_data = json.load(open(T107 / "split.json"))
    docs = set(split_data["dev_docs"] if split == "dev" else split_data["heldout_docs"])
    rows = [r for r in rows if r["doc"] in docs]
    caps = {
        "multi_page_difference": 40, "multi_page_ratio": 20,
        "multi_page_aggregation": 25, "multi_page_filtered_aggregation": 25,
        "multi_page_condition_then_lookup": 12, "multi_page_rank_comparison": 10,
        "multi_table_computation": 25, "multi_table_retrieval": 20,
        "single_table_multi_hop": 20, "multi_table_multi_hop": 20,
        "document_level_difference": 8, "document_level_aggregation": 10,
        "table_text_joint_reasoning": 15,
    }
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_name"], []).append(row)
    sample = []
    for case, group in by_case.items():
        cap = caps.get(case, 8)
        rng.shuffle(group)
        sample.extend(group[:cap])
    rng.shuffle(sample)
    return sample[:limit] if limit else sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="e1_llm_binding")
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--qids-file", default=None)
    args = parser.parse_args()

    out_path = T107 / f"{args.out}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                pass
    if args.qids_file:
        from src.t107.common_sample import rows_for_qids
        sample = rows_for_qids(args.qids_file)
    else:
        sample = select_sample(args.split, 0)
    sample = [r for r in sample if r["qid"] not in done][: args.limit]
    print(f"todo {len(sample)} (done {len(done)})", flush=True)
    if not sample:
        return

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    kwargs = {"dtype": torch.bfloat16, "device_map": args.device}
    if "Qwen3.5" in args.model:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    print("loaded", round(time.time() - t0, 1), flush=True)

    with out_path.open("a") as fh:
        for i, row in enumerate(sample):
            tables_text, total_chars = render_tables(row["doc"], row["gold_tables"])
            if total_chars > 30000:
                rec = {"qid": row["qid"], "skipped": f"table_too_long:{total_chars}"}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                continue
            prompt = PROMPT.format(q=row["question"], tables=tables_text)
            message = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = processor(text=message, return_tensors="pt").to(model.device)
            t1 = time.time()
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=args.max_new,
                                           do_sample=False)
            raw = processor.tokenizer.decode(
                generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            cells, answer, status = parse_output(raw)
            rec = {
                "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
                "question": row["question"], "gold_answer": row["answer"],
                "gold_cells": row["gold"], "n_gold": row["n_gold"],
                "pred_cells": cells, "pred_answer": answer, "status": status,
                "cell_class": classify(cells, row["gold"]),
                "cell_exact": (set(cells) == set(map(tuple, row["gold"]))) if cells is not None else None,
                "answer_ok": answer_ok(answer, row["answer"]),
                "answer_in_json": answer is not None,
                "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "seconds": round(time.time() - t1, 1),
                "raw": raw[:600],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{i+1}/{len(sample)} {row['qid']} {rec['cell_class']} "
                  f"ans_ok={rec['answer_ok']} {rec['seconds']}s", flush=True)

    rows = [json.loads(line) for line in open(out_path)]
    ok_rows = [r for r in rows if "cell_class" in r]
    summary = {
        "n": len(ok_rows),
        "cell_exact": sum(1 for r in ok_rows if r["cell_exact"]),
        "answer_ok": sum(1 for r in ok_rows if r["answer_ok"]),
        "answer_scored": sum(1 for r in ok_rows if r["gold_answer"] and parse_number(r["gold_answer"]) is not None),
        "classes": dict(Counter(r["cell_class"] for r in ok_rows)),
        "seconds": round(sum(r["seconds"] for r in ok_rows), 1),
    }
    (T107 / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()