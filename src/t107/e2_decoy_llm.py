"""T107 E2: within-model independent vs joint binding on decoy-controlled pools.

For each dev single-column question, build the S2 decoy pool (gold cells + role-swapped
decoys, 100% gold recall). Ask the same LLM twice:

  * JOINT: select the minimal consistent subset of candidate cells that answers the question.
  * INDEPENDENT: rate each candidate cell's relevance independently (1-5); take top-n.

Comparing the two isolates whether coordinating across roles helps when every correct
candidate is already visible. Resumable per qid.

Run (GPU 2/3 after E1):
  PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 CUDA_VISIBLE_DEVICES=2 \
    python -m src.t107.e2_decoy_llm --split dev --limit 100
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
from src.t107.s1_binding_benchmark import tables_for, cell_universe  # noqa: E402
from src.t107.e1_llm_binding import answer_ok  # noqa: E402
from src.t107.s2_decoy_binding import cell_lookup, build_pool  # noqa: E402

T107 = Path("research/results/T107")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"

JOINT_PROMPT = """You are given a question and a short list of candidate table cells from a scientific document. Each candidate is indexed [table, row, column] with its value and surrounding row/column labels.

Question: {q}

Candidates:
{candidates}

Select the minimal subset of candidates that are consistent with one another and sufficient to answer the question. Then compute the answer.
Return ONLY JSON: {{"cells": [[table, row, column], ...], "answer": <number or string>}}"""

INDEP_PROMPT = """You are given a question and a short list of candidate table cells from a scientific document. Each candidate is indexed [table, row, column] with its value and surrounding row/column labels.

Question: {q}

Candidates:
{candidates}

Rate EACH candidate independently from 1 (irrelevant) to 5 (clearly needed to answer the question). Do not coordinate scores across candidates.
Return ONLY JSON: {{"scores": [[table, row, column, score], ...]}}"""


def render_candidates(row, lookup, tables):
    lines = []
    pool, _ = build_pool(row, tables, lookup)
    for t, r, c in sorted(pool):
        cell = lookup[(t, r, c)]
        shown = cell["raw"] if cell.get("value") is None else cell["value"]
        lines.append(
            f"[{t},{r},{c}] value={shown} | row: {cell['row_key'][:110]} | col: {cell['col_key'][:90]}")
    return "\n".join(lines), pool


def parse_joint(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None, None, "no_json"
    try:
        obj = json.loads(m.group(0))
    except Exception:
        triples = re.findall(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", raw)
        if not triples:
            return None, None, "bad_json"
        return [(int(a), int(b), int(c)) for a, b, c in triples], None, "truncated_json"
    cells = []
    for c in obj.get("cells") or []:
        if isinstance(c, (list, tuple)) and len(c) >= 3:
            try:
                cells.append((int(c[0]), int(c[1]), int(c[2])))
            except Exception:
                pass
    return cells, obj.get("answer"), "ok"


def parse_indep(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None, "no_json"
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, "bad_json"
    scores = {}
    for item in obj.get("scores") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 4:
            try:
                scores[(int(item[0]), int(item[1]), int(item[2]))] = float(item[3])
            except Exception:
                pass
    return scores, "ok"


def consistent(cells_set):
    if not cells_set:
        return False
    cols = {(t, c) for t, _, c in cells_set}
    rows = {(t, r) for t, r, _ in cells_set}
    return len(cols) == 1 and len(rows) == len(cells_set)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="e2_decoy_llm")
    parser.add_argument("--max-new", type=int, default=180)
    args = parser.parse_args()

    out_path = T107 / f"{args.out}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                pass
    split = json.load(open(T107 / "split.json"))
    docs = set(split["dev_docs"] if args.split == "dev" else split["heldout_docs"])
    rows = [json.loads(line) for line in open(T107 / "s1_binding_rows.jsonl")]
    rows = [r for r in rows if r.get("clean") and r["doc"] in docs and r["single_column"]
            and r["n_gold"] <= 8]
    import random
    rng = random.Random(20261222)
    rows = [r for r in rows if r["qid"] not in done]
    # stratify by case and spread across documents: shuffle within case, cap per case
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_name"], []).append(row)
    sample = []
    for case, group in by_case.items():
        rng.shuffle(group)
        sample.extend(group[:max(3, args.limit // max(1, len(by_case)))])
    rng.shuffle(sample)
    rows = sample[: args.limit]
    print(f"todo {len(rows)} (done {len(done)})", flush=True)
    if not rows:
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

    def ask(prompt):
        message = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = processor(text=message, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=args.max_new,
                                       do_sample=False)
        return processor.tokenizer.decode(
            generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    with out_path.open("a") as fh:
        for i, row in enumerate(rows):
            if row["doc"] not in cache:
                tables = tables_for(row["doc"])
                cache[row["doc"]] = (tables, cell_lookup(tables))
            tables, lookup = cache[row["doc"]]
            cand_text, pool = render_candidates(row, lookup, tables)
            gold = set(map(tuple, row["gold"]))
            n = len(gold)
            t0 = time.time()
            raw_joint = ask(JOINT_PROMPT.format(q=row["question"], candidates=cand_text))
            cells, ans, jstatus = parse_joint(raw_joint)
            raw_ind = ask(INDEP_PROMPT.format(q=row["question"], candidates=cand_text))
            scores, istatus = parse_indep(raw_ind)
            ind_cells = None
            if scores:
                ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
                ind_cells = [k for k, _ in ranked]
            rec = {
                "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
                "question": row["question"], "gold": sorted(gold), "n_gold": n,
                "pool_size": len(pool),
                "joint_cells": cells, "joint_answer": ans, "joint_status": jstatus,
                "joint_exact": (set(cells) == gold) if cells is not None else None,
                "joint_consistent": consistent(set(cells)) if cells else None,
                "joint_answer_ok": answer_ok(ans, row["answer"]),
                "ind_scores": {f"{t},{r},{c}": s for (t, r, c), s in (scores or {}).items()},
                "ind_cells": ind_cells, "ind_status": istatus,
                "ind_exact": (set(ind_cells) == gold) if ind_cells is not None else None,
                "ind_consistent": consistent(set(ind_cells)) if ind_cells else None,
                "seconds": round(time.time() - t0, 1),
                "raw_joint": raw_joint[:400], "raw_ind": raw_ind[:400],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{i+1}/{len(rows)} {row['qid']} joint={rec['joint_exact']} "
                  f"ind={rec['ind_exact']} {rec['seconds']}s", flush=True)

    records = [json.loads(line) for line in open(out_path)]
    summary = {
        "n": len(records),
        "joint_exact": sum(r["joint_exact"] is True for r in records),
        "ind_exact": sum(r["ind_exact"] is True for r in records),
        "joint_consistent": sum(r["joint_consistent"] is True for r in records),
        "ind_consistent": sum(r["ind_consistent"] is True for r in records),
        "joint_status": dict(Counter(r["joint_status"] for r in records)),
        "ind_status": dict(Counter(r["ind_status"] for r in records)),
    }
    (T107 / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()