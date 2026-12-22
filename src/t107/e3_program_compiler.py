"""T107 E3: LLM program induction + deterministic execution on gold PubTables grids.

Same interface oracle as E1 (question + the gold table(s)), but the model returns a typed
program instead of cells+answer. `program_exec.execute` resolves columns/rows, applies
filters deterministically, computes the value, and returns the exact evidence cells. This
tests whether separating schema/operation induction from cell selection fixes the
binding/condition/indexing errors seen with direct cell selection.

Resumable per qid.

Run (GPU 2):
  PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 CUDA_VISIBLE_DEVICES=2 \
    python -m src.t107.e3_program_compiler --split dev --limit 60
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from src.t105.common import parse_number  # noqa: E402
from src.t107.e1_llm_binding import answer_ok, render_tables  # noqa: E402
from src.t107.e1_rescore import revised_gold  # noqa: E402
from src.t107.program_exec import execute_any, tables_for  # noqa: E402

T107 = Path("research/results/T107")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"

PROMPT = """You are given a question and table(s) from a scientific document. Each table lists its column headers and rows with explicit row indices (r0, r1, ...). Use the column header paths and row labels exactly as shown.

Question: {q}

{tables}

Write a JSON program for the computation. Use exactly ONE of these operation schemas:
- {{"op":"lookup","table":T,"column":"<header path>","row":"<row label>"}}
- {{"op":"diff","table":T,"column":"<header path>","row_a":"<row label>","row_b":"<row label>"}}
- {{"op":"ratio","table":T,"column":"<header path>","row_a":"<row label>","row_b":"<row label>"}}
- {{"op":"sum"|"mean"|"max"|"min"|"count","table":T,"column":"<header path>","rows":["<row label>", ...]}}
- {{"op":"filter_count"|"filter_sum"|"filter_mean","table":T,"column":"<header path>","filters":[{{"column":"<header path>","op":">=","value":<number>}}]}}
- {{"op":"argmax_value"|"argmin_value","table":T,"column":"<search header path>","return_column":"<value header path>","filters":[...]}}
- {{"op":"argmax_row"|"argmin_row","table":T,"column":"<header path>","filters":[...]}}
- {{"op":"top2_ratio"|"top2_diff","table":T,"column":"<header path>","filters":[...]}}  (largest vs second-largest value)
- {{"op":"header_of","table":T,"row":"<row>","value":<number>}}  (column header under which the value appears)
- {{"op":"row_of_value","table":T,"column":"<header path>","value":<number>,"label_column":"c0"}}
- {{"op":"compare","table":T,"column":"<header path>","row_a":"<row>","row_b":"<row>","which":"higher"|"lower","label_column":"c0"}}
- {{"op":"chain_join","table_a":A,"column_a":"<header path>","agg_a":"argmin"|"argmax","entity_column_a":"c0","table_b":B,"entity_column_b":"c0","column_b":"<header path>","filters":[...]}}

Rules:
- A column may be its header path OR its index cN (e.g. "c3"); a row may be its label OR its index rN (e.g. "r14").
- If a filter threshold is relative to the column (e.g. "at least the column average"), write value "mean" (or "max"/"min"/"median").
- Use filter_sum for "total/sum", filter_mean for "average/mean", filter_count for "how many"; mean for "average/mean" of listed rows.
- Use top2_ratio/top2_diff for "largest to second-largest" / "second-largest".
- Use header_of for "under which column header"; compare for "which row has a higher/lower value"; chain_join for "find the row with the highest/lowest X in Table A, then look up that entity's Y in Table B".
- For a question asking for several items (e.g. "which X and which Y"), return a JSON array of programs.
- Do not answer a comparison with two bare lookups; use compare. Do not answer a cross-table lookup with bare lookups; use chain_join.
- Prefer one JSON object with op/rows; a JSON array of program objects is also accepted for multi-step sums.
- Return ONLY the JSON program, no explanation.

Example 1: "What is the total of column Cov for rows whose Cov is at least the column average?"
{{"op":"filter_sum","table":1,"column":"c6","filters":[{{"column":"c6","op":">=","value":"mean"}}]}}
Example 2: "What is the difference between the Year for row A and row B?"
{{"op":"diff","table":1,"column":"c1","row_a":"r4","row_b":"r9"}}
Example 3: "Add the counts in column c3 for rows r5 and r8."
{{"op":"sum","table":2,"column":"c3","rows":["r5","r8"]}}
Example 4: "What is the ratio of the largest to the second-largest value in column c4?"
{{"op":"top2_ratio","table":1,"column":"c4"}}
Example 5: "Which prefecture has the lowest MMT in Table 2, and what is its value in Table 3?"
{{"op":"chain_join","table_a":2,"column_a":"c2","agg_a":"argmin","entity_column_a":"c0","table_b":3,"entity_column_b":"c0","column_b":"c3"}}
Example 6: "Which cohort, r3 or r23, has the higher odds ratio in column c7?"
{{"op":"compare","table":2,"column":"c7","row_a":"r3","row_b":"r23","which":"higher","label_column":"c0"}}"""


def parse_program(raw):
    match = re.search(r"[\[{].*[\]}]", raw, re.S)
    if match:
        try:
            return json.loads(match.group(0)), "ok"
        except Exception:
            pass
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", raw):
        try:
            objs.append(json.loads(m.group(0)))
        except Exception:
            pass
    if objs:
        return objs, "recovered_objects"
    return None, "bad_json"


def select_rows(split, limit):
    split_data = json.load(open(T107 / "split.json"))
    docs = set(split_data["dev_docs"] if split == "dev" else split_data["heldout_docs"])
    rows = [json.loads(line) for line in open(T107 / "s1_binding_rows.jsonl")]
    keep_cases = {
        "multi_page_difference", "multi_page_ratio", "multi_page_aggregation",
        "multi_page_filtered_aggregation", "multi_page_condition_then_lookup",
        "multi_page_rank_comparison", "document_level_aggregation",
        "document_level_difference", "single_table_multi_hop",
    }
    import random
    rng = random.Random(20261222)
    rows = [r for r in rows if r.get("clean") and r["doc"] in docs
            and r["case_name"] in keep_cases
            and ";" not in str(r.get("answer", ""))
            and len(str(r.get("answer", ""))) <= 24]
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_name"], []).append(row)
    sample = []
    caps = {"multi_page_difference": 12, "multi_page_ratio": 8,
            "multi_page_aggregation": 12, "multi_page_filtered_aggregation": 12,
            "multi_page_condition_then_lookup": 8, "multi_page_rank_comparison": 6,
            "document_level_aggregation": 8, "document_level_difference": 6,
            "single_table_multi_hop": 10}
    for case, group in by_case.items():
        rng.shuffle(group)
        sample.extend(group[:caps.get(case, 8)])
    rng.shuffle(sample)
    return sample[:limit] if limit else sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="e3_program_compiler")
    parser.add_argument("--max-new", type=int, default=320)
    parser.add_argument("--qids-file", default=None)
    parser.add_argument("--hints-file", default=None)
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
        all_rows = rows_for_qids(args.qids_file)
    else:
        all_rows = select_rows(args.split, 0)
    rows = [r for r in all_rows if r["qid"] not in done][: args.limit]
    print(f"todo {len(rows)} (done {len(done)})", flush=True)
    if not rows:
        return

    gold_map = revised_gold()
    hints_map = json.load(open(args.hints_file)) if args.hints_file else {}
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    kwargs = {"dtype": torch.bfloat16, "device_map": args.device}
    if "Qwen3.5" in args.model:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    print("loaded", flush=True)

    with out_path.open("a") as fh:
        for i, row in enumerate(rows):
            tables_text, total_chars = render_tables(row["doc"], row["gold_tables"])
            if total_chars > 30000:
                fh.write(json.dumps({"qid": row["qid"], "skipped": "too_long"}) + "\n")
                fh.flush()
                continue
            hints = ""
            if hints_map.get(row["qid"]):
                lines = []
                for h in hints_map[row["qid"]][:15]:
                    lines.append(
                        f"[{h['t']},{h['r']},{h['c']}] value={h['raw']} | "
                        f"row: {h['row_key'][:100]} | col: {h['col_key'][:80]}")
                hints = ("\n\nRetriever hints (top candidate cells; not guaranteed correct):\n"
                         + "\n".join(lines))
            prompt = PROMPT.format(q=row["question"], tables=tables_text) + hints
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
            program, pstatus = parse_program(raw)
            result = {"value": None, "evidence": [], "status": "no_program"}
            if program is not None:
                result = execute_any(program, tables_for(row["doc"]), row["question"])
            gold_cells = gold_map.get(row["qid"], set())
            ev = {(c["t"], c["r"], c["c"]) for c in result.get("evidence", [])}
            inter = len(ev & gold_cells)
            rec = {
                "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
                "question": row["question"], "gold_answer": row["answer"],
                "program": program, "program_status": pstatus,
                "exec_status": result.get("status"), "value": result.get("value"),
                "evidence": sorted(ev), "n_evidence": len(ev),
                "n_gold": len(gold_cells),
                "evidence_recall": (inter / len(gold_cells)) if gold_cells else None,
                "evidence_precision": (inter / len(ev)) if ev else None,
                "evidence_exact": bool(ev) and ev == gold_cells,
                "answer_ok": answer_ok(result.get("value"), row["answer"]),
                "seconds": round(time.time() - t0, 1),
                "raw": raw[:1200],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{i+1}/{len(rows)} {row['qid']} {rec['exec_status']} "
                  f"ans_ok={rec['answer_ok']} ev_exact={rec['evidence_exact']} "
                  f"{rec['seconds']}s", flush=True)

    records = [json.loads(line) for line in open(out_path)]
    records = [r for r in records if "exec_status" in r]
    summary = {
        "n": len(records),
        "exec_ok": sum(r["exec_status"] == "ok" for r in records),
        "answer_ok": sum(r["answer_ok"] is True for r in records),
        "answer_scored": sum(r["answer_ok"] is not None for r in records),
        "evidence_exact": sum(r["evidence_exact"] for r in records),
        "exec_status": dict(collections.Counter(r["exec_status"] for r in records)),
        "by_case": {},
    }
    for case, group in collections.Counter(r["case_name"] for r in records).items():
        sub = [r for r in records if r["case_name"] == case]
        summary["by_case"][case] = {
            "n": len(sub),
            "exec_ok": sum(r["exec_status"] == "ok" for r in sub),
            "answer_ok": sum(r["answer_ok"] is True for r in sub),
            "evidence_exact": sum(r["evidence_exact"] for r in sub),
        }
    (T107 / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()