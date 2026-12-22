"""Evaluate the LoRA program inducer on FinQA dev or PubTables held-out.

Run (GPU):
  python -m src.t107.eval_program_inducer --split finqa_dev
  python -m src.t107.eval_program_inducer --split pubtables_held --qids-file common_held_60.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from src.t107.e3_program_compiler import parse_program
from src.t107.grid_render import render_grid_list
from src.t107.program_exec import execute, execute_any, tables_for
from src.t107.common_rescore import full_answer_ok
from src.t107.e1_rescore import revised_gold
from src.t107.train_program_inducer import MODEL, OUT_DIR, T107
from src.t107.inducer_prompts import get_prompt


def load_model(model_path, adapter):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    proc = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda:0")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, proc


def generate(proc, model, prompt):
    import torch
    msg = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = proc(text=msg, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    return proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                 skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="finqa_dev",
                        choices=["finqa_dev", "pubtables_held"])
    parser.add_argument("--qids-file", default="common_held_60.json")
    parser.add_argument("--adapter", default=OUT_DIR)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--prompt", default="full", choices=["full", "compact"])
    parser.add_argument("--cell-chars", type=int, default=80)
    args = parser.parse_args()
    out_name = args.out or f"inducer_eval_{args.split}"
    out_path = T107 / f"{out_name}.jsonl"
    PROMPT_T = get_prompt(args.prompt)
    model, proc = load_model(args.model, args.adapter)
    print("loaded", flush=True)
    if args.split == "finqa_dev":
        records = [json.loads(l) for l in open(T107 / "finqa_convert_dev.jsonl")]
        if args.limit:
            records = records[: args.limit]
        with out_path.open("w") as fh:
            for i, rec in enumerate(records):
                grid = {"grid_con": rec["grid"], "original_markup": ""}
                prompt = PROMPT_T.format(
                    q=rec["question"],
                    tables=render_grid_list([grid], cell_chars=args.cell_chars))
                raw = generate(proc, model, prompt)
                program, pstatus = parse_program(raw)
                res = execute(program, [grid]) if program is not None else {
                    "value": None, "status": "no_program"}
                ok = full_answer_ok(res.get("value"), rec["exe_ans"])
                row = {"qid": rec["qid"], "question": rec["question"],
                       "gold_program": rec["program"], "pred_program": program,
                       "status": res.get("status"), "value": res.get("value"),
                       "gold": rec["exe_ans"], "ok": ok, "raw": raw[:300]}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if (i + 1) % 20 == 0:
                    print(f"{i+1}/{len(records)} ok? {ok}", flush=True)
        rows = [json.loads(l) for l in open(out_path)]
        summary = {"n": len(rows), "ok": sum(r["ok"] for r in rows),
                   "exec_ok": sum(r["status"] == "ok" for r in rows)}
        (T107 / f"{out_name}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary, indent=1))
        return

    # PubTables held-out
    from src.t107.common_sample import rows_for_qids
    rows = rows_for_qids(T107 / args.qids_file)
    if args.limit:
        rows = rows[: args.limit]
    gm = revised_gold()
    with out_path.open("w") as fh:
        for i, row in enumerate(rows):
            tables = tables_for(row["doc"])
            grids = [{"grid_con": tables[t - 1]["grid_con"],
                      "original_markup": tables[t - 1].get("original_markup", "")}
                     for t in row["gold_tables"]]
            prompt = PROMPT_T.format(
                q=row["question"],
                tables=render_grid_list(grids, cell_chars=args.cell_chars))
            raw = generate(proc, model, prompt)
            program, pstatus = parse_program(raw)
            res = execute_any(program, tables, row["question"]) if program is not None \
                else {"value": None, "evidence": [], "status": "no_program"}
            ev = {(c["t"], c["r"], c["c"]) for c in res.get("evidence", [])}
            rec = {"qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
                   "question": row["question"], "gold_answer": row["answer"],
                   "pred_program": program, "status": res.get("status"),
                   "value": res.get("value"),
                   "ok": full_answer_ok(res.get("value"), row["answer"]),
                   "evidence_exact": bool(ev) and ev == gm.get(row["qid"], set()),
                   "raw": raw[:300]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{i+1}/{len(rows)} {row['qid']} {rec['status']} ok={rec['ok']}", flush=True)
    records = [json.loads(l) for l in open(out_path)]
    summary = {"n": len(records), "ok": sum(r["ok"] for r in records),
               "evidence_exact": sum(r["evidence_exact"] for r in records),
               "status": dict(collections.Counter(r["status"] for r in records))}
    (T107 / f"{out_name}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()