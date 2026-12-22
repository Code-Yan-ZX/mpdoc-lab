"""T107 E8: execution-feedback program repair.

Reuses the single-pass program-compiler outputs; for each question whose program fails to
execute (or produces no value) with the current executor, sends the failure status, previous
program and table listing back to the LLM and asks for a corrected program. The repaired
program is executed deterministically. Measures rescue/regression vs single pass.

Run (GPU 2/3):
  PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 CUDA_VISIBLE_DEVICES=2 \
    python -m src.t107.e8_exec_repair --qids-file common_dev_60.json \
      --source e3_program_compiler_v2.jsonl --out e8_exec_repair
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from src.t107.e3_program_compiler import PROMPT, parse_program
from src.t107.e1_llm_binding import render_tables
from src.t107.program_exec import execute_any, tables_for
from src.t107.common_sample import rows_for_qids
from src.t107.common_rescore import full_answer_ok

T107 = Path("research/results/T107")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qids-file", default="common_dev_60.json")
    parser.add_argument("--source", default="e3_program_compiler_v2.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="e8_exec_repair")
    parser.add_argument("--max-new", type=int, default=320)
    args = parser.parse_args()

    qids = set(json.load(open(T107 / args.qids_file))["qids"])
    rows = {json.loads(l)["qid"]: json.loads(l)
            for l in open(T107 / args.source)}
    meta = {r["qid"]: r for r in rows_for_qids(T107 / args.qids_file)}
    rows = [r for q, r in rows.items() if q in qids]
    for r in rows:
        r["gold_tables"] = meta[r["qid"]]["gold_tables"]
    todo = []
    for row in rows:
        res = execute_any(row["program"], tables_for(row["doc"]), row["question"]) \
            if row.get("program") is not None else {"value": None, "status": "no_program"}
        status = res.get("status")
        if status not in ("ok", "ok_text") or res.get("value") is None:
            todo.append((row, res))
    print("questions", len(rows), "to repair", len(todo), flush=True)
    out_path = T107 / f"{args.out}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                pass
    todo = [(r, res) for r, res in todo if r["qid"] not in done]
    print("todo after resume", len(todo), flush=True)
    if not todo:
        return

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    kwargs = {"dtype": torch.bfloat16, "device_map": args.device}
    if "Qwen3.5" in args.model:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    print("loaded", flush=True)

    with out_path.open("a") as fh:
        for i, (row, first_res) in enumerate(todo):
            tables_text, _ = render_tables(row["doc"], row["gold_tables"])
            base_prompt = PROMPT.format(q=row["question"], tables=tables_text)
            prev = row.get("program")
            if prev is None:
                prev_text = str(row.get("raw", ""))[:600]
            else:
                prev_text = json.dumps(prev, ensure_ascii=False)
            prompt = (base_prompt + "\n\nA previous program failed:\n" + prev_text
                      + f"\nExecution status: {first_res.get('status')}\n"
                      + "Return ONLY a corrected JSON program, no explanation.")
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
            res = execute_any(program, tables_for(row["doc"]), row["question"]) \
                if program is not None else {"value": None, "status": "no_program"}
            rec = {
                "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
                "question": row["question"], "gold_answer": row["gold_answer"],
                "first_program": prev, "first_status": first_res.get("status"),
                "first_value": first_res.get("value"),
                "first_ok": full_answer_ok(first_res.get("value"), row["gold_answer"]),
                "repaired_program": program, "repaired_status": res.get("status"),
                "repaired_value": res.get("value"),
                "repaired_ok": full_answer_ok(res.get("value"), row["gold_answer"]),
                "seconds": round(time.time() - t0, 1), "raw": raw[:500],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{i+1}/{len(todo)} {row['qid']} {rec['first_status']}->"
                  f"{rec['repaired_status']} first={rec['first_ok']} "
                  f"repaired={rec['repaired_ok']}", flush=True)

    records = [json.loads(line) for line in open(out_path)]
    summary = {
        "n_to_repair": len(records),
        "first_ok": sum(r["first_ok"] for r in records),
        "repaired_ok": sum(r["repaired_ok"] for r in records),
        "rescues": sum(1 for r in records if r["repaired_ok"] and not r["first_ok"]),
        "regressions": sum(1 for r in records if r["first_ok"] and not r["repaired_ok"]),
    }
    (T107 / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()