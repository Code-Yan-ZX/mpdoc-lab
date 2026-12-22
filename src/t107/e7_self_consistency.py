"""T107 E7: execution-verified self-consistency over sampled typed programs.

For each question, sample K programs from the LLM (temperature > 0), execute each with the
deterministic executor, and vote over the executed answers. Measures whether execution
provides a reliable verification signal (accuracy when samples agree vs disagree) and
whether voting beats the greedy single program.

Run (GPU 2/3):
  PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 CUDA_VISIBLE_DEVICES=2 \
    python -m src.t107.e7_self_consistency --qids-file common_dev_20.json --k 3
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

from src.t107.e3_program_compiler import PROMPT, parse_program
from src.t107.e1_llm_binding import render_tables
from src.t107.program_exec import execute_any, tables_for
from src.t107.common_sample import rows_for_qids

T107 = Path("research/results/T107")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"


def norm_answer(v):
    if isinstance(v, (int, float)):
        return ("num", round(float(v), 4))
    return ("txt", re.sub(r"\W+", " ", str(v).lower()).strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qids-file", default="common_dev_20.json")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="e7_self_consistency")
    parser.add_argument("--max-new", type=int, default=320)
    args = parser.parse_args()
    rows = rows_for_qids(T107 / args.qids_file)
    print("questions", len(rows), flush=True)

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    kwargs = {"dtype": torch.bfloat16, "device_map": args.device}
    if "Qwen3.5" in args.model:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    print("loaded", flush=True)
    out_path = T107 / f"{args.out}.jsonl"
    with out_path.open("w") as fh:
        for i, row in enumerate(rows):
            tables_text, _ = render_tables(row["doc"], row["gold_tables"])
            prompt = PROMPT.format(q=row["question"], tables=tables_text)
            message = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = processor(text=message, return_tensors="pt").to(model.device)
            samples = []
            t0 = time.time()
            for k in range(args.k):
                with torch.no_grad():
                    if args.temperature > 0:
                        generated = model.generate(
                            **inputs, max_new_tokens=args.max_new, do_sample=True,
                            temperature=args.temperature, top_p=0.9)
                    else:
                        generated = model.generate(
                            **inputs, max_new_tokens=args.max_new, do_sample=False)
                raw = processor.tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                program, pstatus = parse_program(raw)
                res = execute_any(program, tables_for(row["doc"]), row["question"]) \
                    if program is not None else {"value": None, "evidence": [], "status": "no_program"}
                samples.append({
                    "program": program, "program_status": pstatus,
                    "exec_status": res.get("status"), "value": res.get("value"),
                    "evidence": [[c["t"], c["r"], c["c"]] for c in res.get("evidence", [])],
                    "raw": raw[:500],
                })
            valid = [s for s in samples if s["exec_status"] in ("ok", "ok_text")
                     and s["value"] is not None]
            votes = collections.Counter(norm_answer(s["value"]) for s in valid)
            majority, count = (votes.most_common(1)[0] if votes else (None, 0))
            # representative value: first sample with the majority key
            maj_value = None
            for s in valid:
                if majority is not None and norm_answer(s["value"]) == majority:
                    maj_value = s["value"]
                    break
            rec = {
                "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
                "question": row["question"], "gold_answer": row["answer"],
                "samples": samples, "n_valid": len(valid),
                "majority_count": count, "agreement": count / max(1, len(valid)),
                "majority_value": maj_value,
                "majority_evidence": next((s["evidence"] for s in valid
                                           if majority is not None
                                           and norm_answer(s["value"]) == majority), []),
                "seconds": round(time.time() - t0, 1),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{i+1}/{len(rows)} {row['qid']} valid={len(valid)} agree={rec['agreement']:.2f} "
                  f"maj={maj_value} gold={row['answer']}", flush=True)


if __name__ == "__main__":
    main()