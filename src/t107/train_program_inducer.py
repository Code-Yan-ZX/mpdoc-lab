"""Train a LoRA typed program inducer (Qwen2.5-VL-3B) on converted FinQA programs plus
PubTables dev gold programs.

Input: question + table listing (same serializer as the E3 interface); target: JSON typed
program. Saved adapter: /DataDisk1/yzx/doct/artifacts/T107/lora_program_inducer

Run (GPU):
  python -m src.t107.train_program_inducer --epochs 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.t107.grid_render import render_grid_list
from src.t107.inducer_prompts import FULL_PROMPT, get_prompt

T107 = Path("research/results/T107")
MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
OUT_DIR = "/DataDisk1/yzx/doct/artifacts/T107/lora_program_inducer"
MAXLEN = 2048

INDUCER_PROMPT = FULL_PROMPT


class JSONLDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class ProgramCollator:
    def __init__(self, proc, maxlen=MAXLEN):
        self.proc = proc
        self.maxlen = maxlen

    def __call__(self, batch):
        texts, prompts = [], []
        for r in batch:
            target = json.dumps(r["program"], ensure_ascii=False)
            msgs = [
                {"role": "user", "content": [{"type": "text", "text": r["prompt"]}]},
                {"role": "assistant", "content": [{"type": "text", "text": target}]},
            ]
            texts.append(self.proc.apply_chat_template(msgs, tokenize=False))
            prompts.append(self.proc.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True))
        enc = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True,
                        max_length=self.maxlen)
        pen = self.proc(text=prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=self.maxlen)
        labels = enc["input_ids"].clone()
        for i in range(labels.shape[0]):
            n = int(pen["attention_mask"][i].sum())
            labels[i, :n] = -100
        labels[enc["attention_mask"] == 0] = -100
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "labels": labels}


def build_pt_rows(repeat=4, prompt_template=None, cell_chars=80):
    from src.t107.s1_binding_benchmark import tables_for
    from src.t107.program_exec import execute_any, tables_for as tf
    from src.t107.common_rescore import full_answer_ok
    s1 = {json.loads(l)["qid"]: json.loads(l)
          for l in open(T107 / "s1_binding_rows.jsonl")}
    items = {}
    if (T107 / "program_data.jsonl").exists():
        for line in open(T107 / "program_data.jsonl"):
            rec = json.loads(line)
            if rec.get("split") != "dev":
                continue
            items[rec["qid"]] = (rec["question"], rec["program"], rec["gold_answer"])
    # add verified zero-shot 9B dev programs (dict programs only)
    if (T107 / "e3_program_compiler_v2.jsonl").exists():
        for line in open(T107 / "e3_program_compiler_v2.jsonl"):
            rec = json.loads(line)
            qid = rec.get("qid")
            if qid in items or qid not in s1 or not isinstance(rec.get("program"), dict):
                continue
            base = s1[qid]
            res = execute_any(rec["program"], tf(base["doc"]), base["question"])
            if full_answer_ok(res.get("value"), base["answer"]):
                items[qid] = (base["question"], rec["program"], base["answer"])
    rows = []
    for qid, (question, program, answer) in items.items():
        base = s1[qid]
        ts = tables_for(base["doc"])
        grids = [{"grid_con": ts[t - 1]["grid_con"],
                  "original_markup": ts[t - 1].get("original_markup", "")}
                 for t in base["gold_tables"]]
        prompt = (prompt_template or INDUCER_PROMPT).format(
            q=question, tables=render_grid_list(grids, cell_chars=cell_chars))
        if len(prompt) > 6500:
            continue
        for _ in range(repeat):
            rows.append({"prompt": prompt, "program": program, "source": "pubtables",
                         "qid": qid, "question": question, "answer": answer})
    return rows


def build_rows(only_pt=False, prompt_template=None, cell_chars=80):
    if only_pt:
        return build_pt_rows(prompt_template=prompt_template, cell_chars=cell_chars)
    rows = []
    # FinQA converted train
    for line in open(T107 / "finqa_convert_train.jsonl"):
        rec = json.loads(line)
        grid = {"grid_con": rec["grid"], "original_markup": ""}
        tables = render_grid_list([grid], cell_chars=cell_chars)
        rows.append({
            "prompt": (prompt_template or INDUCER_PROMPT).format(
                q=rec["question"], tables=tables),
            "program": rec["program"], "source": "finqa", "qid": rec["qid"],
            "question": rec["question"], "answer": rec["answer"],
        })
    # PubTables dev gold programs (from program_data.jsonl, split == dev)
    meta = {}
    if (T107 / "program_data.jsonl").exists():
        from src.t107.s1_binding_benchmark import tables_for
        s1 = {json.loads(l)["qid"]: json.loads(l)
              for l in open(T107 / "s1_binding_rows.jsonl")}
        for line in open(T107 / "program_data.jsonl"):
            rec = json.loads(line)
            if rec.get("split") != "dev":
                continue
            base = s1.get(rec["qid"])
            if base is None:
                continue
            grids = [{"grid_con": tables_for(base["doc"])[t - 1]["grid_con"],
                      "original_markup": tables_for(base["doc"])[t - 1].get("original_markup", "")}
                     for t in base["gold_tables"]]
            tables = render_grid_list(grids, cell_chars=cell_chars)
            prompt = (prompt_template or INDUCER_PROMPT).format(
                q=rec["question"], tables=tables)
            if len(prompt) > 6500:
                continue  # avoid truncating the target on very large tables
            for _ in range(3):
                rows.append({
                    "prompt": prompt,
                    "program": rec["program"], "source": "pubtables", "qid": rec["qid"],
                    "question": rec["question"], "answer": rec["gold_answer"],
                })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--only-pt", action="store_true")
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--prompt", default="full", choices=["full", "compact"])
    parser.add_argument("--cell-chars", type=int, default=80)
    parser.add_argument("--max-len", type=int, default=2048)
    args = parser.parse_args()
    prompt_template = get_prompt(args.prompt)
    rows = build_rows(only_pt=args.only_pt, prompt_template=prompt_template,
                      cell_chars=args.cell_chars)
    print("train examples", len(rows),
          "sources", {s: sum(1 for r in rows if r["source"] == s)
                      for s in {r["source"] for r in rows}}, flush=True)

    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model
    proc = AutoProcessor.from_pretrained(args.model)
    keep = []
    for r in rows:
        n = (len(proc.tokenizer(r["prompt"]).input_ids)
             + len(proc.tokenizer(json.dumps(r["program"])).input_ids))
        if n <= args.max_len - 100:
            keep.append(r)
    rows = keep
    print("after length filter", len(rows),
          {s: sum(1 for r in rows if r["source"] == s)
           for s in {r["source"] for r in rows}}, flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    training_args = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=2,
        gradient_accumulation_steps=4, num_train_epochs=args.epochs,
        learning_rate=1e-4, warmup_ratio=0.05, logging_steps=20,
        save_strategy="no", bf16=True, gradient_checkpointing=True,
        report_to=[], remove_unused_columns=False, max_grad_norm=1.0)
    Trainer(model=model, args=training_args, train_dataset=JSONLDataset(rows),
            data_collator=ProgramCollator(proc, maxlen=args.max_len)).train()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    proc.save_pretrained(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()