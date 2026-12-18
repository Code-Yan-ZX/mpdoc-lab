"""LoRA SFT for deletion-completion: predict missing evidence pages from partial context."""
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

ROOT = Path("research/results/T104")
MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
MAX_LEN = 5120


class DS(Dataset):
    def __init__(self, path):
        limit = int(os.environ.get("LIMIT", "0"))
        self.rows = [json.loads(l) for l in open(path)]
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


@dataclass
class Collator:
    proc: object

    def __call__(self, batch):
        texts, prompts = [], []
        for r in batch:
            target = json.dumps(r["target"], ensure_ascii=False)
            msgs = [{"role": "user", "content": [{"type": "text", "text": r["prompt"]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": target}]}]
            texts.append(self.proc.apply_chat_template(msgs, tokenize=False))
            prompts.append(self.proc.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True))
        enc = self.proc(text=texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=MAX_LEN)
        pen = self.proc(text=prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=MAX_LEN)
        labels = enc["input_ids"].clone()
        for i in range(labels.shape[0]):
            n = int(pen["attention_mask"][i].sum())
            labels[i, :n] = -100
        labels[enc["attention_mask"] == 0] = -100
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "labels": labels}


def main():
    from transformers import (AutoProcessor, AutoModelForImageTextToText,
                              Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    train = DS(ROOT / "completion_train.jsonl")
    dev = DS(ROOT / "completion_dev.jsonl")
    args = TrainingArguments(
        output_dir="research/results/T104/completion_ckpt",
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        num_train_epochs=int(os.environ.get("EPOCHS", "2")),
        learning_rate=1e-4, warmup_ratio=0.03, lr_scheduler_type="cosine",
        logging_steps=20, save_strategy="epoch", bf16=True,
        gradient_checkpointing=True, report_to=[], remove_unused_columns=False,
        dataloader_num_workers=2, max_grad_norm=1.0,
        max_steps=int(os.environ.get("MAX_STEPS", "-1")))
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      data_collator=Collator(proc))
    trainer.train()
    trainer.save_model("research/results/T104/completion_lora")
    proc.save_pretrained("research/results/T104/completion_lora")
    print("saved")


if __name__ == "__main__":
    main()