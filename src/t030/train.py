"""T030 matched-budget, answer-only SFT of local Qwen3.5 LoRA adapters.

Both data conditions use exactly the same cross-entropy objective. No pairwise
loss is implemented. Imports/loading are lazy so --help and data checks are CPU
only. Training itself is an explicit CLI operation and never runs on import.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import time

MODEL_PATH = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions():
    result = {}
    for name in ("torch", "transformers", "peft", "accelerate", "safetensors", "flash-linear-attention", "causal-conv1d"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def read_rows(path):
    path = Path(path).resolve()
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for field in ("id", "image_path", "prompt", "answer"):
            if field not in row or not isinstance(row[field], str):
                raise ValueError(f"{path}:{line_no}: expected string {field}")
        if not row["answer"].strip():
            raise ValueError(f"{row['id']}: empty answer")
        json.loads(row["answer"])
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        row["image_path"] = str(image_path.resolve())
        rows.append(row)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Dataset must contain nonempty, unique IDs")
    # Preserve generated row order: both arms share the same base-table order.
    return rows


def load_processor(model_path=MODEL_PATH, max_pixels=512 * 512):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 256 * 256, "longest_edge": max_pixels}
    return processor


def row_messages(row):
    return [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": row["prompt"]}
    ]}]


def encode_row(processor, row, max_length=4096):
    """Native template, exact prompt prefix, targets = answer plus end-of-turn.

    Returns only target-position logits indices. This avoids materializing
    prompt_length x 248,320 logits and provides the same answer-only CE.
    """
    import torch
    from PIL import Image
    messages = row_messages(row)
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = processor.apply_chat_template(
        messages + [{"role": "assistant", "content": row["answer"]}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )
    if not full_text.startswith(prompt_text):
        raise ValueError(f"{row['id']}: native template does not preserve prompt prefix")
    with Image.open(row["image_path"]) as opened:
        image = opened.convert("RGB")
    encoded = processor(text=[full_text], images=[image], return_tensors="pt")
    prompt = processor(text=[prompt_text], images=[image], return_tensors="pt")
    ids = encoded["input_ids"]
    start = prompt["input_ids"].shape[1]
    if not torch.equal(ids[:, :start], prompt["input_ids"]):
        raise ValueError(f"{row['id']}: tokenized prompt is not an exact prefix")
    if ids.shape[1] > max_length:
        raise ValueError(f"{row['id']}: {ids.shape[1]} tokens exceed {max_length}; truncation is forbidden")
    eos_positions = (ids[0, start:] == processor.tokenizer.eos_token_id).nonzero().flatten()
    if len(eos_positions) != 1:
        raise ValueError(f"{row['id']}: expected exactly one target end-of-turn")
    end = start + int(eos_positions[0]) + 1
    if end <= start + 1:
        raise ValueError(f"{row['id']}: no answer tokens")
    targets = ids[:, start:end].clone()
    prediction_positions = torch.arange(start - 1, end - 1, dtype=torch.long)
    return dict(encoded), targets, prediction_positions, {
        "id": row["id"], "sequence_tokens": ids.shape[1],
        "prompt_tokens": start, "target_tokens": end - start,
        "image_grid_thw": encoded["image_grid_thw"].tolist(),
    }


def lora_targets(model, last_n_layers=8):
    import torch
    count = model.config.text_config.num_hidden_layers
    if not 1 <= last_n_layers <= count:
        raise ValueError(f"last_n_layers must be 1..{count}")
    pattern = re.compile(
        r"model\.language_model\.layers\.(\d+)\."
        r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
        r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|"
        r"mlp\.(?:gate_proj|up_proj|down_proj))$"
    )
    targets = []
    for name, module in model.named_modules():
        match = pattern.fullmatch(name)
        if match and int(match.group(1)) >= count - last_n_layers and isinstance(module, torch.nn.Linear):
            targets.append(name)
    if not targets:
        raise ValueError("No language-only LoRA target modules matched")
    return targets


def attach_lora(base, rank=8, last_n_layers=8, checkpointing=True):
    from peft import LoraConfig, TaskType, get_peft_model
    targets = lora_targets(base, last_n_layers)
    base.config.text_config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=2 * rank,
        lora_dropout=0.0, bias="none", target_modules=targets,
    ))
    if checkpointing:
        # Non-reentrant checkpointing supports trainable LoRA parameters even
        # when the incoming hidden states have requires_grad=False.
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # transformers 5.17 installs embedding-grad hooks automatically. Remove
        # these to avoid backpropagating through the frozen prefix/visual tower.
        base.disable_input_require_grads()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name or ".language_model.layers." not in name for name, _ in trainable):
        raise ValueError("Only language-layer LoRA weights may be trainable")
    return model, targets


def load_model(model_path=MODEL_PATH, device="cuda:0", adapter_path=None, adapter_name="default"):
    """Shared eval loader. Load extra adapters with model.load_adapter(...).

    For a fixed base merger, use `with model.disable_adapter(): ...` around
    generation. The returned processor has the same image budget as training.
    """
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": device}, attn_implementation="sdpa",
    )
    if adapter_path is not None:
        from peft import PeftModel
        base = PeftModel.from_pretrained(
            base, adapter_path, adapter_name=adapter_name, is_trainable=False,
            local_files_only=True,
        )
    return base, load_processor(model_path)


def target_loss(model, encoded, targets, prediction_positions):
    import torch.nn.functional as F
    outputs = model(**encoded, logits_to_keep=prediction_positions, use_cache=False)
    # No labels are passed to HF: the explicit predecessor positions already
    # perform the causal shift, and prompts/vision tokens never enter the loss.
    return F.cross_entropy(outputs.logits.float().reshape(-1, outputs.logits.shape[-1]), targets.reshape(-1))


def freeze_records(paths):
    records = []
    for raw in paths:
        path = Path(raw).resolve()
        payload = json.loads(path.read_text())
        if not payload:
            raise ValueError(f"Empty frozen manifest: {path}")
        records.append({"path": str(path), "sha256": sha256(path)})
    return records


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", required=True)
    result.add_argument("--output", required=True)
    result.add_argument("--model", default=MODEL_PATH)
    result.add_argument("--max-steps", type=int, default=64)
    result.add_argument("--seed", type=int, default=2030)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--grad-accum", type=int, default=4)
    result.add_argument("--lr", type=float, default=1e-4)
    result.add_argument("--rank", type=int, default=8)
    result.add_argument("--last-n-layers", type=int, default=8)
    result.add_argument("--max-length", type=int, default=4096)
    result.add_argument("--max-pixels", type=int, default=512 * 512)
    result.add_argument("--eval-manifest", default=str(ROOT / "research/results/T030/freeze.json"))
    result.add_argument("--selection", default=str(ROOT / "research/results/T030/selection.json"))
    result.add_argument("--dry-run", action="store_true", help="CPU-only encode all rows; do not load weights or train")
    return result


def main():
    args = parser().parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if os.environ["CUDA_VISIBLE_DEVICES"] != "0" or args.device not in ("cuda", "cuda:0"):
            raise ValueError("T030 training is restricted to physical GPU 0: CUDA_VISIBLE_DEVICES=0 --device cuda:0")
    if min(args.max_steps, args.grad_accum, args.rank, args.last_n_layers) <= 0:
        raise ValueError("Steps, accumulation, rank, and layer count must be positive")
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    rows = read_rows(args.data)
    processor = load_processor(args.model, args.max_pixels)
    if args.dry_run:
        stats = [encode_row(processor, row, args.max_length)[3] for row in rows]
        print(json.dumps({"dry_run": True, "rows": len(rows), "data_sha256": sha256(args.data),
            "max_sequence_tokens": max(s["sequence_tokens"] for s in stats),
            "target_tokens": sum(s["target_tokens"] for s in stats),
            "versions": versions(), "cuda_initialized": torch.cuda.is_initialized()}, indent=2))
        return
    frozen = freeze_records([args.eval_manifest, args.selection])
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {output}")
    # All checks above are CPU/file-only. CUDA starts only after this point.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("Full 9B training requires explicit CUDA device; use --dry-run for CPU")
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(args.seed)
    base, _ = load_model(args.model, str(device))
    model, targets = attach_lora(base, args.rank, args.last_n_layers)
    model.train()
    # The frozen vision tower has no train-time stochastic behavior in this run.
    base.model.visual.eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    manifest = {"config": vars(args), "data_sha256": sha256(args.data), "rows": len(rows),
        "frozen_manifests": frozen, "versions": versions(), "target_modules": targets,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "objective": "mean_answer_token_cross_entropy_per_example_including_end_of_turn",
        "model_config_sha256": sha256(Path(args.model) / "config.json"),
        "train_script_sha256": sha256(__file__), "actual_samples": args.max_steps * args.grad_accum,
        "cuda_device": torch.cuda.get_device_name(device), "status": "running"}
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.monotonic()
    order, cursor, epoch = [], 0, -1
    optimizer.zero_grad(set_to_none=True)
    with (output / "train_log.jsonl").open("w", buffering=1) as log:
        for step in range(args.max_steps):
            losses, ids, token_count = [], [], 0
            for _ in range(args.grad_accum):
                if cursor == len(order):
                    epoch += 1
                    order = list(range(len(rows)))
                    random.Random(args.seed + epoch).shuffle(order)
                    cursor = 0
                row = rows[order[cursor]]
                cursor += 1
                encoded, labels, positions, stats = encode_row(processor, row, args.max_length)
                encoded = {key: value.to(device) for key, value in encoded.items()}
                loss = target_loss(model, encoded, labels.to(device), positions.to(device))
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Nonfinite loss at step {step + 1}, {row['id']}")
                losses.append(float(loss.detach()))
                ids.append(row["id"])
                token_count += stats["target_tokens"]
                (loss / args.grad_accum).backward()
                del encoded, labels, positions, loss
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            if step == 0 and not any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in parameters):
                raise RuntimeError("No nonzero LoRA gradients; refusing a no-op training run")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = {"step": step + 1, "loss": sum(losses) / len(losses),
                "grad_norm": float(grad_norm), "ids": ids, "target_tokens": token_count,
                "elapsed_seconds": time.monotonic() - start_time,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
            line = json.dumps(record)
            log.write(line + "\n")
            print(line, flush=True)
    if freeze_records([args.eval_manifest, args.selection]) != frozen:
        raise RuntimeError("Frozen evaluation manifests changed during training")
    model.save_pretrained(output, safe_serialization=True, save_embedding_layers=False)
    processor.save_pretrained(output)
    manifest.update(status="complete", completed_steps=args.max_steps,
                    elapsed_seconds=time.monotonic() - start_time)
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
