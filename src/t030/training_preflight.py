"""CPU-only local-model/processor/LoRA and gradient preflight for T030."""
from __future__ import annotations

import argparse
import copy
import json
import os

if __package__:
    from .train import MODEL_PATH, attach_lora, encode_row, load_processor, read_rows, sha256, target_loss, versions
else:
    from train import MODEL_PATH, attach_lora, encode_row, load_processor, read_rows, sha256, target_loss, versions


def tiny_backward(config):
    """Exercise frozen-prefix + non-reentrant checkpointing on a tiny model.

    This validates gradient plumbing, including PyTorch delta-rule fallback;
    it does not estimate GPU memory or claim a full-size GPU smoke test.
    """
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    config = copy.deepcopy(config)
    text = config.text_config
    config.dtype = text.dtype = config.vision_config.dtype = torch.float32
    text.hidden_size, text.intermediate_size = 32, 64
    text.num_hidden_layers = 4
    text.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 2, 1, 16
    text.linear_num_key_heads, text.linear_num_value_heads = 1, 2
    text.linear_key_head_dim, text.linear_value_head_dim = 16, 16
    text.vocab_size = 256
    text.rope_parameters["mrope_section"] = [2, 3, 3]
    vision = config.vision_config
    vision.hidden_size, vision.intermediate_size, vision.out_hidden_size = 32, 64, 32
    vision.depth, vision.num_heads = 1, 2
    config.image_token_id, config.video_token_id = 250, 251
    config.vision_start_token_id, config.vision_end_token_id = 252, 253
    torch.manual_seed(2030)
    base = Qwen3_5ForConditionalGeneration(config)
    model, targets = attach_lora(base, rank=2, last_n_layers=2)
    model.train()
    observed = {}
    def capture(name):
        def hook(module, inputs, output):
            observed[name] = bool(output.requires_grad)
        return hook
    hooks = [base.model.language_model.layers[i].register_forward_hook(capture(str(i))) for i in (0, 1, 2)]
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
              "attention_mask": torch.ones(1, 8, dtype=torch.long)}
    loss = target_loss(model, inputs, torch.tensor([[7, 8]]), torch.tensor([5, 6]))
    loss.backward()
    for hook in hooks:
        hook.remove()
    nonzero = [name for name, p in model.named_parameters()
               if p.requires_grad and p.grad is not None and bool(p.grad.abs().sum() > 0)]
    wrong = [name for name, p in model.named_parameters() if not p.requires_grad and p.grad is not None]
    assert nonzero and not wrong, (nonzero, wrong)
    assert observed["0"] is False and observed["1"] is False and observed["2"] is True, observed
    return {"loss": float(loss.detach()), "nonzero_lora_gradient_tensors": len(nonzero),
            "target_module_count": len(targets), "layer_output_requires_grad": observed,
            "frozen_weights_received_gradients": bool(wrong)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--data", nargs="*", default=[])
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0, help="0 means every row")
    parser.add_argument("--last-n-layers", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(4)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    processor = load_processor(args.model)
    with torch.device("meta"):
        base = Qwen3_5ForConditionalGeneration(config)
        model, targets = attach_lora(base, args.rank, args.last_n_layers)
    report = {"versions": versions(), "config_class": type(config).__name__,
        "processor_class": type(processor).__name__, "model_class": "Qwen3_5ForConditionalGeneration",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "target_module_count": len(targets), "first_target": targets[0], "last_target": targets[-1]}
    del base, model
    report["tiny_backward"] = tiny_backward(config)
    report["datasets"] = []
    for path in args.data:
        rows = read_rows(path)
        inspected = rows[:args.limit] if args.limit else rows
        stats = [encode_row(processor, row, args.max_length)[3] for row in inspected]
        report["datasets"].append({"path": path, "sha256": sha256(path), "rows": len(rows), "encoded_rows": len(stats),
            "max_sequence_tokens": max(s["sequence_tokens"] for s in stats),
            "target_tokens": sum(s["target_tokens"] for s in stats)})
    report["cuda_initialized"] = torch.cuda.is_initialized()
    assert not report["cuda_initialized"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
