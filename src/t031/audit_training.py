"""CPU-only audit of frozen T030 SFT and named-adapter plumbing.

Does not load the 9B base weights, initialize CUDA, generate answers, or modify
T030. A meta skeleton plus storage-free CPU target weights tests the actual
checkpoint-name mapping; a tiny CPU model tests numerical loss/gradient logic.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
T030 = ROOT / "research/results/T030"
ART = Path("/home/yzx/doct/artifacts/T030")


def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def processor_audit(processor):
    import torch
    from PIL import Image
    from src.t030.train import encode_row, row_messages
    details = []
    for name in ("ordinary_data", "intervention_data", "ordinary_val", "intervention_val"):
        data = read(T030 / "training" / (name + ".jsonl"))
        selected = {}
        for row in data:
            m = row["metadata"]
            selected.setdefault((m["corruption_type"], m["output_mode"], m["render_kind"]), row)
        for row in selected.values():
            with Image.open(row["image_path"]) as opened:
                image = opened.convert("RGB").copy()
            text = processor.apply_chat_template(row_messages(row), tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            train_prompt = processor(text=[text], images=[image], return_tensors="pt")
            runtime = processor.apply_chat_template([{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": row["prompt"]}]}],
                tokenize=True, add_generation_prompt=True, return_dict=True,
                return_tensors="pt", enable_thinking=False)
            encoded, targets, positions, stats = encode_row(processor, row)
            n = train_prompt["input_ids"].shape[1]
            fields = {}
            for key in sorted(set(train_prompt) | set(runtime)):
                left, right = train_prompt.get(key), runtime.get(key)
                equal = left is not None and right is not None and torch.equal(left, right)
                fields[key] = {"equal": equal, "train_shape": list(left.shape) if left is not None else None,
                               "runtime_shape": list(right.shape) if right is not None else None}
                if equal and key in ("pixel_values", "image_grid_thw"):
                    fields[key]["same_in_full_training_sequence"] = torch.equal(encoded[key], left)
                if equal and key in ("input_ids", "attention_mask", "mm_token_type_ids"):
                    fields[key]["same_prefix_in_full_training_sequence"] = torch.equal(encoded[key][:, :n], left)
            assert all(v["equal"] for v in fields.values()), (row["id"], fields)
            assert all(v.get("same_in_full_training_sequence", True) and
                       v.get("same_prefix_in_full_training_sequence", True) for v in fields.values())
            assert torch.equal(targets, encoded["input_ids"][:, positions[0] + 1:positions[-1] + 2])
            details.append({"dataset": name, "id": row["id"], "stratum": row["metadata"]["corruption_type"],
                            "fields": fields, "stats": stats,
                            "first_target": processor.tokenizer.decode(targets[0, :8]),
                            "last_target_token_id": int(targets[0, -1]),
                            "first_prediction_position": int(positions[0])})
    return {"status": "PASS", "checked_examples": len(details), "details": details,
            "scope": "One row per condition/split/corruption/mode/render-kind combination; exact tensor equality, not only template text."}


def tiny_loss_audit(config):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    from src.t030.train import attach_lora, target_loss
    c = copy.deepcopy(config)
    t, v = c.text_config, c.vision_config
    c.dtype = t.dtype = v.dtype = torch.float32
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 32, 64, 4
    t.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 2, 1, 16
    t.linear_num_key_heads, t.linear_num_value_heads = 1, 2
    t.linear_key_head_dim, t.linear_value_head_dim, t.vocab_size = 16, 16, 256
    t.rope_parameters["mrope_section"] = [2, 3, 3]
    v.hidden_size, v.intermediate_size, v.out_hidden_size, v.depth, v.num_heads = 32, 64, 32, 1, 2
    c.image_token_id, c.video_token_id, c.vision_start_token_id, c.vision_end_token_id = 250, 251, 252, 253
    torch.manual_seed(2031)
    base = Qwen3_5ForConditionalGeneration(c)
    model, modules = attach_lora(base, rank=2, last_n_layers=2, checkpointing=True)
    model.train()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    positions, targets = torch.tensor([4, 5, 6]), ids[:, 5:8]
    masked = ids.clone(); masked[:, :5] = -100
    sparse = target_loss(model, inputs, targets, positions)
    sparse.backward()
    sparse_grad = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    full = model(**inputs, labels=masked, use_cache=False).loss
    full.backward()
    maximum = max(float((sparse_grad[n] - p.grad).abs().max()) for n, p in model.named_parameters() if n in sparse_grad)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    frozen_grad = [n for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None]
    assert torch.allclose(sparse, full, atol=1e-6, rtol=1e-6)
    assert maximum < 1e-6 and not frozen_grad
    nonzero = [n for n, p in trainable.items() if p.grad is not None and bool(p.grad.abs().sum() > 0)]
    assert nonzero
    # Verify that an enabled adapter can affect outputs and the base context restores them.
    with torch.no_grad():
        for n, p in trainable.items():
            if "lora_B" in n:
                p.fill_(0.02)
    model.eval()
    with torch.no_grad():
        on = model(**inputs, use_cache=False).logits
        with model.disable_adapter():
            off = model(**inputs, use_cache=False).logits
            disabled_inside = all(m.disable_adapters for m in model.modules() if hasattr(m, "lora_A"))
        restored = model(**inputs, use_cache=False).logits
    assert torch.equal(on, restored) and not torch.equal(on, off) and disabled_inside
    causal_checks = []
    with torch.no_grad():
        for target_index in (5, 6, 7):
            changed_ids = ids.clone()
            changed_ids[:, target_index:] += 31
            changed = model(input_ids=changed_ids, attention_mask=inputs["attention_mask"], use_cache=False).logits
            difference = float((on[:, :target_index] - changed[:, :target_index]).abs().max())
            assert difference < 1e-6, (target_index, difference)
            causal_checks.append({"changed_tokens_from_index": target_index,
                                  "unchanged_predecessor_prefix_max_logit_difference": difference})
    return {"status": "PASS", "sparse_ce": float(sparse.detach()), "hf_masked_full_ce": float(full.detach()),
            "max_gradient_absolute_difference": maximum, "nonzero_gradient_tensors": len(nonzero),
            "frozen_parameters_with_gradients": frozen_grad, "target_module_count": len(modules),
            "adapter_on_off_max_logit_difference": float((on-off).abs().max()),
            "disable_context_restores_outputs_exactly": torch.equal(on, restored),
            "future_target_perturbation_checks": causal_checks,
            "scope": "Tiny float32 CPU Qwen3.5 with frozen prefix and non-reentrant checkpointing; not an actual 9B GPU replay."}


def checkpoint_audit(config):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import Qwen3_5ForConditionalGeneration
    from src.t030.train import lora_targets
    with torch.device("meta"):
        base = Qwen3_5ForConditionalGeneration(config)
    targets = lora_targets(base, 8)
    # Shape-correct one-element expanded weights avoid allocating any base model
    # weights, while putting target modules on CPU for the normal PEFT loader.
    for name in targets:
        module = base.get_submodule(name)
        module.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16).expand(module.weight.shape), requires_grad=False)
    model, result, saved = base, {}, {}
    for index, name in enumerate(("ordinary_data", "intervention_data")):
        path = ART / "adapters" / name
        saved[name] = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        if index == 0:
            model = PeftModel.from_pretrained(model, path, adapter_name=name, is_trainable=False)
        else:
            model.load_adapter(path, adapter_name=name, is_trainable=False)
        actual = get_peft_model_state_dict(model, adapter_name=name)
        assert set(actual) == set(saved[name])
        equal = {key: torch.equal(value.cpu().float(), saved[name][key].float()) for key, value in actual.items()}
        assert all(equal.values())
        norms = {key: float(value.float().norm()) for key, value in saved[name].items()}
        assert all(norm > 0 for norm in norms.values())
        model.set_adapter(name)
        active = [m for m in model.modules() if hasattr(m, "lora_A")]
        assert len(active) == len(targets) and all(m.active_adapters == [name] and not m.disable_adapters for m in active)
        with model.disable_adapter():
            assert all(m.disable_adapters for m in active)
        assert all(not m.disable_adapters for m in active)
        result[name] = {"saved_tensor_count": len(saved[name]), "loaded_tensor_count": len(actual),
                        "all_tensors_exact_after_dtype_conversion": all(equal.values()),
                        "all_saved_lora_tensors_nonzero": all(norm > 0 for norm in norms.values()),
                        "tensor_norm_min": min(norms.values()), "tensor_norm_max": max(norms.values()),
                        "active_layers": len(active), "named_activation_and_disable_context_pass": True,
                        "saved_dtypes": sorted({str(v.dtype) for v in saved[name].values()}),
                        "loaded_dtypes": sorted({str(v.dtype) for v in actual.values()})}
    changed = sum(not torch.equal(saved["ordinary_data"][k], saved["intervention_data"][k]) for k in saved["ordinary_data"])
    assert changed > 0
    coverage = Counter(name.split(".")[3] for name in targets)
    return {"status": "PASS", "conditions": result, "different_tensors_between_conditions": changed,
            "target_module_count": len(targets), "target_modules_per_layer": dict(coverage),
            "scope": "Actual T030 checkpoint tensors loaded via the runtime PeftModel.from_pretrained/load_adapter APIs into the exact architecture and target shapes; base weights are CPU expanded placeholders/meta, so this verifies serialization/name mapping, not 9B logits."}


def data_audit():
    datasets = {name: read(T030 / "training" / (name + ".jsonl")) for name in
                ("ordinary_data", "intervention_data", "ordinary_val", "intervention_val")}
    summary = {}
    for name, data in datasets.items():
        changes, by_record, edit_ops, op_corruption = Counter(), Counter(), Counter(), Counter()
        for row in data:
            m = row["metadata"]
            if m["output_mode"] != "patch":
                continue
            op_corruption[m["program"]["op"] + ":" + m["corruption_type"]] += 1
            old = {r["id"]: r for r in m["draft"]}
            for target in m["correct_records"]:
                for field, value in target.items():
                    if old[target["id"]][field] != value:
                        changes[field] += 1; by_record[target["id"]] += 1
            edit_ops.update(e["op"] for e in json.loads(row["answer"])["edits"])
        summary[name] = {"rows": len(data), "unique_images": len({r["image_path"] for r in data}),
                         "record_count_distribution": dict(Counter(len(r["metadata"]["draft"]) for r in data)),
                         "corruption_counts_rows": dict(Counter(r["metadata"]["corruption_type"] for r in data)),
                         "actual_changed_fields_one_per_source": dict(changes),
                         "actually_changed_record_ids_one_per_source": dict(by_record), "patch_operation_counts": dict(edit_ops),
                         "program_corruption_counts_one_per_source": dict(op_corruption)}
    train_hashes = {r["metadata"]["image_sha256"] for name in ("ordinary_data", "intervention_data") for r in datasets[name]}
    val_hashes = {r["metadata"]["image_sha256"] for name in ("ordinary_val", "intervention_val") for r in datasets[name]}
    real = read(T030 / "case_candidates.jsonl")
    drafts = read(T030 / "drafts.jsonl")
    logs = {}
    for name in ("ordinary_data", "intervention_data"):
        rows = read(ART / "adapters" / name / "train_log.jsonl")
        logs[name] = {"updates": len(rows), "samples": sum(len(r["ids"]) for r in rows),
                      "distinct_samples": len({sid for r in rows for sid in r["ids"]}),
                      "first_8_mean_loss": statistics.mean(r["loss"] for r in rows[:8]),
                      "last_8_mean_loss": statistics.mean(r["loss"] for r in rows[-8:]),
                      "all_steps_nonzero_gradient_norm": all(r["grad_norm"] > 0 for r in rows),
                      "target_tokens": sum(r["target_tokens"] for r in rows)}
    return {"datasets": summary, "train_validation_image_hash_overlap": sorted(train_hashes & val_hashes),
            "real_page_count_distribution": dict(Counter(len(r["method_input"]["actual_qa_images"]) for r in real)),
            "real_draft_record_count_distribution": dict(Counter(len(r["records"]) for r in drafts)),
            "training_logs": logs,
            "observed_coverage_limits": [
                "All supervised source images are one synthetic page with exactly two records, IDs r0/r1, physical page 1.",
                "Only value fields are corrupted; entity/time/metric/unit/evidence are already correct and copied to targets.",
                "No add/delete operations, derived-result rows, missing evidence, wrong physical pages or inconsistent duplicate rows appear in training.",
                "Ordinary nonclean examples always edit r0. Intervention equal-answer swaps always use sum, and neighbor/year errors use difference.",
                "The two rows for each image (patch and rewrite) occur in training; 256 rows are 128 distinct source images and one epoch.",
                "No benchmark facts or answers are supplied to synthetic generation; training/validation image hashes are disjoint."],
            "interpretation": "Coverage and operation-label correlations are measured facts. Whether the model exploits a text-only shortcut or ignores images requires a blank/shuffled-image inference probe; low training CE alone cannot establish visual grounding or broad generalization."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "research/results/T031/training_audit.json")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoConfig
    from src.t030.train import MODEL_PATH, load_processor, sha256, versions
    torch.set_num_threads(4)
    cfg = AutoConfig.from_pretrained(MODEL_PATH, local_files_only=True)
    report = {"versions": versions(), "source_hashes": {n: sha256(ROOT / n) for n in
              ("src/t030/train.py", "src/t030/runtime.py", "src/t030/synth.py", "src/t030/core.py")},
              "processor": processor_audit(load_processor()), "tiny_loss_gradient": tiny_loss_audit(cfg),
              "checkpoint_loading": checkpoint_audit(cfg), "training_data": data_audit()}
    report["cuda_initialized"] = torch.cuda.is_initialized()
    assert not report["cuda_initialized"]
    report["status"] = "PASS"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "processor_examples": report["processor"]["checked_examples"],
                      "cuda_initialized": report["cuda_initialized"]}))


if __name__ == "__main__":
    main()
