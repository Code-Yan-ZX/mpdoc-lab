"""Minimal local HF generation wrapper (Qwen3.5-9B text; Qwen2.5-VL for images)."""
import os, sys, time
import torch

MODELS = {
    "qwen3.5-9b": "/home/yzx/doct/artifacts/models/Qwen3.5-9B",
    "qwen2.5-vl-3b": "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct",
    "qwen3-vl-8b": "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct",
}


def load(name, device="cuda:0", dtype=torch.bfloat16):
    from transformers import AutoProcessor, AutoModelForCausalLM
    path = MODELS[name]
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, device_map=device,
                                                 trust_remote_code=True)
    proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    print(f"loaded {name} in {time.time()-t0:.1f}s", file=sys.stderr)
    return model, proc


def gen_text(model, proc, messages, max_new_tokens=256, temperature=0.0):
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=temperature > 0, temperature=temperature or None,
                             pad_token_id=proc.tokenizer.eos_token_id)
    n = inputs["input_ids"].shape[1]
    return proc.tokenizer.decode(out[0][n:], skip_special_tokens=True)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5-9b"
    model, proc = load(name)
    print(gen_text(model, proc, [{"role": "user", "content": "Reply with exactly: OK"}]))
