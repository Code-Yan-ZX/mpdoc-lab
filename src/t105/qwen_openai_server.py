"""Minimal OpenAI-compatible server for Qwen3-VL-8B (8-bit).

The local vLLM environment is broken by a GLIBC mismatch; DocLens only needs an
OpenAI-compatible /v1/chat/completions endpoint. This server loads Qwen3-VL-8B with
transformers (8-bit) and serves text+image chat requests for DocLens phase 2.

Run:
  PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 python -m src.t105.qwen_openai_server \
      --port 8099 --load-bits 8
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import time

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import (
    AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
)

app = FastAPI()
LOCK = asyncio.Lock()
STATE = {}


def load_model(path, device, load_bits):
    kwargs = {"torch_dtype": torch.bfloat16, "device_map": device}
    if load_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif load_bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    STATE["model"] = AutoModelForImageTextToText.from_pretrained(path, **kwargs)
    STATE["processor"] = AutoProcessor.from_pretrained(path)


def decode_image(url, max_width):
    if isinstance(url, dict):
        url = url.get("url", "")
    payload = url.split(",", 1)[-1]
    image = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    if image.width > max_width:
        image = image.resize((max_width, int(image.height * max_width / image.width)))
    return image


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    texts, images = [], []
    for message in body.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
            continue
        for part in content or []:
            kind = part.get("type")
            if kind == "text":
                texts.append(part.get("text", ""))
            elif kind == "image_url":
                images.append(decode_image(part.get("image_url", {}), 700))
    prompt = "\n".join(texts)
    n = max(1, int(body.get("n", 1)))
    max_tokens = min(int(body.get("max_tokens", 1024)), 1024)
    temperature = float(body.get("temperature", 0) or 0)
    async with LOCK:
        processor = STATE["processor"]
        model = STATE["model"]
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        if images:
            inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
        else:
            inputs = processor(text=message, return_tensors="pt").to(model.device)
        gen_kwargs = {"max_new_tokens": max_tokens}
        if temperature > 0 and n > 1:
            gen_kwargs.update(do_sample=True, temperature=temperature,
                              num_return_sequences=n)
        elif temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            generated = model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        outputs = []
        for sequence in generated:
            outputs.append(processor.tokenizer.decode(
                sequence[prompt_len:], skip_special_tokens=True))
    if len(outputs) < n:
        outputs += [outputs[-1]] * (n - len(outputs))
    choices = [{"index": i, "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"} for i, text in enumerate(outputs[:n])]
    return JSONResponse({
        "id": f"chatcmpl-{int(time.time()*1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "qwen3-vl-8b"),
        "choices": choices,
        "usage": {"prompt_tokens": int(prompt_len), "completion_tokens": 0,
                  "total_tokens": int(prompt_len)},
    })


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "qwen3-vl-8b", "object": "model"}]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str,
                        default="/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    load_model(args.model, args.device, args.load_bits)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()