"""A/B the reader prompt and backbone on gold pages (12 lookup questions)."""
import json, re, sys, time
from pathlib import Path
import torch
from PIL import Image

ROOT = Path("research/results/T104")
PNG = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
REF = {r["doc_id"] + "::" + r["question"]: r for r in map(json.loads, open(ROOT / "phase1_reference.jsonl"))}
SIMPLE = "Based on the document, please answer the question: {q}"
JSONP = """You are reading {k} pages of a long document. They are the only pages you have.
Question: {q}
Expected answer format: {fmt}
Answer using only these pages.
Return only JSON: {{"answer": <answer in the expected format>}}"""

def main():
    sample = [json.loads(l) for l in open(ROOT / "phase1_sample.jsonl")]
    sel = [s for s in sample if s["split"] == "dev" and s["task"] == "lookup"][:12]
    from transformers import AutoModelForImageTextToText, AutoProcessor
    out = ROOT / "ablate_reader.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.open()}
    for mname, path in [("qwen3vl8b", "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"),
                        ("qwen35_9b", "/home/yzx/doct/artifacts/models/Qwen3.5-9B")]:
        m = AutoModelForImageTextToText.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda:0")
        p = AutoProcessor.from_pretrained(path)
        f = out.open("a")
        for s in sel:
            stem = s["doc_id"][:-4]
            pages = s["gold"][:3]
            imgs = [Image.open(PNG / stem / f"page_{p:04d}.png").convert("RGB") for p in pages]
            for pname, tmpl in [("simple", SIMPLE), ("json", JSONP)]:
                    key = f"{s['doc_id']}|{s['question']}|{mname}|{pname}"
                    if key in done: continue
                    prompt = tmpl.format(k=len(imgs), q=s["question"], fmt=s["fmt"])
                    content = [{"type": "image", "image": i} for i in imgs] + [{"type": "text", "text": prompt}]
                    text = p.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
                    try:
                        inp = p(text=[text], images=imgs, return_tensors="pt").to(m.device)
                    except Exception:
                        inp = p(text=text, return_tensors="pt").to(m.device)
                    t = time.time()
                    with torch.no_grad():
                        o = m.generate(**inp, max_new_tokens=80, do_sample=False)
                    raw = p.tokenizer.decode(o[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                    rec = {"key": key, "doc_id": s["doc_id"], "question": s["question"],
                           "task": s["task"], "fmt": s["fmt"], "gold": s["gold"],
                           "model": mname, "prompt": pname, "raw": raw.strip(), "secs": round(time.time()-t,1)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                    print(mname, pname, raw.strip()[:60].replace("\n"," "), flush=True)
        f.close()
        del m, p
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
