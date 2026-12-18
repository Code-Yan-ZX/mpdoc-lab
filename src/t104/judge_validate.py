"""Validate the local pilot judge against historical gpt-6-luna labels (T008)."""
import json, random, re, sys
import torch
MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
rows = [json.loads(l) for l in open("research/results/T008/eval/base_eval_gpt6luna.jsonl")]
random.seed(11); rows = random.sample(rows, 30)
from transformers import AutoModelForImageTextToText, AutoProcessor
m = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
p = AutoProcessor.from_pretrained(MODEL)
sample = {x["doc_id"] + "::" + x["question"]: x
          for x in json.load(open("data/MMLongBench/samples.json"))}
agree = n = 0
with open("research/results/T104/judge_validate.jsonl", "w") as f:
    for r in rows:
        g = sample.get(r["doc_id"] + "::" + r["question"], {}).get("answer", "")
        prompt = f"""Question: {r['question']}
Predicted Answer: {r['predicted_answer']}
Ground Truth Answer: {g}

Please evaluate if the predicted answer is correct compared to the ground truth.
Score the answer on:
Binary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect

Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {{"binary_correctness": 1}}"""
        text = p.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = p(text=text, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = m.generate(**inp, max_new_tokens=80, do_sample=False)
        raw = p.tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        mm = re.search(r'"binary_correctness"\s*:\s*([01])', raw)
        s = int(mm.group(1)) if mm else None
        f.write(json.dumps({"doc_id": r["doc_id"], "question": r["question"],
                            "local": s, "luna": r["score"], "raw": raw}) + "\n"); f.flush()
        if s is not None:
            n += 1; agree += (s == r["score"])
print("n", n, "agreement", agree / n)
