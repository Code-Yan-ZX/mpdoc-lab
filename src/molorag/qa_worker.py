"""T008 - MoLoRAG reproduction, Step 3: QA prediction.

Verbatim from MoLoRAG main.py::main_lvlm_QA for the QwenVL config:
  prompt = f"Based on the document, please answer the question: {question}"
  temperature 0.0, max_new_tokens 256, no concat, topk pages of the retriever ranking.
Deviations (per user directive "same configuration as ours"):
  - QA LVLM = our Qwen3.5-9B served by vLLM (official repo uses Qwen2.5-VL-7B local HF)
  - page snapshots are the pre-rendered dpi=144 PNGs from Step 1 (identical images)
  - sharded + resumable jsonl
"""
import os
import sys
import json
import base64
import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from tqdm import tqdm
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieve_core import IMG_DIR
from retrieve_base import key_of

REPO = "/home/yzx/doct/mpdoc-lab"
OUT_DIR = f"{REPO}/research/results/T008/qa"

client = None


def encode_image_to_base64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def answer_question(prompt, image_paths, args):
    content = [{"type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encode_image_to_base64(p)}"}}
               for p in image_paths]
    content.append({"type": "text", "text": prompt})
    resp = client.chat.completions.create(
        model="docmemo-model",
        messages=[{"role": "user", "content": content}],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    return resp.choices[0].message.content.strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieved", type=str, required=True,
                        help="comma-separated retrieved jsonl files for this arm")
    parser.add_argument("--arm", type=str, required=True, help="output subdir name")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n_shards", type=int, default=1)
    parser.add_argument("--base_url", type=str, default="http://127.0.0.1:8001/v1")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0, help="smoke: only first N of this shard")
    args = parser.parse_args()

    client = OpenAI(api_key="EMPTY", base_url=args.base_url, timeout=600, max_retries=2)

    retrieved = {}
    for path in args.retrieved.split(","):
        for line in open(path):
            row = json.loads(line)
            retrieved[key_of(row)] = row
    samples = json.load(open(f"{REPO}/data/MMLongBench/samples.json"))
    my = [s for i, s in enumerate(samples) if i % args.n_shards == args.shard]
    if args.limit:
        my = my[:args.limit]

    out_dir = f"{OUT_DIR}/{args.arm}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/shard{args.shard}.jsonl"
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(key_of(json.loads(line)))
            except Exception:
                pass
    todo = [s for s in my if key_of(s) in retrieved and key_of(s) not in done]
    missing = sum(1 for s in my if key_of(s) not in retrieved)
    print(f"QA {args.arm} shard{args.shard}: {len(my)} samples, todo {len(todo)}, "
          f"missing-retrieval {missing}", flush=True)

    fout_lock = Lock()

    def work(sample):
        k = key_of(sample)
        row = retrieved[k]
        # main.py: ranked_pages = eval(sample["pages_ranking"])[:args.topk]
        ranked_pages = row["pages_ranking"][:args.topk]
        image_paths = [f"{IMG_DIR}/MMLong/{sample['doc_id'].replace('.pdf', '')}-{p}.png"
                       for p in ranked_pages]
        image_paths = [p for p in image_paths if os.path.exists(p)]
        prompt = f"Based on the document, please answer the question: {sample['question']}"
        try:
            raw_response = answer_question(prompt, image_paths, args)
            error = None
        except Exception as e:
            # official main.py: response = "None" on failure
            raw_response = "None"
            error = str(e)
        out = {"doc_id": sample["doc_id"], "question": sample["question"],
               "arm": args.arm, "pages_used": ranked_pages, "raw_response": raw_response,
               "error": error}
        with fout_lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        return out

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        list(tqdm(ex.map(work, todo), total=len(todo), desc=f"qa {args.arm} s{args.shard}"))
