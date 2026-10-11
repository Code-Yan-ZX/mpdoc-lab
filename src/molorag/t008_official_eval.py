"""T008 secondary metric: MoLoRAG's OFFICIAL MMLong evaluation protocol.

Pipeline verbatim from MoLoRAG main_eval.py:
  Step 1  answer extraction: prompt_for_answer_extraction.md + f"\n\nQuestion: {q}\nAnalysis: {raw}\n"
          -> parse "Extracted answer: ..." before "Answer format:"
  Step 2  rule-based scoring: evaluate/eval_qa.py::eval_one_sample (EM + relaxed Acc;
          AnLS-style answer_score for Str/List, exact/is_float for Int/Float)
Official repo calls GPT-4o via api.deerapi.com; we use the same relay/key as the standing
judge with model gpt-6-luna (deviation recorded in the report; extraction model is
configurable). Pure API calls, resumable jsonl.
"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from openai import OpenAI

sys.path.insert(0, "/home/yzx/doct/artifacts/MoLoRAG")
from evaluate.eval_qa import eval_one_sample  # official rule-based scorer, verbatim

REPO = "/home/yzx/doct/mpdoc-lab"
T8 = f"{REPO}/research/results/T008"
KEY_FILE = "/home/yzx/doct/artifacts/secrets/gpt41_key"
BASE_URL = "https://llm-api.net/v1"
MODEL = os.environ.get("T008_EXTRACT_MODEL", "gpt-6-luna")

EXTRACTOR_PROMPT = open("/home/yzx/doct/artifacts/MoLoRAG/evaluate/prompt_for_answer_extraction.md").read()

client = OpenAI(api_key=open(KEY_FILE).read().strip(), base_url=BASE_URL, timeout=180, max_retries=2)


def extract_one(question, raw_response):
    full = f"{EXTRACTOR_PROMPT}\n\nQuestion: {question}\nAnalysis: {raw_response}\n"
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": "You are a helpful assistant."},
                          {"role": "user", "content": full}],
                max_tokens=256, temperature=0.1)
            return r.choices[0].message.content.strip()
        except Exception as e:
            if attempt == 2:
                return "Failed"
            time.sleep(5 * (attempt + 1))


def main(arm):
    results = json.load(open(f"{T8}/eval/{arm}_results.json"))
    samples = json.load(open(f"{REPO}/data/MMLongBench/samples.json"))
    gt = {(s["doc_id"], s["question"]): s for s in samples}

    out_path = f"{T8}/eval/{arm}_official_eval.jsonl"
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                r = json.loads(line)
                done.add((r["doc_id"], r["question"]))
            except Exception:
                pass
    todo = [r for r in results if (r["doc_id"], r["question"]) not in done]
    print(f"{arm}: {len(todo)} to extract (done {len(done)})", flush=True)

    lock = Lock()

    def work(r):
        s = gt[(r["doc_id"], r["question"])]
        raw = r.get("final_answer") or ""
        ext = extract_one(r["question"], raw)
        try:
            pred_ans = ext.split("Answer format:")[0].split("Extracted answer:")[1].strip()
        except Exception:
            pred_ans = "Failed to extract"
        em, acc = eval_one_sample(gt=s["answer"], pred=pred_ans, answer_type=s["answer_format"])
        row = {"doc_id": r["doc_id"], "question": r["question"], "pred_ans": pred_ans,
               "extraction_raw": ext, "EM": em, "Acc": acc}
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    with ThreadPoolExecutor(max_workers=32) as ex:
        list(ex.map(work, todo))

    rows = [json.loads(l) for l in open(out_path)]
    n = len(rows)
    em = sum(r["EM"] for r in rows) / n * 100
    acc = sum(r["Acc"] for r in rows) / n * 100
    print(f"[official-protocol] {arm}: n={n} EM={em:.2f} Acc={acc:.2f}")
    return {"n": n, "EM": round(em, 2), "Acc": round(acc, 2)}


if __name__ == "__main__":
    out = {}
    for arm in ["base", "beamsearch", "beamsearch_LoRA"]:
        if os.path.exists(f"{T8}/eval/{arm}_results.json"):
            out[arm] = main(arm)
    if out:
        json.dump(out, open(f"{T8}/eval/official_protocol_summary.json", "w"), indent=2)
        print("saved official_protocol_summary.json")
