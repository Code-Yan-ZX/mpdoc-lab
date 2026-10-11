"""T008 judge validation: gpt-6-luna via llm-api.net relay (same key/endpoint/prompt as before).

Part A: 9 probes (3 answerable questions x {correct, empty, wrong PA}) -- empty-PA behavior check.
Part B: re-judge 200 deterministic samples of T002 R2 (already scored by gpt-5.6-luna),
        report per-sample agreement + accuracy delta.
Raw openai.OpenAI client, no autogen cache. Resumable per-row jsonl.
"""
import json, os, re, random, time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = "/home/yzx/doct/artifacts/secrets/gpt41_key"
BASE_URL = "https://llm-api.net/v1"
MODEL = "gpt-6-luna"
R2_FILE = "/home/yzx/doct/mpdoc-lab/research/results/T002/full_R2_eval_gpt56luna.jsonl"
OUT_PROBES = os.path.join(HERE, "probe_gpt6luna.jsonl")
OUT_AGREE = os.path.join(HERE, "agreement_gpt6luna_vs_gpt56luna.jsonl")

PROMPT = """Question: {question}
Predicted Answer: {pred}
Ground Truth Answer: {gt}

Please evaluate if the predicted answer is correct compared to the ground truth.
Score the answer on:
Binary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect

Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {{"binary_correctness": 1}}"""

PROBES = [
    ("Which attraction in Bergen is not friendly to people with wheelchair?", "ESCAPE BRYGGEN", "ESCAPE BRYGGEN", "", "Statue of Liberty"),
    ("what is EBITDA  for costco in FY2021?", "8489", "8489", "", "12345"),
    ("What is the Pier with the longest coast line?", "Pier 45", "Pier 45", "", "Pier 999"),
]

client = OpenAI(api_key=open(KEY_FILE).read().strip(), base_url=BASE_URL, timeout=180, max_retries=2)

def call(prompt, max_tokens=512, temperature=0.0):
    for attempt in range(4):
        try:
            r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                               max_tokens=max_tokens, temperature=temperature)
            txt = r.choices[0].message.content.strip()
            try:
                score = json.loads(txt).get("binary_correctness", 0)
            except Exception:
                m = re.search(r'"binary_correctness"\s*:\s*([0-9.]+)', txt)
                score = float(m.group(1)) if m else -1
            return score, txt
        except Exception as e:
            if attempt == 3:
                return -2, f"ERROR: {e}"
            time.sleep(5 * (attempt + 1))

def load_done(path, keyfn):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                row = json.loads(line)
                done[keyfn(row)] = row
            except Exception:
                pass
    return done

def run_rows(rows, out_path, keyfn, n_jobs):
    done = load_done(out_path, keyfn)
    todo = [r for r in rows if keyfn(r) not in done]
    print(f"todo {len(todo)} / {len(rows)} (done {len(done)})", flush=True)
    import threading
    write_lock = threading.Lock()

    def work(r):
        score, txt = call(PROMPT.format(question=r["question"], pred=r["pred"], gt=r["gt"]))
        row_out = dict(r)
        row_out.update({"score_gpt6luna": score, "explanation": txt, "model": MODEL})
        with write_lock:
            f = open(out_path, "a")
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            f.close()
        return row_out

    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        list(ex.map(work, todo))

if __name__ == "__main__":
    # ---- Part A: probes ----
    probe_rows = []
    for qi, (q, gt, ok, empty, wrong) in enumerate(PROBES):
        for vi, (tag, pred) in enumerate([("correct", ok), ("empty", empty), ("wrong", wrong)]):
            probe_rows.append({"probe_id": f"q{qi}_{tag}", "question": q, "gt": gt, "pred": pred, "variant": tag})
    run_rows(probe_rows, OUT_PROBES, lambda r: r["probe_id"], n_jobs=9)
    print("=== PROBES ===")
    for line in open(OUT_PROBES):
        r = json.loads(line)
        print(f"{r['probe_id']:>12}  gt={r['gt'][:20]!r:<24} pred={r['pred'][:20]!r:<22} -> score={r['score_gpt6luna']}")

    # ---- Part B: agreement on 200 deterministic samples of R2 ----
    random.seed(20261012)
    all_rows = [json.loads(l) for l in open(R2_FILE)]
    sample = random.sample(all_rows, 200)
    rows = [{"id": i, "question": r["question"], "gt": r["ground_truth"],
             "pred": r["predicted_answer"], "score_gpt56luna": int(r["score"]),
             "is_notanswerable_gt": r.get("is_notanswerable_gt")} for i, r in enumerate(sample)]
    run_rows(rows, OUT_AGREE, lambda r: r["id"], n_jobs=32)

    done_rows = [json.loads(l) for l in open(OUT_AGREE)]
    valid = [r for r in done_rows if r["score_gpt6luna"] in (0, 1) and r["score_gpt56luna"] in (0, 1)]
    agree = sum(1 for r in valid if int(r["score_gpt6luna"]) == int(r["score_gpt56luna"]))
    acc6 = sum(r["score_gpt6luna"] for r in valid) / len(valid)
    acc5 = sum(r["score_gpt56luna"] for r in valid) / len(valid)
    flips_up = sum(1 for r in valid if r["score_gpt6luna"] == 1 and r["score_gpt56luna"] == 0)
    flips_dn = sum(1 for r in valid if r["score_gpt6luna"] == 0 and r["score_gpt56luna"] == 1)
    print(f"=== AGREEMENT n={len(valid)}: agree={agree} ({agree/len(valid)*100:.1f}%)  "
          f"acc gpt6luna={acc6*100:.1f}%  gpt56luna={acc5*100:.1f}%  flips +{flips_up}/-{flips_dn}")
    # empty-PA subset
    empties = [r for r in valid if not str(r["pred"]).strip()]
    if empties:
        e1 = sum(1 for r in empties if r["score_gpt6luna"] == 1)
        print(f"empty-PA subset n={len(empties)}: gpt6luna scored 1 on {e1}")
