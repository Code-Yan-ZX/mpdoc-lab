"""T104 CLEC pilot: claim-level evidence completion vs relevance expansion.

Arms (same reader, same max page budget = 6):
  A  read ColPali top-6, answer.
  B  read top-3, answer with atomic claims + support; unsupported claims yield literal
     search strings; BM25 over page text fetches up to 3 new pages; answer from the union.
  C  oracle gold pages (upper bound).
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, ".")
from src.t104.reader import Reader, resize
from src.t104.textret import bm25_rank, load as load_tokens

ROOT = Path("research/results/T104")
PROMPT_VERSION = "clec_v1"
PNG_ROOT = Path("/home/yzx/doct/artifacts/pagecache/dpi150")

ANSWER = """You are reading {k} pages of a long document. They are the only pages you have.
Question: {q}
Expected answer format: {fmt}
Answer using only these pages. Be concise.
Return only JSON: {{"answer": <answer in the expected format>, "evidence_pages": [page numbers used]}}"""

CLAIMS = """You are reading {k} pages of a long document. They are the only pages you have.
Question: {q}
Expected answer format: {fmt}

First answer as best you can from these pages. Then decompose the answer into 1-4 atomic
claims. For each claim, name the page that supports it, or write "UNSUPPORTED" if no page
supports it. For every UNSUPPORTED claim, give a 2-6 word literal search string that would
appear on the page that could support it (use names, quantities, column labels, section
titles; do not copy the question).
Return only JSON: {{"answer": ..., "claims": [{{"claim": ..., "support": "page N" or
"UNSUPPORTED", "search": "..."}}]}}"""


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


class VLM:
    def __init__(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.model = AutoModelForImageTextToText.from_pretrained(
            "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct",
            torch_dtype=torch.bfloat16, device_map="cuda:0")
        self.proc = AutoProcessor.from_pretrained(
            "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct")

    def gen(self, doc_id, pages, prompt, max_new_tokens=360):
        stem = doc_id[:-4] if doc_id.endswith(".pdf") else doc_id
        max_w = 900 if len(pages) <= 4 else 740
        imgs = [resize(Image.open(PNG_ROOT / stem / f"page_{p:04d}.png").convert("RGB"), max_w)
                for p in pages]
        content = [{"type": "image", "image": i} for i in imgs]
        content.append({"type": "text", "text": prompt})
        msgs = [{"role": "user", "content": content}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        inp = self.proc(text=[text], images=imgs, return_tensors="pt").to(self.model.device)
        t = time.time()
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        raw = self.proc.tokenizer.decode(out[0][inp["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        return raw, parse_json(raw), round(time.time() - t, 2)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    sample = [json.loads(l) for l in open(ROOT / "phase1_sample.jsonl")]
    col = {(r["doc_id"], r["question"]): r["pages_ranking"]
           for r in map(json.loads, open("research/results/T008/retrieved/base_shard0.jsonl"))}
    tokens = load_tokens()
    sel = []
    for s in sample:
        if s["split"] != "dev" or s["task"] not in ("count", "enumerate", "lookup"):
            continue
        rank = col.get((s["doc_id"], s["question"]))
        if not rank:
            continue
        obs = [p for p in rank[:3] if p <= s["n_pages"]]
        withheld = set(s["gold"]) - set(obs)
        if not withheld:
            continue
        sel.append((s, obs, withheld, rank))
    cap = {"count": 24, "enumerate": 12, "lookup": 18}
    picked, seen = [], {"count": 0, "enumerate": 0, "lookup": 0}
    for item in sel:
        t = item[0]["task"]
        if seen[t] < cap[t]:
            picked.append(item)
            seen[t] += 1
    print("selected", seen, flush=True)
    vlm = VLM()
    out_path = ROOT / f"clec_{mode}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in out_path.open()}
    with out_path.open("a", encoding="utf-8") as f:
        for s, obs, withheld, rank in picked:
            n = s["n_pages"]
            doc = s["doc_id"]
            base = {"doc": doc, "q": s["question"], "obs": obs, "hidden": sorted(withheld)}
            # arm A: top-6
            keyA = digest({**base, "arm": "A", "prompt": PROMPT_VERSION})
            if keyA not in done:
                pagesA = [p for p in rank if p <= n][:6]
                rawA, parA, secA = vlm.gen(doc, pagesA, ANSWER.format(
                    k=len(pagesA), q=s["question"], fmt=s["fmt"]))
                rec = {"key": keyA, "arm": "A", "doc_id": doc, "question": s["question"],
                       "task": s["task"], "fmt": s["fmt"], "gold": s["gold"],
                       "pages": pagesA, "withheld": sorted(withheld), "raw": rawA,
                       "parsed": parA, "secs": secA}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print("A", s["task"], pagesA, (parA or {}).get("answer"), flush=True)
            # arm B: top-3 -> claims -> search -> union
            keyB = digest({**base, "arm": "B", "prompt": PROMPT_VERSION})
            if keyB not in done:
                rawC, parC, secC = vlm.gen(doc, obs, CLAIMS.format(
                    k=len(obs), q=s["question"], fmt=s["fmt"]))
                acquired = []
                searches = []
                if parC:
                    for c in parC.get("claims", []):
                        if str(c.get("support", "")).upper().startswith("UNSUPPORTED"):
                            q = str(c.get("search") or "").strip()
                            if q:
                                searches.append(q)
                                for p in bm25_rank(q, tokens[doc]):
                                    if p not in obs and p not in acquired and p <= n:
                                        acquired.append(p); break
                # if no claims parsed, fall back to next-ranked pages (explicit in report)
                fallback = False
                if not acquired:
                    fallback = True
                    acquired = [p for p in rank if p not in obs and p <= n][:3]
                acquired = acquired[:3]
                pagesB = obs + acquired
                rawB, parB, secB = vlm.gen(doc, pagesB, ANSWER.format(
                    k=len(pagesB), q=s["question"], fmt=s["fmt"]))
                rec = {"key": keyB, "arm": "B", "doc_id": doc, "question": s["question"],
                       "task": s["task"], "fmt": s["fmt"], "gold": s["gold"],
                       "pages": pagesB, "obs": obs, "acquired": acquired,
                       "searches": searches, "fallback": fallback,
                       "claims_raw": rawC, "claims": parC,
                       "raw": rawB, "parsed": parB, "secs": secC + secB}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print("B", s["task"], "acq", acquired, "fallback", fallback,
                      (parB or {}).get("answer"), flush=True)
            # arm C: oracle
            keyC = digest({**base, "arm": "C", "prompt": PROMPT_VERSION})
            if keyC not in done:
                pagesC = [p for p in s["gold"] if p <= n][:6]
                rawC2, parC2, secC2 = vlm.gen(doc, pagesC, ANSWER.format(
                    k=len(pagesC), q=s["question"], fmt=s["fmt"]))
                rec = {"key": keyC, "arm": "C", "doc_id": doc, "question": s["question"],
                       "task": s["task"], "fmt": s["fmt"], "gold": s["gold"],
                       "pages": pagesC, "raw": rawC2, "parsed": parC2, "secs": secC2}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print("C", s["task"], pagesC, (parC2 or {}).get("answer"), flush=True)


if __name__ == "__main__":
    main()