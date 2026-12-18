"""T104 closure probe: holistic sufficiency vs typed artifact-based closure.

For the same observed page sets (ColPali top-k, k=3/6/10), compare two completeness
signals and their calibration:
  H  holistic: global "is the evidence sufficient?" judgment.
  T  typed: lookup -> supported citation; count/enumerate -> enumerated members plus
     an explicit scope/continuation judgment.

Ground truth for completeness: all gold evidence pages are in the observed set.
Judge-free calibration plus standing-judge answers (answered from the same pages).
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
from src.t104.reader import resize
from src.t104.clec import VLM, parse_json

ROOT = Path("research/results/T104")
PNG = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
VER = "closure_v1"

HOLISTIC = """You are reading {k} pages of a long document. They are the only pages you have.
Question: {q}
Task type: {task}

Is the evidence in these pages SUFFICIENT to answer the question completely? Say false if a
needed operand, member of a set, column header, continuation, chart or section page is missing.
Return only JSON: {{"sufficient": true/false, "reason": "one sentence"}}"""

TYPED_LOOKUP = """You are reading {k} pages of a long document. They are the only pages you have.
Question: {q}
Expected answer format: {fmt}

Answer from these pages. Then cite the page and exact supporting text. If no observed page
supports the answer, set supported to false and do not guess.
Return only JSON: {{"answer": ..., "supported": true/false, "support_page": <number or null>,
"quote": "short exact text"}}"""

TYPED_SET = """You are reading {k} pages of a long document. They are the only pages you have.
Question: {q}
Expected answer format: {fmt}

1. Name the scope or set the question refers to.
2. List every member you can see that belongs to that set, with the page number.
3. Does this set or list continue beyond the pages you have read? Answer yes/no/unknown.
4. Is your member list complete for the whole document? Answer yes/no/unknown.
Return only JSON: {{"scope": ..., "items": [{{"text": ..., "page": ...}}],
"continues": "yes|no|unknown", "complete": "yes|no|unknown", "answer": ...}}"""


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def signal(arm, task, parsed):
    if not parsed:
        return None
    if arm == "H":
        return bool(parsed.get("sufficient"))
    if task == "lookup":
        return bool(parsed.get("supported"))
    return str(parsed.get("complete", "")).lower() == "yes" and \
        str(parsed.get("continues", "")).lower() != "yes"


def main():
    sample = [json.loads(l) for l in open(ROOT / "phase1_sample.jsonl")]
    col = {(r["doc_id"], r["question"]): r["pages_ranking"]
           for r in map(json.loads, open("research/results/T008/retrieved/base_shard0.jsonl"))}
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    cap = {"lookup": 16, "count": 16, "enumerate": 8} if split == "dev" else \
          {"lookup": 30, "count": 20, "enumerate": 20}
    picked, seen = [], {"lookup": 0, "count": 0, "enumerate": 0}
    for s in sample:
        if s["split"] != split or s["task"] not in cap:
            continue
        if not col.get((s["doc_id"], s["question"])):
            continue
        if seen[s["task"]] < cap[s["task"]]:
            picked.append(s); seen[s["task"]] += 1
    print("picked", seen, flush=True)
    vlm = VLM()
    out = ROOT / (f"closure_probe_{split}.jsonl" if split != "dev" else "closure_probe.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.open()}
    with out.open("a") as f:
        for s in picked:
            rank = [p for p in col[(s["doc_id"], s["question"])] if p <= s["n_pages"]]
            for k in [3, 6]:
                pages = rank[:k]
                if not pages:
                    continue
                for arm in ["H", "T"]:
                    key = digest({"doc": s["doc_id"], "q": s["question"], "k": k,
                                  "arm": arm, "ver": VER})
                    if key in done:
                        continue
                    if arm == "H":
                        prompt = HOLISTIC.format(k=len(pages), q=s["question"], task=s["task"])
                    elif s["task"] == "lookup":
                        prompt = TYPED_LOOKUP.format(k=len(pages), q=s["question"], fmt=s["fmt"])
                    else:
                        prompt = TYPED_SET.format(k=len(pages), q=s["question"], fmt=s["fmt"])
                    raw, par, sec = vlm.gen(s["doc_id"], pages, prompt, max_new_tokens=420)
                    rec = {"key": key, "arm": arm, "doc_id": s["doc_id"],
                           "question": s["question"], "task": s["task"], "fmt": s["fmt"],
                           "gold": s["gold"], "k": k, "pages": pages,
                           "complete_gt": set(s["gold"]) <= set(pages),
                           "signal": signal(arm, s["task"], par),
                           "parsed": par, "raw": raw, "secs": sec}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                    print(arm, s["task"], k, "gt", rec["complete_gt"], "sig", rec["signal"],
                          flush=True)


if __name__ == "__main__":
    main()