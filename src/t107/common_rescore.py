"""T107 common-sample full-denominator rescore and paired method comparison.

Reads E1 (direct 9B), E3 (program compiler), E4 (VLM) outputs on the common dev questions and
computes answer correctness for numeric and text gold, then paired McNemar tests and
document-cluster bootstrap CIs.

Run: python -m src.t107.common_rescore
"""
from __future__ import annotations

import collections
import json
import math
import random
import re
from pathlib import Path

import sys
sys.path.insert(0, ".")

from src.t105.common import parse_number  # noqa: E402

T107 = Path("research/results/T107")


def text_norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"[\s\u00a0]+", " ", s)
    s = re.sub(r"[^\w\u4e00-\u9fff%.\-\+ ]+", "", s)
    return s.strip()


def _num_list(text):
    if text is None:
        return None
    parts = [x for x in re.split(r"[;,]|\band\b", str(text)) if x.strip()]
    if len(parts) < 2:
        return None
    vals = []
    for part in parts:
        v = parse_number(part)
        if v is None:
            m = re.match(r"\s*(-?\d+(?:\.\d+)?)", part.strip())
            if not m:
                return None
            v = float(m.group(1))
        vals.append(v)
    return vals


def full_answer_ok(pred, gold):
    if pred is None:
        return False
    gl = _num_list(gold)
    pl = _num_list(pred)
    if gl is not None and pl is not None and len(gl) == len(pl):
        for g, p in zip(gl, pl):
            if abs(p - g) > max(0.5001 * 10 ** -2, 1e-4 * abs(g)) * 1.01:
                return False
        return True
    g = parse_number(gold)
    if g is not None:
        p = parse_number(pred)
        if p is None:
            # try extracting a leading number from the prediction string
            m = re.match(r"\s*\(?(-?\d+(?:\.\d+)?)\)?", str(pred))
            if not m:
                return False
            p = float(m.group(1))
        raw = str(gold).strip()
        decimals = len(raw.split(".")[1].rstrip("%").strip()) if "." in raw else 0
        tol = (0.5001 * 10 ** (-decimals) + 1e-9) if abs(g) < 100 else max(
            0.5001 * 10 ** (-decimals), 1e-4 * abs(g))
        if abs(p - g) <= tol:
            return True
        if "%" in str(gold) and abs(p * 100.0 - g) <= tol:
            return True
        return False
    # text/unit gold: try a leading number in gold vs numeric prediction
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*[A-Za-z%/\u00b0]*", str(gold))
    if m:
        p = parse_number(pred)
        if p is not None:
            gv = float(m.group(1))
            tol = 0.5001 * 10 ** (-(len(m.group(1).split(".")[1]) if "." in m.group(1) else 0)) + 1e-9
            if abs(p - gv) <= tol:
                return True
    a, b = text_norm(pred), text_norm(gold)
    if not b:
        return False
    if a == b or b in a:
        return True
    # require every gold content token to be present in the prediction (no partial answers)
    gold_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", b))
    pred_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", a))
    return bool(gold_tokens) and gold_tokens <= pred_tokens


def load_e3(path, gold_map):
    from src.t107.program_exec import execute_any, tables_for
    out = {}
    for line in open(path):
        try:
            row = json.loads(line)
        except Exception:
            continue
        qid = row.get("qid")
        if not qid or "answer_ok" not in row:
            continue
        prog = row.get("program")
        if prog is None and row.get("raw"):
            from src.t107.e3_program_compiler import parse_program
            prog, _ = parse_program(row["raw"])
        pred, ev = row.get("value"), set()
        status = row.get("exec_status")
        if prog is not None:
            res = execute_any(prog, tables_for(row["doc"]), row["question"])
            pred = res.get("value")
            status = res.get("status")
            ev = {(c["t"], c["r"], c["c"]) for c in res.get("evidence", [])}
        out[qid] = {
            "doc": row.get("doc"), "pred": pred, "gold": row.get("gold_answer"),
            "case_name": row.get("case_name"),
            "ok": full_answer_ok(pred, row.get("gold_answer")),
            "ev_exact": bool(ev) and ev == gold_map.get(qid, set()) if ev else False,
            "status": status,
        }
    return out


def load_e1(path, gold_map):
    out = {}
    for line in open(path):
        try:
            row = json.loads(line)
        except Exception:
            continue
        qid = row.get("qid")
        if not qid or "answer_ok" not in row:
            continue
        ev = {tuple(x) for x in (row.get("pred_cells") or [])}
        out[qid] = {
            "doc": row.get("doc"), "pred": row.get("pred_answer"),
            "gold": row.get("gold_answer"), "case_name": row.get("case_name"),
            "ok": full_answer_ok(row.get("pred_answer"), row.get("gold_answer")),
            "ev_exact": bool(ev) and ev == gold_map.get(qid, set()) if ev else False,
        }
    return out


def load_method(path):
    out = {}
    if not path.exists():
        return out
    for line in open(path):
        try:
            row = json.loads(line)
        except Exception:
            continue
        if "qid" not in row:
            continue
        if row.get("skipped"):
            continue
        pred = row.get("pred_answer", row.get("value"))
        if "pred_answer" in row or "value" in row:
            out[row["qid"]] = {
                "doc": row.get("doc"), "pred": pred,
                "gold": row.get("gold_answer"), "case_name": row.get("case_name"),
                "ok": full_answer_ok(pred, row.get("gold_answer")),
                "ev_exact": row.get("evidence_exact"),
            }
    return out


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def cluster_ci(rows, n_boot=5000, seed=0):
    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(r)
    docs = list(by_doc)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sample = [by_doc[docs[rng.randrange(len(docs))]] for _ in range(len(docs))]
        flat = [r for doc_rows in sample for r in doc_rows]
        if flat:
            diffs.append(sum(r["a"] - r["b"] for r in flat) / len(flat))
    diffs.sort()
    if not diffs:
        return None
    return [round(diffs[int(0.025 * len(diffs))], 4),
            round(diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))], 4)]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default="common_dev_60.json")
    parser.add_argument("--e1", default="e1_llm_binding.jsonl")
    parser.add_argument("--e3", default="e3_program_compiler_v2.jsonl")
    parser.add_argument("--e4", default="e4_vlm_baseline.jsonl")
    parser.add_argument("--out", default="common_rescore.json")
    args = parser.parse_args()
    common = json.load(open(T107 / args.sample))["qids"]
    from src.t107.e1_rescore import revised_gold
    gold_map = revised_gold()
    methods = {
        "e1_direct": load_e1(T107 / args.e1, gold_map),
        "e3_program": load_e3(T107 / args.e3, gold_map),
        "e4_vlm": load_method(T107 / args.e4),
    }
    summary = {"common_n": len(common), "methods": {}, "paired": {}}
    for name, res in methods.items():
        present = [q for q in common if q in res]
        ok = sum(res[q]["ok"] for q in present)
        ev = [q for q in present if res[q].get("ev_exact") is not None]
        summary["methods"][name] = {
            "n_present": len(present), "answer_ok": ok,
            "accuracy": round(ok / len(present), 4) if present else None,
            "evidence_exact": sum(bool(res[q]["ev_exact"]) for q in ev) if ev else None,
            "n_evidence_scored": len(ev),
        }
    for a_name, b_name in (("e3_program", "e1_direct"), ("e3_program", "e4_vlm"),
                           ("e1_direct", "e4_vlm")):
        ra, rb = methods[a_name], methods[b_name]
        qs = [q for q in common if q in ra and q in rb]
        if not qs:
            continue
        rows = [{"qid": q, "doc": ra[q]["doc"], "a": int(ra[q]["ok"]), "b": int(rb[q]["ok"])}
                for q in qs]
        wins = sum(1 for r in rows if r["a"] and not r["b"])
        losses = sum(1 for r in rows if r["b"] and not r["a"])
        summary["paired"][f"{a_name}_vs_{b_name}"] = {
            "n": len(rows), "a_ok": sum(r["a"] for r in rows),
            "b_ok": sum(r["b"] for r in rows), "wins": wins, "losses": losses,
            "diff": round(sum(r["a"] - r["b"] for r in rows) / len(rows), 4),
            "mcnemar_p": round(mcnemar_exact(wins, losses), 4),
            "doc_cluster_ci": cluster_ci(rows),
        }
    (T107 / args.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()