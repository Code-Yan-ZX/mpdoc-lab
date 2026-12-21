"""T106 Stage 1b: frozen-stack oracle rescue ceiling for the financial 10-K residuals.

For each residual question we enumerate every (label, page, value) binding the frozen
synonym list and frozen line-item/number parser can produce on *any* page, evaluate the
frozen template formula over all combinations, and ask whether the gold answer is reachable
without changing the parser, the synonyms, or the formula. Gold is used only to score the
oracle; no method sees it.

Outputs: research/results/T106/frozen_oracle.jsonl
         research/results/T106/frozen_oracle_summary.json
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from src.t104.fin_statements import TEXT, block_numbers, year_order  # noqa: E402
from src.t104.fin_template import line_items, norm  # noqa: E402
from src.t105.e40_fin_scale import ALL_SYN, EXCLUDE, ORDERED, agrees  # noqa: E402

SAMPLES = "/DataDisk2/yzx/doct/artifacts/data/MMLongBench/samples.json"
DEST = Path("research/results/T106")


def role_candidates(doc, role, year, question, limit=6):
    """Top frozen-parser bindings for a role on every page (oracle search)."""
    if role.endswith("_prior2"):
        base, off = role[:-7], -2
    elif role.endswith("_prior"):
        base, off = role[:-6], -1
    else:
        base, off = role, 0
    base = {"ar": "receivables", "ap": "payables", "inv": "inventory"}.get(base, base)
    if base not in ALL_SYN:
        return []
    stmt, syns = ALL_SYN[base]
    targets = [norm(s) for s in syns]
    q_tokens = set(re.findall(r"[a-z]+", question.lower()))
    candidates = []
    for page, text in TEXT[doc].items():
        for item in line_items(doc, page):
            ni = norm(item)
            if any(x in ni for x in EXCLUDE.get(base, ())):
                continue
            lt = set(ni.split())
            if not lt:
                continue
            best = 0.0
            for target in targets:
                st = Counter(target.split())
                if not st:
                    continue
                if ni == target:
                    score = 3.0
                else:
                    shared = sum((Counter(lt) & st).values())
                    cover = shared / sum(st.values())
                    prec = shared / len(lt)
                    if cover < 0.75 or prec < 0.5:
                        continue
                    score = cover + 0.5 * prec
                best = max(best, score + 0.4 * len(lt & q_tokens) / max(1, len(lt)))
            if best <= 0:
                continue
            nums, _ = block_numbers(doc, page, item)
            idx = year_order(doc, page, year + off)
            value = nums[idx] if len(nums) > idx else None
            candidates.append({"score": round(best, 4), "label": item, "page": page,
                               "index": idx, "value": value})
    candidates.sort(key=lambda x: (-x["score"], -len(x["label"])))
    # keep the best binding per (label, page) and then the top-k overall
    seen, unique = set(), []
    for c in candidates:
        key = (c["label"].lower(), c["page"], c["value"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique[:limit]


def roles_of(formula):
    return [x for x in re.findall(r"[a-zA-Z_]+", formula)
            if x in ALL_SYN or x in ("inv", "ar", "ap", "sti")
            or x.endswith("_prior") or x.endswith("_prior2")]


def match_template(question):
    q = question.lower()
    for name, pattern, formula, _ in ORDERED:
        if re.search(pattern, q):
            return name, formula
    return None, None


def main():
    samples = json.load(open(SAMPLES))
    tenk = [s for s in samples if "10K" in s.get("doc_id", "").upper()
            or "10-K" in s.get("doc_id", "").upper()]
    rows = []
    for s in tenk:
        q = s["question"]
        name, formula = match_template(q)
        if formula is None:
            continue
        year = int(re.search(r"(20\d{2})", q).group(1)) if re.search(r"(20\d{2})", q) else 2021
        roles = roles_of(formula)
        per_role = {role: role_candidates(s["doc_id"], role, year, q) for role in roles}
        # Evaluate the frozen formula over the frozen-parser candidate bindings.
        best = None
        combos = 0
        keys = [r for r in roles if per_role.get(r)]
        for choice in itertools.product(*[per_role[r] for r in keys]):
            combos += 1
            env = {}
            for role, cand in zip(keys, choice):
                env[role] = cand["value"]
            if any(v is None for v in env.values()):
                continue
            try:
                value = eval(formula, {"__builtins__": {"abs": abs}}, env)
            except Exception:
                continue
            if agrees(value, s["answer"], q, {}, s["doc_id"]):
                binding = {role: cand for role, cand in zip(keys, choice)}
                if best is None or sum(c["score"] for c in binding.values()) > best["score"]:
                    best = {"value": value, "score": sum(c["score"] for c in binding.values()),
                            "binding": binding}
        # Cap the combinatorial explosion: 6^k is small for this library (k<=4).
        rows.append({
            "doc": s["doc_id"], "question": q, "gold": s["answer"],
            "template": name, "formula": formula, "roles": roles,
            "candidates": {role: per_role.get(role, []) for role in roles},
            "combos": combos,
            "oracle_rescue": best is not None,
            "oracle_solution": best,
        })
    with (DEST / "frozen_oracle.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Restrict the rescue ceiling to the questions the deployed compiler actually gets
    # wrong or leaves unanswered.
    e40 = {(r["doc"], r["question"]): r
           for r in json.load(open("research/results/T105/e40_fin_scale.json"))["rows"]}
    residuals = []
    for r in rows:
        actual = e40[(r["doc"], r["question"])]
        actual_ok = actual["status"] == "ok" and bool(actual["agree"])
        if not actual_ok:
            residuals.append(r | {"actual_status": actual["status"],
                                  "actual_value": actual["value"],
                                  "actual_gold": actual["gold"]})
    residual_rescued = [r for r in residuals if r["oracle_rescue"]]
    rescued = [r for r in rows if r["oracle_rescue"]]
    summary = {
        "questions_with_template": len(rows),
        "oracle_rescues": len(rescued),
        "actual_residuals_with_template": len(residuals),
        "residual_oracle_rescues": len(residual_rescued),
        "residual_rows": [
            {"doc": r["doc"], "question": r["question"], "actual_status": r["actual_status"],
             "actual_value": r["actual_value"], "gold": r["actual_gold"],
             "oracle_rescue": r["oracle_rescue"]} for r in residuals],
        "by_doc": dict(Counter(r["doc"] for r in rescued)),
        "rescued_questions": [
            {"doc": r["doc"], "question": r["question"], "gold": r["gold"],
             "template": r["template"], "oracle_value": r["oracle_solution"]["value"],
             "binding_pages": [v["page"] for v in r["oracle_solution"]["binding"].values()]}
            for r in rescued],
        "note": ("Oracle searches every page with the frozen synonym list, line-item "
                 "extractor and number parser, and evaluates the frozen formula. A rescue "
                 "means one more read could work *without changing parser or formula*."),
    }
    (DEST / "frozen_oracle_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()