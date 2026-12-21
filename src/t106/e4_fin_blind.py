"""T106 Stage 2V: pre-registered blind financial paired test on five unseen companies.

Frozen: T104/T105 template library, synonyms, line-item/number parser, formula executor.
Manipulated: which single page is added to the initial statement evidence.

Arms (paired within question, same one-page budget):
  S0      initial statement pages only
  SF      the deployed frozen compiler (its own all-page fallback)
  REL     one page by BM25(question)
  ADJ     one adjacent page
  RND     one random unobserved page (seeded)
  IDR     one page maximizing the pre-declared interpretation-discrimination score
  IDR_SEL IDR only when the initial evidence is ambiguous
  ORACLE  the audited gold-source page (diagnostic, not a method)

Outputs: research/results/T106/fin_blind_rows.jsonl
         research/results/T106/fin_blind_summary.json
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t104.fin_statements import TEXT, block_numbers, year_order  # noqa: E402
from src.t104.fin_template import line_items, norm, page_for  # noqa: E402
from src.t105.e40_fin_scale import ALL_SYN, EXCLUDE, ORDERED, agrees, run_case  # noqa: E402

ROOT = Path("research/results/T106")
PAGES = Path("/DataDisk1/yzx/doct/artifacts/T106/page_text")
SEED = 20261221
CUES = ("including current", "excluding current", "current portion", "current maturities",
        "current installments", "short-term", "long-term", "advertising", "marketing",
        "cost of sales", "cost of products", "cost of goods", "inventory", "average",
        "total debt", "total liabilities")


def load_pages():
    for path in PAGES.glob("*.jsonl"):
        for line in open(path):
            row = json.loads(line)
            TEXT.setdefault(row["doc_id"], {})[row["page"]] = row["text"]


def match_template(question):
    q = question.lower()
    for name, pattern, formula, _ in ORDERED:
        if re.search(pattern, q):
            return name, formula
    return None, None


def roles_of(formula):
    return sorted({x for x in re.findall(r"[a-zA-Z_]+", formula)
                   if x in ALL_SYN or x in ("inv", "ar", "ap", "sti")
                   or x.endswith("_prior") or x.endswith("_prior2")})


def initial_pages(doc, formula, year):
    pages = set()
    for role in roles_of(formula):
        base = role[:-7] if role.endswith("_prior2") else role[:-6] if role.endswith("_prior") else role
        base = {"ar": "receivables", "ap": "payables", "inv": "inventory"}.get(base, base)
        if base not in ALL_SYN:
            continue
        stmt, _ = ALL_SYN[base]
        page = page_for(doc, stmt, year)
        if page:
            pages.add(page)
    return sorted(pages)


def role_candidates(doc, role, year, question, pages):
    if role.endswith("_prior2"):
        base, off = role[:-7], -2
    elif role.endswith("_prior"):
        base, off = role[:-6], -1
    else:
        base, off = role, 0
    base = {"ar": "receivables", "ap": "payables", "inv": "inventory"}.get(base, base)
    if base not in ALL_SYN:
        return []
    _, syns = ALL_SYN[base]
    targets = [norm(s) for s in syns]
    q_tokens = set(re.findall(r"[a-z]+", question.lower()))
    out = []
    for page in pages:
        if page not in TEXT[doc]:
            continue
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
            out.append({"score": round(best, 4), "label": item, "page": page,
                        "value": value})
    out.sort(key=lambda x: (-x["score"], -len(x["label"])))
    return out


def run_pages(doc, question, pages):
    name, formula = match_template(question)
    if formula is None:
        return {"status": "no_template", "value": None, "detail": {}, "ambiguous": False}
    year = int(re.search(r"(20\d{2})", question).group(1)) if re.search(r"(20\d{2})", question) else 2021
    roles = roles_of(formula)
    env, detail, ambiguous = {}, {}, False
    for role in roles:
        cands = role_candidates(doc, role, year, question, pages)
        if not cands:
            return {"status": f"unmatched:{role}", "value": None, "detail": detail,
                    "ambiguous": False}
        if len(cands) > 1 and cands[0]["value"] != cands[1]["value"]:
            ambiguous = True
        env[role] = cands[0]["value"]
        detail[role] = cands[0] | {"alternatives": cands[1:3]}
    if any(v is None for v in env.values()):
        return {"status": "null_operand", "value": None, "detail": detail,
                "ambiguous": ambiguous}
    try:
        return {"status": "ok", "value": eval(formula, {"__builtins__": {"abs": abs}}, env),
                "detail": detail, "ambiguous": ambiguous, "template": name}
    except Exception as exc:
        return {"status": f"eval:{type(exc).__name__}", "value": None, "detail": detail,
                "ambiguous": ambiguous}


def idf(doc):
    pages = sorted(TEXT[doc])
    df = Counter()
    for page in pages:
        for token in set(re.findall(r"[a-z]{3,}", TEXT[doc][page].lower())):
            df[token] += 1
    n = len(pages)
    return {t: math.log((n + 1) / (v + 1)) + 1 for t, v in df.items()}, pages


def bm25(doc, question, page, stats):
    idf_map, pages = stats
    tokens = re.findall(r"[a-z]{3,}", question.lower())
    text = TEXT[doc][page].lower()
    score = 0.0
    for token in tokens:
        tf = text.count(token)
        score += idf_map.get(token, 0.0) * tf / (tf + 1.5)
    return score


def idr_score(doc, question, page, roles):
    text = norm(TEXT[doc][page])
    label_hits = 0
    for role in roles:
        base = role[:-7] if role.endswith("_prior2") else role[:-6] if role.endswith("_prior") else role
        base = {"ar": "receivables", "ap": "payables", "inv": "inventory"}.get(base, base)
        if base not in ALL_SYN:
            continue
        for syn in ALL_SYN[base][1]:
            if norm(syn) and norm(syn) in text:
                label_hits += 1
                break
    cue_hits = sum(1 for cue in CUES if cue in text)
    q_tokens = set(re.findall(r"[a-z]{3,}", question.lower()))
    q_overlap = len(q_tokens & set(text.split())) / max(1, len(q_tokens))
    return 3 * label_hits + 2 * cue_hits + q_overlap - 0.2 * math.log(len(text) + 1)


def choose_page(doc, question, initial, arm, rng, roles, oracle_page=None):
    stats = idf(doc)
    candidates = [p for p in stats[1] if p not in initial]
    if not candidates:
        return None
    if arm == "ORACLE":
        return oracle_page if oracle_page in candidates else None
    if arm == "REL":
        return max(candidates, key=lambda p: (bm25(doc, question, p, stats), -p))
    if arm == "ADJ":
        pivot = initial[0] if initial else 1
        ordered = sorted(candidates, key=lambda p: (abs(p - pivot), p))
        return ordered[0] if ordered else None
    if arm == "RND":
        return int(rng.choice(candidates))
    if arm in ("IDR", "IDR_SEL"):
        return max(candidates, key=lambda p: (idr_score(doc, question, p, roles), -p))
    raise ValueError(arm)


def main():
    load_pages()
    spec = json.load(open(ROOT / "blind_fin_questions.json"))
    rows = []
    rng = np.random.default_rng(SEED)
    for q in spec["questions"]:
        doc, question = q["doc"], q["question"]
        name, formula = match_template(question)
        year = int(re.search(r"(20\d{2})", question).group(1))
        init = initial_pages(doc, formula, year)
        roles = roles_of(formula)
        base = run_pages(doc, question, init)
        sf = run_case(doc, question)
        arm_values = {"S0": {**base, "seconds": 0.0, "page_words": 0}}
        for arm in ("REL", "ADJ", "RND", "IDR"):
            page = choose_page(doc, question, init, arm, rng, roles)
            t0 = time.perf_counter()
            arm_values[arm] = run_pages(doc, question, init + ([page] if page else []))
            arm_values[arm]["seconds"] = round(time.perf_counter() - t0, 5)
            arm_values[arm]["extra_page"] = page
            arm_values[arm]["page_words"] = len(TEXT[doc][page].split()) if page else 0
        oracle_page = q.get("gold_source_page")
        t0 = time.perf_counter()
        arm_values["ORACLE"] = run_pages(doc, question, init + ([oracle_page] if oracle_page else []))
        arm_values["ORACLE"]["seconds"] = round(time.perf_counter() - t0, 5)
        arm_values["ORACLE"]["extra_page"] = oracle_page
        arm_values["ORACLE"]["page_words"] = len(TEXT[doc][oracle_page].split()) if oracle_page else 0
        # selective IDR: read only when the initial evidence is ambiguous or empty
        if base["ambiguous"] or base["status"] != "ok":
            page = choose_page(doc, question, init, "IDR_SEL", rng, roles)
            t0 = time.perf_counter()
            arm_values["IDR_SEL"] = run_pages(doc, question, init + ([page] if page else []))
            arm_values["IDR_SEL"]["seconds"] = round(time.perf_counter() - t0, 5)
            arm_values["IDR_SEL"]["extra_page"] = page
            arm_values["IDR_SEL"]["page_words"] = len(TEXT[doc][page].split()) if page else 0
        else:
            arm_values["IDR_SEL"] = dict(base)
            arm_values["IDR_SEL"]["extra_page"] = None
            arm_values["IDR_SEL"]["seconds"] = 0.0
            arm_values["IDR_SEL"]["page_words"] = 0
        rec = {"id": q["id"], "doc": doc, "type": q["type"], "question": question,
               "gold": q["gold"], "gold_source_page": oracle_page,
               "initial_pages": init, "template": name, "roles": roles,
               "deployed_frozen": {"status": sf[1], "value": sf[0],
                                   "correct": agrees(sf[0], q["gold"], question, sf[2], doc)
                                   if sf[1] == "ok" else False},
               "arms": {}}
        for arm, result in arm_values.items():
            correct = result["status"] == "ok" and bool(
                agrees(result["value"], q["gold"], question, result["detail"], doc))
            rec["arms"][arm] = {
                "status": result["status"], "value": result["value"],
                "extra_page": result.get("extra_page"), "correct": correct,
                "seconds": result.get("seconds", 0.0),
                "page_words": result.get("page_words", 0),
                "ambiguous": result.get("ambiguous", False),
                "detail": {k: {kk: vv for kk, vv in v.items() if kk != "alternatives"}
                           for k, v in result.get("detail", {}).items()},
                "alternatives": {k: v.get("alternatives", [])
                                 for k, v in result.get("detail", {}).items()},
            }
        rows.append(rec)

    with (ROOT / "fin_blind_rows.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    arms = ("S0", "REL", "ADJ", "RND", "IDR", "IDR_SEL", "ORACLE")
    summary = {"n": len(rows), "documents": len({r["doc"] for r in rows}),
               "deployed_frozen": {
                   "correct": sum(r["deployed_frozen"]["correct"] for r in rows),
                   "accuracy": round(sum(r["deployed_frozen"]["correct"] for r in rows) / len(rows), 4)},
               "arms": {}, "by_type": {}, "trigger_rate": None}
    for arm in arms:
        correct = sum(r["arms"][arm]["correct"] for r in rows)
        summary["arms"][arm] = {
            "correct": correct, "accuracy": round(correct / len(rows), 4),
            "seconds": round(sum(r["arms"][arm]["seconds"] for r in rows), 3),
            "page_words": sum(r["arms"][arm]["page_words"] for r in rows)}
    for arm in ("REL", "ADJ", "RND", "IDR", "IDR_SEL", "ORACLE"):
        summary["arms"][arm]["rescues"] = sum(
            1 for r in rows if r["arms"][arm]["correct"] and not r["arms"]["S0"]["correct"])
        summary["arms"][arm]["regressions"] = sum(
            1 for r in rows if r["arms"]["S0"]["correct"] and not r["arms"][arm]["correct"])
    summary["trigger_rate"] = round(sum(
        1 for r in rows if r["arms"]["IDR_SEL"]["extra_page"] is not None) / len(rows), 4)
    for typ in sorted({r["type"] for r in rows}):
        sub = [r for r in rows if r["type"] == typ]
        summary["by_type"][typ] = {
            "n": len(sub),
            "S0": sum(r["arms"]["S0"]["correct"] for r in sub),
            "IDR": sum(r["arms"]["IDR"]["correct"] for r in sub),
            "ORACLE": sum(r["arms"]["ORACLE"]["correct"] for r in sub),
        }
    # document-clustered bootstrap of the paired delta IDR - S0 (5 clusters)
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(int(r["arms"]["IDR"]["correct"]) - int(r["arms"]["S0"]["correct"]))
    docs = sorted(by_doc)
    rng2 = np.random.default_rng(SEED)
    deltas = []
    for _ in range(4000):
        pick = rng2.integers(0, len(docs), len(docs))
        vals = np.concatenate([by_doc[docs[i]] for i in pick])
        deltas.append(float(vals.mean()))
    summary["IDR_minus_S0_cluster_ci95"] = [
        round(float(np.quantile(deltas, .025)), 4), round(float(np.quantile(deltas, .975)), 4)]
    summary["note"] = ("Five clusters (companies); the cluster CI is correspondingly wide. "
                       "Gold pages are used only for scoring and for the ORACLE diagnostic.")
    (ROOT / "fin_blind_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()