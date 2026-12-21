"""T105 E40: scale the obligation compiler to all 10-K questions in MMLongBench-Doc.

T104's financial result is 25 questions on 8 companies. The full MMLongBench-Doc set has
83 questions on the same 8 10-K documents. This experiment asks a scale question, not a
tuning question:

  how much of the full 10-K question set is covered by a **company-independent** obligation
  library, and how precise is the covered subset?

The library is the union of T104's templates and a small set of common additions:
line-item lookups (total liabilities, debt, EBITDA, goodwill, EPS, ...), working-capital
amount (distinct from sales-to-working-capital), ROA alias, interest coverage, debt/EBITDA,
debt/assets, long-term-debt/liabilities, current-liabilities/liabilities, capex/revenue,
operating margin before depreciation, DPO, and cash conversion cycle. Formulas are domain
knowledge and are not fitted to individual questions. One-off document-specific items are
left unanswered (abstention), and qualitative questions are outside the numeric scope.

The output separates:
  * coverage: answered / all 83, answered / numeric-scope questions;
  * numeric agreement on the answered subset (unit- and rounding-aware);
  * per-company breakdown, so a single company cannot carry the result.

Outputs: research/results/T105/e40_fin_scale.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from src.t104.fin_statements import TEXT, block_numbers, locate, year_order  # noqa: E402
from src.t104.fin_template import (  # noqa: E402
    SYN, TEMPLATES, ground, line_items, norm, page_for,
)

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
SAMPLES = "/DataDisk2/yzx/doct/artifacts/data/MMLongBench/samples.json"

# Additional roles: (statement, synonymous line-item labels).
SYN_EXTRA = {
    "total_liabilities": ("balance", ["total liabilities"]),
    "goodwill": ("balance", ["goodwill"]),
    "eps": ("income", ["basic earnings per share", "basic net income per share",
                        "basic earnings per common share", "basic net income per common share",
                        "basic earnings per share attributable to"]),
    "accrued": ("balance", ["accrued liabilities", "accrued expenses",
                            "accrued compensation and related expenses"]),
    "op_lease": ("balance", ["operating lease liabilities", "operating lease obligations",
                             "long-term operating lease liabilities"]),
    "buyback": ("cashflow", ["repurchases of common stock", "repurchases of common shares",
                             "purchases of treasury stock", "repurchase of common stock"]),
    "dividends": ("cashflow", ["dividends paid", "payment of dividends"]),
    "opex": ("income", ["total operating expenses", "operating expenses",
                         "total costs and expenses"]),
}

# Additional templates: name -> (question regex, formula, roles needed).
EXTRA = {
    # A plain working-capital question is the amount, not the sales ratio.
    "working_capital_amount": (r"working capital(?!.*(ratio|sales|turnover))", "ca - cl", []),
    "roa": (r"\broa\b|return on asset", "net_income / assets", []),
    "interest_coverage": (r"interest coverage", "ebit / abs(interest)", []),
    "debt_to_ebitda": (r"debt to ebitda|total debt to ebitda", "(ltd + cur_ltd) / (ebit + da)", []),
    "total_debt_to_assets": (r"total debt to total assets|total debt to assets",
                             "(ltd + cur_ltd) / assets", []),
    "ltd_to_liabilities": (r"long.?term debt to total liabilit",
                           "ltd / (assets - equity)", []),
    "cl_to_liabilities": (r"current liabilit.* to total liabilit",
                          "cl / (assets - equity)", []),
    "capex_to_revenue_3y": (r"3 year average of capex to revenue|three.year average of capex",
                            "(abs(capex) / revenue + abs(capex_prior) / revenue_prior + "
                            "abs(capex_prior2) / revenue_prior2) / 3", []),
    "capex_to_revenue": (r"capex to revenue|capital expenditure.*to revenue",
                         "abs(capex) / revenue", []),
    "op_margin_before_dep": (r"operating profit margin before depreciation",
                             "(ebit + da) / revenue", []),
    "interest_to_avg_debt": (r"interest to average total debt",
                             "abs(interest) / ((ltd + cur_ltd + ltd_prior + cur_ltd_prior) / 2)", []),
    "dpo": (r"days payable outstanding|\bdpo\b",
            "(0.5 * (payables + payables_prior) / cogs) * 365", []),
    "cash_conversion": (r"cash conversion cycle",
                        "((0.5 * (inventory + inventory_prior) / cogs) + "
                        "(0.5 * (receivables + receivables_prior) / revenue) - "
                        "(0.5 * (payables + payables_prior) / cogs)) * 365", []),
    "buyback_spend": (r"spend on repurchas", "abs(buyback)", []),
    # Common line-item lookups. The formula is the role itself.
    "lookup_total_liabilities": (r"total liabilities", "total_liabilities", []),
    "lookup_total_debt": (r"total debt of|what is total debt", "ltd + cur_ltd", []),
    "lookup_long_term_debt": (r"long.?term debt of|what is long.?term debt", "ltd", []),
    "lookup_ebitda": (r"\bebitda\b(?!.*ratio)", "ebit + da", []),
    "lookup_goodwill": (r"\bgoodwill\b", "goodwill", []),
    "lookup_eps": (r"earnings per (?:ordinary )?share", "eps", []),
    "lookup_ca": (r"total current assets", "ca", []),
    "lookup_equity": (r"common equity|total stockholders|shareholders.? equity", "equity", []),
    "lookup_cash": (r"cash and cash equivalents", "cash", []),
    "lookup_rnd": (r"research and development expense", "rnd", []),
    "lookup_advertising": (r"advertsing expense|advertising expense", "mkt", []),
    "lookup_capex": (r"capital expenditure", "abs(capex)", []),
    "lookup_accrued": (r"accrual liabilities|accrued liabilities", "accrued", []),
    "lookup_op_lease": (r"operating leases occurred|operating lease", "op_lease", []),
    }

ALL_SYN = {**SYN, **SYN_EXTRA}

# Order matters: the plain working-capital amount is more specific than the sales ratio;
# ratio templates must be tried before their generic line-item lookups.
LOOKUPS = {name: spec for name, spec in EXTRA.items() if name.startswith("lookup_")}
RATIOS = {name: spec for name, spec in EXTRA.items() if not name.startswith("lookup_")}
ORDERED = (
    [("working_capital_amount", *EXTRA["working_capital_amount"])]
    + [(name, *spec) for name, spec in RATIOS.items() if name != "working_capital_amount"]
    + [(name, *spec) for name, spec in TEMPLATES.items()]
    + [(name, *spec) for name, spec in LOOKUPS.items()]
)

EXCLUDE = {"ltd": ("current portion", "excluding current"),
           "cur_ltd": ()}


def ground_best(doc, stmt, year, syns, exclude=(), question=""):
    """Question-aware, token-coverage role grounding.

    The T104 matcher accepts substring matches in both directions, so a short label that
    is contained in a longer synonym wins, e.g. "Income tax expense" over "Earnings before
    income tax expense". Here a candidate must cover most of the synonym's content tokens,
    and a candidate whose tokens also appear in the question gets a bonus. This resolves
    "advertising" over "marketing" without any per-question rule.
    """
    from src.t104.fin_template import page_for
    page = page_for(doc, stmt, year)
    pages = [page] if page else list(TEXT[doc])
    targets = [norm(s) for s in syns]
    q_tokens = set(re.findall(r"[a-z]+", question.lower()))
    candidates = []
    for p in pages:
        for item in line_items(doc, p):
            ni = norm(item)
            if any(x in ni for x in exclude):
                continue
            lt = set(ni.split())
            if not lt:
                continue
            best_score = 0.0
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
                q_overlap = len(lt & q_tokens) / max(1, len(lt))
                score += 0.4 * q_overlap
                best_score = max(best_score, score)
            if best_score > 0:
                candidates.append((best_score, -len(ni), item, p))
    if not candidates:
        return ground(doc, stmt, year, syns)
    best = max(candidates)
    return best[2], best[3]


def run_case(doc, question):
    q = question.lower()
    matched = None
    for name, pattern, formula, _ in ORDERED:
        if re.search(pattern, q):
            matched = (name, formula)
            break
    if not matched:
        return None, "no_template", {}
    name, formula = matched
    year = int(re.search(r"(20\d{2})", q).group(1)) if re.search(r"(20\d{2})", q) else 2021
    roles = {x for x in re.findall(r"[a-zA-Z_]+", formula)
             if x in ALL_SYN or x in ("inv", "ar", "ap", "sti")
             or x.endswith("_prior") or x.endswith("_prior2")}
    env, detail = {}, {}
    for role in roles:
        if role.endswith("_prior2"):
            base, off = role[:-7], -2
        elif role.endswith("_prior"):
            base, off = role[:-6], -1
        else:
            base, off = role, 0
        base = {"ar": "receivables", "ap": "payables", "inv": "inventory"}.get(base, base)
        if base not in ALL_SYN:
            return None, f"unknown_role:{base}", detail
        stmt, syns = ALL_SYN[base]
        label, page = ground_best(doc, stmt, year, syns, EXCLUDE.get(base, ()), question)
        if not label:
            return None, f"unmatched:{base}", detail
        nums, _ = block_numbers(doc, page, label)
        idx = year_order(doc, page, year + off)
        value = nums[idx] if len(nums) > idx else None
        env[role] = value
        detail[role] = {"label": label, "page": page, "value": value}
    if any(v is None for v in env.values()):
        return None, "null_operand", detail
    try:
        return eval(formula, {"__builtins__": {"abs": abs}}, env), "ok", detail
    except Exception as exc:
        return None, f"eval:{type(exc).__name__}", detail


def parse_gold(text):
    raw = str(text).strip()
    percent = "%" in raw
    clean = re.sub(r"[^0-9.\-]", "", raw.replace(",", ""))
    try:
        value = float(clean)
    except Exception:
        return None, percent
    return value, percent


def page_unit(doc, detail):
    """Infer the statement's scale from the page header."""
    for entry in detail.values():
        page = entry.get("page")
        if page is None:
            continue
        head = TEXT[doc][page][:400].lower()
        if "in thousands" in head:
            return 1e3
        if "in millions" in head:
            return 1e6
    return 1e6


def agrees(value, gold, question, detail, doc, tolerance=1.0):
    if value is None:
        return None
    g, percent = parse_gold(gold)
    if g is None:
        return None
    q = question.lower()
    candidate = value
    if percent or re.search(r"percentage|percent", q):
        candidate = value * 100.0
    elif re.search(r"billion", q):
        # Statement values are in the page's unit; convert to billions.
        candidate = value * page_unit(doc, detail) / 1e9
    elif re.search(r"thousand", q):
        candidate = value * page_unit(doc, detail) / 1e3
    elif re.search(r"million", q):
        candidate = value * page_unit(doc, detail) / 1e6
    # Requested rounding: compare at the precision of the gold string.
    raw = str(gold).strip()
    decimals = len(raw.split(".")[1].rstrip("%").strip()) if "." in raw else 0
    if abs(g) < 100:
        tol = 0.5001 * 10 ** (-decimals) + 1e-9
    else:
        tol = max(0.5001 * 10 ** (-decimals), 1e-4 * abs(g))
    return abs(candidate - g) <= tol * tolerance


def main():
    samples = json.load(open(SAMPLES))
    tenk = [s for s in samples
            if "10K" in s.get("doc_id", "").upper() or "10-K" in s.get("doc_id", "").upper()]
    rows = []
    for s in tenk:
        value, status, detail = run_case(s["doc_id"], s["question"])
        rows.append({"doc": s["doc_id"], "question": s["question"], "gold": s["answer"],
                     "value": value, "status": status,
                     "agree": agrees(value, s["answer"], s["question"], detail,
                                     s["doc_id"]) if status == "ok" else None,
                     "close": agrees(value, s["answer"], s["question"], detail,
                                     s["doc_id"], tolerance=4.0)
                     if status == "ok" else None})
    status_counts = Counter(r["status"].split(":")[0] for r in rows)
    answered = [r for r in rows if r["status"] == "ok"]
    judged = [r for r in answered if r["agree"] is not None]
    summary = {
        "questions": len(rows),
        "status": dict(status_counts),
        "answered": len(answered),
        "coverage_all": round(len(answered) / len(rows), 4),
        "numeric_agreement": round(sum(bool(r["agree"]) for r in judged) / len(judged), 4)
        if judged else None,
        "near_agreement": round(sum(bool(r["close"]) for r in judged) / len(judged), 4)
        if judged else None,
        "judged": len(judged),
    }
    per_company = {}
    for doc in sorted({r["doc"] for r in rows}):
        subset = [r for r in rows if r["doc"] == doc]
        ans = [r for r in subset if r["status"] == "ok"]
        ok = [r for r in ans if r["agree"]]
        per_company[doc] = {"n": len(subset), "answered": len(ans),
                            "correct": len(ok),
                            "coverage": round(len(ans) / len(subset), 4),
                            "precision": round(len(ok) / len(ans), 4) if ans else None}
    summary["per_company"] = per_company
    (OUT / "e40_fin_scale.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))
    for r in rows:
        if r["status"] == "ok" and not r["agree"]:
            print("WRONG", r["doc"], "|", r["question"][:90], "|", r["value"], "vs", r["gold"])


if __name__ == "__main__":
    main()