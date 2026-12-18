"""Template-based obligation compiler with closed-vocabulary role grounding.

Templates are company-independent; for each role the executor selects the exact line item
from the located statement's own line-item list. No per-question formula is used.
"""
import json
import re
from pathlib import Path

from src.t104.fin_statements import TEXT, block_numbers, locate, year_order
from src.t104.fin_compiler import TITLES

ROOT = Path("research/results/T104")

# role -> statement -> synonymous labels (normalized)
SYN = {
    "revenue": ("income", ["revenues", "revenue", "net sales", "total net revenues", "net revenues", "total revenue"]),
    "cogs": ("income", ["cost of sales", "cost of revenues", "merchandise costs", "product costs"]),
    "gross_profit": ("income", ["gross profit"]),
    "ebit": ("income", ["operating income"]),
    "interest": ("income", ["interest expense"]),
    "pretax": ("income", ["income before income taxes", "earnings before income tax expense", "income before income tax expense", "income before income taxes"]),
    "tax": ("income", ["income tax expense", "provision for income taxes"]),
    "net_income": ("income", ["net income", "net earnings"]),
    "rnd": ("income", ["research and development", "product development"]),
    "inventory": ("balance", ["inventories", "merchandise inventories", "inventories, net"]),
    "receivables": ("balance", ["accounts receivable, net", "accounts receivable, net and other", "receivables, net", "trade receivables, net"]),
    "payables": ("balance", ["accounts payable"]),
    "cash": ("balance", ["cash and equivalents", "cash and cash equivalents"]),
    "sti": ("balance", ["short-term investments", "marketable securities"]),
    "ca": ("balance", ["total current assets"]),
    "cl": ("balance", ["total current liabilities"]),
    "assets": ("balance", ["total assets"]),
    "equity": ("balance", ["total stockholders' equity", "total shareholders' equity", "total equity"]),
    "ppe": ("balance", ["property and equipment, net", "property, plant and equipment, net"]),
    "ltd": ("balance", ["long-term debt", "long-term debt, net", "long-term debt, excluding current portion"]),
    "cur_ltd": ("balance", ["current portion of long-term debt"]),
    "cfo": ("cashflow", ["net cash provided by operating activities"]),
    "da": ("cashflow", ["depreciation and amortization", "depreciation of property and equipment, including internal-use software and website development, and", "depreciation and amortization of property, equipment and intangibles"]),
    "capex": ("cashflow", ["purchases of property, plant and equipment (pp&e)", "purchases of property, plant and equipment", "capital expenditures"]),
    "mkt": ("income", ["marketing", "advertising and promotion", "advertising"]),
}

# name -> (question regex, formula over roles)
TEMPLATES = {
    "inventory_turnover": (r"inventory turnover", "cogs / ((inv + inv_prior) / 2)", ["inv", "inv_prior"]),
    "receivables_turnover": (r"receive.*turnover|receivables turnover", "revenue / ((ar + ar_prior) / 2)", ["ar", "ar_prior"]),
    "payables_turnover": (r"payable.*turnover", "cogs / ((ap + ap_prior) / 2)", ["ap", "ap_prior"]),
    "cash_ratio": (r"cash[_ ]ratio", "cash / cl", []),
    "current_ratio": (r"current ratio", "ca / cl", []),
    "quick_ratio": (r"quick ratio", "(cash + sti + ar) / cl", []),
    "working_capital": (r"working capital", "revenue / (ca - cl)", []),
    "equity_ratio": (r"stockholder equity|shareholder equity|sales to equity", "revenue / equity", []),
    "asset_turnover": (r"(?<!fixed )asset turnover", "revenue / ((assets + assets_prior) / 2)", []),
    "fixed_asset_turnover": (r"fixed asset turnover", "revenue / ((ppe + ppe_prior) / 2)", []),
    "roa": (r"return on asset", "net_income / assets", []),
    "roe": (r"return on equity", "net_income / equity", []),
    "after_tax_roe": (r"after-tax return on average equity", "net_income / ((equity + equity_prior) / 2)", []),
    "effective_tax": (r"effective tax", "abs(tax) / pretax", []),
    "gross_profit_to_assets": (r"gross profit to total assets", "gross_profit / assets", []),
    "roce": (r"return on capital employed", "ebit / (assets - cl)", []),
    "ocf_ratio": (r"operating cash flow ratio|operating cash flow to current liabilit", "cfo / cl", []),
    "ocf_to_debt": (r"cash flow to total debt", "cfo / (ltd + cur_ltd)", []),
    "capex": (r"capital expenditure", "abs(capex)", []),
    "rnd_to_assets": (r"r&d to asset", "rnd / assets", []),
    "ebitda_margin": (r"ebitda.*margin", "(ebit + da) / revenue", []),
    "interest_to_debt": (r"interest expense to average long-term debt", "abs(interest) / ((ltd + ltd_prior) / 2)", []),
    "capitalization": (r"capitalization ratio", "(cur_ltd + ltd) / (cur_ltd + ltd + equity)", []),
    "cash_to_liabilities": (r"cash balance to total liabilit", "cash / (assets - equity)", []),
    "advertising_to_sales": (r"advertising.*to sales|advertsing expense to sales", "mkt / revenue", []),
}


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def page_for(doc, stmt, year):
    for t in TITLES.get(stmt, []):
        p = locate(doc, t, year)
        if p:
            return p
    return None


def line_items(doc, page):
    lines = [re.sub(r"\s+", " ", l).strip() for l in TEXT[doc][page].splitlines()]
    out = []
    for i, line in enumerate(lines):
        if not (3 <= len(line) <= 220):
            continue
        nxt = [x.replace("$", "").strip() for x in lines[i + 1:i + 4] if x]
        if any(re.fullmatch(r"\(?-?[\d,]+(?:\.\d+)?\)?", x.strip("$ ")) for x in nxt):
            out.append(line)
    return out


def ground(doc, stmt, year, synonyms):
    page = page_for(doc, stmt, year)
    if not page:
        # structural fallback: locate the line item itself on any page
        nsyn = [norm(x) for x in synonyms]
        best = (0, None, None)
        for p, t in TEXT[doc].items():
            items = line_items(doc, p)
            for item in items:
                ni = norm(item)
                if any(x in ni or ni in x for x in nsyn if len(x) > 4):
                    score = (100 if str(year) in t[:1000] else 0) + min(len(re.findall(r"\d[\d,]{2,}", t)), 80)
                    if score > best[0]:
                        best = (score, item, p)
        return (best[1], best[2]) if best[1] else (None, None)
    items = line_items(doc, page)
    nsyn = [norm(s) for s in synonyms]
    for item in items:
        ni = norm(item)
        if ni in nsyn:
            return item, page
    for item in items:
        ni = norm(item)
        if any(s in ni or ni in s for s in nsyn if len(s) > 4):
            return item, page
    # page found but item absent: structural fallback over all pages
    best = (0, None, None)
    for p, t in TEXT[doc].items():
        for item in line_items(doc, p):
            ni = norm(item)
            if len(ni) < 5:
                continue
            if any(x in ni or ni in x for x in nsyn if len(x) > 4):
                score = (100 if str(year) in t[:1000] else 0) + min(len(re.findall(r"\d[\d,]{2,}", t)), 80)
                if score > best[0]:
                    best = (score, item, p)
    return (best[1], best[2]) if best[1] else (None, page)


def infer_year(q):
    m = re.search(r"(20\d{2})", q)
    return int(m.group(1)) if m else 2021


def run_case(doc, q):
    t = next((name for name, (pat, _, _) in TEMPLATES.items() if re.search(pat, q.lower())), None)
    if not t:
        return None, "no_template", {}
    _, formula, _ = TEMPLATES[t]
    year = infer_year(q)
    roles = {}
    # operands named like inv_prior / assets_prior use the same role offset -1
    need = {x for x in re.findall(r"[a-zA-Z_]+", formula)
            if x in SYN or x in ("inv", "ar", "ap", "sti") or x.endswith("_prior")}
    env = {}
    detail = {}
    for name in need:
        base = name[:-6] if name.endswith("_prior") else name
        off = -1 if name.endswith("_prior") else 0
        if base == "ar":
            base = "receivables"
        if base == "ap":
            base = "payables"
        if base == "inv":
            base = "inventory"
        if base not in SYN:
            return None, f"unknown_role:{base}", {}
        stmt, syns = SYN[base]
        label, page = ground(doc, stmt, year, syns)
        if not label:
            return None, f"unmatched:{base}", detail
        nums, _ = block_numbers(doc, page, label)
        idx = year_order(doc, page, year + off)
        val = nums[idx] if len(nums) > idx else None
        env[name] = val
        detail[name] = {"label": label, "page": page, "value": val}
    if any(v is None for v in env.values()):
        return None, "null_operand", detail
    try:
        return eval(formula, {"__builtins__": {"abs": abs}}, env), "ok", detail
    except Exception as exc:
        return None, f"eval:{type(exc).__name__}", detail


def main():
    rows = json.load(open(ROOT / "fin_statements.json"))
    out = []
    for r in rows:
        val, status, detail = run_case(r["doc_id"], r["question"])
        out.append({"doc_id": r["doc_id"], "question": r["question"], "kind": r["kind"],
                    "value": val, "status": status, "detail": detail})
        print(r["kind"], status, val, flush=True)
    (ROOT / "fin_template.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()