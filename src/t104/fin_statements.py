"""Obligation-driven financial-ratio acquisition.

Question -> formula obligations (line item, fiscal year, statement type) -> locate the
statement page by its title -> extract the operand from native text -> compute.
No gold answers or gold pages are used; formulas are a domain library.
"""
import json, re
from pathlib import Path

ROOT = Path("research/results/T104")
TEXT = {}
for line in open(ROOT / "page_text.jsonl"):
    r = json.loads(line)
    TEXT.setdefault(r["doc_id"], {})[r["page"]] = r["text"]

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def num(s):
    return float(s.replace(",", ""))


def locate(doc, title, year):
    anchor = title.startswith("ANCHOR:")
    if anchor:
        title = title[7:]
    head_c, any_c = [], []
    for p, t in TEXT[doc].items():
        low = t.lower()
        pos = low.find(title.lower())
        if pos < 0:
            continue
        digits = len(re.findall(r"\d[\d,]{2,}", t))
        yr = 100 if str(year) in t[:800] else 0
        score = yr + min(digits, 120)
        if anchor or pos < 150:
            head_c.append((score - pos * 0.1, -p, p))
        else:
            any_c.append((score, -p, p))
    pick = head_c or any_c
    return max(pick)[2] if pick else None


def year_order(doc, page, year):
    t = TEXT[doc][page]
    head = t[:800]
    years = [int(y) for y in re.findall(r"(19\d{2}|20\d{2})", head)]
    seen = []
    for y in years:
        if y not in seen:
            seen.append(y)
    if year in seen:
        return seen.index(year)
    return 0


def block_numbers(doc, page, label, limit=8):
    """Numbers that follow a label, one per line (PyMuPDF line layout)."""
    t = TEXT[doc][page]
    lines = [re.sub(r"\s+", " ", l).strip() for l in t.splitlines()]
    lab = label.lower().replace("\u2019", "'").replace("\u2018", "'")
    for i, line in enumerate(lines):
        if line.lower().replace("\u2019", "'").replace("\u2018", "'").startswith(lab):
            nums, j = [], i + 1
            while j < len(lines) and len(nums) < limit:
                cell = lines[j].replace("$", "").strip()
                if not cell:
                    j += 1; continue
                neg = cell.startswith("(") and cell.endswith(")")
                core = cell.strip("()").strip()
                if re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", core):
                    v = num(core)
                    nums.append(-v if neg else v); j += 1
                else:
                    break
            return nums, line
    return [], None


def operand(doc, page, label, year):
    nums, line = block_numbers(doc, page, label)
    idx = year_order(doc, page, year)
    if len(nums) > idx:
        return nums[idx], line
    return None, line


def ratio_formula(kind):
    return {
        "inventory_turnover": lambda v: v["cogs"] / ((v["inv"] + v["inv_prior"]) / 2),
        "receivables_turnover": lambda v: v["rev"] / ((v["ar"] + v["ar_prior"]) / 2),
        "payables_turnover": lambda v: v["cogs"] / ((v["ap"] + v["ap_prior"]) / 2),
        "cash_ratio": lambda v: v["cash"] / v["cl"],
        "sales_to_working_capital": lambda v: v["rev"] / (v["ca"] - v["cl"]),
        "advertising_to_sales": lambda v: v["mkt"] / v["rev"],
        "sales_to_equity": lambda v: v["rev"] / v["eq"],
        "fixed_asset_turnover": lambda v: v["rev"] / ((v["ppe"] + v["ppe_prior"]) / 2),
        "rnd_to_assets": lambda v: v["rnd"] / v["assets"],
        "current_ratio": lambda v: v["ca"] / v["cl"],
        "quick_ratio": lambda v: (v["cash"] + v["sti"] + v["ar"]) / v["cl"],
        "roa": lambda v: v["ni"] / v["assets"],
        "roe": lambda v: v["ni"] / v["eq"],
        "capex": lambda v: abs(v["capex"]),
        "effective_tax": lambda v: abs(v["tax"]) / v["pretax"],
        "cash_to_liabilities": lambda v: v["cash"] / (v["assets"] - v["eq"]),
        "ocf_to_cl": lambda v: v["cfo"] / v["cl"],
        "gross_profit_to_assets": lambda v: v["gp"] / v["assets"],
        "roce": lambda v: v["ebit"] / (v["assets"] - v["cl"]),
        "ocf_ratio": lambda v: v["cfo"] / v["cl"],
    }[kind]


CASES = [
    # (doc, question, year, kind, [(key, page_title, label, year_offset)])
    ("NIKE_2021_10K.pdf", "what is the FY2021 inventory turnover ratio for Nike?Round your answer to two decimal places.", 2021, "inventory_turnover", [("cogs", "CONSOLIDATED STATEMENTS OF INCOME", "Cost of sales", 0), ("inv", "CONSOLIDATED BALANCE SHEETS", "Inventories", 0), ("inv_prior", "CONSOLIDATED BALANCE SHEETS", "Inventories", 1)]),
    ("NIKE_2021_10K.pdf", "What is receive turnover in FY2021 for Nike? Round your answer to two decimal places.", 2021, "receivables_turnover", [("rev", "CONSOLIDATED STATEMENTS OF INCOME", "Revenues", 0), ("ar", "CONSOLIDATED BALANCE SHEETS", "Accounts receivable, net", 0), ("ar_prior", "CONSOLIDATED BALANCE SHEETS", "Accounts receivable, net", 1)]),
    ("NIKE_2021_10K.pdf", "What is payables  turnover in FY2021 for Nike? Round your answer to two decimal places.", 2021, "payables_turnover", [("cogs", "CONSOLIDATED STATEMENTS OF INCOME", "Cost of sales", 0), ("ap", "CONSOLIDATED BALANCE SHEETS", "Accounts payable", 0), ("ap_prior", "CONSOLIDATED BALANCE SHEETS", "Accounts payable", 1)]),
    ("NIKE_2021_10K.pdf", "What is  cash_ratio in FY2021 for Nike? Round your answer to two decimal places.", 2021, "cash_ratio", [("cash", "CONSOLIDATED BALANCE SHEETS", "Cash and equivalents", 0), ("cl", "CONSOLIDATED BALANCE SHEETS", "Total current liabilities", 0)]),
    ("NETFLIX_2015_10K.pdf", "What is sales to working capital ratio of Neflix in FY 2015?Round your answer to two decimal places.", 2015, "sales_to_working_capital", [("rev", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Revenues", 0), ("ca", "CONSOLIDATED BALANCE SHEETS", "Total current assets", 0), ("cl", "CONSOLIDATED BALANCE SHEETS", "Total current liabilities", 0)]),
    ("NETFLIX_2015_10K.pdf", "what is advertsing expense to sales ratio of Neflix in FY 2015? Round your answer to three decimal places.", 2015, "advertising_to_sales", [("mkt", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Marketing", 0), ("rev", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Revenues", 0)]),
    ("NETFLIX_2015_10K.pdf", "what is sales to stockholder equity ratio  of Neflix in FY 2015? Round your answer to three decimal places.", 2015, "sales_to_equity", [("rev", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Revenues", 0), ("eq", "CONSOLIDATED BALANCE SHEETS", "Total stockholders", 0)]),
    ("ACTIVISIONBLIZZARD_2019_10K.pdf", "what is the FY2019 fixed asset turnover ratio for Activision Blizzard?", 2019, "fixed_asset_turnover", [("rev", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Total net revenues", 0), ("ppe", "CONSOLIDATED BALANCE SHEETS", "Property and equipment, net", 0), ("ppe_prior", "CONSOLIDATED BALANCE SHEETS", "Property and equipment, net", 1)]),
    ("ACTIVISIONBLIZZARD_2019_10K.pdf", "what is R&D to asset ratio for Activision Blizzard in FY 2019?", 2019, "rnd_to_assets", [("rnd", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Product development", 0), ("assets", "CONSOLIDATED BALANCE SHEETS", "Total assets", 0)]),
    ("NIKE_2021_10K.pdf", "What is current ratio in FY2021 for Nike?  Round your answer to two decimal places.", 2021, "current_ratio", [("ca", "CONSOLIDATED BALANCE SHEETS", "Total current assets", 0), ("cl", "CONSOLIDATED BALANCE SHEETS", "Total current liabilities", 0)]),
    ("NIKE_2021_10K.pdf", "What is quick ratio cycle in FY2021 for Nike? Round your answer to two decimal places.", 2021, "quick_ratio", [("cash", "CONSOLIDATED BALANCE SHEETS", "Cash and equivalents", 0), ("sti", "CONSOLIDATED BALANCE SHEETS", "Short-term investments", 0), ("ar", "CONSOLIDATED BALANCE SHEETS", "Accounts receivable, net", 0), ("cl", "CONSOLIDATED BALANCE SHEETS", "Total current liabilities", 0)]),
    ("AMAZON_2017_10K.pdf", "what is Amazon's FY2017 return on asset ? round your answer to three decimal", 2017, "roa", [("ni", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Net income", 0), ("assets", "CONSOLIDATED BALANCE SHEETS", "Total assets", 0)]),
    ("AMAZON_2017_10K.pdf", "what is Amazon's FY2017 return on equity? round your answer to three decimal", 2017, "roe", [("ni", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Net income", 0), ("eq", "CONSOLIDATED BALANCE SHEETS", "Total stockholders", 0)]),
    ("3M_2018_10K.pdf", "What is the FY2018 capital expenditure amount (in USD millions) for 3M based on cash flow statement?", 2018, "capex", [("capex", "ANCHOR:Cash Flows from Investing Activities", "Purchases of property, plant and equipment (PP&E)", 0)]),
    ("AMAZON_2017_10K.pdf", "what is Amazon's FY2017 effective tax rate? round your answer to three decimal", 2017, "effective_tax", [("tax", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Provision for income taxes", 0), ("pretax", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Income before income taxes", 0)]),
    ("AMAZON_2017_10K.pdf", "what is Amazon's FY2017 cash balance to total liability ratio? round your answer to three decimal", 2017, "cash_to_liabilities", [("cash", "CONSOLIDATED BALANCE SHEETS", "Cash and cash equivalents", 0), ("assets", "CONSOLIDATED BALANCE SHEETS", "Total assets", 0), ("eq", "CONSOLIDATED BALANCE SHEETS", "Total stockholders", 0)]),
    ("COSTCO_2021_10K.pdf", "what is Operating cash flow to Current Liabilitiesfor COSTCO in FY2021? Round your answer to three decimal places.", 2021, "ocf_to_cl", [("cfo", "CONSOLIDATED STATEMENTS OF CASH FLOWS", "Net cash provided by operating activities", 0), ("cl", "CONSOLIDATED BALANCE SHEETS", "Total current liabilities", 0)]),
    ("BESTBUY_2023_10K.pdf", "What is effective tax ratio of Best Buy for for the fiscal year ending January 28, 2023?Answer in percentage t", 2023, "effective_tax", [("tax", "Consolidated Statements of Earnings", "Income tax expense", 0), ("pretax", "Consolidated Statements of Earnings", "Earnings before income tax expense", 0)]),
    ("BESTBUY_2023_10K.pdf", "what is Gross Profit to Total Assets ratio for Best Buy for the fiscal year ending January 28, 2023? Round You", 2023, "gross_profit_to_assets", [("gp", "Consolidated Statements of Earnings", "Gross profit", 0), ("assets", "Consolidated Balance Sheets", "Total assets", 0)]),
    ("BESTBUY_2023_10K.pdf", "what is Return on Capital Employed for the fiscal year ending January 28, 2023? round your answer to three dec", 2023, "roce", [("ebit", "Consolidated Statements of Earnings", "Operating income", 0), ("assets", "Consolidated Balance Sheets", "Total assets", 0), ("cl", "Consolidated Balance Sheets", "Total current liabilities", 0)]),
    ("ADOBE_2015_10K.pdf", "what is the FY2015 operating cash flow ratio for Adobe?", 2015, "ocf_ratio", [("cfo", "CONSOLIDATED STATEMENTS OF CASH FLOWS", "Net cash provided by operating activities", 0), ("cl", "CONSOLIDATED BALANCE SHEETS", "Total current liabilities", 0)]),
]


def main():
    out = []
    for doc, q, year, kind, ops in CASES:
        vals, ev = {}, []
        for key, title, label, off in ops:
            page = locate(doc, title, year)
            v, line = operand(doc, page, label, year - off) if page else (None, None)
            # year_offset uses column order, not literal year; recompute by index
            if page:
                nums, _ = block_numbers(doc, page, label)
                idx = year_order(doc, page, year - off)
                v = nums[idx] if len(nums) > idx else None
            vals[key] = v
            ev.append({"key": key, "page": page, "label": label, "value": v})
        try:
            r = ratio_formula(kind)(vals)
        except Exception:
            r = None
        out.append({"doc_id": doc, "question": q, "kind": kind, "values": vals,
                    "raw_ratio": r, "evidence": ev})
        print(kind, vals, "=>", r, flush=True)
    (ROOT / "fin_statements.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
