"""Held-out financial confirmation (pre-registered in protocols/T104_financial_holdout.md)."""
import json
from pathlib import Path
from src.t104.fin_statements import block_numbers, locate, year_order, TEXT

ROOT = Path("research/results/T104")
CASES = [
    ("AMAZON_2017_10K.pdf", "what is Amazon's FY2017 Interest Expense to Average Long-Term Debt Ratio?  round your answer to three decimal", 2017,
     [("interest", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Interest expense", 0),
      ("debt", "CONSOLIDATED BALANCE SHEETS", "Long-term debt", 0),
      ("debt_prior", "CONSOLIDATED BALANCE SHEETS", "Long-term debt", -1)], "interest_to_debt"),
    ("BESTBUY_2023_10K.pdf", "what is After-tax Return on Average Equity  for the fiscal year ending January 28, 2023? round your answer to ", 2023,
     [("ni", "Consolidated Statements of Earnings", "Net earnings", 0),
      ("eq", "Consolidated Balance Sheets", "Total equity", 0),
      ("eq_prior", "Consolidated Balance Sheets", "Total equity", -1)], "after_tax_roe"),
    ("BESTBUY_2023_10K.pdf", "what is capitalization ratio for Best Buy for the fiscal year ending January 28, 2023? Answer in percentage te", 2023,
     [("cur", "Consolidated Balance Sheets", "Current portion of long-term debt", 0),
      ("ltd", "Consolidated Balance Sheets", "Long-term debt", 0),
      ("eq", "Consolidated Balance Sheets", "Total equity", 0)], "capitalization"),
    ("NETFLIX_2015_10K.pdf", "what is the FY2015 unadjusted EBITDA % margin for Netflix?Answer in percentage term, round to one decimal plac", 2015,
     [("ebit", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Operating income", 0),
      ("da", "CONSOLIDATED STATEMENTS OF CASH FLOWS", "Depreciation and amortization of property, equipment and intangibles", 0),
      ("rev", "CONSOLIDATED STATEMENTS OF OPERATIONS", "Revenues", 0)], "ebitda_margin"),
]
FORM = {
    "interest_to_debt": lambda v: v["interest"] / ((v["debt"] + v["debt_prior"]) / 2),
    "after_tax_roe": lambda v: v["ni"] / ((v["eq"] + v["eq_prior"]) / 2),
    "capitalization": lambda v: (v["cur"] + v["ltd"]) / (v["cur"] + v["ltd"] + v["eq"]),
    "ebitda_margin": lambda v: (v["ebit"] + v["da"]) / v["rev"],
}

def main():
    out = []
    for doc, q, year, ops, kind in CASES:
        vals = {}
        for key, title, label, off in ops:
            page = locate(doc, title, year)
            nums, _ = block_numbers(doc, page, label) if page else ([], None)
            idx = year_order(doc, page, year + off) if page else 0
            vals[key] = nums[idx] if len(nums) > idx else None
        try:
            r = FORM[kind](vals)
        except Exception:
            r = None
        out.append({"doc_id": doc, "question": q, "kind": kind, "values": vals,
                    "raw_ratio": r})
        print(kind, vals, "=>", r, flush=True)
    (ROOT / "fin_holdout.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
