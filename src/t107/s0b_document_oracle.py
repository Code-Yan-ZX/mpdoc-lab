"""T107 S0b: parser-free document oracle for the 17 financial residuals.

S0.1 showed 0/17 rescues even with an untruncated frozen-parser candidate pool. That
negative is about the *parser*. This script asks a different question: is the gold answer
reachable from the raw numbers on the document's pages without the line-item parser?

  * lookup (1 role): does the gold number appear anywhere in the document text?
  * diff/ratio (2 roles): do any two numbers on any page yield the gold difference/ratio?
  * other formulas: report unsupported (manual reading required).

Reachable = H2 (parser/interface miss). Not reachable = H4 (definition/annotation or
formula mismatch). Numbers are extracted with the same regex vocabulary as the frozen
stack; page units are ignored (a ratio is scale-free; a lookup is exact).

Run: python -m src.t107.s0b_document_oracle
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.t104.fin_statements import TEXT  # noqa: E402
from src.t105.e40_fin_scale import agrees  # noqa: E402

T107 = Path("research/results/T107")
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def page_numbers(doc):
    out = {}
    for page, text in TEXT[doc].items():
        vals = []
        for tok in NUM.findall(text):
            try:
                vals.append(float(tok.replace(",", "")))
            except Exception:
                pass
        out[page] = vals
    return out


def main():
    audit = json.load(open(T107 / "s0_t106_audit.json"))
    residuals = audit["oracle_full"]["residuals"]
    rows = []
    for r in residuals:
        doc, gold, formula = r["doc"], r["gold"], r["formula"]
        roles = r["roles"]
        nums_by_page = page_numbers(doc)
        all_nums = [v for vals in nums_by_page.values() for v in vals]
        gold_val = None
        try:
            gold_val = float(str(gold).replace(",", "").replace("%", "").strip())
        except Exception:
            pass
        found_pages = []
        if gold_val is not None:
            for page, vals in nums_by_page.items():
                if any(abs(v - gold_val) <= max(1e-6, 1e-4 * abs(gold_val)) for v in vals):
                    found_pages.append(page)
        # O(n) hash-lookup pair check for simple 2-role ratio/diff formulas.
        pair_hits = 0
        pair_checked = False
        if len(roles) == 2 and gold_val is not None:
            pair_checked = True
            import bisect
            vals = sorted(set(v for v in all_nums if v != 0))
            def present(target):
                tol = max(1e-6, 1e-4 * abs(target))
                i = bisect.bisect_left(vals, target - tol)
                return i < len(vals) and vals[i] <= target + tol
            r0, r1 = roles
            compact = formula.replace(" ", "")
            if compact in (f"{r0}/{r1}", f"{r1}/{r0}"):
                for a in vals:
                    for target in (a / gold_val if gold_val else None,
                                   a * gold_val if gold_val else None):
                        if target is None:
                            continue
                        if present(target):
                            pair_hits += 1
                            break
                    if pair_hits:
                        break
            elif compact in (f"{r0}-{r1}", f"{r1}-{r0}", f"abs({r0}-{r1})",
                             f"abs({r1}-{r0})"):
                for a in vals:
                    for target in (a - gold_val, a + gold_val):
                        if present(target):
                            pair_hits += 1
                            break
                    if pair_hits:
                        break
        rows.append({
            "doc": doc, "question": r["question"], "template": r["template"],
            "gold": gold, "formula": formula, "n_roles": len(roles),
            "gold_literal_in_doc": bool(found_pages), "gold_literal_pages": sorted(found_pages),
            "pair_oracle_checked": pair_checked, "pair_oracle_hits": pair_hits,
            "reachable_raw_numbers": bool(found_pages) or pair_hits > 0,
        })
    summary = {
        "n": len(rows),
        "literal_in_doc": sum(1 for r in rows if r["gold_literal_in_doc"]),
        "reachable_raw_numbers": sum(1 for r in rows if r["reachable_raw_numbers"]),
        "by_template": {},
        "rows": rows,
    }
    for r in rows:
        key = r["template"]
        summary["by_template"].setdefault(key, {"n": 0, "reachable": 0})
        summary["by_template"][key]["n"] += 1
        summary["by_template"][key]["reachable"] += int(r["reachable_raw_numbers"])
    (T107 / "s0b_document_oracle.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    for r in rows:
        print(f"{r['template']:24s} gold={str(r['gold']):10s} literal={r['gold_literal_in_doc']} "
              f"pair_hits={r['pair_oracle_hits']} pages={r['gold_literal_pages']}")


if __name__ == "__main__":
    main()