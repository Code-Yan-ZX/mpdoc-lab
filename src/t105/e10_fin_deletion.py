"""T105 E10: natural financial deletion and targeted acquisition.

The T104 financial compiler already answers 24/25 ratio questions by grounding each
operand to a named line item on a named statement page. Here we remove one operand from
the document text (its value cells or its label line) and ask whether the compiler's
obligation-directed grounding can detect the gap and acquire the operand elsewhere.

Metrics per case/operand/mask:
  * detection: the original label yields no numbers after masking;
  * recovery: the grounded alternative yields the original value;
  * final accuracy: the formula with the recovered value matches the original answer;
  * baseline: no acquisition (abstain) and an exhaustive exact-label search.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
import src.t104.fin_statements as fs  # noqa: E402
from src.t104.fin_template import SYN, TEMPLATES, ground, infer_year  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
STMT = {"inv": "balance", "ar": "balance", "ap": "balance", "cash": "balance",
        "sti": "balance", "ca": "balance", "cl": "balance", "assets": "balance",
        "equity": "balance", "ppe": "balance", "ltd": "balance", "cur_ltd": "balance",
        "cfo": "cashflow", "da": "cashflow", "capex": "cashflow"}
ALIAS = {"ni": "net_income", "eq": "equity", "rev": "revenue", "gp": "gross_profit",
         "ar": "receivables", "ap": "payables", "inv": "inventory"}
NUM_LINE = re.compile(r"^[\(\$\)\-\d,\.\s]+$")


def lines_of(text):
    return [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]


def mask_values(text, label):
    lines = lines_of(text)
    out, i = [], 0
    lab = label.lower()
    while i < len(lines):
        line = lines[i]
        out.append(line)
        if line.lower().startswith(lab):
            j = i + 1
            while j < len(lines) and lines[j] and NUM_LINE.fullmatch(lines[j]):
                out.append("MASKED")
                j += 1
            i = j
            continue
        i += 1
    return "\n".join(out)


def mask_label(text, label):
    lines = lines_of(text)
    out = []
    for line in lines:
        out.append("MASKED LABEL" if line.lower().startswith(label.lower()) else line)
    return "\n".join(out)


def numbers(doc, page, label):
    return fs.block_numbers(doc, page, label)


def value_index(doc, page, year):
    return fs.year_order(doc, page, year)


def eval_formula(kind, env):
    if not env or any(v is None for v in env.values()):
        return None
    formula = TEMPLATES[kind][1]
    try:
        return eval(formula, {"__builtins__": {"abs": abs}}, env)
    except Exception:
        return None


def exhaustive_exact(doc, label, year, off):
    """Baseline: search every page for the exact label, take the first with numbers."""
    for page in sorted(fs.TEXT[doc]):
        nums, _ = numbers(doc, page, label)
        if nums:
            idx = value_index(doc, page, year + off)
            if len(nums) > idx:
                return nums[idx], page
    return None, None


def run_case(case, mask_type):
    doc = case["doc_id"]
    kind = case["kind"]
    year = infer_year(case["question"])
    detail = case.get("detail") or {}
    original_answer = case.get("value")
    rows = []
    for role, info in detail.items():
        base = role[:-6] if role.endswith("_prior") else role
        off = -1 if role.endswith("_prior") else 0
        syn_key = ALIAS.get(base, base)
        if syn_key not in SYN:
            continue
        stmt, syn = SYN[syn_key]
        label, page = info["label"], info["page"]
        original_value = info["value"]
        text = fs.TEXT[doc][page]
        masked = mask_values(text, label) if mask_type == "values" else mask_label(text, label)
        fs.TEXT[doc][page] = masked
        # Detection: the original label no longer yields a number at the original page.
        original_nums, _ = numbers(doc, page, label)
        detected = not original_nums
        # Targeted acquisition: role-description grounding on the masked document.
        label2, page2 = ground(doc, stmt, year, syn)
        recovered = None
        if label2 and page2:
            nums, _ = numbers(doc, page2, label2)
            idx = value_index(doc, page2, year + off)
            if len(nums) > idx:
                recovered = nums[idx]
        exact, exact_page = exhaustive_exact(doc, label, year, off)
        fs.TEXT[doc][page] = text
        env = {k: v["value"] for k, v in detail.items()}
        env[role] = recovered
        final = eval_formula(kind, env)
        env_exact = dict(env)
        env_exact[role] = exact
        final_exact = eval_formula(kind, env_exact)
        env_none = dict(env)
        env_none[role] = None
        final_none = eval_formula(kind, env_none)

        def close(a, b):
            return a is not None and b is not None and abs(a - b) <= max(1e-9, 1e-6 * abs(b))

        rows.append({
            "doc": doc, "kind": kind, "role": role, "mask": mask_type,
            "detected": int(detected),
            "recovered": int(close(recovered, original_value)),
            "wrong": int(recovered is not None and not close(recovered, original_value)),
            "targeted_page": page2, "targeted_label": label2,
            "exact_found": int(close(exact, original_value)),
            "exact_page": exact_page,
            "final_correct": int(close(final, original_answer)),
            "exact_final_correct": int(close(final_exact, original_answer)),
            "no_acq_final_correct": int(close(final_none, original_answer)),
            "targeted_value": recovered, "original_value": original_value,
        })
    return rows


def summarize(rows):
    out = {}
    for mask in ("values", "label"):
        sub = [r for r in rows if r["mask"] == mask]
        if not sub:
            continue
        out[mask] = {
            "n": len(sub),
            "detected": round(sum(r["detected"] for r in sub) / len(sub), 4),
            "recovered": round(sum(r["recovered"] for r in sub) / len(sub), 4),
            "wrong": round(sum(r["wrong"] for r in sub) / len(sub), 4),
            "exact_found": round(sum(r["exact_found"] for r in sub) / len(sub), 4),
            "final_correct": round(sum(r["final_correct"] for r in sub) / len(sub), 4),
            "exact_final_correct": round(sum(r["exact_final_correct"] for r in sub) / len(sub), 4),
            "no_acq_final_correct": round(sum(r["no_acq_final_correct"] for r in sub) / len(sub), 4),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    cases = json.load(open(ROOT / "fin_template.json"))
    if args.limit:
        cases = cases[: args.limit]
    rows = []
    for case in cases:
        if case.get("status") != "ok" or not case.get("detail"):
            continue
        for mask in ("values", "label"):
            rows.extend(run_case(case, mask))
    (OUT / "e10_fin_deletion.json").write_text(json.dumps(rows, indent=1))
    summary = summarize(rows)
    (OUT / "e10_fin_deletion_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()