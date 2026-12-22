"""Compare E5 (financial program compiler), E6 (direct 9B), and the frozen compiler on the
25 unseen-company blind questions.

Run: python -m src.t107.e5_compare
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from src.t107.common_rescore import full_answer_ok, mcnemar_exact

T107 = Path("research/results/T107")
T106 = Path("research/results/T106")


def main():
    e5 = {json.loads(l)["id"]: json.loads(l) for l in open(T107 / "e5_fin_program.jsonl")}
    e6 = {json.loads(l)["id"]: json.loads(l) for l in open(T107 / "e6_fin_direct.jsonl")}
    ids = sorted(set(e5) & set(e6))
    a = {i: full_answer_ok(e5[i]["value"], e5[i]["gold"]) for i in ids}
    b = {i: full_answer_ok(e6[i]["value"], e6[i]["gold"]) for i in ids}
    wins = sum(1 for i in ids if a[i] and not b[i])
    losses = sum(1 for i in ids if b[i] and not a[i])
    frozen = json.load(open(T106 / "fin_blind_summary.json"))
    out = {
        "n": len(ids),
        "program_correct": sum(a.values()),
        "direct_correct": sum(b.values()),
        "program_vs_direct_wins": wins, "losses": losses,
        "mcnemar_p": round(mcnemar_exact(wins, losses), 4),
        "frozen_compiler_correct": 8,
        "frozen_reference_source": "reports/T106_report.md",
        "per_question": [
            {"id": i, "type": e5[i]["type"], "gold": e5[i]["gold"],
             "program_ok": a[i], "program_value": e5[i]["value"],
             "direct_ok": b[i], "direct_value": e6[i]["value"]}
            for i in ids
        ],
    }
    (T107 / "e5_e6_comparison.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_question"}, indent=1))


if __name__ == "__main__":
    main()
