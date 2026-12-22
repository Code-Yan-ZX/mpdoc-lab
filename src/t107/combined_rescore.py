"""T107 combined dev + held-out paired statistics (120 questions, 151 docs).

Run: python -m src.t107.combined_rescore
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.t107.common_rescore import (  # noqa: E402
    cluster_ci, load_e1, load_e3, load_method, mcnemar_exact,
)
from src.t107.e1_rescore import revised_gold  # noqa: E402

T107 = Path("research/results/T107")


def main():
    gm = revised_gold()
    e1 = load_e1(T107 / "e1_llm_binding.jsonl", gm)
    e1.update(load_e1(T107 / "e1_llm_binding_held.jsonl", gm))
    e3 = load_e3(T107 / "e3_program_compiler_v2.jsonl", gm)
    e3.update(load_e3(T107 / "e3_program_compiler_held.jsonl", gm))
    e4 = load_method(T107 / "e4_vlm_baseline.jsonl")
    e4.update(load_method(T107 / "e4_vlm_baseline_held.jsonl"))
    common = (json.load(open(T107 / "common_dev_60.json"))["qids"]
              + json.load(open(T107 / "common_held_60.json"))["qids"])
    out = {"n": len(common), "methods": {}, "paired": {}}
    for name, d in (("e1_direct", e1), ("e3_program", e3), ("e4_vlm", e4)):
        present = [q for q in common if q in d]
        out["methods"][name] = {
            "n": len(present), "answer_ok": sum(d[q]["ok"] for q in present),
            "evidence_exact": (sum(bool(d[q].get("ev_exact")) for q in present)
                               if name != "e4_vlm" else None),
        }
    methods = {"e3_program": e3, "e1_direct": e1, "e4_vlm": e4}
    for a, b in (("e3_program", "e1_direct"), ("e3_program", "e4_vlm"),
                 ("e1_direct", "e4_vlm")):
        da, db = methods[a], methods[b]
        qs = [q for q in common if q in da and q in db]
        rows = [{"qid": q, "doc": da[q]["doc"], "a": int(da[q]["ok"]),
                 "b": int(db[q]["ok"])} for q in qs]
        wins = sum(1 for r in rows if r["a"] and not r["b"])
        losses = sum(1 for r in rows if r["b"] and not r["a"])
        out["paired"][f"{a}_vs_{b}"] = {
            "n": len(rows), "a_ok": sum(r["a"] for r in rows),
            "b_ok": sum(r["b"] for r in rows), "wins": wins, "losses": losses,
            "diff": round(sum(r["a"] - r["b"] for r in rows) / len(rows), 4),
            "mcnemar_p": round(mcnemar_exact(wins, losses), 4),
            "doc_cluster_ci": cluster_ci(rows),
        }
    (T107 / "combined_rescore.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()