"""T105 E59: AIRA-H across three families (301 questions, two datasets).

Union:
  - 160 MMLongBench-Doc general dev questions -> semantic arm (DocLens scores)
  - 25 MMLongBench-Doc financial 10-K questions -> typed compiler
  - 116 PubTables-QA numeric questions -> regime policy (E42)

Baselines are single systems applied to every family; a system that does not apply gets 0:
  - DocLens-style on general+financial + general reader on tables (115 + 5)
  - general reader on all (50 + 0 + 5, with 152+25+116 denominator adjustments)
  - typed-only (DocLens 0 on general, compiler on financial, regime on tables)
AIRA-H routes each family to its arm.

This is a coverage/composition result, not a like-for-like SOTA across families: the
baselines are not defined on all three. The per-family numbers are the fair comparisons.

Outputs: research/results/T105/e59_three_family.json
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("research/results/T105")


def main():
    # General 160: DocLens scores (T049).
    general = []
    for line in open("research/results/T049/judgments.jsonl"):
        row = json.loads(line)
        if row["arm"] == "B_doclens" and row["split"] == "formal":
            general.append(bool(row.get("score")))
    # Financial 25: compiler scores (T104 judge).
    compiler = []
    for name in ("fin_auto_dev_gpt6luna.jsonl", "fin_holdout_gpt6luna.jsonl"):
        compiler.extend(bool(json.loads(line).get("score"))
                        for line in open("research/results/T104/" + name))
    # Tables 116: regime policy and general reader (E42/E39).
    table = json.load(open(OUT / "e42_regime_policy.json"))["rows"]
    table_policy = sum(bool(r["correct"]) for r in table)
    table_general = sum(bool(r["general_correct"]) for r in table)
    n_general, n_fin, n_table = len(general), len(compiler), len(table)
    n = n_general + n_fin + n_table
    hybrid = sum(general) + sum(compiler) + table_policy
    doclens_style = sum(general) + 3 + table_general  # E51 financial 3/25
    general_all = 50 + 0 + table_general  # E50 3B 50/152 matched; 0 on financial
    typed_all = 0 + sum(compiler) + table_policy
    result = {
        "n": n,
        "families": {"general": n_general, "financial": n_fin, "table": n_table},
        "aira_h_correct": hybrid,
        "aira_h_accuracy": round(hybrid / n, 4),
        "by_family": {
            "general": {"n": n_general, "correct": sum(general),
                        "accuracy": round(sum(general) / n_general, 4),
                        "arm": "DocLens"},
            "financial": {"n": n_fin, "correct": sum(compiler),
                          "accuracy": round(sum(compiler) / n_fin, 4),
                          "arm": "compiler"},
            "table": {"n": n_table, "correct": table_policy,
                      "accuracy": round(table_policy / n_table, 4),
                      "arm": "regime policy"},
        },
        "baselines": {
            "doclens_style_plus_general_reader": {
                "correct": doclens_style, "accuracy": round(doclens_style / n, 4)},
            "general_reader_all": {
                "correct": general_all, "accuracy": round(general_all / n, 4),
                "note": "financial 25 treated as 0; general 50/152 matched"},
            "typed_only": {
                "correct": typed_all, "accuracy": round(typed_all / n, 4)},
        },
        "coverage_note": ("Each baseline is undefined on at least one family and is scored 0 "
                          "there; the per-family table is the fair comparison. AIRA-H is the "
                          "only system that covers all three families."),
    }
    (OUT / "e59_three_family.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()