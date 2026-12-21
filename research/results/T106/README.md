# T106 results

- `t105_reaudit.json` — corrected T105 E40 split, E42 fallback, E52 key-join, E58
  full-denominator selective curve, E59 undefined-family labelling.
- `dev_audit_financial.jsonl` — per-question financial audit (trace, used pages, gold
  pages, heuristic class).
- `dev_audit_tables.json` — table-arm error taxonomy.
- `dev_audit_summary.json` — audit summary and gate.
- `frozen_oracle.jsonl`, `frozen_oracle_summary.json` — frozen-stack all-page rescue
  oracle. 0/17 actual financial residuals rescuable.
- `blind_fin_questions.json` — pre-registered 25 questions and audited gold for five
  unseen companies.
- `fin_blind_rows.jsonl`, `fin_blind_summary.json` — per-question arm traces and summary.
- `table_blind_rows.jsonl`, `table_blind_summary.json` — 112 unseen PubTables-v2 documents,
  one-page arms.
- `paired_stats.json` — McNemar exact tests and document-clustered bootstrap intervals.

Commands are listed in `research/reports/T106_report.md` §7. All numbers are deterministic
and were produced with `/home/yzx/doct/artifacts/T061/env/bin/python`; no model call or GPU
was used.