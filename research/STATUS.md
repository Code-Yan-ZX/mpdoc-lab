# STATUS

State values: `READY` (brain released it) · `RUNNING` · `DONE` · `BLOCKED` · `HOLD` (not released yet).
The executor only changes the `state`, `gpus`, and `note` columns.

| id | title | depends_on | state | gpus | note |
|---|---|---|---|---|---|
| T000 | Environment inventory & migration | - | DONE | - | inventory in ENV.md; smoke-repro step voided by brain decision (rebuild baseline from scratch → T001) |
| T001 | Baseline rebuild: data + models + env + SimpleDoc+ T=0 | - | READY | - | user-directed 2026-09-28: download MMLongBench-Doc & models, rebuild baseline |
