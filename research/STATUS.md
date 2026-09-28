# STATUS

State values: `READY` (brain released it) · `RUNNING` · `DONE` · `BLOCKED` · `HOLD` (not released yet).
The executor only changes the `state`, `gpus`, and `note` columns.

| id | title | depends_on | state | gpus | note |
|---|---|---|---|---|---|
| T000 | Environment inventory & migration | - | BLOCKED | - | spec premise false: no old repo/datasets/weights on this server; inventory in ENV.md + report; blocked on data/model sourcing decision (see report QUESTIONS) |
