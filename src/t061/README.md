# T061 ten inherited mechanisms

Run from the repository root:

```bash
bash scripts/t061_launch.sh
```

The launch performs mechanism tests, uses the immutable 26-PDF preparation and
plan, starts an owned single-GPU Qwen3.5-9B Transformers service, runs 50
interface and 600 development results, grades through the unchanged standing
gpt-6-luna evaluator when its credential is available, and releases its service.
It never silently resends a physical request with an unknown outcome.

Paths:

- `research/protocols/T061_ten_ideas.md`: hypotheses, source attribution,
  budget/control identities, preregistered selection and limitations.
- `research/results/T061_r2/controller_state.json`: actual running stage.
- `research/results/T061_r2/results.jsonl`: per-case answers and logical usage.
- `research/results/T061_r2/generation_requests.jsonl`: physical HTTP ledger.
- `research/results/T061_r2/summary.json`: mechanically recomputable results.
- `research/reports/T061_report.md`: generated score/status table.
- `artifacts/T061_r2`: source PDF renders/crops, raw request/response
  gzip files, model verification and private evaluation truth.

The environment remains in `artifacts/T061/env`. Original `T061` outputs are
preserved diagnostics: nine HTTP400 interface requests, zero formal results,
and two released service owners. R2 fixes message content normalization and
local proxy handling; all 26 public cases are byte-for-byte equal as objects,
and algorithm prompts and seed remain unchanged.

The default judge credential path is `artifacts/secrets/gpt41_key`; an existing
file can instead be selected with `T061_JUDGE_KEY_FILE`. Never commit credentials.
After generation is complete, restoring this file and rerunning the launch
continues grading without restarting generation. A failed/unknown request or
released service before generation completion requires explicit reconciliation;
the controller deliberately refuses an automatic fresh model attempt.

All five reference arms are local budget adaptations. In particular,
`b_docatlas_protocol` does **not** execute the official DocAtlas harness and
`b_docpilot_prompt` does **not** execute the author's trained DocPilot policy.
Do not relabel this table as an official five-system comparison or SOTA.

Matched conditions `r1`–`r10` are implemented in `retrieval.py` and
`reasoning.py`. The collection is exploratory: identical evidence and payloads
are replayed from the exact-payload cache, while logical costs still count them.
Explicit scope constraints can be inapplicable; an inactive arm is not evidence
against its hypothesis. Object union identifies distinct literal names, not
multiple visual instances with the same name. Native-text quote occurrence is
a source-consistency check, not proof of semantics or complete extraction.

Verify CPU mechanisms:

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m unittest discover -s src/t061 -t . -p 'test_*.py' -q
```
