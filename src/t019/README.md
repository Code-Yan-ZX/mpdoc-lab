# T019：QA execution contract diagnostic

All commands run at repository root, Python env `/home/yzx/doct/artifacts/envs/mpdoc/bin/python`.
Read `research/protocols/T019_thinking_budget.md` and `research/reports/T019_configuration.md` first.
This is internal development on fixed80, not historical exact replay or independent generalization.
The original local length field omitted prompt tokens because BatchEncoding len counted keys; the original80 are retained. See selection_length_audit.json and protocol deviations. Exact service token counts control context; prepare.py now names the retained selection proxy explicitly and correctly counts text tokens for future metadata.

## Immutable evidence and safe replay

- `history_audit.json`, `historical_service_evidence.json`: source grades, versions, file hashes; no keys.
- `evidence/`: retained launch scripts/model configs/template. Historical scripts are configuration evidence, not HTTP evidence.
- `preexisting_untracked.json`: seven original files and hashes, verified unchanged.
- `cohort_freeze.json`, `cohort.jsonl`, `capacity_cohort.jsonl`: identity/GT, image page order, texts/fallback, hashes, complete prompt.
- `toggle_gate.json`, `extraction_contract_cases.json`, `judge_probes.json`: before-experiment interface/format/judge gates.
- `capacity_results.jsonl`, `capacity_gate.json`, `formal_capacity.jsonl`: nonformal capacity choice and exact service input counts.
- `experiment_freeze.json`, `frozen_requests.jsonl`: final L, two primary comparisons and every actual four-arm payload.
- `generation_requests.jsonl`, `judge_requests.jsonl`: every actual attempt, before-send fsync, all raw response JSON/text/usage/finish/latency, SDK retries0.
- `generated.jsonl`, `per_question.jsonl`, `scores/`, `paired/`, `representative_cases.json`: original and same-raw final-only extraction results kept separate.
- `budget.json`, `server_sessions.jsonl`, `runtime_completion.json`, `verification.json`: hard cap accounting/owned cleanup/audit.

Image files, token sequences and full exact wire requests (including base64) are under `/home/yzx/doct/artifacts/T019/`.
Each reference has a SHA256. `io.decode_payload` replaces `sha256:<PNG>` with exact base64; wire JSON uses sorted UTF8 canonical serialization, matching recorded wire_sha256.
Archive images/token arrays/wire requests are deliberately not in git (large artifacts and source documents).
Dataset/model source locations and hashes are preserved; no remote API credentials are in artifacts.
`response_text` is the server's entire raw response body, not only the SDK's selected message field.

## Executed stages (do not rerun generators casually)

```bash
PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
$PY -m src.t019.audit
$PY -m src.t019.prepare
$PY -m src.t019.runtime serve --gpu 1
$PY -m src.t019.probes
$PY -m src.t019.judge probes --model gpt-6-luna --add_notanswerable
$PY -m src.t019.experiment capacity
$PY -m src.t019.experiment freeze
# Commit/push the frozen L/inputs/code before formal generation.
$PY -m src.t019.experiment smoke
# Only if smoke_gate.passed and resource_projection.fits:
$PY -m src.t019.experiment generate
$PY -m src.t019.runtime stop
$PY -m src.t019.judge original --model gpt-6-luna --add_notanswerable
$PY -m src.t019.judge corrected --model gpt-6-luna --add_notanswerable
```

Stages reject already frozen cohorts; generation resumes durable labels without resending successful requests.
Successful original generation is never reused as a different arm. Judge caching is strict identity/GT/actual text/prompt/model, with conflicts triggering a new judgment. Mutable score files are snapshotted before reuse.
A changed max_tokens or thinking kwargs cannot recover a prior label's response: full verification compares frozen/actual bodies.
A client start without an end is visible; never silently overwrite or discount it.
All real API attempts count toward generation400/judge700, including failures and retries. Four-hour watchdog includes warmup.

## Offline reproduction (no model, no judge calls)

```bash
PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
$PY -m src.t019.history_extract
$PY -m src.t019.analyze
$PY -m src.t019.verify
```

Statistics use `score==1` and no error; unresolved failures remain in denominator. 95% paired intervals bootstrap documents (100000, seed20261019), not independent arms. Original-extraction D−C and D−B are primary; other contrasts and strict-final-only rescoring are diagnostic. No result overwrites T018 or proves its historical advantage source.
Local QA money rate and relay billing tariff/invoice are unverified: report actual requests/tokens/GPU seconds/latency, currency amount unknown. Legacy wrapper price hints are not actual billing.

The supplemental 3 NA probes used the same evaluator prompt: the empty prediction with GT `Not answerable` received score1 (expectations2/3, preserved). This is an observed original judge policy/behavior, not a transport/parser error. `scoring_audit.py` verifies actual probe payloads and reports empty-answer score credits separately without changing any original label. The9/9 answerable calibration gate remains as frozen. Never interpret empty credits in the strict-final-only column as completed answers or an unqualified quality improvement.


## Final offline reproduction and known extraction limits

Use `python -m src.t019.recompute_offline` for a pure-file check of original/strict_v0/repair_v1 scores, paired intervals, frozen hashes and resource counts: no HTTP/model/GPU/process queries. This is the preferred later recomputation entry point.

`python -m src.t019.repair_v1_analyze` reproduces the post hoc paired diagnosis; `python -m src.t019.final_audit` supplements the frozen audit with raw-only repair/provenance/case checks. `python -m src.t019.tables` renders report tables. `cost_details` inventories exact wire/PNG/token artifacts. See hash_notes.json for canonical-JSON versus raw UTF8 digest conventions.

`repair_v1 prepare/score` were separate explicitly versioned post hoc stages (T019_delimiter_repair.md), not extra generation. They recovered14 false-mode answers after a mismatched visible-analysis closing delimiter; 319 labels were exactly reused,1 new judge call. The original and strict_v0 files remain unchanged. The strict_v0 column must not be called a validated repair: it discarded those14 real terminal tags. Per-contrast primary flags under paired.corrected describe fixed contrast names only; the primary result mode is original (analysis_scope.json).

The observed false-mode responses all start visible scratchpad and have no generated think opening;14 use a think closing for that scratchpad. All160 actual service template prefixes were verified. Do not conflate this generated formatting error with service mode fallback, or claim the false mode removes prompt-requested analysis.

A203.70-second diagnostic SIGSTOP affected10 judge wall-latency observations, flagged in scoring_hold_effects.json; raw latency values are retained and QA generation latency is unaffected. No requests failed or retried. Relay-internal retry/billing remains unobservable. Current total is346 generation /373 judge /84.47 GPU-service minutes; old source files remain preserved.
