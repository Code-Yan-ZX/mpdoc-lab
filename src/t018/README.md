# T018 retained-prediction comparison

Stage one makes no new answer or retrieval generation. `study.py` aligns original benchmark row identities,
hashes the three retained prediction sources, checks exact GT, preserves empty/list outputs,
and uses the unchanged `evaluation/evaluate_responses.py` judge functions.

The source of truth is `research/results/T018/`: the manifest maps original dataset indices,
`inputs/` preserves aligned historical predictions, `scores/` preserves final official judge
rows, `score_attempts.jsonl` preserves every evaluation attempt, and `requests.jsonl` records
each client HTTP attempt before sending and its full response/usage/finish reason. Reused
scores reference source path, row and hash. The historical evaluator and predictions are
never overwritten. API credentials live outside this repository.

Recompute without API or GPU:

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
"$TASK_PY" -m src.t018.study analyze
"$TASK_PY" -m src.t018.audit
"$TASK_PY" -m src.t018.factor_audit
"$TASK_PY" -m src.t018.factor_analyze P1
"$TASK_PY" -m src.t018.factor_analyze P2
"$TASK_PY" -m src.t018.factor_score_audit
"$TASK_PY" -m src.t018.resume_audit
"$TASK_PY" -m src.t018.restore_assets --restore --roundtrip
```

The audit replays every actual judge prompt through the original evaluator with an in-memory
capture client (zero HTTP requests). It checks all 3,273 score rows, exact reuse lineage,
source hashes, original conflicting duplicate identities, request accounting and independent
SciPy McNemar/document bootstrap statistics. It also verifies the preexisting uncommitted
files were preserved byte for byte.

These explicit stage-one commands can make remote judge requests (completed outputs are
skipped; no SDK retry; three harness attempts maximum per new prediction):

```bash
"$TASK_PY" -m src.t018.judge --mode probes --model gpt-6-luna --add_notanswerable
"$TASK_PY" -m src.t018.judge --mode full --model gpt-6-luna --add_notanswerable --workers 32
```

`study prepare` is the initial one-time freeze command and refuses to overwrite an existing
`source_audit.json`. The historical launch token cap is unknown; the unchanged evaluator
default is 512, used for every new call. Model, original prompt, temperature, inclusion of NA,
identity, GT, prediction and returned valid JSON are checked. The two historical transport
failures are never reused as valid judgments. Any residual error remains in the denominator
and is explicitly bounded under both 0/1 assignments; these hypothetical assignments do not
overwrite official scores. All confidence intervals are benchmark-internal, retained-prediction
comparisons rather than evidence of across-generation repeatability.

Stage two is complete: P1 old/new41/45 of80, delta+5.0pp, document95%CI[-4.76,14.93];
P2 old/new54/52 of80, delta-2.5pp, CI[-8.75,3.53]. Neither passed the frozen97.5%
main signal gate, so neither repeat was triggered and no further factor/generation was run.
This is unconfirmed contribution, not equivalence or method invalidity. All320 actual QA
outputs and320 factor score rows are preserved;309 judge HTTP attempts were new and11
scores were exactly reused. The source of the retained47-row advantage remains unresolved.

Stage two was initially stopped by a predeclared throughput forecast on a shared CPU-offload
service. Its four cancelled requests and original `resource_stop.json` remain historical evidence,
not QA outputs or accuracy labels. After the user reported free GPUs, the continuation protocol
`research/protocols/T018_resume.md` resumed the original full80 cohorts on GPU1. The original
2600/400 request caps and six-hour service cap continue across both runs. Completed totals:
2476 judge attempts,326 generation attempts (320 QA,2 capacity,4 prior cancellations),
4627.77 service seconds. All owned groups/port8041 are stopped; GPU0 then GPU1 were used
sequentially, with maximum one owned GPU at a time. `active_time.json`
carries the original4208 active seconds and explicitly excludes the user-away gap.

The controlled execution commands below issue real model requests; they are conditional branches,
not a script to run all branches. P1 first; repeat P1 only if its main signal passes. Otherwise P2,
and repeat its frozen32 only if P2 passes. Stop as defined in `T018_factors.md`.

```bash
python3 -m src.t018.runtime serve --gpu 1
"$TASK_PY" -m src.t018.generate capacity --capacity-label capacity_resume1
"$TASK_PY" -m src.t018.generate P1 --workers 8 --smoke-only
"$TASK_PY" -m src.t018.generate P1 --workers 8
"$TASK_PY" -m src.t018.factor_judge P1
"$TASK_PY" -m src.t018.factor_analyze P1
# Conditional: use P1 --rep, or P2 (and conditional P2 --rep), with the same entrypoints.
python3 -m src.t018.runtime stop
```

Large exact PNG inputs live under `/home/yzx/doct/artifacts/T018/qa_images/`. The restore
command regenerates them byte for byte from bound source PDFs and verifies every canonical
request payload hash; it needs no network/model/GPU. Only `generate.py` and the explicit
judge entrypoints (`judge.py`, `factor_judge.py`) can issue model calls. Recalculation/audit/
restore commands above cannot. To inspect lifecycle without launching anything:

```bash
python3 -m src.t018.runtime status
```
