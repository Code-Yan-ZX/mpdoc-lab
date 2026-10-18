# T018 retained-prediction comparison

No new answer or retrieval generation. `study.py` aligns original benchmark row identities,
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
```

The audit replays every actual judge prompt through the original evaluator with an in-memory
capture client (zero HTTP requests). It checks all 3,273 score rows, exact reuse lineage,
source hashes, original conflicting duplicate identities, request accounting and independent
SciPy McNemar/document bootstrap statistics. It also verifies the preexisting uncommitted
files were preserved byte for byte.

Only these explicit commands can make new remote judge requests (completed outputs are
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
