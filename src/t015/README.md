# T015 evidence policy experiment

This user-directed diagnostic compares a fixed-ranking baseline with generic sufficiency,
claim coverage and operation-aware coverage. `claims` is a prompt-based, HALT-inspired
control, not a reproduction of HALT's trained verifier. All inference uses the existing local
Qwen3.5-9B; gpt-6-luna is used only for evaluation.

The frozen study design and expansion rule are in
`research/protocols/T014_T015_protocol.md`.

## Run

After launching and checking the four smoke workers, run the complete resumable chain with
`/home/yzx/doct/artifacts/envs/mpdoc/bin/python -u src/t015/drive_study.py --gpus 0,1,2`.
It waits for those exact workers, audits their outputs, runs the pilot and judge, applies
the frozen expansion gate, and shuts down only verified servers belonging to this study.
Use `--self-test` for a no-model driver check; a real driver owns server cleanup.

Use `/home/yzx/doct/artifacts/envs/mpdoc/bin/python` (OpenAI SDK, httpx, numpy and PyMuPDF).
The model, cached ColQwen candidates, page summaries and source PDFs already exist under
the lab artifact root. No new model download is required.

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
"$TASK_PY" src/t015/controllers.py
"$TASK_PY" src/t015/run_t015.py --policy fixed \
  --results-dir research/results/T015/smoke --n-samples 6 --workers 3
# Repeat smoke for operator, generic, claims; validate before the pilot.
"$TASK_PY" src/t015/run_t015.py --policy operator \
  --results-dir research/results/T015 --n-samples 240 --workers 12 \
  --base-urls http://127.0.0.1:8030/v1 http://127.0.0.1:8031/v1 http://127.0.0.1:8032/v1
# Repeat the pilot for fixed, generic, claims. All use exactly the same saved manifest.
"$TASK_PY" scripts/judge_resumable.py \
  --input research/results/T015/O1_predictions.jsonl \
  --output research/results/T015/O1_eval_gpt6luna.jsonl
"$TASK_PY" src/t015/analyze.py --results-dir research/results/T015
```

`run_t015.py` is resumable by original benchmark row ID, with prediction regeneration from
completed traces. Each image is labelled with its physical PDF page number and stored by
hash; annotations are used only for population selection, identity and subsequent scoring.
The shared reader contract returns complete answer/not-answerable tags; the external
controller handles retrieval, so a reader query_update is not a valid terminal answer.

F0/F1 and O0/O1 share their own trajectories. Every trajectory collects three QA calls,
three controller calls and one consolidation call. Identical QA inputs share one recorded
observation across policies, with nominal usage and physical cache hits logged separately.
The off endpoints omit consolidation;
the on endpoints include it. Adaptive endpoints retain the first valid terminal prefix;
later calls are collected for matched-budget diagnostics and cannot enter that prefix's
answer. Actual online early-stopping speedups are not measured by this collection mode.

Every trace stores raw QA/control/consolidation responses, prompts without image bytes,
usage, finish reasons, parser status, selected prefixes and executed page mappings. The
initial pre-pilot smoke is retained under `smoke_v1` because printed page citations were
mistaken for PDF source IDs. Explicit image labels fix this before the current smoke/pilot.
