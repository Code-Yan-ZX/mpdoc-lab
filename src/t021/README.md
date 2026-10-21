# T021 unified fresh baselines

T021 reruns official SimpleDoc (`sd`), legacy SimpleDoc+ (`sdp`), and DocMemo (`docmemo`) on all original1091 MMLongBench questions, and DocLens (`doclens`) on a metadata-only frozen200-question subset. The shared model is Qwen3.5-9B with native thinking explicitly disabled,131072 context tokens and16384 maximum output tokens per physical request. Each method retains its analysis, navigation, sampling, and decisions; DocLens retains Te=8/Ta=8. The complete scope and later diagnostic/confirmation stages are in [the protocol](../../research/protocols/T021_unified_baselines.md).

The original dataset order defines `mmlb-0000` through `mmlb-1090`. `research/results/T021/freeze.json` binds the dataset, evaluator and metadata files. The corrected metadata-v2 `common200.jsonl` contains45 NA,87 single-page,65 multi-page and3 answerable questions without valid evidence-page annotations. `smoke.jsonl` has six disjoint questions; these are regenerated in the full run. Existing freezes cannot be resampled or silently overwritten. No historical answer is reused for new generation.

Before formal generation and smoke-case judging, `correct_annotations.py` archived the original cohort/common/smoke/freeze and exact original prepare source under `metadata_v1/`, then changed only the group/count metadata for `mmlb-0144/0189/0941`: their original `evidence_pages=[0]` is not a valid physical page. Dataset inputs and input hashes remain unchanged. All original200 common IDs/order and six smoke IDs/order are preserved; the smoke file remains byte-identical. Full strata are now244 NA/477 single/358 multi/12 unannotated; only0941 changes a common-subset stratum. V2 records original selection time, correction time and parent/archive hashes. Existing `prepare` calls verify v2 directly rather than resampling under the corrected strata. The migration refuses formal rows or smoke judge requests/scores; independent probes are allowed.

Run from the repository root. The driver entry points are:

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
"$TASK_PY" -m src.t021.prepare --verify
"$TASK_PY" -m src.t021.run smoke
"$TASK_PY" -m src.t021.run all
"$TASK_PY" -m src.t021.run status
"$TASK_PY" -m src.t021.report
```

The driver is responsible for the owned GPU1 service, preflights, smoke gate, common-subset priority, resumable generation/judging and final service cleanup. `all` must not bypass smoke. These are interface commands; actual completion is established by per-sample outputs and the execution ledger. Lower-level tools are independently callable:

```bash
# Check the immutable identities without any model request.
"$TASK_PY" -m src.t021.prepare --verify

# Each colliding upstream package namespace runs in a separate process.
/home/yzx/doct/artifacts/envs/docmemo/bin/python -m src.t021.worker --method sd \
  --samples research/results/T021/common200.jsonl \
  --output-dir research/results/T021/formal/sd

/home/yzx/doct/artifacts/envs/doclens/bin/python -m src.t021.doclens \
  --samples research/results/T021/common200.jsonl \
  --output-dir research/results/T021/formal/doclens

# Invoke the unchanged official evaluator on extracted final strings only.
"$TASK_PY" -m src.t021.judge \
  --results-file research/results/T021/formal/sd/results.jsonl \
  --output-file research/results/T021/formal/sd/scores.jsonl \
  --model gpt-6-luna --add_notanswerable --workers 12

# Repeat --results/--scores pairs to include all methods.
"$TASK_PY" -m src.t021.analyze \
  --results sd=research/results/T021/formal/sd/results.jsonl \
  --scores sd=research/results/T021/formal/sd/scores.jsonl \
  --output-file research/results/T021/metrics.json
```

`prepare.py` selects only from dataset metadata, using seed20261021 and proportional allocation. `baselines.py` preserves the three original agents, with CPU query embeddings and physical image/label alignment repairs; SDP retains its original-query ranking cache. `doclens.py` observes the installed official navigator, localizer, eight answer samples and adjudicator without supplying annotations or answers. Existing summaries, OCR, crops, page embeddings and rankings are static preprocessing inputs; unavailable historical preprocessing cost is unknown, separate from measured online cost.

`response.py` extracts complete terminal answer blocks outside analysis or DocLens JSON prediction fields; it does not grade raw analysis or truncated blocks. A missing final is an execution failure. `transport.py` supplies an explicitly instrumented `httpx` client to both OpenAI SDK variants, disables SDK retries and normalizes model/native-thinking/output settings at the physical HTTP boundary. Original method retries remain visible. Requests and responses are bound to gzipped wire artifacts under `/home/yzx/doct/artifacts/T021/wire/`; result and request journals preserve exact identities and unknown/pending states. Do not resume a pending physical request without investigating it.

The initial smoke used an installed SDK whose default `httpx2` backend bypassed the first recorder. Three completed HTTP200 access-log entries are known; complete request count, actual thinking and token usage are unknown. Workers were stopped and the incident retained under `research/results/T021/transport_uninstrumented_v0/`. None of these outputs is scored. The repaired transport forces `httpx`; smoke must be repeated. Unknown initial cost is never recorded as zero.

`judge.py` calls unchanged `evaluation/evaluate_responses.py:process_item`, explicitly `gpt-6-luna`, temperature0,512 output tokens and `add_notanswerable=True`. A shared lock prevents duplicate concurrent9-case probe runs. Per-question attempts and raw judge responses are saved; valid completed IDs resume without a new call. Invalid/truncated judge output remains unresolved. `execution_failure_zero_v1` preserves the raw judge result while setting only generation/extraction failures to reporting score0, including an empty failed NA answer that the raw judge credits. This overlay is separate from the original judge policy.

`analyze.py` verifies frozen identities and generation fingerprints, takes the latest explicit judge attempt, and withholds complete accuracy if IDs or raw judgments remain unresolved. It reports full and common200 accuracy, answerability/evidence strata and paired common-subset differences. `reading_pages/qa_reading_pages` count source pages supplied for answering, including repeated reading and DocLens answer samples. `image_exposures` counts image appearances times sample count, including crops; DocLens additionally records `nav_page_exposures`, `answer_page_exposures`, and `crop_image_exposures`. Calls, tokens, missing-cost coverage, per-question elapsed sums and owned GPU wall time must stay distinguishable.

`audit.py --phase smoke` verifies the actual compressed requests/responses and physical images before formal generation. `provenance.py` fingerprints the imported method source, prompts and static assets; `run_freeze.json` also binds the code loaded at driver startup. Intermediate sampled candidates can reach their output limit while the adjudicator completes; all such costs and length events remain visible, and the execution gate separately requires complete, untruncated evaluated finals.

`report.py` is a CPU-only renderer for the [Chinese progress/final report](../../research/reports/T021_report.md). It reads progress, smoke, completion, runtime and formal-metrics artifacts, saves source hashes in `report_inputs.json`, and publishes no final accuracy while formal inputs are missing or unresolved. `python -m src.t021.report --final` verifies every expected final result and raw judge decision; it marks T021 DONE only when the matching runtime artifact confirms `live=false`. It never commits or pushes.

SDP diagnostic work subsequently uses new baseline traces to separate finding, selecting, reading, and using facts. Freeze a60–80-question diagnostic with correct and NA controls; do not rerun all methods to inspect it. Develop on that set, confirm the frozen change on an independent sample, and only then expand a successful method to1091. T020's60 questions remain known-case regressions, not repeated proof of effectiveness.
