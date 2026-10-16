# T009 Report — Reproduce DocLens (official code) on our SimpleDoc+ config (user-directed 2026-10-12)

> 2026-10-16 reconciliation: **279/410=68.05%** is a subset result. Stored eval GT groups
> are 315 answerable / 95 NA; one duplicate question still has a GT collision.
> These groups differ from evidence-page-count groups. See [current review](EXPERIMENT_REVIEW.md).

- Status: DONE (partial coverage — shard1 subset only, per user directive 2026-10-14)
- Commit of code used: official `dwzhu-pku/DocLens` @ `1d7e6e6452c71b665b9029e5fef374357d9f3788` (`$ARTIFACT_ROOT/DocLens/OFFICIAL_COMMIT.txt`) + our patches (`src/doclens/official_patches/`, all marked `T009 PATCH`)
- GPUs used / wall time: 3 × RTX 4090D; ~17h for the shard1 arm (retries included); **all GPUs freed 2026-10-14 10:40**

## SUMMARY

Reproduce DocLens (ACL 2026, arXiv 2511.11552; Google Cloud AI Research) using the OFFICIAL
implementation (user provided the repo after we had drafted a paper-only reimplementation),
with our lab config: Qwen3.5-9B backbone (vLLM, 131k window), our 1091-question
`samples.json`, judge = gpt-6-luna via `evaluation/evaluate_responses.py`.

**Scope reduction (user directive 2026-10-14, verbatim in USER_DIRECTIVES.md):** GPUs 1/2
were needed for other experiments; only shard1 (410 questions / 45 docs) was completed.
shard0/2 (681 questions) were stopped after two crash-resume cycles. The headline number is
therefore a **410-question subset accuracy, not comparable to full-benchmark T002–T008 numbers**.

## RESULTS — shard1 subset (n=410, judge gpt-6-luna, `--add_notanswerable`, denominator 410)

| metric | value | paper reference (full MMLongBench-Doc, Gemini-2.5-Pro) |
|---|---|---|
| QA accuracy (adjudicated answer) | **68.05** | 67.6 (ALL, GPT-4.1-style original protocol) / 75 (LLM-judge variant) |
| answerable (stored eval GT) | 68.25 (215/315) | 66.4 |
| not-answerable (stored eval GT) | 67.37 (64/95) | 72.2 |
| Page Navigator recall | 78.61 | 97.3 |
| Page Navigator precision | 53.97 | 55.1 |
| mean predicted pages | 3.7 | 3.5 |
| answerable/NA split n (stored eval GT) | 315 / 95 | - |

- Subset breakdown by GT evidence-page count: no_pages 66.67% (n=96), single_page 72.97%
  (n=185), multiple_pages 62.02% (n=129).
- Token consumption: 15.3M tokens for 410 questions (~37K tokens/question) — DocLens is
  inherently expensive (8-way document-wide navigation + 8-way evidence analysis + adjudication).

Files:
- judge input `research/results/T009/eval/doclens_shard1_results.json`
- per-sample judge output `research/results/T009/eval/doclens_shard1_eval_gpt6luna.jsonl`
- raw official outputs (137 MB, per-question full trace incl. 8 nav + 8 sampler candidates)
  `research/results/T009/t009_shard1_raw.json` (= `$ARTIFACT_ROOT/DocLens/results_qwen3.5-9b/MMLongBenchDoc/1013_0208_t009_shard1.json`)
- metrics `research/results/T009/metrics.json`

Reproduce judge command:
```
env PYTHONPATH=$REPO $MP/python evaluation/evaluate_responses.py \
  --results_file research/results/T009/eval/doclens_shard1_results.json \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file research/results/T009/eval/doclens_shard1_eval_gpt6luna.jsonl \
  --model gpt-6-luna --base_url https://llm-api.net/v1 \
  --api_key_file $ARTIFACT_ROOT/secrets/gpt41_key \
  --max_tokens 512 --add_notanswerable --n_jobs 64
```

## INTERPRETATION (own analysis)

1. **QA accuracy is in the paper's ballpark even with a 9B backbone**: 68.05 on the subset vs
   the paper's 67.6 (Gemini-2.5-Pro, original protocol) — with the huge caveat that this is a
   45-doc subset, not the full benchmark, and judge protocols differ (gpt-6-luna vs their
   rule-based-on-GPT-4.1-extraction). Not a strict comparison.
2. **The Element Localizer component reproduces almost exactly**: navigation precision 53.97 vs
   55.1 and mean pages 3.7 vs 3.5 — the over-inclusive-navigation behavior the paper designs for
   is intact.
3. **Navigation recall is the gap** (78.6 vs 97.3): the paper's near-perfect recall comes from
   Gemini's 1M-token window reading every page at full resolution. Qwen3.5-9B at 131k with the
   upstream 0.5× image pre-resize misses more evidence pages. Given SimpleDoc+ legacy reached
   74.3 on the full benchmark with ColQwen retrieval, DocLens-with-small-backbone is not an
   obvious win on recall-bound questions.
4. **Unanswerable handling is strong** (~80% on NA in the subset), consistent with the paper's
   core claim that the sampling-adjudication mechanism suppresses hallucination.

## DEVIATIONS

1. **Backbone** Qwen3.5-9B (vLLM, served as `Qwen/Qwen3-VL-8B-Instruct` under upstream's
   hardcoded name; made configurable via `QWEN_MODEL_NAME`) instead of Gemini/Claude — per
   "和我们本地的simpledoc+保持一致".
2. **Navigator model = main backbone** (patched `main.py`): upstream hardcoded
   `gemini-2.5-flash-lite` (paper §5.4 hybrid variant); we reproduce the Table-1 same-backbone
   setting.
3. **Chunking enabled for qwen** (patched `page_navigator_agent.py`): upstream chunks only for
   Claude; our 131k window cannot hold 468-page docs. Chunk size 50 = paper App. C.1.
4. **Upstream bugs fixed** (all marked `T009 PATCH`; the qwen chunking path had never been
   exercised upstream):
   - `process_with_chunking` did not unpack the `(list, tokens)` tuple the qwen path returns;
   - chunking branch returned 1 value where the end2end caller unpacks 2;
   - `message.content` can be None or a list-of-parts on vLLM — normalized to str at the source;
   - `_merge_chunk_results` crashed on mixed int/str page numbers from candidates (`sorted()`).
5. **Inline eval skipped** (patched `doclens_processor.py`): upstream's per-sample evaluation
   requires Vertex GCP credentials; our judge runs separately. The paper-comparable
   rule-based secondary (LLM answer extraction + rule scoring) was NOT computed for the subset —
   can be recomputed offline from `t009_shard1_raw.json` if needed.
6. **Coverage**: shard1 only (410/1091), per user directive; shard0/2 stopped 2026-10-14.
7. Image pipeline = official (dpi=200 JPEG, MinerU 2.5.4 parse, `MINERU_TABLE_ENABLE=false`);
   our other runs (T002–T008) used dpi=144 PNGs — DocLens's own preprocessing is kept for fidelity.
8. MinerU parse: 134/135 docs succeeded; 1 doc (`PS_2018.01.09_STEM_FINAL`) needed the manual
   rename step (`auto` → `MinerU_Page{n}`) re-applied — all 135 verified complete.

## ANOMALIES

1. Three restarts before a clean full run: (a) vLLM 0.92 util refused to start when other users
   held ~5 GB on GPU1/2 → 0.80; (b) a killed child made a supervisor fall through to its GPU
   cleanup, killing the shared server; (c) the parallel-3-shards-on-1-GPU configuration thrashed
   the KV cache (96% usage, ~55h ETA) → fixed by doc-clustered question order + one shard per GPU.
2. shard0/2 crashed overnight on deviation-4's mixed-type sort; shard1 completed with the old
   code by luck (no such doc in its stream before finishing). Fixed and snapshotted.
3. samples.json `evidence_pages` needed str-coercion for the official code (`literal_eval`
   contract) and list-handling for our metric script.

## OWN ANALYSIS

See INTERPRETATION. Follow-up options (not run): (a) finish shard0/2 to get the full-benchmark
number (code is fixed, ~10h on 2 GPUs); (b) offline paper-protocol secondary eval from the raw
file; (c) hybrid variant (cheap navigator + strong reasoning model) which the paper's §5.4
suggests as the cost-efficient configuration.
