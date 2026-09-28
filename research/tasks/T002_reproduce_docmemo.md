# T002 — Reproduce DocMemo and SimpleDoc on MMLongBench-Doc (Qwen3.5-9B, DeepSeek judge)

depends_on: T001 (use the paths/serving commands recorded in `research/ENV.md`)

## Why
DocMemo (arXiv 2608.07067, code https://github.com/Harrygof/DocMemo) is the current best open-source,
training-free system: 71.3 on MMLongBench-Doc, 81.2 LongDocURL, 80.4 PaperTab (GPT-4.1 judge,
Qwen3.5-9B for everything). Same backbone, their SimpleDoc number is 69.3. We will reproduce both
under OUR judge (DeepSeek-Chat, `evaluation/evaluate_responses.py`) so that all later comparisons are
apples-to-apples. **We never compare our numbers with the paper's numbers directly** — only
relative gaps (DocMemo − SimpleDoc) are compared with the paper (+2.0 on MMLongBench).

## Setup
1. Clone DocMemo into `$ARTIFACT_ROOT/DocMemo` (do NOT vendor it into this repo). Record its commit sha.
   Create env `docmemo` per its README (`requirements.txt`: ag2 0.12, colpali-engine 0.3.9,
   transformers 4.50, torch <2.7). A separate env for vLLM is fine.
2. Model: `Qwen/Qwen3.5-9B` (HF id; arch `Qwen3_5ForConditionalGeneration`). Serve with vLLM on ONE
   GPU: `--served-model-name docmemo-model --max-model-len 32768 --gpu-memory-utilization 0.90
   --trust-remote-code`. Record the exact vLLM version. If vLLM cannot load Qwen3.5, report BLOCKED
   with the error; do not substitute another model silently.
3. Embeddings: `vidore/colqwen2.5-v0.2`, 150 DPI. Reuse the T001 embeddings ONLY if their tensor format
   matches what DocMemo's `agent/retriever_agent.py` loads (`torch.load({pdf_stem}.pt)` → multi-vector
   per page, scored with `processor.score_multi_vector`). Otherwise regenerate with DocMemo's
   `scripts/generate_embeddings.sh`. Report which option you used.
   Note: DocMemo pins `colpali-engine==0.3.9, transformers 4.50` while the T001 env has
   colpali-engine 0.3.18 / transformers 5.17. Use a separate `docmemo` env with DocMemo's pins for the
   DocMemo process (ColQwen runs inside it on `--embedding-device`); vLLM stays in its own env.
4. Summaries: DocMemo generates page summaries with the SAME model (Qwen3.5-9B) via
   `scripts/generate_summaries.sh`, then doc memory via `scripts/generate_doc_memory.sh`. Do this;
   do NOT reuse the old Qwen2.5-VL-32B summaries (different model = different system).
   Store under `$ARTIFACT_ROOT/mmlb/qwen35_9b/{summaries,doc_memory}`.
5. Data: MMLongBench-Doc samples as used in the old project (report the count; expected 1073 after the
   old filtering, paper says 1082 — report the exact number and how it differs).

## Runs
All runs: same vLLM server, `--n-jobs` as high as the server tolerates (start 4), resumable.

| run id | system | notes |
|---|---|---|
| R1 | DocMemo, defaults from README (`--max-rounds 3 --max-page-retrieval 30 --max-pages 9`) | main reproduction |
| R2 | SimpleDoc with Qwen3.5-9B for retrieval+QA, same summaries, `max_iter 3` | use the SimpleDoc code in this repo (`pipeline/run_simpledoc_chat.py`), point it to the Qwen3.5-9B summaries; T=0.6 retrieval as original |
| R3 | DocMemo R1 repeated with a different seed | measures run-to-run noise (DocMemo uses T=0.6 page selection + Thompson sampling via unseeded `np.random`) |

Smoke first: first 20 samples of R1 and R2, evaluate, check nothing is empty/None, then full runs.

**Instrumentation (important, needed for the next task).** Without changing DocMemo's behaviour, log per
sample and per round into a jsonl sidecar (`R1_trace.jsonl`):
`{sample_id, round, question_used, candidates(top-30 after Thompson), colqwen_scores(normalized, all pages),
llm_selected_pages, pages_for_qa, useful_pages, irrelevant_pages, answer_type/response_type, final_answer}`.
Implement as a thin wrapper/monkey-patch in `src/docmemo_trace/` in THIS repo; do not edit the upstream
clone. Also add `np.random.seed(<seed>)` per sample in the wrapper so R1/R3 are reproducible (R1 seed=0,
R3 seed=1) — list this under DEVIATIONS.

## Evaluation
`evaluation/evaluate_responses.py --model deepseek-chat --base_url https://api.deepseek.com
--api_key_file .deepseek_api_key --add_notanswerable --n_jobs 8` (DeepSeek API only, never a subagent judge;
if the key file is missing, finish all predictions and report BLOCKED-on-key) (check field names: DocMemo outputs `final_answer`/`relevant_pages` like SimpleDoc; adapt only
via a converter script, never by editing the evaluator).

## Deliverables (research/results/T002/)
- `R{1,2,3}_results.json`, `R{1,2,3}_eval.jsonl`, `R1_trace.jsonl`, `R3_trace.jsonl`, logs.
- `metrics.json` and a table in the report with, for each run: overall acc, answerable acc, NA acc,
  acc by evidence source (Pure-text, Layout, Chart, Table, Figure), acc by #evidence pages (1, 2, 3, 4+),
  avg #pages fed to QA, avg rounds, % samples with error/None answer, wall time, GPU-hours.
- Paired comparison R1 vs R2: exact McNemar p-value, #wins/#losses.
- R1 vs R3: overall diff, % samples whose correctness flips.
- Retrieval metrics when evidence pages exist: recall of GT pages in `pages_for_qa`, precision, F1.

## Acceptance
R1 and R2 complete on all samples with <1% errors; per-sample files committed; every number in the report
recomputable from committed files with a script in `src/analysis/t002_metrics.py`.

## Do NOT
Tune any DocMemo hyperparameter, change prompts, or use a different judge. Do not start LongDocURL yet.
