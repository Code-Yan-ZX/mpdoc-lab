# T001 — Baseline rebuild: data, models, env, SimpleDoc+ T=0 on MMLongBench

> NOTE: this spec was authored by the executor on direct instruction of the user (2026-09-28),
> because the legacy data/outputs assumed by T000 do not exist on this server. It replaces
> T000 step 8 ("compare with old outputs") — there is no old baseline to compare against;
> this task ESTABLISHES the new baseline.

Goal: from zero, rebuild everything the SimpleDoc+ T=0 pipeline needs on this server and
produce the first full baseline run of `pipeline/run_simpledoc_chat.py`
(`--retrieval_temperature 0.0 --max_iter 4`) on MMLongBench-Doc, evaluated with
`evaluation/evaluate_responses.py --add_notanswerable`.

## Background

T000 found: no legacy data, no weights, no env, no reachable old VLM server. Server has
3 × RTX 4090 D (48 GB), 63 TB free at `/home`, HF/hf-mirror/pypi reachable.

## Steps

1. **Env**: create `/home/yzx/doct/artifacts/envs/mpdoc` (python 3.10) with
   vllm (Qwen3-VL-capable), colpali-engine, pymupdf, pdf2image, pandas, joblib, retry,
   ag2[openai], openai, networkx, qwen-agent, transformers, accelerate, flash-attn
   (best-effort; fall back to sdpa/eager if the wheel fails).
2. **Data**: obtain MMLongBench-Doc (raw benchmark: ~135 PDFs + question metadata).
   Build `data/MMLongBench/samples.json` in the legacy schema
   (`doc_id` = PDF filename, `question`, `answer`, `evidence_pages`, plus not-answerable
   info) so that `agent/retriever_agent.py`, `agent/reasoning_agent.py`,
   `preprocess/generate_query_top_pages.py` and `preprocess/generate_summaries.py` all work
   unchanged. Documents go to `data/MMLongBench/documents/*.pdf` (symlink or absolute-path
   layout on `$ARTIFACT_ROOT` if large — but `documents/` itself must be reachable at the
   configured `--data_base_path`). Do NOT commit the PDFs.
3. **Models**: download to `$HF_HOME=/home/yzx/doct/artifacts/hf_cache`:
   `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen2.5-VL-32B-Instruct`, `vidore/colqwen2.5-v0.2`.
4. **Serving** (check `nvidia-smi` first; record exact commands in ENV.md):
   - GPU0: vLLM OpenAI server for Qwen3-VL-8B-Instruct (this is the retrieval + QA model
     per `scripts/legacy/run_simpledoc.sh`).
   - GPU1+2: vLLM TP=2 for Qwen2.5-VL-32B-Instruct (summaries).
   - GPU0 (sharing with 8B): `server/colqwen_embedding_server.py` for ColQwen2.5.
   - Verify multi-image input works on the 8B endpoint.
5. **Caches** (all under `data/MMLongBench/`, resumable, logs in `research/results/T001/logs/`):
   - ColQwen page embeddings per doc (`preprocess/generate_embeddings.py`).
   - `query_top_pages/top_pages_k30_full.json` (`preprocess/generate_query_top_pages.py`,
     k=30).
   - Page summaries with Qwen2.5-VL-32B (`preprocess/generate_summaries.py`).
6. **Smoke run**: `pipeline/run_simpledoc_chat.py` with `--retrieval_temperature 0.0`
   `--max_iter 4` on the **first 20 samples**; evaluate with
   `evaluation/evaluate_responses.py --add_notanswerable`. Fix integration bugs; report.
7. **Full run**: all MMLongBench samples, same flags. Resumable per-sample jsonl.
8. **Evaluate** — the judge is executed by a **subagent** (no external judge API): the
   subagent applies the judge prompt from `evaluation/evaluate_responses.py::evaluate_response`
   **verbatim** (temperature 0 semantics: 1 if correct else 0, output `{"binary_correctness": 0|1}`)
   to each prediction, matching the script's answer-extraction and "Not answerable" handling.
   Per-sample judgments are written as jsonl so the exact prompt + scores are auditable.

## Deliverables

- `research/ENV.md` updated (Serving section: exact start commands used).
- `research/results/T001/`: `smoke20_results.json`, `smoke20_eval.jsonl`,
  `baseline_results.json`, `baseline_eval.jsonl`, `metrics.json`, `logs/`.
- `research/reports/T001_report.md` per template.

## Acceptance

- 20/20 smoke samples complete end-to-end (retrieval → QA → judge).
- Full-run accuracy reported with n, plus answerable/not-answerable breakdown.
- All artifacts reproducible: exact commands recorded; per-sample outputs committed.

## Do NOT

- Copy datasets/weights into the repo; commit keys; change judge prompts.
