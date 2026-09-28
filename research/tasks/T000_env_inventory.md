# T000 — Environment inventory & migration

Goal: give the brain an exact picture of the server so later task specs can use real paths and
commands. No research experiments in this task.

## Background
This repo copies the legacy code of the previous project `multipage-docvqa-diagnosis`
(SimpleDoc+ pipeline: ColQwen2.5 top-30 page retrieval → Qwen3-VL-8B page selection over
Qwen2.5-VL-32B page summaries → Qwen3-VL-8B QA → DeepSeek-Chat judge). The old checkout, the
datasets and the caches already exist somewhere on this server.

## Steps

1. **Hardware / system**: `nvidia-smi`, `nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv`,
   `df -h` for data disks, CPU count, RAM, CUDA version, driver version.
2. **Python envs**: `conda env list`; in the env used by the old project, record versions of
   torch, transformers, vllm, flash-attn, peft, trl, colpali-engine, pymupdf, openai, autogen.
3. **Old project location**: find the old checkout (e.g. `find / -maxdepth 4 -name "run_simpledoc_chat.py" 2>/dev/null`).
   Record its path and `git log -1`.
4. **Data inventory** (paths + counts, do not copy anything):
   - MMLongBench-Doc: samples.json (count answerable vs `Not answerable`), documents dir (#PDFs),
     summaries dir, ColQwen embeddings, `query_top_pages/top_pages_k30_full.json`.
   - LongDocURL, PaperTab, FetaTab: same items if present.
   - Any other doc-VQA datasets on disk (SlideVQA, MP-DocVQA, DUDE, ViDoRe, M3DocVQA, FinRAGBench-V ...).
5. **Model weights on disk**: list local HF model dirs (Qwen3-VL-*, Qwen2.5-VL-*, Qwen3.5-VL-27B,
   ColQwen2.5, any ColPali / jina / nomic visual embedders) with sizes.
6. **Serving**: how vLLM endpoints and the ColQwen embedding server are started (commands/scripts),
   which ports, and whether they are currently running (`ss -ltnp | grep -E "8000|8001"`).
   Record max-model-len and whether multi-image input works.
7. **Network**: can the server reach huggingface.co (or hf-mirror.com), github.com, api.deepseek.com, pypi?
   (`curl -sI` each, report status only.)
8. **Legacy smoke reproduction**: run the SimpleDoc+ T=0 pipeline (`pipeline/run_simpledoc_chat.py`,
   see old README for flags, `--retrieval_temperature 0.0`, `max_iter 4`) on the **first 20 samples**
   of MMLongBench, then evaluate with `evaluation/evaluate_responses.py --add_notanswerable`.
   Compare per-sample correctness with the old `outputs/simpledoc_t0` (or equivalent T=0) results
   for the same 20 ids and report the agreement count.

## Deliverables
- `research/ENV.md`: a clean reference with sections Hardware, Envs, Paths (define
  `DATA_ROOT`, `ARTIFACT_ROOT`, `OLD_REPO`), Models, Serving (exact start commands), Network.
  Pick `ARTIFACT_ROOT` on a disk with ≥ 500 GB free and create it.
- `research/results/T000/smoke20_results.json`, `smoke20_eval.jsonl`, `logs/`.
- `research/reports/T000_report.md` (template), including the 20-sample agreement numbers.

## Acceptance
ENV.md paths all exist (`ls` them in the report); smoke run finishes 20/20 samples; agreement with
the legacy run is reported (disagreements listed by id). Do not "fix" disagreements — just report.

## Do NOT
Copy datasets into the repo, commit weights/keys, or change any evaluation prompt.
