# T001 Report — Baseline rebuild (reduced scope per T001_AMENDMENT_brain.md)

- Status: DONE
- Commit of code used: 2a5a011 (report), serving check run 2026-10-03
- GPUs used / wall time: GPU0/GPU1/GPU2 at various times (download, embeddings shared with
  another user's job, serving check) / ~5 days elapsed, most of it downloads

## UPDATE 2026-10-03 — serving check PASSED

`/home/yzx/doct/artifacts/vllm_check_qwen35.sh`: vLLM 0.30.0 serves Qwen3.5-9B on ONE 4090D
(weights 17.66 GiB, `--max-model-len 32768 --gpu-memory-utilization 0.90 --trust-remote-code`),
and a 5-page 150-DPI multi-image chat request returned normally. **`VLLM_USE_FLASHINFER_SAMPLER=0`
is required** — the system nvcc (11.5) cannot JIT-compile flashinfer's sampler kernels. Exact
command recorded in ENV.md §Serving. `docmemo` env (ag2 0.12.3, colpali-engine 0.3.9,
transformers 4.50.3, torch 2.6.0) created and import-verified for T002.

## SUMMARY

Per `T001_AMENDMENT_brain.md`: kept env, data, ColQwen, Qwen3-VL-8B; added Qwen3.5-9B; dropped
SimpleDoc+ Qwen2.5-VL-32B steps. All five models downloaded from ModelScope (direct, no proxy)
and **sha256-verified** against ModelScope API manifests. MMLongBench-Doc v1 + V2 in place with
exact counts. ColQwen2.5 page embeddings generated for all 135 MMLongBench docs (135/135 files
load, correct multi-vector format). vLLM serving check for Qwen3.5-9B pending GPU availability
(all three 4090D are 2/3 occupied by another user's training job as of 2026-09-29 09:00).

## RESULTS

| item | value | source | command |
|---|---|---|---|
| MMLB v1 samples | 1091 questions (244 "Not answerable"), 135 docs | `data/MMLongBench/samples.json` | `src/build_mmlongbench_samples.py` (from official parquet `train-00000-of-00001.parquet`) |
| MMLB v1 PDFs | 135 files, `data/MMLongBench/documents/*.pdf` (symlinks → `$ARTIFACT_ROOT/datasets/MMLongBench-Doc/documents/`) | - | `ls data/MMLongBench/documents/*.pdf \| wc -l` |
| MMLB-Doc-V2 | 1071 questions, 134 docs, 194 not-answerable; NOT used yet | `$ARTIFACT_ROOT/datasets/MMLongBench-Doc-V2` (commit `3aba3c6`) | clone of github.com/VectifyAI/MMLongBench-Doc-V2 |
| Models | Qwen3-VL-8B-Instruct (17 files), Qwen3.5-9B (17 files), Qwen2.5-VL-32B (32 files, unused), colqwen2.5-v0.2 adapter + colqwen2.5-base | `$ARTIFACT_ROOT/models/` | sha256 verify: `/home/yzx/doct/artifacts/verify_clean.sh <dir> <manifest>` → REDOWNLOAD=0 for all |
| ColQwen embeddings | 135/135 .pt files, 1.2 GB, shape [pages, 755, 128] bf16, `{pdf_stem}.pt` naming | `data/MMLongBench/embeddings/` | `preprocess/generate_embeddings.py --input_dir data/MMLongBench --image_dpi 150 --batch_size 4` (log: `research/results/T001/logs/embeddings.log`) |
| vLLM Qwen3.5-9B check | PENDING (no GPU ≥ 42 GB free) | - | watcher: `/home/yzx/doct/artifacts/vllm_check_qwen35.sh` |

## DEVIATIONS

- `preprocess/generate_embeddings.py`: model id made overridable via `COLQWEN_MODEL` env var
  (was hardcoded to the HF id; we load the local ModelScope copy).
- `server/colqwen_embedding_server.py`: added `--model_path` arg (backward-compatible default).
- `colqwen2.5-v0.2/adapter_config.json` (in ARTIFACT_ROOT, not in repo):
  `base_model_name_or_path` patched to the local `colqwen2.5-base` dir (PEFT would otherwise
  fetch from HF).
- Embeddings generated at batch_size 4 (not 32) and on GPU2 shared with another user's job
  (GPU etiquette) — output identical, only slower.
- conda env: `/home/yzx/doct/artifacts/envs/mpdoc`, python 3.10, vllm 0.30.0, torch 2.13.0,
  colpali-engine 0.3.18, transformers 5.17.0, **ag2 0.9.7** (`pyautogen>=0.10`/`ag2>=1.0` no
  longer ship the `autogen` module the legacy code imports). flash-attn build failed
  (non-fatal; colpali falls back to its default attention).
- Judge: the earlier user directive "评测直接用子agent" was implemented in the T001 spec but is
  **overridden** by `T001_AMENDMENT_brain.md` / CLAUDE.md: judge = DeepSeek API only. Recorded
  in `research/USER_DIRECTIVES.md`.
- Network routing per user directive (2026-09-29): domestic (ModelScope) direct, no proxy;
  foreign sites via clash proxy `127.0.0.1:7890`. `/etc/environment` proxy vars must be
  stripped for domestic downloads (they broke aria2 with TLS failures).

## ANOMALIES

- Double-launched aria2 instance + curl leftovers corrupted several 8B/Qwen3.5-9B files
  (`.incomplete` collisions); detected via sha256, cleaned, re-downloaded. All verified clean.
- aria2 size-based "verification" is unreliable: falloc preallocation makes partial files
  full-size. Only sha256 counts.
- Another user (chenyu) holds ~32 GB on each of the 3 GPUs — Qwen3.5-9B serving check waits.

## OWN ANALYSIS

The embedding output format matches DocMemo's expectation (`torch.load({pdf_stem}.pt)` →
multi-vector per page) per T002 §Setup-3, so T002 can likely reuse these 135 .pt files instead
of regenerating; final call after checking `processor.score_multi_vector` compatibility in the
docmemo env (colpali-engine 0.3.9 vs our 0.3.18 tensors are plain float tensors, likely fine).

## QUESTIONS

- none currently; will report the vLLM serving check result when it runs.
