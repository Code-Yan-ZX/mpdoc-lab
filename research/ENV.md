# ENV.md — Server reference (filled by T000, 2026-09-28)

## node01 migration (2026-12-17)

- Source host `yzx@58.198.176.189` (`node01`, Ubuntu 22.04 / glibc 2.35, 3×RTX 4090 D 48 GB).
  Details and exact deltas: `reports/2026-12-17_node01_migration.md`.
- Merged node01 `codex/t060-eight-ideas-batch` through `cdccbbba` (T062–T090) into the local
  branch; merge commit `2827f8e2`. Local T061 commits are preserved in history.
- Node01 `artifacts/{models,datasets,data}` inventories are byte-identical to local (312 and
  557 files); not retransferred.
- **Environment copy is not portable:** `artifacts/envs/mpdoc` copied from node01 cannot run
  here — its Python needs GLIBC 2.28, this host has 2.27 (Ubuntu 18.04). Rebuild environments
  locally; the working T061 env remains `artifacts/T061/env`.
- `/DataDisk2` has only ~4 GB free after this migration. Large assets still only on node01:
  `T063/models` (17 GB), `T079/corpus` (2.3 GB), `T083/OvisOCR3` (1.7 GB), `envs/docmemo`
  (6 GB), `envs/mineru` (7 GB), and historical task artifacts (T017–T059, incl. `T029_r2` 34 GB).

## Current migrated host (T061, 2026-11-13; supersedes old hardware/environment entries)

- Workspace `/home/yzx/doct/mpdoc-lab` links to `/DataDisk2/yzx/doct/mpdoc-lab`;
  artifacts similarly link to `/DataDisk2/yzx/doct/artifacts`.
- Actual GPUs: **4 × RTX 4090, 24564 MiB each**, driver 535.261.
  GPU0/3 were idle; unrelated workloads occupy about16GB on GPU1/2.
- Old T057/mpdoc virtualenvs and `artifacts/secrets` were **not migrated**.
  Do not rerun old 48GB resource queues on this host: their thresholds cannot fit.
- T061 isolated Python: `/home/yzx/doct/artifacts/T061/env/bin/python`, Python3.12;
  Transformers5.3.0 and Torch2.5.1 CUDA12.1, single-GPU SDPA inference.
  Its finite owner binds GPU0/localhost8061; `src.t061.runtime status` reads ownership.
- 8-bit quantized 8B runs: bitsandbytes 0.46.1 is installed in
  `/home/yzx/doct/artifacts/T061/bnb046` and used via
  `PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046`; the env's default bitsandbytes
  0.45.5 is unchanged.
- DocLens phase-2 local run: `json_repair` and minimal `google.genai` / `anthropic` /
  `google.auth` stubs are in `/home/yzx/doct/artifacts/T061/docdeps` (use
  `PYTHONPATH=.:/home/yzx/doct/artifacts/T061/docdeps` from the DocLens root). The local
  DocLens `utils/doclens_processor.py` has a phase-2 tuple-unpacking fix. The official
  vLLM environment remains unusable (GLIBC 2.28). 3B bf16 runs fit on one 4090; bf16 8B does not fit beside the
  other users' ~6–13 GB allocations.
- Model Qwen3.5-9B: all17 files/4 weight shards matched the original SHA inventory;
  verification receipt: `artifacts/T061/model_verification.json`.
- Root disk has only~4GB free. Place package cache, TMPDIR, environments and raw
  artifacts under DataDisk2; T061 package logs and cache are experiment-owned.
- Existing original PDFs, summaries, ColQwen candidate caches and some author
  repositories are readable. DocAtlas/DocPilot author checkouts are absent;
  distinguish local protocol adapters from full official reproductions.
- Standing judge remains gpt-6-luna. Recover the prior credential file locally
  or set `T061_JUDGE_KEY_FILE`; do not replace the judge or print credentials.

> ⚠️ T000 found that the legacy project's datasets, caches and weights are **NOT on this
> server** (see `research/reports/T000_report.md`). DATA_ROOT / OLD_REPO below are therefore
> UNRESOLVED — the brain must decide where to source data before releasing data-dependent tasks.

## Hardware

- GPUs: 3 × NVIDIA GeForce RTX 4090 D, 49140 MiB (48 GB) each
  - `nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv`
- Driver: 580.173.02, CUDA capability reported by driver: 13.0
  - `nvcc` on PATH is CUDA 11.5 (`/usr/lib/cuda` era) — stale; conda/pip CUDA runtimes are what matter
- CPU: 32 cores (`nproc`)
- RAM: 125 GB total, ~114 GB available (`free -g`)
- Disks (`df -h`):
  - `/` (nvme0n1p4): 882 GB total, **685 GB free**
  - `/home` (sda): 73 TB total, **63 TB free**

## Envs

- Conda: `/opt/anaconda3` (only `base` env, Python 3.13.5, root-owned — **not writable by
  `yzx`**; conda needs `CONDA_PKGS_DIRS=/home/yzx/doct/artifacts/conda_pkgs` to work).
- System python: `/usr/bin/python3` = Python 3.10.12 (has user-site tools: modelscope CLI).
- **Research env (T001)**: `/home/yzx/doct/artifacts/envs/mpdoc` — conda env, Python 3.10,
  with vllm 0.30.0, torch 2.13.0, transformers 5.17.0, colpali-engine 0.3.18, pymupdf,
  pyautogen-equivalent (**ag2 0.9.7** — note: `pyautogen>=0.10` and `ag2>=1.0` no longer
  provide the `autogen` module the legacy code imports), pandas, joblib, retry, qwen-agent,
  modelscope, networkx. flash-attn build failed (non-fatal); colpali falls back per
  `attn_implementation` logic in the scripts.
  - Activate: `conda activate /home/yzx/doct/artifacts/envs/mpdoc`
    (or use `/home/yzx/doct/artifacts/envs/mpdoc/bin/python` directly).
  - Setup script: `/home/yzx/doct/artifacts/setup_conda_env.sh`.

## Paths

- `OLD_REPO`: **NOT FOUND** on this server. `run_simpledoc_chat.py` exists only inside this
  repo (`/home/yzx/doct/mpdoc-lab/pipeline/run_simpledoc_chat.py`), which is itself the copy
  of the legacy code. Searched: `/` depth 6, `/home` depth 8–9, `/mnt`, `/media`, `/srv`,
  `/opt`, `/data`. No old checkout, no `outputs/`, no `data/MMLongBench/`, no
  `query_top_pages/top_pages_k30_full.json`, no ColQwen caches anywhere.
- `DATA_ROOT`: **UNRESOLVED**. No doc-VQA dataset (MMLongBench, LongDocURL, PaperTab, FetaTab,
  MP-DocVQA, SlideVQA, DUDE, ViDoRe, …) found on disk. `/home/Datasets/` holds unrelated data
  (nuScenes 549 GB, VOC 5.6 GB).
- `REPO_ROOT`: `/home/yzx/doct/mpdoc-lab`
- `ARTIFACT_ROOT`: `/home/yzx/doct/artifacts` (on `/home`, 63 TB free — created by T000)
  - Note: `/home` is a shared multi-user disk; keep artifacts under the `yzx` subtree.
- `data/MMLongBench` (repo) → symlink → `/home/yzx/doct/artifacts/data/MMLongBench`
  **(the symlink must point at `.../artifacts/data`, NOT at `.../artifacts/data/MMLongBench`,
  or every `data/MMLongBench/...` path breaks — this bit us once)**
  - `samples.json`: 1091 questions (244 "Not answerable"), 135 unique docs, built by
    `src/build_mmlongbench_samples.py` from the official parquet.
  - `documents/`: 135 PDFs (symlinks into `$ARTIFACT_ROOT/datasets/MMLongBench-Doc/documents/`,
    downloaded from HF `yubo2333/MMLongBench-Doc`).
- `MMLongBench-Doc-V2`: `$ARTIFACT_ROOT/datasets/MMLongBench-Doc-V2` (github clone,
  commit `3aba3c6`): 1071 questions, 134 docs, 194 not-answerable. **Not used yet** (T001
  amendment); its PDFs = upstream minus 1, already on disk.
- `$ARTIFACT_ROOT/DocMemo`: T002 will clone the DocMemo repo here (not yet done).

## Models

- All models downloaded from **ModelScope, DIRECT connection (no proxy)** — note
  `/etc/environment` sets `http(s)_proxy=127.0.0.1:7890` (clash); every download/serving
  command must strip proxy vars (`env -u http_proxy -u https_proxy ...`). Proxy broke
  downloads repeatedly (TLS handshake failures). Direct ModelScope is ~3 MB/s here; verified
  with **sha256 against the ModelScope API manifests** (scripts:
  `/home/yzx/doct/artifacts/{ms_watchdog.sh,verify_clean.sh,ms_curl_dl.sh}`).
- `/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct` (17 files, sha256-verified)
- `/home/yzx/doct/artifacts/models/Qwen3.5-9B` (17 files, sha256-verified) ← **T002 backbone**
- `/home/yzx/doct/artifacts/models/Qwen2.5-VL-32B-Instruct` (32 files, verified; unused per
  T001_AMENDMENT_brain.md — kept on disk)
- `/home/yzx/doct/artifacts/models/colqwen2.5-v0.2` — LoRA adapter; **base** is
  `/home/yzx/doct/artifacts/models/colqwen2.5-base`; local
  `adapter_config.json.base_model_name_or_path` patched to the local base path.
- `HF_HOME=/home/yzx/doct/artifacts/hf_cache` (stale partial HF downloads; safe to delete).

## Serving

- **Qwen3.5-9B on ONE 4090D — VERIFIED 2026-10-03** (vLLM 0.30.0, weights 17.66 GiB,
  multi-image 5-page request OK). Exact command (`/home/yzx/doct/artifacts/vllm_check_qwen35.sh`):

  ```
  env -u http_proxy -u https_proxy -u all_proxy VLLM_USE_FLASHINFER_SAMPLER=0 \
    CUDA_VISIBLE_DEVICES=0 <envs/mpdoc>/bin/vllm serve \
    /home/yzx/doct/artifacts/models/Qwen3.5-9B \
    --served-model-name docmemo-model --max-model-len 32768 \
    --gpu-memory-utilization 0.90 --trust-remote-code --port 8000
  ```

  ⚠️ `VLLM_USE_FLASHINFER_SAMPLER=0` is REQUIRED: system nvcc is CUDA 11.5, flashinfer JIT
  compilation of the sampler fails without it.
- `docmemo` env: `/home/yzx/doct/artifacts/envs/docmemo` (python 3.10, ag2 0.12.3 [ships
  `autogen`], colpali-engine 0.3.9, transformers 4.50.3, torch 2.6.0, peft 0.14.0) — per
  DocMemo requirements.txt; used for DocMemo + its ColQwen embedding scoring.
- Legacy endpoints: none on this server (see T000).

## T017 isolated serving check (2026-10-17)

T017 uses `/home/yzx/doct/artifacts/envs/mpdoc/bin/python`, Qwen3.5-9B,
and an ownership-checked GPU0 service on localhost port 8040. Its recorded
command and pre-launch GPU occupancy are in `research/results/T017/server.json`;
`python3 src/t017/runtime.py status` checks the exact PID/start time/command,
and `runtime.py stop` manages only that recorded process group.
The service is configured for 131072 context tokens and at most 13 images.
A real 13-page, 150dpi capacity/label probe consumed 27330 tokens without
truncation (`research/results/T017/capacity_probe.json`); this is one measured
input, not a universal guarantee for every document. Final cleanup is verified
separately by the T017 runtime and independent audit records.

## Network

| endpoint | status |
|---|---|
| https://huggingface.co | 200 |
| https://hf-mirror.com | 200 |
| https://github.com | 200 |
| https://api.deepseek.com | 401 (reachable, needs key) |
| https://pypi.org | 200 |
| http://192.168.180.190:8000 | timeout (unreachable) |

- Git push works via stored HTTPS credential (`~/.git-credentials`, chmod 600).

## Environment gotchas

- `nvidia-smi` shows driver CUDA 13.0; pick torch/vllm wheels accordingly (cu121/cu124 fine on
  4090D; driver is new enough for anything).
- System locale is Chinese (`zh_CN`); paths with spaces/Chinese chars must be quoted.
- No passwordless sudo (`sudo -n` fails).

## Standing judge credential (T104, 2026-12-18)

- Restored `/home/yzx/doct/artifacts/secrets/gpt6luna_key` (mode 600) from node01
  `/home/yzx/doct/artifacts/secrets/gpt6luna_key`; the file was lost in the 2026-12-17
  migration. The endpoint `https://llm-api.net/v1` with model `gpt-6-luna` responds.
- Use the standing evaluator with the credential path:
  `--model gpt-6-luna --api_key_file /home/yzx/doct/artifacts/secrets/gpt6luna_key
  --base_url https://llm-api.net/v1 --add_notanswerable`.
- A local Qwen3.5-9B pilot judge agrees with gpt-6-luna on only 73% of 30 historical
  T008 predictions and is systematically stricter; do not use it for reported numbers.

## T104 env state (2026-12-19)

- Working env: `/home/yzx/doct/artifacts/T061/env` (Python 3.12, torch 2.5.1+cu121,
  torchvision 0.20.1+cu121, transformers 5.3.0, huggingface_hub 1.3.0, peft 0.22.0).
  `import torch, torchvision, transformers, peft` verified.
- A `pip install mineru-vl-utils[transformers]` attempt upgraded torch to 2.6.0 and
  huggingface_hub to 2.8.0, breaking torchvision/transformers. Restored:
  `huggingface_hub==1.3.0` and `torch==2.5.1+cu121` (pytorch cu121 index); removed stale
  `~orch` and `torch-2.6.0.dist-info`.
- MinerU2.5 package is installed with `--no-deps` (`mineru_vl_utils` 2.1.0), but its
  transformers extra requires torch>=2.6.0 and transformers>=5.10.1, which is incompatible
  with this env. Running MinerU requires a **separate environment** (torch 2.6 +
  transformers 5.10 + torchvision 0.21); do not upgrade the T061 env in place.
- Disk: /DataDisk2 has ~25 GB free; a separate MinerU env (~8–10 GB) is feasible but must
  be created deliberately.

## MinerU env on /DataDisk1 (2026-12-20)

- Built the separate env at `/DataDisk1/yzx/doct/artifacts/envs/mineru` (5.6 GB; verified):
  Python 3.12.8, torch 2.6.0+cu124, torchvision 0.21.0+cu124, transformers 5.27.1,
  huggingface_hub 2.8.0, `mineru-vl-utils` 2.1.0, kernels 0.19.3.
  `torch.cuda.is_available()` is True on RTX 4090 (driver 535 runs the cu124 wheels via
  CUDA minor-version compatibility); matmul verified.
- Caches redirected to `/DataDisk1/yzx/`: `cache/pip`, `cache/hf`, `tmp`. Downloaded
  wheels remain in `/DataDisk1/yzx/tmp/wheels` (~2.9 GB) and can be removed once the env is
  frozen.
- Network note: pip downloads from PyPI/Aliyun were slow and repeatedly truncated for
  large wheels. Resumable `curl -C -` against
  `https://mirrors.aliyun.com/pypi/packages/...` was fast (10 MB/s) and hashes matched
  PyPI; use that for future large installs/torch upgrades.
- Smoke: `CUDA_VISIBLE_DEVICES=0 /DataDisk1/yzx/doct/artifacts/envs/mineru/bin/python -m
  src.t104.mineru_smoke <page.png>` on `PMC10572221` pages 6–7 (the failing row-cell
  question `PMC10572221__table2__diff_col5`). MinerU extracted full Table 2 HTML:
  univariate Volume CR HR 4.031 (p6) and multivariate-after-stepwise Volume CR HR 2.153
  (p7); 4.031 − 2.153 = 1.878 = gold. POTATR had returned no value for this question.
