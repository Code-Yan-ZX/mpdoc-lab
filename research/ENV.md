# ENV.md — Server reference (filled by T000, 2026-09-28)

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

- Conda: `/opt/anaconda3` (only `base` env). `/opt/anaconda3/bin/python` = **Python 3.13.5**
- System python: `/usr/bin/python3` = **Python 3.10.12**
- Neither env has torch / transformers / vllm / flash-attn / peft / trl / colpali-engine /
  pymupdf / openai / autogen installed (`pip list | grep` verified empty).
- **No usable research env exists yet — a task must create one** (suggested: new conda env or
  venv under `$ARTIFACT_ROOT/envs`, from `requirements.txt` in the repo root).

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
- `ARTIFACT_ROOT`: `/home/yzx/doct/artifacts` (on `/home`, 63 TB free — created by T000;
  existing contents: `artifacts/research/T000/`)
  - Note: `/home` is a shared multi-user disk; keep artifacts under the `yzx` subtree.

## Models

- **No model weights on disk** (no Qwen3-VL-*, Qwen2.5-VL-*, Qwen3.5-VL-*, ColQwen2.5,
  ColPali, jina, nomic). `~/.cache/huggingface/hub` contains only `AutonLab/MOMENT-1-large`
  (unrelated time-series model). `~/.modelscope` is empty of models.

## Serving

- Nothing running: `ss -ltnp | grep -E ":8000|:8001"` → empty; no vllm/colqwen processes.
- Legacy setup referenced by `scripts/legacy/run_simpledoc.sh`: a remote vLLM OpenAI-compatible
  server at `http://192.168.180.190:8000/v1` (Qwen/Qwen3-VL-8B-Instruct for retrieval & QA).
  **Currently unreachable** (`curl` timeout, exit 28). This machine's IPs: 58.198.176.189
  (public), 172.18.0.1/172.17.0.1 (docker), 100.107.181.41 (tailscale).
- Implication: future tasks should plan to serve models **locally with vLLM** on the 4090Ds,
  or the brain must provide a reachable endpoint + API keys.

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
