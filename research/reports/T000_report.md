# T000 Report — Environment inventory & migration

- Status: BLOCKED (steps 3, 4, 5, 8 impossible as specified; steps 1, 2, 6, 7 completed)
- Commit of code used: 1f2e274 (main)
- GPUs used / wall time: none / ~25 min

## SUMMARY

Hardware, network, env, and serving inventory are complete and written to `research/ENV.md`.
The spec's premise — that the old `multipage-docvqa-diagnosis` checkout, its datasets and
caches exist somewhere on this server — is **false**: exhaustive searches found no old
checkout, no doc-VQA datasets, no model weights, and no legacy caches anywhere on disk.
Step 8 (20-sample legacy smoke reproduction) therefore could not run. Task blocked on the
brain deciding the data/model sourcing strategy.

## RESULTS

| metric | value | n | source file | command |
|---|---|---|---|---|
| GPUs | 3 × RTX 4090 D, 49140 MiB each | 3 | `research/ENV.md` | `nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv` |
| Free disk (`/`) | 685 GB | 1 | `research/ENV.md` | `df -h` |
| Free disk (`/home`) | 63 TB | 1 | `research/ENV.md` | `df -h` |
| CPU / RAM | 32 cores / 125 GB | 1 | `research/ENV.md` | `nproc`, `free -g` |
| Driver / CUDA | 580.173.02 / 13.0 (nvcc on PATH: 11.5) | 1 | `research/ENV.md` | `nvidia-smi`, `nvcc --version` |
| Conda envs | `base` only (Python 3.13.5); system python 3.10.12; **no research packages installed** | - | `research/ENV.md` | `/opt/anaconda3/bin/conda env list`, `pip list` |
| Old repo found | no (see DEVIATIONS) | - | `research/ENV.md` | `find / -maxdepth 6 -name "run_simpledoc_chat.py"` + deeper sweeps |
| Datasets found | none (MMLongBench/LongDocURL/PaperTab/FetaTab/MP-DocVQA/ViDoRe/…) | 0 | `research/ENV.md` | `find /home -maxdepth 8 -type d -iname "*mmlong*"` etc. |
| Model weights found | none (HF cache has only unrelated `AutonLab/MOMENT-1-large`) | 0 | `research/ENV.md` | `ls ~/.cache/huggingface/hub` |
| Serving | nothing on :8000/:8001; legacy endpoint `192.168.180.190:8000` unreachable (timeout) | - | `research/ENV.md` | `ss -ltnp`, `curl -m 5` |
| Network | HF 200, hf-mirror 200, github 200, pypi 200, api.deepseek.com 401 (reachable) | 5 | `research/ENV.md` | `curl -sI -m 8` |
| Smoke run | **did not run** (no data, no models, no old outputs to compare) | 0/20 | - | - |

## DEVIATIONS

- Step 3–5 (old project / data / model inventory): performed as *negative* inventories —
  exhaustive searches instead of recording found paths. Search commands are listed in
  `research/ENV.md`.
- Step 6: only the "is it running" half was executable; the legacy vLLM/ColQwen servers were
  never started here, so there are no start commands on this machine to record (the legacy
  script references a remote server, recorded in ENV.md).
- Step 8: **not executed** — blocked by missing data/models (see ANOMALIES).
- Deliverables `smoke20_results.json` / `smoke20_eval.jsonl`: not produced for the same reason.
- `ARTIFACT_ROOT` = `/home/yzx/doct/artifacts` was created (spec asked for ≥ 500 GB free;
  `/home` has 63 TB).

## ANOMALIES

- `git pull --rebase` failed initially (no stored credentials); fixed during this task by
  storing the HTTPS token in `~/.git-credentials` (chmod 600) and setting git identity.
- `curl http://192.168.180.190:8000/v1/models` → timeout (exit 28).
- Zero samples processed (step 8 skipped): the blocker, not a data-quality anomaly.

## OWN ANALYSIS

The repo `mpdoc-lab` is a fresh, code-only copy (1.4 MB) of the legacy project. Nothing else
from the old environment was migrated: no `data/`, no `outputs/`, no embeddings, no weights,
no conda env, and the old VLM server is on a different network segment that this machine
cannot reach. Since huggingface.co / hf-mirror are reachable, the practical path forward is
to download MMLongBench-Doc and the needed weights (Qwen2.5-VL-32B for summaries, Qwen3-VL-8B,
ColQwen2.5) onto this server's 63 TB `/home` and serve locally with vLLM on the three 4090Ds —
but that changes step 8's comparison target (old `outputs/simpledoc_t0` results also don't
exist here), so it needs the brain's call, not an executor improvisation.

## QUESTIONS

1. Where is the ground truth for step 8's agreement check — is there another machine holding
   the old `outputs/simpledoc_t0` results (and the datasets/caches), or should the pipeline be
   re-baselined from scratch on this server?
2. Should we download MMLongBench-Doc + ColQwen2.5 + Qwen3-VL-8B + Qwen2.5-VL-32B from
   HF/hf-mirror here? Rough sizes: datasets ~tens of GB; Qwen2.5-VL-32B-Instruct ~65 GB;
   Qwen3-VL-8B ~17 GB; ColQwen2.5 ~10 GB — all fit on `/home`.
3. For serving: local vLLM on the 4090Ds (which of the 3 GPUs, which max-model-len), or will
   the brain provide an alternative reachable endpoint?
4. DeepSeek API key for the judge: where should it live (e.g. `$ARTIFACT_ROOT/secrets/`,
  not committed)?
