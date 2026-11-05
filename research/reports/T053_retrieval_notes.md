# T053 ViSAR retrieval adapter

Official repository: https://github.com/adrienmialland/ViSAR, checked out at
`/home/yzx/doct/artifacts/ViSAR-T053`, commit
`1e007e5f7a051cbcabfbb95e2cb8b4bc32abe57f`.

`src/t053/official_adapter/retrievers.py` contains the verbatim official
`ViSARSelector` class with isolated imports. Its class AST is identical to
`pipeline/retrievers.py` at the pinned commit. The algorithm defaults are
`top_T=50`, `block_size=4`, `weight_thr=0`, `gamma=100000`, `epsilon=0`,
`top_j=top_p=top_s=None`. No ViSAR-Approx is enabled. The original algorithm
calculates an unrestricted `k_star`; its generation code then slices the
ranked pages by `k_star` followed by the configured maximum. The adapter uses
that order for maximum 5 and 10 pages, and converts zero-based indexes to
one-based physical page numbers without sorting the selected ranking.

The CPU inventory projects only sample ID, dataset index, document ID and
question from the frozen T029 cohort. Answers, evidence annotations, prior
outputs and scores never enter query encoding or selection. All 1091
identities, including the duplicate question identities, are retained. There
are 1090 distinct question strings and 135 document IDs. All 135 original
ColQwen caches are full `[page,patch,128]` bf16 multi-vectors, with 6522 pages
matching the current PDFs exactly and finite values. Original tensors retain
their normalization and padding; there is no additional renormalization.
The inventory records PDF, cache, input projection, model/config and upstream
hashes in `research/results/T053/retrieval_inventory.json`.

The official code supports ColQwen2.5-v0.1. This controlled local experiment
uses the existing ColQwen2.5-v0.2 page caches and the same v0.2 query encoder,
which is an explicit encoder adaptation rather than a claim of reproducing
the paper's exact encoder or scores. Local framework versions and eager
attention follow the available `docmemo` environment. Fixed-k and adaptive-k
use exactly the same newly encoded query vectors and old full-page vectors.
Old T029 min-max normalized page scores cannot reconstruct ViSAR's patch
weights or page similarity matrix and are not substituted for multi-vectors.
Query vectors were not found in the old experiment artifacts, so new query
encoding is separately counted. Existing page encoding is reused, with its
historical cost retained as an unmeasured prior cost rather than zero.

T001/T002 document the historical page cache production as 150 dpi with
`colpali-engine 0.3.18`; the current query environment is 0.3.9. Both versions
use the same ColQwen2.5 visual prompt prefix, but their query defaults differ:
0.3.9 uses `Query: ` plus the question and ten end-of-text augmentation
tokens, whereas the current 0.3.18 class inherits an empty query prefix.
This run retains the declared 0.3.9 query path used by the project's earlier
DocMemo experiments. The pinned official repository extracts at 144 dpi.
These are material preprocessing adaptations, shared by both new arms;
tensor compatibility and fairness do not establish equality to the paper's
embeddings. Environment versions are recorded separately in
`research/results/T053/retrieval_environment.json`. The T029 resource index
binds all 135 current PDF hashes, but does not contain full page-cache hashes;
T053 therefore records and protects the cache hashes prospectively.

CPU checks compare both homogeneous and heterogeneous patch shapes against
the untouched official class, including complete ranking, scores and
`k_star`. The adapter also saves patch-weight summaries and hashes the full
similarity matrix; full tensors are stored outside git under
`/home/yzx/doct/artifacts/T053/retrieval/intermediates`. No QA or judge is
called by this preparation script. Retrieval-only results do not establish
answer quality or a cost–accuracy tradeoff.

Commands:

```bash
CUDA_VISIBLE_DEVICES='' /home/yzx/doct/artifacts/envs/docmemo/bin/python scripts/t053_prepare_retrieval.py check
CUDA_VISIBLE_DEVICES='' /home/yzx/doct/artifacts/envs/docmemo/bin/python scripts/t053_prepare_retrieval.py inventory
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/yzx/doct/artifacts/envs/docmemo/bin/python -u scripts/t053_prepare_retrieval.py run --smoke --limit 2
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/yzx/doct/artifacts/envs/docmemo/bin/python -u scripts/t053_prepare_retrieval.py run
```

The explicit run requires at least 4 GiB free device memory and shares a
cumulative 2700-second GPU budget across smoke and full retrieval sessions.
Start/end ledgers record physical device, PID, actual encodings, selections,
elapsed service occupancy and peak PyTorch memory. It does not start or stop
other GPU processes. Every completed case is fsynced and resumed by sample
ID. Numerical degeneracy from the official selector raises an explicit error;
there is no unregistered fixed-k fallback or modified epsilon.

Before any new QA/judging, root explicitly extended the permitted cumulative
retrieval GPU window to 10800 seconds because of full page-pair similarities;
the original 2700-second freeze and ongoing process are retained. The
authorization and continuation policy are preserved in
`research/results/T053/retrieval_budget_amendment.json`. No method, default,
encoder, input, cache, cap or sample is changed by that time-only amendment.
`top_T=50` limits the highest directional patch-match values averaged for
each page pair. It does not truncate the document to 50 pages. The full
active-page similarity matrix requires approximately
`O(N_active^2 * patches_per_page^2 * embedding_dimension)` work; optional
`top_p`/`top_j`/`top_s` approximations remain disabled.

All 1091 retrieval rows are complete. `retrieval.jsonl` SHA256 is
`73f471a305ac170dac7a8a52855c6ff2d8e8409dfcbd7b85293e41e93c8f9da5`.
Average selected pages are fixed5 **5.0000**, fixed10 **9.9927**, ViSAR max5
**2.7232**, and ViSAR max10 **3.4170**. All 1091 fixed10/ViSAR10 ordered
lists differ; 1086 differ as sets and five differ only in page order. These
are input/cost diagnostics, not QA improvements.

Actual cumulative GPU-stage session occupancy is **2979.842190749 seconds
(49.664036512 minutes)** across three sessions: two-case smoke 46.528407958
seconds, initial full prefix 2660.432541117 seconds, and authorized
continuation 272.881241673 seconds. The initial process stopped after 1044
complete cases at its case-boundary time check; cumulative occupancy then
was 2706.960949 seconds, 6.960949 beyond the original 2700 estimate and
within the already-authorized 10800-second window. Original `status=error`
and traceback are retained as a time-budget stop, not an algorithm failure.
The old PID was confirmed absent before continuation.

The original freeze was preserved byte for byte as
`retrieval_freeze_initial45m.json`; the active and separately archived
continuation freeze differ from it only in `max_gpu_seconds:2700→10800`.
All scientific source hashes remain identical. The 1044-line completed
prefix and hashes of 1043 existing query tensors were sealed before
continuation; final audit verifies those bytes unchanged. Only the remaining
47 identities were selected. All sessions append to the same main ledger.

Actual new query encodings total **1090**. There are **1093** case-selection
executions, including the two retrieval smoke cases selected again in the
full run; their query vectors are reused. Peak allocated PyTorch memory is
**7898622976 bytes (7.3562 GiB)** and peak reserved memory is
**8197767168 bytes (7.6348 GiB)**. All encoder PIDs (757570, 758931, 795188)
exited and disappeared from `nvidia-smi`; no other processes were signaled.
These occupancies include loading and bookkeeping and are not GPU active
kernel time or complete project cost.

The read-only CPU replay passed for all 1091 rows/intermediate tensors,
1090 query tensor files, both time-only freeze versions, and all 135
original PDF/page-cache hashes. It verifies exact preserved output/query
prefixes, source/input hashes, ranking score order, physical page bounds,
cap-after-k-star behavior, matrix/patch-weight integrity and cumulative cost.
This is mechanical replay, not an independent QA evaluator or human source
review.

```bash
CUDA_VISIBLE_DEVICES='' /home/yzx/doct/artifacts/envs/docmemo/bin/python research/results/T053/retrieval_audit.py
```

Final small artifacts are indexed in `research/results/T053/retrieval_manifest.json`.
The retrieval component made **0 QA and 0 judge calls**; the parent workflow
owns subsequent answering/evaluation. All prior experiments, the standing
evaluator, original PDF/page caches and QA baseline assets remain unchanged.
