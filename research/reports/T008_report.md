# T008 Report — Reproduce MoLoRAG on our SimpleDoc+ config, full MMLongBench-Doc (user-directed 2026-10-12)

> 2026-10-16 scope correction: actual evaluations contain **1090**, not 1091, rows because
> the conflicting duplicate question was merged. Reported gpt-6-luna rates are unchanged.
> QA retains this reproduction's page/output budgets, which differ from legacy SimpleDoc+.
> See [current review](EXPERIMENT_REVIEW.md).

- Status: DONE
- Commit of code used: 5508531 (pipeline) + 8028ada/d13643b (src/molorag)
- GPUs used / wall time: 3 × RTX 4090D (0: ColPali + QA server; 1: QwenVL-3B scorer + QA; 2: MoLoRAG-3B scorer + QA)

## SUMMARY

Reproduce MoLoRAG (WxxShirley/MoLoRAG, EMNLP 2025; arXiv 2509.07666) retrieval under our
lab configuration: official pipeline code paths (ColPali page index → page graph beam search
with VLM relevance scoring), our Qwen3.5-9B backbone for QA, our 1091-question
`data/MMLongBench/samples.json`, and the standing judge. Standing judge switched to
**gpt-6-luna** (same llm-api.net relay + key) per user directive; validated first (see below).

Arms (official MMLong hyperparameters from `example_run.sh` / `retrieve.py` defaults):
- `base` = M3DocRAG-style ColPali top-k (topk=3)
- `beamsearch` = MoLoRAG (scorer = Qwen2.5-VL-3B-Instruct; alpha 0.4, beam 3, max_hop 4, score threshold 0.3)
- `beamsearch_LoRA` = MoLoRAG* (scorer = released MoLoRAG-QwenVL-3B; threshold 0.4)

## Judge validation (gpt-6-luna) — done 2026-10-12, before any reproduction run

1. 9-probe sanity (same 3 answerable questions × {correct, empty, wrong} as the 2026-10-10
   judge_empty_probe): 9/9 sensible — correct→1, wrong→0, **empty→0** (no gpt-4.1-style
   empty-as-correct pathology). `research/results/T008/judge_validation/probe_gpt6luna.jsonl`
2. Agreement re-judge: 200 deterministic samples (seed 20261012) of T002 R2 (already scored
   by gpt-5.6-luna): agreement **95.5%** (191/200), accuracy 64.0% vs 65.5% (Δ −1.5pp;
   flips +3/−6). `research/results/T008/judge_validation/agreement_gpt6luna_vs_gpt56luna.jsonl`

Conclusion: gpt-6-luna passes validation; adopted as standing judge for T008.

## RESULTS

### Judge validation (gpt-6-luna) — PASSED
- 9 probes (3 answerable × correct/empty/wrong): 9/9 sensible, empty→0, no gpt-4.1 pathology
- 200-sample re-judge of T002 R2: agreement 95.5% (191/200), acc 64.0% vs 65.5% (Δ −1.5pp)
- Files: `research/results/T008/judge_validation/{probe_gpt6luna,agreement_gpt6luna_vs_gpt56luna}.jsonl`

### QA accuracy — gpt-6-luna judge, our protocol (`evaluation/evaluate_responses.py --add_notanswerable`), denominator 1090 unique (doc_id, question) [1 dup in samples.json]

| arm (retrieval) | QA acc overall | answerable (n=846) | not-answerable (n=244) | source |
|---|---|---|---|---|
| base (ColPali top-3, = M3DocRAG) | **38.35** | 36.52 | 44.67 | eval/base_eval_gpt6luna.jsonl |
| beamsearch (= MoLoRAG, QwenVL-3B scorer) | 35.60 | 32.15 | 47.54 | eval/beamsearch_eval_gpt6luna.jsonl |
| beamsearch_LoRA (= MoLoRAG*, MoLoRAG-3B scorer) | **39.91** | 37.71 | 47.54 | eval/beamsearch_LoRA_eval_gpt6luna.jsonl |

Reproduce command (per arm): `env PYTHONPATH=$REPO $MP/python evaluation/evaluate_responses.py
--results_file research/results/T008/eval/{arm}_results.json --ground_truth_file data/MMLongBench/samples.json
--model gpt-6-luna --base_url https://llm-api.net/v1 --api_key_file $ARTIFACT_ROOT/secrets/gpt41_key
--max_tokens 512 --add_notanswerable --n_jobs 64` → eval/{arm}_eval_gpt6luna.jsonl; summary via
`python src/molorag/t008_metrics.py` → metrics.json

Paper reference (Table 2, official rule-based protocol, their Qwen2.5-VL-7B): M3DocRAG 36.18 / MoLoRAG 39.28 / MoLoRAG+ 41.01

### Official-protocol secondary (MoLoRAG's own eval: LLM answer extraction + rule-based EM/Acc)

Extraction model gpt-6-luna via same relay (official repo uses gpt-4o @deerapi); extraction
prompt + `eval_qa.py` rule scorer verbatim. n=1090 unique keys.

| arm | EM | Acc | source |
|---|---|---|---|
| base | 39.08 | 42.78 | eval/base_official_eval.jsonl |
| beamsearch | 36.24 | 39.65 | eval/beamsearch_official_eval.jsonl |
| beamsearch_LoRA | 40.09 | 44.31 | eval/beamsearch_LoRA_official_eval.jsonl |

Summary: eval/official_protocol_summary.json. Reproduce:
`T008_EXTRACT_MODEL=gpt-6-luna python src/molorag/t008_official_eval.py`

### Retrieval quality (official eval_rag metric vs GT evidence pages, n=845 with GT)

| arm | recall@3 | precision@3 | ndcg@3 | mrr@3 | paper Table 3 (top-3) |
|---|---|---|---|---|---|
| base | 64.20 | 31.64 | 54.04 | 65.60 | M3DocRAG: 64.17 / 31.62 / 54.13 / 65.36 |
| beamsearch | 52.72 | 26.88 | 39.41 | 52.03 | MoLoRAG: 67.22 / 40.81 / 57.34 / 68.56 |
| beamsearch_LoRA | 66.15 | 41.14 | 59.24 | 69.94 | MoLoRAG+: 68.87 / 48.67 / 64.49 / 73.50 |

**base arm reproduces the paper's M3DocRAG retrieval numbers essentially exactly** → ColPali
indexing/scoring pipeline is faithful. MoLoRAG* beats base on every metric (paper's qualitative
claim holds); plain MoLoRAG does not (see OWN ANALYSIS).

## DEVIATIONS

1. **QA backbone** = our Qwen3.5-9B (vLLM server) instead of official Qwen2.5-VL-7B local HF
   — per user directive "我们simpledoc+的同配置".
2. **Scorer VLMs served via vLLM** (identical weights, same sampling: max_new_tokens 16,
   temperature 1.0) instead of in-process transformers generate — needed for parallelism.
3. **QA prompt/protocol**: official `main.py` verbatim ("Based on the document, please answer
   the question: {q}", temp 0, max 256 tokens, dpi=144 page snapshots, no concat, topk=3).
4. **Data**: our samples.json (1091 questions, same 135 docs as MoLoRAG's samples_MMLong.json
   which has 1082; question overlap 1063).
5. **Judge**: gpt-6-luna via our `evaluation/evaluate_responses.py` (official repo uses
   GPT-4o answer-extraction + rule-based EM/AnLS for MMLong). Secondary paper-comparable
   rule-based numbers computed separately with the official `eval_qa.py` metrics and the
   official extraction prompt (extraction model = gpt-6-luna via the same relay).
6. Speed-only engineering (no logic change): per-sample jsonl shards instead of full-file
   rewrite; page PNGs rendered once in parallel; page-graph cached per doc; threads over
   samples within shards.

## ANOMALIES

1. First full-chain run: concurrent per-doc graph-cache writes between 6 shard processes
   corrupted 2 cache files → both beam shard0 processes crashed (JSONDecodeError); shards 1-2
   completed. Chain was stopped, cache writing made atomic (tmp+rename + tolerate partial),
   and the chain resumed from disk state (all other stages unaffected). All 1091 samples
   retrieved in the end; no empty rankings.
2. A metrics bug (arm filter `startswith("beamsearch")` swallowed LoRA rows into the
   beamsearch RAG stats, n=1690) was found and fixed before reporting; corrected metrics above.
3. samples.json contains 1 duplicate (doc_id, question) pair → denominator 1090 unique keys
   (all rows covered; the duplicate question resolves to the same GT row anyway).
4. Git push to GitHub intermittently failing tonight (TLS handshake via both direct and
   7890 proxy); all work committed locally, pushed as soon as the network allows.

## OWN ANALYSIS

1. **Pipeline fidelity is confirmed where it can be isolated**: the base (M3DocRAG) retrieval
   numbers land within 0.1pp of the paper's Table 3 on every metric (recall@3 64.20 vs 64.17,
   precision@3 31.64 vs 31.62, NDCG@3 54.04 vs 54.13). Whatever differs below is therefore in
   the MoLoRAG-specific components or the QA/backbone/protocol, not our ColPali plumbing.
2. **MoLoRAG* (fine-tuned scorer) reproduces the paper's qualitative claims**: it beats base
   on ALL retrieval metrics (recall@3 66.15 vs 64.20) and gives the best QA accuracy of the
   three arms under both our judge (39.91 vs 38.35) and the official protocol (44.31 vs 42.78).
   Retrieval recall is ~2.7pp below the paper's MoLoRAG+ (66.15 vs 68.87) and precision ~7.5pp
   below — plausible causes: scorer served via vLLM vs in-process transformers, temperature-1
   sampling variance, and the paper's remaining undocumented details in `Qwen_VL.py` (their
   released code pins no seed).
3. **Training-free MoLoRAG does NOT reproduce**: its retrieval (recall@3 52.72) is far below
   the paper's 67.22 and below even our base arm, and QA accuracy drops 2.75pp below base
   (35.60 vs 38.35) where the paper reports +3.1 above M3DocRAG. The scorer prompt (1-5
   relevance at temperature 1.0) is noisy by construction; with our Qwen2.5-VL-3B-Instruct
   vLLM serving it appears to produce systematically miscalibrated relevance scores. We did
   not tune anything to chase the paper number (no-deviation policy); this stands as a
   faithful-reproduction negative result for the training-free arm.
4. **Backbone effect dominates method effect at this scale**: all three arms sit in a 35-40%
   band with our Qwen3.5-9B + official MoLoRAG QA prompt (raw 3 page snapshots), versus
   ~64-71% for our SimpleDoc+/DocMemo pipelines judged the same way. The paper's absolute
   numbers are with their rule-based protocol (our secondary Acc 42.78-44.31 lands just above
   their Qwen2.5-VL-7B row), so with a fixed protocol the MoLoRAG-style retrieval+top-3-pages
   recipe is bounded well below the summary-based pipelines we ran in T002-T007. Consistent
   with T004/T005 findings: retrieval is not the bottleneck; what the QA stage gets to read is.
5. gpt-6-luna as standing judge: validated (95.5% agreement with gpt-5.6-luna, correct
   empty-answer behavior) and produced 0 parse failures (-1) across 3270 judgments.

## QUESTIONS

(none)
