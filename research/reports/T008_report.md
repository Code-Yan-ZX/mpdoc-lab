# T008 Report — Reproduce MoLoRAG on our SimpleDoc+ config, full MMLongBench-Doc (user-directed 2026-10-12)

- Status: RUNNING
- Commit of code used: <sha>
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

(filled after runs)

| metric | value | n | source file | command |
|---|---|---|---|---|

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

(none yet)

## OWN ANALYSIS

(filled after results)

## QUESTIONS

(none)
