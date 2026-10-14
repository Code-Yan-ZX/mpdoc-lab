# T012 — SLEUTH same-config reproduction + same-candidates control (user-directed 2026-10-14)

- Type: user-directed (verbatim in `USER_DIRECTIVES.md` 2026-10-14)
- Paper: **SLEUTH** — "Resolving Evidence Sparsity: Agentic Context Engineering for
  Long-Document Understanding", arXiv 2511.22850 (Fudan; CVPR 2026 poster). Retriever +
  4 collaborative agents, coarse-to-fine evidence extraction/consolidation.
- Judge: **gpt-6-luna**. Backbone Qwen3.5-9B (vLLM), 1091 MMLongBench questions, same
  page-image pipeline as SimpleDoc+ (dpi 150) — "同口径".

## DESIGN

| arm | retriever | agents | question answered |
|---|---|---|---|
| S0 | SLEUTH's own retrieval | full SLEUTH (4 agents) | end-to-end SLEUTH number |
| S1 | **SimpleDoc+ candidates** (same `top_pages_k30_full.json`, capped 9) | full SLEUTH (4 agents) | gain from evidence extraction + input organization alone |
| ref | SimpleDoc+ (A0) | — | 63.43 (existing, gpt-6-luna) |

- S0 − S1 ⇒ retrieval contribution; S1 − ref ⇒ agent/evidence-organization contribution.
- Before implementing: read the paper's method + prompts in full; if official code exists,
  clone it (record commit); otherwise reimplement per paper and log as deviation.
- Same judge command as T009; smoke 5 questions per arm first.

## RULES

- Implementation under `src/sleuth/`; all patches marked `T012 PATCH`.
- Resumable per-sample; S0 and S1 must not share any retrieval state.
- Report: `research/reports/T012_report.md`; raw outputs >50 MB → `$ARTIFACT_ROOT`.
