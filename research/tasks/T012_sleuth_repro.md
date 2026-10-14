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
| B | ColQwen top-5 (same pool as SLEUTH's ColPali role) | none — pages fed directly | Base inference (paper's baseline), decomposes SLEUTH gain |
| S0 | ColQwen top-5 | full SLEUTH (4 agents) | end-to-end SLEUTH number |
| S1 | **SimpleDoc+ actual pages** (`full_R2_results.json` `relevant_pages`, the exact pages A0's QA saw, cap 9) | full SLEUTH (4 agents) | SLEUTH agents on the system's own candidate set |

- B − S0 with the same top-5 candidates ⇒ contribution of evidence extraction + input
  organization; S0 vs S1 ⇒ sensitivity to candidate quality; S1 − 63.43 (SimpleDoc+ A0)
  ⇒ what SLEUTH's organization adds over our QA input organization on identical pages.
- Paper config: Top-5, T=0.1, prompts verbatim from Appendix F (extracted to
  `src/t012/prompts/`). Retention rule (paper is implicit): drop a page only if
  Page-Screening says Irrelevant; "none" (pure-text) pages are kept iff Clue Discovery
  reports relevant evidence — recorded as interpretation in the report.
- Judge: gpt-6-luna, `--add_notanswerable`; "No answers found!" → "Not answerable".
- Before implementing: read the paper's method + prompts in full (done — paper HTML +
  Appendix F extracted at `$ARTIFACT_ROOT/sleuth/`; no official code released).
- Same judge command as T009; smoke 5 questions per arm first.

## RULES

- Implementation under `src/sleuth/`; all patches marked `T012 PATCH`.
- Resumable per-sample; S0 and S1 must not share any retrieval state.
- Report: `research/reports/T012_report.md`; raw outputs >50 MB → `$ARTIFACT_ROOT`.
