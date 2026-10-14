# T011 — Oracle evidence pages vs +random vs +confusable distractors (user-directed 2026-10-14)

- Type: user-directed (verbatim in `USER_DIRECTIVES.md` 2026-10-14)
- Judge: **gpt-6-luna**. Backbone: Qwen3.5-9B (vLLM), single QA call per question per arm.
- Question answered: **"多几页到底会不会明显伤害回答"** — and is the damage from generic
  context dilution or from confusion with look-alike pages.

## DESIGN

Population: all 1091 questions of `data/MMLongBench/samples.json`. Page budget fixed at **9**
(SimpleDoc+ cap) in every arm. Distractors never include evidence pages.

| arm | pages given |
|---|---|
| E | GT `evidence_pages` only (first 9 if >9; NA questions get 0 pages) |
| E+R | E + random non-evidence pages of the same doc, filling to 9 (seed 42; NA → 9 random) |
| E+C | E + "confusable" fill: highest-ranked ColQwen pages from `top_pages_k30_full.json` that are NOT evidence (NA → top-9 retrieved = all distractors) |

- Reader: legacy QA prompt (`prompts/doc_qa_prompt.txt`), pages in page-number order,
  dpi-150 renders cached once per (doc,page). **Greedy decode T=0** (diagnostic, removes
  sampling noise; deviation from the T=0.6 system setting — recorded).
- 3 × 1091 QA calls ≈ cheap; run all three arms through the same vLLM.

## METRICS

- Per arm: overall / answerable / NA accuracy (gpt-6-luna, `--add_notanswerable`).
- Paired E+R − E and E+C − E: delta, bootstrap 95% CI, McNemar; split by
  answerable-vs-NA. Hypotheses: E+C hurts more than E+R; NA accuracy drops with more
  distractor pages (hallucination pressure).
- Secondary: accuracy vs number of evidence pages (1,2,3+).

## RULES

- Smoke = 10 questions × 3 arms before full run. Resumable per-sample jsonl.
- Distractor sampling saved (per-question page lists) for full reproducibility.
