# T013 — Within-page region ablation: mask irrelevant regions / crop-zoom (user-directed 2026-10-14)

- Type: user-directed (verbatim in `USER_DIRECTIVES.md` 2026-10-14)
- Judge: **gpt-6-luna**. Backbone Qwen3.5-9B. Runs AFTER T011 (reuses its oracle-page
  infrastructure and distractor conclusions).
- Question answered: on evidence pages, is the residual error from **in-page interference**
  (irrelevant regions distract) or from **illegibility** (small/too-dense content)? Decides
  whether to invest in an automatic region-localization judge/component.

## DESIGN

Population: single-evidence-page questions first (cleanest), then extend if budget allows.
Layout source: **MinerU parse from T009** (`$ARTIFACT_ROOT/DocLens`, per-page blocks) —
zero new OCR cost. Region relevance per question via Qwen3.5-9B text scoring of MinerU
block contents against the question (T=0), no extra model.

| arm | evidence page(s) presented as |
|---|---|
| P0 | full page image (baseline, = T011 arm E restricted to this population) |
| P1 | irrelevant regions masked (grey-out blocks scored irrelevant; ≥1 relevant block kept) |
| P2 | crop-zoom: bounding box of relevant blocks, cropped and upscaled to original pixel size |

- Same QA prompt / greedy decode as T011. Paired deltas P1−P0 (interference removal),
  P2−P0 (legibility fix), P1−P2 (which dominates).
- Secondary: effect by page text density (chars/page from MinerU) — interference should
  concentrate on dense pages.

## RULES

- Smoke 10 questions before full run; per-sample resumable jsonl; masks/crops saved as
  small contact-sheet PNGs for a sanity sample (≤50 images, committed).
- Decision rule to report: if P1/P2 gains < ~1 pp and n.s., recommend NOT building the
  region-localization component; if either > ~2 pp significant, recommend it and say which.
