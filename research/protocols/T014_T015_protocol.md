# T014 and T015 evidence control experiments

User-directed on 2026-10-16. The user requested experiments following the preceding
analysis and proposed innovations, and supplied the gpt-6-luna judge credential/endpoint.
Credentials live outside this repository. No changes to existing predictions or judge prompts.

## Questions

1. Does the historical T006 gain survive the current judge, and how much changes when
   final-answer consolidation is removed from the same recorded trajectory?
2. With a common reader, candidate pool, page budget and output format, does explicit
   question-operator coverage improve decisions beyond generic sufficiency and claim coverage?
3. Does any gain survive controls for extra model calls and final-answer consolidation,
   without simply trading answerable accuracy for more refusal?

## T014 historical reevaluation

- Population: all 604 original T006 pilot rows (244 NA and 360 answerable multi-evidence).
- Reuse existing T006 final predictions; preserve complete benchmark sample identities.
- Judge: `gpt-6-luna`, base URL `https://llm-api.net/v1`; unchanged
  `evaluation/evaluate_responses.py` prompt/function, include NA.
- Smoke: nine uncached correct/empty/wrong-answer judge probes before real evaluation.
- Compare with the exact same pilot rows from T002-R2's existing gpt-6-luna evaluation.
- Reconstruct a consolidation-off prediction only where consolidation was actually invoked;
  retain the same last QA trajectory and other postprocessing. Reuse judgments for identical
  predictions rather than spending duplicate API calls.
- Limitation: this historical comparison does not isolate the controller from reader sampling,
  retrieval selection or repeated calls; the historical reader's page ordering is preserved.

## T015 common implementation

- Backbone: existing local Qwen3.5-9B; ColQwen cached top-30 candidates and existing page summaries.
- Canonical sample identity includes GT evidence pages for bookkeeping only. Inference receives
  question, document, candidate summaries, observed pages and its own outputs; never GT labels.
- Sort page IDs before both image construction and prompt formatting; record the correspondence.
- Initially read top-5 candidates; at most 9 distinct pages, at most 3 QA rounds.
- Common legacy QA prompt/sampling, with thinking disabled for well-formed, bounded answers.
  This differs from the historical thinking-enabled reader and is shared by every new arm.
- All text control calls use the same model and token ceiling. Store raw responses, parsing
  status, page selections, decision reasons and actual usage for every call.
- Controllers: generic sufficiency; claim coverage inspired by HALT (not its official trained
  verifier); question-operator coverage, including uncertainty about unobserved candidates.
- Exhausting a page/call budget means unverified, never proof of document-level absence.

## Arms

| policy | consolidation off | consolidation on |
|---|---|---|
| fixed ranking / fixed maximum rounds | F0 | F1 |
| operator coverage / adaptive continuation | O0 | O1 |

Add G1 (generic sufficiency) and C1 (claim coverage), both using the same final consolidation
as F1/O1. F0/F1 and O0/O1 share their respective generated trajectories; only the final
consolidation step changes. The fixed arm performs a matched text control call each round
but follows the original candidate ranking and maximum-round schedule. It therefore controls
for repeated QA and control-call capacity, while adaptive policies may save actual calls.
Report actual token/latency budgets; page-budget equality is not claimed to be equal FLOPs.

## Population and gates

- Smoke: 6 fixed, stratified samples covering NA, single-evidence and multi-evidence questions;
  inspect real payload/page mappings, controller validity, output tags and usage.
- Initial paired diagnostic: 240 questions, chosen deterministically before new predictions,
  stratified by NA / answerable single-or-no-evidence / answerable multi-evidence. Save exact
  sample IDs and selection rule. This is a diagnostic pilot, not a held-out publication test.
- If smoke reveals a broken intervention, repair it before the pilot; never interpret no-ops
  as negative method results.
- If O1 beats both F1 and G1 by at least 2 percentage points on the pilot with no more than
  a 2-point loss on answerable questions, extend the same frozen configurations to all 1091
  questions. Otherwise report the diagnostic and isolate failure modes before larger runs.
- No training or threshold fitting on MMLongBench evaluation labels. A trained controller or
  paper-level generalization claim requires a later separate training corpus and held-out test.

## Analysis and deliverables

- Correct iff `score == 1` and no pipeline error; retain errors in denominators.
- Full identities, paired bootstrap over aligned sample differences, exact McNemar tests.
- Report overall and answerable/NA accuracy, false refusals, unsupported answering on NA,
  response rate, risk/coverage where a real confidence score is available, pages, calls,
  tokens, parser failures and intervention execution rates.
- Preserve per-sample outputs and executable commands in `research/results/T014/`,
  `research/results/T015/`; report facts separately from interpretation and deviations.
- Start one GPU for smoke; increase parallel resources only if needed and available. Stop
  only servers launched for this study after inference finishes; never terminate other jobs.
