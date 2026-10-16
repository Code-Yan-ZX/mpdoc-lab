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
  Label each image with its physical PDF page index; printed page numbers are not source IDs.
  The initial 6-question smoke revealed this citation ambiguity and was retained as smoke_v1;
  per-image labels and budget-aware invalid-citation handling were repaired before the pilot.
- Initially read top-5 candidates; grow by 2 pages per round to 7 and 9, exactly 3 QA rounds
  for matched-budget trajectory collection. Record the first controller answer/abstain
  decision but finish the trajectory. Adaptive endpoints use only that decision's prefix;
  later observations never enter its answer or consolidation. This measures decision
  quality under matched collection budgets, not actual online early-stopping speedups.
- Common legacy QA prompt/sampling, with thinking disabled for well-formed, bounded answers.
  This differs from the historical thinking-enabled reader and is shared by every new arm.
  Append a common output contract: the external controller handles retrieval; the reader
  returns a complete answer or not-answerable block, not a query_update tool request.
  Model schema/format errors remain measured failures; they are not removed from denominators.
- All text control calls use the same model and token ceiling. Store raw responses, parsing
  status, page selections, decision reasons and actual usage for every call.
- Identical reader requests share one cached observation across policies. The second smoke
  showed that an SDK seed alone did not make batched GPU outputs identical; the common
  QA cache removes this avoidable paired noise. Cache hits retain nominal standalone usage
  and separately flag physical requests. Controller responses remain independently generated.
  The same smoke also exposed an 8-fact parser cap; removing it preserves valid 9-fact lists.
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
consolidation step changes. The fixed arm performs a matched generic control call each round
but follows the original candidate ranking and maximum-round schedule. All policies execute
3 logical QA + 3 control calls; consolidation-on adds exactly one common text call (7 vs 6).
Identical QA cache hits reduce physical work shared by the experiment, without providing
extra observations to any policy. Off/on outputs also share trajectory collection.
Use the final round for fixed, the first valid terminal prefix for adaptive policies, and
the final prefix if no valid early terminal decision exists. Abstention is explicitly
uncertainty, not a claim that the entire document was exhaustively searched. Save last-round
QA endpoints separately to diagnose selection versus stopping without additional inference.
Report actual token/latency budgets and prefix costs; do not claim actual online savings.

## Population and gates

- Smoke: 6 fixed, stratified samples covering NA, single-evidence and multi-evidence questions;
  inspect real payload/page mappings, controller validity, output tags and usage.
- Initial paired diagnostic: 240 questions, chosen deterministically before new predictions,
  stratified by NA / answerable single-or-no-evidence / answerable multi-evidence. Save exact
  sample IDs and selection rule. This is a diagnostic pilot, not a held-out publication test.
- If smoke reveals a broken intervention, repair it before the pilot; never interpret no-ops
  as negative method results.
- Pre-pilot amendment, 2026-10-16: the completed 6-question smoke passed the page/image,
  input isolation, shared-reader and selected-prefix checks, but the original audit stopped
  on stochastic output-error rates (one event among six endpoints already exceeds 5%).
  No new accuracy labels were inspected. Preserve that audit/configuration under
  `research/results/T015/preflight_failure_20261016/`. Separate structural failures from
  model-quality flags: structural failures still stop the study; malformed/truncated
  responses and rejected unvisited-page citations remain in the cohort and are judged.
  Report all original rate thresholds (5% schema/truncation/parse, 10% raw unvisited-support
  events); on the 240-question pilot they additionally gate expansion, never sample removal
  or suppression of accuracy evaluation. The six-question smoke establishes mechanics,
  not a reliable population error rate. Reader, controller, parser and budgets are unchanged.
  A terminated study server can be relaunched only through an explicit recovery option after
  verifying process termination, an unused port and no live generation workers; a live
  loading server is never restarted because of a timeout. Archive the old source freeze and
  freeze the amended orchestration before the first pilot prediction.
- If O1 beats both F1 and G1 by at least 2 percentage points on the pilot with no more than
  a 2-point loss on answerable questions, extend the same frozen configurations to all 1091
  questions. Otherwise report the diagnostic and isolate failure modes before larger runs.
- No training or threshold fitting on MMLongBench evaluation labels. A trained controller or
  paper-level generalization claim requires a later separate training corpus and held-out test.

## Runtime capacity amendment, 2026-10-16 (before new accuracy evaluation)

The 32768-token serving ceiling rejected QA inputs for `mmlb-0099` and `mmlb-0102`
in all four policies (8 recorded failures, input lengths 35674–39963). This is a
serving-capacity failure, not an answer-quality observation. The study-owned workers,
driver and server were stopped after verifying their identities. Original outputs,
errors, process records and the old source freeze are losslessly archived under
`research/results/T015/context_recovery/attempt32768/`; no new-arm accuracy was inspected.

Use a uniform **65536-token** serving ceiling, within the model's native context, after
the CPU-only candidate-page/token preflight saved in `context_recovery/context_preflight.json`.
Keep checkpoint, tokenizer, image processing, PDF pages, prompts, sampling, seed and output
budgets unchanged; do not remove long-input questions or reduce their image resolution.
The new freeze records the full serving command and context ceiling. Preserve every completed
valid trajectory byte-for-byte (fixed/operator/generic/claims: 17/18/18/18), including
model-quality failures; regenerate the capacity-failed or unwritten trajectories and retain
the full 240-question cohort. The archive manifest identifies predictions generated before
recovery; other completed trajectories use the recovered service. Identical QA observations
continue to use the common cache. Serving/batching changes can introduce numerical variation,
so this is resumable paired observation control, not whole-run bitwise determinism.

Report the aborted service epoch separately. Successful-trajectory nominal/physical usage
does not include every abandoned in-flight call; any unrecoverable work is unknown, not zero,
and must not be presented as a measured total execution saving. The quality and performance
expansion gates are unchanged.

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
