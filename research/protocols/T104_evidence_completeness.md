# T104 protocol — Typed evidence obligations and active evidence recovery

Status: pre-registered 2026-12-18, before any new model call for this phase.
Directive: `research/USER_DIRECTIVES.md` entry 2026-12-18 (long-term Goal).
Predecessors preserved: T091–T103 (cross-page table identifiability/coverage) and
`research/paper/draft.md`. This protocol does **not** revise their claims.

## Scientific question

In a partially observable long document, how can a reader know that a decisive piece of
evidence has not been seen, infer what kind of evidence is missing and where it is, and
acquire it with the fewest additional reads?

Prior result (T091–T103): observed candidate ambiguity is largely resolvable; residual
failures are coverage gaps, and model self-certificates are unsound (confident wrong
answers when the needed evidence was never read). The new phase generalises that finding
from cross-page tables to natural long-document QA.

## Positioning (literature scan 2026-12-18)

Saturated and not claimed as novel: "when to retrieve" triggers (Self-RAG, FLARE,
Adaptive-RAG, DRAGIN, SeaKR), scalar context-sufficiency / abstention (Sufficient Context
2411.06037, RINSE 2609.37469, AbstentionBench), page-image retrieval (ColPali, VisRAG,
M3DocRAG, MoLoRAG), structure-as-index (LAD-RAG, MLDocRAG, G²-Reader), counterfactual
perturbation as *evaluation* (RINSE, EVICT), cross-page table continuation *parsing*
(PubTables-v2 2512.10888).

Open gap this task targets: nobody builds the loop
**delete a structural unit → detect that the evidence set is incomplete → predict the
missing unit's type/location → read it (or abstain)** for multi-page visually rich
documents. Closest: RBA 2609.37491 (removes support → abstain; text, no localization),
RINSE (training-free scalar gate), evidence-graph boundary cut 2610.24030 (explicitly does
not infer real-world missingness), TCR-Bench 2607.17742 (answerability distinct from
relevance, diagnostic only).

## Hypotheses (competing, falsifiable)

- **H1 (typed obligation).** Under partial observation, errors are predicted by unmet
  *question-typed* obligations (lookup slot; comparison operands; count/enumerate set
  closure; derive operands), over and above retrieval score and answer confidence.
  Prediction: obligation coverage separates correct from incorrect better than retrieval
  score; acquisition targeted at unmet obligations beats relevance expansion at equal
  page budget, and the gain concentrates in count/enumerate/multi-slot questions.
- **H2 (structural localization).** Unmet obligations are localisable from document
  structure alone (continuation markers, section scope boundaries, table header/body
  relations, cross-references). Prediction: a structure-only locator retrieves withheld
  gold pages above chance and adds to H1.
- **H3 (complementary relevance).** The coverage gap is mostly a modality/lexical
  mismatch; multi-view retrieval (text BM25 + visual ColPali + question-side rewrites)
  closes it, and typing/structure adds nothing once multi-view relevance is controlled.
  Prediction: type-agnostic query rewriting matches the typed planner on coverage.
- **H4 (training).** If prompted models cannot detect/localise missing evidence, a
  deletion-trained objective (counterfactually remove an evidence unit from a complete
  document; predict sufficiency, type, and location) learns the signal and transfers.
  Prediction: fine-tuned held-out-document localisation beats prompted baselines.

H1–H3 can co-exist; the experiments are designed to attribute gains, not to confirm H1.

## Phase 0 — frozen-data diagnostic (done 2026-12-18; no new model calls)

Data: V1 MMLongBench-Doc `samples.json` (1091), V2 annotations
(`question_types.json`: lookup 487, count 234, derive 122, enumerate 122, compare 89,
verify 17; `evidence_sources`: Table/Chart/Figure/text), frozen T008 ColPali top-20
rankings, frozen T008 gpt-6-luna judged base answers, PyMuPDF page text.

Findings (details in `research/results/T104/diagnostic.json` and the report):
- ColPali coverage (all gold pages in top-k) 33.7% @1, 55.2% @3, 62.6% @5, 75.3% @10.
- Accuracy when covered @3 = 54.9% (n=466) vs 14.0% when uncovered (n=371).
- Per task type: count cov@3 40.2%, acc 22.7%; enumerate 54.2%/38.3%; lookup 63.8%/51.2%;
  derive 69.0%/15.5%; compare 68.8%/35.9%. Derive/compare fail even with coverage
  (reasoning-limited) and are not the acquisition target.
- Complementarity: BM25 over page text adds coverage; visual∪text cov@3 62.8% vs visual
  55.7%, @10 83.4% vs 76.0%. Generic multi-view relevance is therefore a required
  baseline for H3.
- Gold evidence is spatially compact: count median span 2 pages (69% ≤5), enumerate
  median 1 (82% ≤5), although the document median is ~34–52 pages. The bottleneck is
  locating the compact evidence region, not exhaustive reading.
- Naive structural cues are weak on natural docs (adjacency +1.3 pp coverage @5;
  explicit page references 0.5%; caption cross-reference 10%). H2 must therefore be
  tested with a stronger structure extractor, not the naive cues.
- Annotation noise: 3 questions have page 0, 6 exceed document length; 837 answerable
  questions remain after filtering. These are recorded, not silently dropped.

## Phase 1 — minimal discriminating experiment (pre-registered)

Sample: 240 answerable questions stratified by task type {lookup 80, count 70,
enumerate 40, compare 25, derive 25}, sampled deterministically (seed 20261218) from the
837 valid questions, with doc-level separation between development (first 60%) and
confirmatory (last 40%) pools. All prompts, queries and page sets are frozen before any
accuracy is computed.

Arms (identical reader, identical page order, identical answer prompt):
- A0 raw question → BM25 top-k over page text.
- A1 raw question → ColPali top-k (frozen T008 ranking; for pages beyond rank 20 use
  the remaining pages in document order as an explicit tail).
- A2 hybrid union of A0+A1, interleaved by reciprocal-rank fusion.
- B generic LLM query rewrite (3 queries: "what evidence is needed", "which terms would
  the page contain", "what would the answer look like") → BM25, union.
- C typed obligation planner (task type + slots + closure criterion) → BM25, union.
- C+ C plus structure locator: for count/enumerate, scope-anchor search (section
  headings, repeated category label, list boundaries); for compare/derive, each operand
  searched separately; for lookup, entity+attribute anchors.
- D oracle gold pages (upper bound).

Primary metric: gold-page coverage@k (k=3,5) and strict answer exact-match on Int/List
(normalised), evaluated by one frozen reader (Qwen3.5-9B for text pages, later
Qwen3-VL-8B for image pages). Secondary: confidence-free premature-answer rate,
pages read, per-type breakdown. Judge-gated accuracy is not used in Phase 1 because the
standing gpt-6-luna credential is not present on this host after migration; any
judge-based number must be produced later with the standing judge and labelled.

Discriminating predictions:
- H1: C > B on coverage and accuracy for count/enumerate, not for derive.
- H3: B ≈ C on coverage; then typing is not the lever and the method must rest on
  closure verification / acquisition, not query wording.
- H2: C+ > C only on count/enumerate where scope anchors exist.

Gate to Phase 2 (end-to-end acquisition with a VLM reader): C (or C+) must beat the best
of {A2,B} by ≥3 pp coverage at k=5 or by ≥2 pp strict exact-match on the development
pool, with the confirmatory pool showing the same sign. Otherwise stop and report a
negative result with the mechanism analysis; do not scale.

## Phase 2 — closure-verified acquisition loop

For set-type questions (count/enumerate), replace "answer a number" with explicit set
construction: extract member + provenance, verify membership predicate and scope
boundaries, read until closure or budget, count programmatically. For operand-type
questions, extract operands with units/periods and compute programmatically; reacquire a
missing operand instead of guessing. Compare at equal page budget against A2, B, C, and
a full-scope reading baseline. This phase is conditional on the Phase 1 gate.

## Phase 3 — deletion-trained predictor (conditional)

If prompted detection/localisation fails (Phase 1 prediction error high), train a small
VLM (Qwen2.5-VL-3B LoRA) on deletion triplets built from complete documents: observed
subset S, withheld unit u*, targets = sufficiency bit, missing type, page/region
distribution. Split by document. Evaluate localisation and sufficiency on held-out docs,
then plug into Phase 2 acquisition. Transfer target: PubTables-v2 cross-page tables →
MMLongBench-Doc. Only start if the prompted ceiling is demonstrably low.

## Controls / integrity

- Same reader, same prompt, same page resolution and ordering across arms.
- Page sets and prompts frozen before outcomes; per-sample jsonl with a hash of inputs.
- No use of gold pages to construct any non-D arm; D is labelled oracle.
- No self/subagent judging for any reported number.
- All numbers reproducible from committed commands and per-sample outputs.
- Compute: GPU0/GPU1 as needed; smoke first; resumable per-sample outputs.

## Deviations

Recorded in the report as they occur.