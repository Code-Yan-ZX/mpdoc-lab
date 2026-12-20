# T105 paper claims and evidence map

2026-12-20. Research record, not a polished manuscript. Each claim points to a committed
result file and the command in `T105_report.md`.

## Claim 1 — The sensitivity law

**Claim.** Under perfect binding, the probability that an answer changes when each artifact
is missing independently at rate `r` is `1-(1-r)^k`, where `k` is the operation's
single-deletion influence cardinality. Support-local operations (lookup, difference, ratio,
compare) have `k=1–2` and are the most robust to value loss; sum/mean/count have `k≈n` and
are the least; order statistics have `k<1` (duplicates) and lie between.

Evidence: `research/results/T105/e1_summary.json`, 5,397 instances / 984 documents / 12
operations / 5 rates. Observed vs predicted at r=.2: lookup .198/.200, diff .356/.360, max
.164/.159, top-2 .301/.296, sum .942/.942, count .960/.959. Command:
`python -m src.t105.e1_sensitivity --min-values 8`.

Why it matters: it falsifies the natural interpretation of T104's operation hierarchy.
Row-cell operations have the *smallest* value-support, so value sensitivity cannot explain
why they are the hardest; binding must.

## Claim 2 — A content-free certificate is operation-specific

**Claim.** The probability that missing evidence would change the answer is predictable from
observed evidence for order statistics, but not for mass-dependent operations. A
risk-controlled certificate raises coverage over the sound support certificate by 7–45
points for max/argmax/top-2 at δ=.2, and by ~0 for sum/mean/count. An operation-blind
certificate cannot hold the risk target.

Evidence: `e1_certificate.json`. At δ=.2: max coverage .262→.710 (risk .073), argmax
.267→.594 (.075), top-2 .258→.563 (.086); sum .265→.270 (.016). Op-blind at δ=.5: coverage
.662 at risk .222; op-aware .576 at risk .082. Command:
`python -m src.t105.e1_certificate`.

## Claim 3 — The row-cell failure is binding, not value

**Claim.** With values complete, hiding row labels collapses lookup/diff/ratio/compare
binding uniqueness to .007–.020, while leaving max/top2/sum/mean/count unchanged. With a
unique header and unique row labels, binding is unique for every operation (1.000). Row-cell
operations need three bindings; order statistics need one.

Evidence: `e2_summary.json`, 33,773 cases / 1,407 tables. Full-evidence answer-set sizes:
diff 22.8, ratio 39.1; with row labels hidden: 506.7, 1004.8. Command:
`python -m src.t105.e2_binding --limit 4000 --max-tables 1500`.

## Claim 4 — Acquisition value is identifiable in regimes

**Claim.**
- Support-local: a content-free influence score reaches the oracle for acquisition
  (lookup .10, diff .19, ratio .20, compare .19 cost-fraction; random .24/.43/.43/.42).
- Order statistics: a within-table rank prior reduces cost from .20–.35 to .18–.29 against
  an oracle of .08–.15; unconditional acquisition costs 1.0. The pivotal block is partially
  identifiable (AUC .649 for a missing maximum).
- Aggregates: every missing cell matters; no ordering reduces the closure cost (.99–1.00).
- Regime-aware policy: macro cost .493 vs best single policy .508 (influence) and oracle
  .440.

Evidence: `e4_summary.json`, 1,201 instances × 2 seeds; `e7_block_predictability.json`,
3,000 instances. Commands: `python -m src.t105.e4_acquisition --max-instances 1200
--seeds 2`; `python -m src.t105.e7_block_predictability --max-instances 3000`.

## Claim 5 — Binding competition explains the harm of unconditional acquisition

**Claim.** Adding a duplicate binding artifact (same header or same row label) makes a
previously unique correct answer non-unique in 80–100% of cases, while adding a uniquely
named artifact (value-only control) never does. Gold is always retained; the harm is
ambiguity, not deletion. This is the mechanism behind T104's 16 fixes / 15 breaks.

Evidence: `e9_harm_summary.json`, 27,840 cases / 1,407 tables. Dup header harm: lookup 1.00,
diff .92, ratio .94, max 1.00, top-2 .80, sum 1.00; unique header 0.00 everywhere. Dup row:
lookup/diff/ratio 1.00, compare .28; unique row 0.00. Command:
`python -m src.t105.e9_harm --limit 4000 --max-tables 1400`.

## Claim 6 — Calibrated intervals replace abstention

**Claim.** Split-conformal intervals conditioned on operation and missingness achieve ~90%
coverage for all numeric operations. Pooled by operation: overall .901 (n=138,932),
max .901, sum .894 under strict signs (sum .856 with the original one-sided rule). Coverage
is rate-dependent (.63 sum / .77 max at r=.5). A two-dimensional Mondrian calibration on the
observed missing count × missing fraction raises r=.5 coverage to .88–.95 for every
operation and overall coverage to .909–.979; the cost is wider max/mean intervals (.184 →
.354 for max), while sum/count intervals narrow. Point exactness is .344; intervals turn the
remaining answers into calibrated uncertainty.

Evidence: `e5_interval.json`, `e5_interval_strict.json`, `e5b_rate_calibration.json`.
Commands: `python -m src.t105.e5_interval`; `python -m src.t105.e5_interval --strict-sign`;
`python -m src.t105.e5b_rate_calibration`.

## Claim 7 — A binding policy decides what to acquire and when to stop

**Claim.** On 1,407 natural tables, a header-first / labels-only-if-informative policy
matches the oracle's success and near-oracle cost for every operation: 96–98% label
acquisition for row-cell, 0% for order statistics/aggregates, saving ~27 binding units per
case versus "both always" with no accuracy change.

Evidence: `e6_summary.json`, 33,773 cases. Command:
`python -m src.t105.e6_binding_policy --limit 4000 --max-tables 1500`.

**Capstone.** With header and labels hidden and 50% of values observed, value-only
acquisition succeeds on 1.6%; AIRA matches binding-first success (lookup .398 vs .404,
compare .463 vs .466) at 5–25% lower cost (30.4 vs 31.7; 25.6 vs 34.1); buying all values
raises success to .433/.558 at 3–4x cost. Evidence: `e20_capstone_summary.json`. Command:
`python -m src.t105.e20_capstone --max-tables 600 --seeds 2`.

## Claim 8 — Natural evidence (inherited from T104)

**Claim.** The framework has large natural advantages where the support is verifiable:
financial ratios 24/25 (96%) vs 7–13% for the reader; PubTables order statistics 23/30
(76.7%) vs 3.6%; column sums with closure 4/4 answered at 100% precision (10% coverage).
Row-cell: the parsed 7/46 (POTATR) is a **benchmark-version artifact**. The PubTables-QA
annotations and released page images share one pagination; the PMC OA PDFs used by T104
share another. On the released QA images, a schema-guided Qwen2.5-VL-3B extracts the two
named values and the operation is computed: **18/46 full page (39.1%, CI [25.5,53.2])** and
20/46 with the gold table crop; full page beats the parsed 7/46 by +23.9 points (14/3,
p=.013) and exceeds the 15/46 gold-cell annotation ceiling. The gold-cell ceiling was
annotation coverage, not a task limit. Evidence: `e21_analysis.json`,
`e21_vlm_fullpage.json`, `e21_vlm_crop.json`.

**Learned necessary evidence.** A content-free predictor over question + table labels
separates support from other cells with AUC .9988 (synthetic held-out) and .8868 (natural E33
support/control cells). It ranks/verifies evidence; it does not replace the reader (E27).
Evidence: `e34_necessary_cells.json`.

**Two-view certificate.** Running the reader on the full pages and the table crop, the two
answers agree on 17/46; among agreeing answers precision is 76.5% [53.3,94.4] versus 39.1%
for always answering. At 50% coverage precision is 65.2%. Evidence: `e22_two_view.json`.

**Multi-view consensus.** Three views (3B full, 3B crop, 8B crop) reach 39.1/43.5/47.8%
individually; a 2-of-3 majority answers 23/46 (50% coverage) at 82.6% precision, and
unanimous 3-of-3 answers 12/46 at 83.3%. A learned certificate over agreement features
predicts correctness with leave-one-document-out AUC .8705 and reaches 84.6% at 28%
coverage. Adding a higher-resolution 8B view (900 px) gives the best single reader (25/46,
54.3%); 3-of-4 agreement answers 19/46 at 89.5% precision and 2-of-4 answers 36/46 at 72.2%.
Evidence: `e24_consensus.json`, `e28_learned_certificate.json`,
`e31_consensus4.json`. Natural counterfactual deletion: masking the support cells changes
the answer 20/20 and destroys accuracy, while control masking changes 8/20 and leaves 70%
accuracy; two-view agreement abstains more under support deletion (75% vs 55%) but agrees
wrongly in 5/20, so it is a heuristic, not a sound certificate. Evidence: `e33_8b.json`,
`e33_3b.json`. A sequential policy (two 3B views, then 8B-900 on disagreement, then
8B-700 if still split) matches the all-four plurality (78.3% coverage, 72.2% precision) with
3.09 instead of 4 views. Evidence: `e32_sequential.json`. T104's 13/46 (28.3%) learned
transfer is value accuracy through the parsed grid, not selection accuracy: on the 20
questions with a clean gold operation the learned model selects all roles exactly in 13/20
(65%) and tolerantly in 15/20 (75%), and with the gold cell interface it reaches the 15/46
gold-cell ceiling. The earlier interface diagnosis (E8c/E8d) was on the mismatched PMC PDFs; the fix is the
benchmark's own page images (E21), not more role training.

Paired comparisons with document-clustered intervals: order statistics +.786 [.556, .941]
(22/0, p<1e-4), financial ratios +.867 [.600, 1.000] (13/0, p=.00024), row-cell +.353
[-.071, .667] (7/1, p=.070). Evidence: `natural_paired.json`, `research/results/T104/*`,
`T104_paper_claims.md`. T105 E8 (46 natural
row-cell questions, POTATR re-parse) is a pilot; it is not a headline until the parse and
binding policy are validated.

## Threats to validity

- Controlled deletion is uniform at the cell level; natural missingness is page/part-level
  and parser-corrupted. E1–E9 isolate mechanisms, not end-to-end accuracy.
- The executor is perfect; no reader error. The financial and PubTables natural results use
  real readers/parsers, so they carry the end-to-end evidence.
- E2/E6 use exact/alias matching, not an LLM binder. The natural binding result may be
  optimistic or pessimistic depending on the binder; E8 is the pilot.
- E5 sum coverage is .856 vs the .90 target; do not claim calibrated sums until fixed.
- E7 AUC .649 is partial identifiability on synthetic deletion, not a guarantee on natural
  order-statistic questions.
- The template/operation compiler for arbitrary natural questions is still hand-designed
  for financial ratios and table operations; free-form compilation is 8/21 in T104.

## Paper sketch

**Title.** What Would Change the Answer? Influence-Identifiable Evidence Acquisition for
Long-Document Reasoning.

**Contributions.**
1. The answer-support / certificate-support distinction and the sensitivity law
   `1-(1-r)^k`.
2. The influence-identifiability regimes: support-local, order-statistic, mass-dependent,
   support-uncertain, with a content-free certificate frontier.
3. AIRA, a regime-aware acquisition and answering policy that outputs exact answers,
   risk-controlled answers, calibrated intervals or abstentions, and a binding-preserving
   merge.
4. Mechanism evidence that row-cell failures are binding failures and that unconditional
   acquisition harms through binding competition.
5. Natural evidence on financial statements and PubTables-QA, plus the boundary on general
   semantic missingness.

**What is still missing for submission.**
- E8 natural end-to-end row-cell result (or a stronger natural binding pilot).
- Scale the order-statistic and sum results to all matching PubTables-QA questions with
  document-clustered intervals.
- A learned operation/obligation compiler (T104's open problem).
- Fix the sum interval undercoverage.
- A direct end-to-end AIRA run on a natural benchmark, not only controlled simulations.