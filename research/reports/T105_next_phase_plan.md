# T105 next-phase plan — from mechanism to a natural method result

2026-12-20. Hand-off for the next long-horizon block. The mechanism is established; the
missing piece for a CCF-A submission is an end-to-end natural gain from the new decision
layer (AIRA), plus scale and a learned compiler.

## Where we are

Established with controlled evidence:

- **Sensitivity law** `P(change)=1-(1-r)^k`: 5,397 columns, 12 operations, 5 rates.
- **Certificate frontier**: operation-aware risk raises order-statistic coverage .26→.71 at
  δ=.2; aggregates get no gain; operation-blind calibration fails.
- **Binding vs value**: row-cell failures are binding failures, not value fragility; with
  unique vocabulary binding is unique for every operation.
- **Acquisition**: support-local reaches the oracle; order statistics partially identifiable
  (AUC .649; learned model rank percentile .296 vs .334 for max); aggregates irreducible.
- **Harm**: duplicate binding evidence makes a unique answer ambiguous in 80–100%; unique
  evidence never does.
- **Intervals**: 90.1% coverage overall (90.6% strict); coverage is rate-dependent.
- **Natural**: financial 24/25 (T104), order stats 23/30 (T104), sums 4/40 at 100%
  precision; binding policy on 1,407 natural tables matches the oracle subset; verified
  financial re-acquisition is coverage-limited (5–10/50); natural row-cell pilot 7/46
  (matches baseline, no gain).

## What is missing for submission

1. **A natural end-to-end AIRA gain.** E6 is binding-only; E8 is a negative pilot whose
   bottleneck is parsed row-label extraction; T104 is the OCTA instantiation, not AIRA.
2. **Scale and clustered statistics.** Natural samples are 25/30/46/40 questions. The full
   PubTables-QA set is 2,086, but only a few hundred are numeric operations. Report
   document-clustered CIs and the exact denominator.
3. **A learned operation/role compiler.** The operation library is hand-designed; free-form
   compilation is 8/21 in T104. This is the path from a framework to a general method.
4. **Interval calibration under high missingness.** Coverage drops to .63 (sum) / .77 (max)
   at r=.5; condition on the missing count/rate.
5. **A direct harm experiment on natural acquisition** (not only synthetic distractors).

## Project A — natural row-cell binding: label column and orientation

**Why.** E8's parse gives noisy labels because the row-label column is assumed to be the
leftmost. Natural tables may put labels in a middle column or transpose entities into
columns. T104 found orientation resolution worth only +1 question, but that test used the
gold grid and the same left-column assumption for label extraction.

**Data.** The 46 cached POTATR grids in `research/results/T105/rowcell_grids/` plus the
PubTables-QA questions and gold answers. No new parsing.

**Experiment.** For each question:
1. For every column of the parsed grid, build a candidate row-label sequence.
2. Score each label column by coverage of the question's named row strings; score each
   candidate orientation (entities in rows vs columns) by whether the named attributes are
   headers vs row labels.
3. Enumerate bindings under the top label-column/orientation candidates; compute the answer
   set and the certificate.
4. If ambiguous, acquire the question-named anchor (the label column or header row) and
   recompute.
5. Report top-1 and gold-in-set accuracy under: left-column (baseline), best label column,
   best orientation, and acquisition.

**Gate.** Beat the T104 7/46 baseline by ≥3 questions with no increase in wrong answers, or
show that the remaining failures are value/parser errors rather than binding. If the label
column is not identifiable from the question, report the boundary and stop tuning.

## Project B — AIRA capstone: binding and value in one policy

**Why.** E4 (value), E6 (binding) and E5 (interval) are separate. AIRA's claim is that one
influence calculus chooses among them.

**Data.** Controlled column instances and 1,400 natural tables.

**Experiment.** Start with header + row labels hidden and 40% of values observed. Actions:
header (cost 1), labels (cost rows), value block (cost B), interval output. Policy: AIRA's
influence-per-cost; baselines: value-only, binding-only, both-always, random, oracle.
Metrics: cost to a certified answer, success, interval width, harm.

**Gate.** AIRA matches the better of binding-only/value-only in every regime and beats both
on the mixed set by ≥5% at matched cost, with no harm. Otherwise report which regime loses
and why.

## Project C — scale and clustered statistics

**Why.** Small natural panels are the main threat to the claims.

**Data.** Full PubTables-QA v3 (2,086 questions, 362 documents); T104's committed parses
where available. Optionally LongDocURL and the MMLongBench table subset (212 questions).

**Experiment.** Enumerate all questions in each operation family (order statistics, row-cell,
sums, filtered); run the T104/AIRA pipelines; report per-family accuracy with
document-clustered bootstrap CIs and the exact denominator. Do not re-select the sample by
difficulty.

**Gate.** The direction and approximate size of the natural advantage must survive the full
family; if not, narrow the claim to the controlled mechanism.

## Project D — learned operation and role compiler

**Why.** The operation library is the main non-learned component. T104's synthetic 3B LoRA
reached 89.2% in-distribution but 28.3% natural transfer; the gap is annotation/format
convention.

**Data.** T090 clean structures, PubTables-1M grids, T104 synthetic row/role questions, and
the natural PubTables annotations.

**Experiment.** Train a constrained compiler (operation + closed-vocabulary roles) on
synthetic + natural data with execution feedback. Evaluate selection accuracy, executed
accuracy, and calibration on held-out documents; compare with the prompted plan and the
hand library.

**Gate.** Learned compiler must beat the prompted plan by ≥5 questions on natural row-cell or
≥10 points on operation selection, without lowering numeric precision; otherwise keep the
constrained prompted compiler and report the negative.

## Project E — rate-conditional interval calibration

**Why.** E5 coverage is .63 (sum) / .77 (max) at r=.5.

**Experiment.** Mondrian conformal by missing count and rate, or conformalized quantile
regression with missingness features; fit on document-disjoint data; evaluate coverage per
rate bin at α=.1.

**Gate.** Coverage ≥.88 in every rate bin for max/sum/mean without doubling the mean width;
otherwise report the rate-dependent boundary.

## Project F — paper completion

1. Integrate T104 and T105 into one manuscript; lead with the sensitivity law and
   identifiability regimes, not the obligation library.
2. Use the claim-evidence map (`T105_paper_claims.md`) as the backbone; every number points
   to a committed file and command.
3. Report the negative boundaries explicitly: E8 natural row-cell, E11 financial
   re-acquisition, E13 algebraic constraints, T104 semantic missingness.
4. Reproducibility appendix: corpus manifest, per-instance outputs, judge policy for any
   judged number, and the deterministic scoring rule for numerics.

## What not to do

- Do not tune prompts, matchers or label heuristics on the same 46 row-cell questions; the
  remaining errors are structural or data-limited.
- Do not swap parsers again (MinerU/POTATR/Ovis) without a cost-quality gate; T104 closed
  that route.
- Do not report controlled deletion results as natural QA accuracy.
- Do not build the method around total/percentage constraints that appear in 0.2–2% of
  general columns.
- Do not claim calibrated sums at high missingness until Project E passes.

## Immediate next action

Run Project A on the cached 46 grids. If it yields ≥10/46, integrate it into E8 and the
paper's natural section; if not, freeze the natural row-cell claim at the T104 7/46 boundary
and move to Project B/E.