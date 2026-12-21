# T105 synthesis — decision value, not necessity (2026-12-20)

This memo consolidates the decision-value block (E35–E45) and states what is established,
what is boundary, and what the next experiments should attack. Detailed commands and
per-instance outputs are in `T105_report.md`; the claim map is `T105_paper_claims.md`; the
pre-registered amendment is `protocols/T105_decision_value_amendment.md`.

## The question, restated

Can a system know, before reading an unobserved artifact, whether revealing it could change
the answer, and use that to decide what to read and when to stop? The literature already
contains active retrieval, sufficiency checking, budgeted stopping, and answer-supervised
acquisition (DocLens, MARDoc, DocMemo, Q-Guide, HyperDoc, Agentic-DocVQA, AFA, budget-control
agents, The Answer Knows Where to Look). None of those concepts is the contribution. The
contribution is the object being estimated and its identifiability.

## The answer

Four quantities must be separated:

| quantity | definition | what it licenses |
|---|---|---|
| relevance `R` | association with the question | a retrieval ranking |
| necessity `N` | membership in the typed support | an upper bound on what can matter |
| sufficiency `Su` | the observed set determines the answer | a (learned or sound) stop |
| **decision value** `V` | revealing `a` can change `Y(O)` | an acquisition or a stop |

`N=1` does not imply `V=1`. On 27 natural order-statistic columns, **100% of cells are
necessary but only 3.8% are pivotal**; a sound content-free test flags 100%, and even an
oracle column bound keeps 86% (99–100% for top-2). Sums are 96.5% pivotal and cannot be
pruned. `max−min` is the exception: a column bound prunes to its 3.2% extreme set. This is
**Proposition 6** in the paper: for top-k and unbounded sums, the sound predicate is constant
on the unobserved set, so no content-free rule can prune. The impossibility is a property of
the operation and the domain, not of the estimator.

The practical object is therefore one of:
- exact `V` for support-local operations (the question names the support);
- a **predictive** ranking for order statistics (cross-column argmax AUC .688; tie-aware
  reads .335 vs .422 random, but 50%-budget accuracy ties random .68); or
- a risk-controlled certificate / conformal interval when `V` is not identifiable
  (E1b/E5/E5b).

## Natural evidence

**Table families (E39/E42).** The same 3B reader with a general answer prompt scores 4/46
row-cell, 1/30 order, 0/40 sum. A question-text router (96.6% over 116 numeric questions)
applies the regime arm—schema reader for row-cell, MinerU column + exact operation for
order/sums—and scores **49/116 (42.2%)** versus **5/116 (4.3%)**, document-clustered paired
delta +37.9 pp [26.1, 49.0], 45 wins / 1 loss. The policy uses 0.40 3B calls + 0.60 parses
per question versus 1.0 3B call.

**Financial 10-K (E40/E41/E43/E44).** On all 83 questions, the obligation compiler answers
49 (59.0%): **24/25 (96.0%) on the pre-registered T104 questions and 15/24 (62.5%) on the 24
new ones**. On the same 49 answered questions and exactly the compiler's statement pages, the
3B image VLM answers 7/49 (14.3%), the 8B image VLM 10/49 (20.4%), the 3B native-text VLM
8/49 (16.3%), and the VLM asked to list the column itself answers 0/10 order and 0/10 sum.
The gap is neither model scale nor modality. The **same 9B backbone DocLens uses**, as a
text reader on the same pages, answers 11/25 (44.0%); the **full official DocLens phase-2**
with a 3B reader answers 0/25; the 8B DocLens-style proxy answers 3/25. The full end-to-end
DocLens navigation attempt reached only 1/25 at 396 s/doc with page_recall 0 and was stopped;
the 9B full run is blocked by the local vLLM/GLIBC environment. The +65-point gap is composition
(typed obligation + question-aware grounding + programmatic execution), not acquisition or
modality. The ten compiler misses are role-definition binding (Costco debt definitions,
Netflix advertising vs Marketing, rounding/average conventions).

**Evidence space (E38).** Random same-document distractors: accuracy 34.8 (K=0) → 28.3 →
26.1 → 26.1 (K=8) → 17.4 (K=16) → 15.2% (K=24). The low doses are not individually
significant; at 18–26 pages the clustered CI excludes zero, paired outcomes are 0 wins /
8–9 losses, and Page's L p≈1e-4. Hard distractors drawn from the document's table pages are
mixed: worse at K=8 (.174 vs .261) but better at K=16 (.217 vs .174; 2/0). The threshold is
about **unrelated** context, not page count alone.

**Selection ceiling (E37).** The E34 content-free support predictor, given a perfect reader,
answers 10/41 row-cell questions, below full-page 18/46; the oracle selection inside the same
annotation pool answers 12/41. Per-cell AUC does not imply a decision.

## What is established

1. The sensitivity law `1-(1-r)^k` (5,397 columns, 12 operations, within ~1 point).
2. The operation-typed decision-value separation and the no-free-pruning impossibility.
3. The regime map: support-local (exact), order (rankable, not certifiable), mass
   (irreducible), binding-limited (role grounding), support-uncertain (abstain).
4. The natural regime policy: +37.9 pp over the same reader, at lower 3B cost; the numeric
   routing layer is learnable (96.6%, document-disjoint, E46), as is closed-list template
   selection (92%, E54). Formula generation is not: a closed-vocabulary 8B compiler is 2/25
   (8.0%), below free-form 8/21; the hand library's grounding is the lever.
5. The matched-evidence composition result: +52 pp over the same 9B backbone, +96 pp over
   the full official DocLens phase-2 (3B), and +65 pp over 3B image readers on identical
   pages; the VLM cannot list the column itself (0/10 order, 0/10 sum).
6. The composition result: AIRA-H 135/185 (73.0%) vs 115/185 (62.2%) on the mixed set, and
   185/301 (61.5%) vs 120/301 (39.9%) on the three-family, two-dataset union.
6. The evidence-space threshold between 10 and 18 unrelated pages.
7. Negative boundaries: cell-level necessity selection loses to full-page reading; the full
   11-class operation router is weak (the in-scope numeric router is learnable, E46); general
   semantic missingness remains retrieval-limited.
8. Semantic page-level influence is measurable when the base reader is stable. On 20 random
   MMLongBench questions the 3B/8B base is 8/20 and 7/20 and most "changes" occur on
   base-wrong answers (E47). On a combined **58-question cross-task sample** (28 lookup + 30
   count/enumerate/compare/derive; 8B base 19/58), gold-page removal changes a
   **base-correct** answer **23/31** times (74.2%), while non-gold addition changes **3/19**
   (15.8%; Fisher p=.0001). By task: derive 20/20, count 16/22, compare 6/10, enumerate
   9/11. Gold pages are decision-relevant across task types, non-gold pages mostly inert;
   the semantic boundary is reader capability.

## What is not established / next

- **A learned compiler.** The constrained layers are learnable: a softmax router on hashed
  n-grams matches the keyword rules at 96.6% (E46), and a closed-list template selector
  matches the hand matcher at 92% (E54). Formula generation is not: a closed-vocabulary 8B
  compiler given the page's own line items answers 2/25 (8.0%), below free-form 8/21 (T104).
  The practical compiler is the hand library + learned selection; unconstrained formula
  invention remains open.
- **Semantic decision value.** For general MMLongBench questions the operation is not a typed
  numeric program; `V` is not computable. E47/E48 are a reader-capability pilot; a larger
  strong-reader lookup sample (30–40 questions, judged base answers) is the next test to turn
  the 2/5 vs 0/8 signal into a significant result.
- **Hard-distractor mechanism.** The mixed K=8/16 result suggests related pages carry useful
  context. A controlled experiment that separates “related and useful” from “related and
  distracting” would refine the threshold.
- **A same-8B/9B matched-evidence financial run.** T104's 8B gold-page baseline is 2/21, but a
  same-page 8B text/image run would remove the model-scale caveat.
- **Full-family scale.** Row-cell 46/49, order 30/30, sum 40/85. The sum family is the least
  covered; the simple-sum gold ceiling is 17/29, the deployable parser 10/29.
- **Interval calibration at high missingness.** E5b fixes coverage (.88–.95 per rate bin) at
  the cost of wider intervals; the paper should keep the boundary explicit.

## The competitive baseline (E50)

On exactly the 160 MMLongBench-Doc dev questions used by T049's adapted DocLens (Qwen3.5-9B,
standing gpt-6-luna), DocLens answers **112/160 (70.0%)**. Our general ColPali-top-2/top-4
policy with a 3B reader answers **50/152 (32.9%)**; the agreement gate covers 63.2% at 45.8%
precision; paired 4 wins / 66 losses, −38.7 pp [−50.0,−31.6]. DocLens is much stronger on
general semantic QA. The decision-value layer is **not a general-QA replacement**; it is a
typed layer that wins where the operation and obligation are verifiable (financial 10-K:
24/25 vs 7–13%; tables: 18/46, 21/30, 10/40). On semantic questions the right action is to
defer to DocLens or abstain. This scopes the paper honestly and is the comparison the goal
required.

## One-line story

Relevance and necessity are cheap proxies; decision value is the quantity that licenses a
read or a stop. It is exactly identifiable only for support-local and bounded-extremum
operations; for top-k and sums no sound content-free rule can prune, so the correct output is
a predictive rank, a risk certificate, or an interval. The natural gains come from compiling
the question into a typed obligation and executing it, not from reading more pages; page
targeting matters only when the unrelated context is large.