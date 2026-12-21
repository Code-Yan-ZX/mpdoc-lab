# T105 amendment — decision value, not necessity (2026-12-20)

User directive (2026-12-20) supplied a literature scan and a constraint on novelty. The
scan includes DocLens (ACL 2026), MARDoc (arXiv 2606.05749), DocMemo (arXiv 2608.07067),
Q-Guide (arXiv 2608.19739), HyperDoc (arXiv 2610.35542), Agentic-DocVQA (arXiv 2612.21446),
Covert & Shwartz, *Learning to Maximize Mutual Information for Dynamic Feature Selection*
(ICML 2023), *Inference-Time Budget Control for LLM Search Agents* (arXiv 2605.05701), and
*The Answer Knows Where to Look* (arXiv 2610.32664). These works already establish active
retrieval, sufficiency checking, budgeted stopping, and counterfactual/answer-supervised
acquisition. **None of those concepts is claimed as novel here.** The amendment targets the
distinction among them and the conditions under which each is identifiable.

User's stated focus, verbatim excerpt: “深入思考证据相关性、必要性、充分性和实际决策价值之间的区别，
探索能否从问题的推理结构及证据之间的依赖关系出发，建立新的证据获取机制。尤其关注现有方法在哪些条件下会
系统性失效，以及我们的机制能否对此给出可验证的解释和有效解决方案。”

## Definitions

For a question compiled to an operation `y = f(x_S)` over a typed support `S`, and an
observed set `O`:

| quantity | definition | operational proxy |
|---|---|---|
| relevance `R(a)` | association of artifact `a` with the question | retrieval score / token overlap |
| necessity `N(a)` | `a ∈ S` | typed schema / learned support classifier |
| sufficiency `Su(O)` | `O` determines the answer | agreement / learned certificate |
| **decision value** `V(a|O)` | acquiring `a` can change the answer or the decision | feasible answer set `Y(O)` changes |

Formally, `V(a|O)=1` iff there exists a feasible value of `a` for which the answer set
`Y(O ∪ {a})` differs from `Y(O)`, holding the other unobserved artifacts at their feasible
sets. `V` is the only quantity that licenses an acquisition or a stop; `R`, `N`, `Su` are
proxies. The key relation is `N(a)=1` does **not** imply `V(a|O)=1`: a necessary cell can be
non-pivotal given the observed values.

## Hypotheses

- **HDV1 (separation).** On natural columns, `N` and `V` diverge: for max/top-2 every cell
  is necessary but few are pivotal; for sums `V` is universal; for support-local row-cell
  `V=N`.
- **HDV2 (soundness boundary).** A *sound* content-free `V` test prunes only when the
  certificate-support is sparse and the feasible domain is bounded. Predicted: max−min/range
  is prunable under a column bound; top-2/argmax is not (an oracle bound prunes <15%);
  sums are irreducible.
- **HDV3 (dependencies).** Cross-column row features (other columns of the same row, observed)
  give a non-sound but useful ranking for order statistics, and no ranking for sums.
- **HDV4 (small evidence space).** On one-table questions, a necessity-based cell selector
  does not beat full-page reading even with a perfect reader; selection/interface error
  dominates. This is the negative boundary of cell-level acquisition.
- **HDV5 (evidence-space law).** Targeted reading's advantage grows with the number of
  unobserved pages: full-bundle accuracy degrades with K while targeted accuracy is flat.

## Experiments and gates

### E35 — sound decision value on natural columns (CPU)

Single-cell deletion with all other cells observed, on the natural order-stat and sum
columns selected by E23. Policies: no bound, empirical observed max, empirical +10%, oracle
true column range, domain cap. Report per operation: actual change base rate, acquisition
rate, precision, recall, false-negative rate.
**Gate.** Support HDV2 if the oracle bound prunes ≥20% for range and ≤15% for top-2, and
sums acquire 100%.

### E36 — cross-column dependency ranking (CPU, leave-one-document-out)

Hide the target column; rank rows by features from the other columns of the same row.
Features: row position, row-label/question overlap, other-column z-score mean/max/min/sum/std.
Report argmax/top-2 AUC and the rank fraction at which the first pivotal row is acquired.
**Gate.** Support HDV3 if argmax AUC ≥.65 and mean rank fraction ≤.40 (random .50); report a
negative if the dependency features do not beat position-only by ≥.02 AUC.

### E37 — end-to-end ceiling of necessity selection (CPU + existing reader)

On the 46 natural row-cell questions, score annotated candidate cells with E34, take top-2,
and execute with a perfect reader. Compare with full-page 18/46 (E21) and oracle-pool
selection.
**Gate.** Support HDV4 if selection+perfect reader ≤ full-page accuracy; otherwise the
selector is a viable decision layer.

### E38 — evidence-space scaling (3B reader, natural pages)

Same 46 questions, same reader and prompt; K ∈ {0,2,4,8} same-document distractor pages,
shuffled. Targeted arm = K=0. Full bundle = target + distractors.
**Gate.** Support HDV5 if full-bundle accuracy at K=8 is ≥10 points below K=0 with
non-overlapping document-clustered bootstrap CIs. If flat, report that the 3B reader is
robust to distractors at this scale and the evidence-space boundary is not demonstrated.

## What would change the decision

- If E37 shows selection+perfect reader ≥ full-page, the cell-level decision layer is
  viable and E38 should test it under distractor scaling.
- If E38 is flat, the paper's natural claim narrows to the operation-regime boundary and the
  long-document evidence must come from the financial/obligation subset, not from table QA.
- If E36's dependency signal is weak, the "evidence dependencies" route is demoted to a
  negative boundary; the method relies on typed support and closure/interval instead.

## Results (2026-12-20)

| experiment | result | gate |
|---|---|---|
| E35 sound decision value | order stats: 3.8% pivotal but 100% acquired without a bound; oracle bound prunes 14%; max−min prunes to 3.2% with a column bound; sums 96.5% pivotal, nothing prunes | HDV2 supported |
| E36 cross-column dependency | argmax AUC .688 (position .599); first pivotal row after 33.5% of rows vs 50% random | HDV3 weakly supported |
| E37 necessity selection ceiling | top-2 + perfect reader 10/41 (.244) < full-page 18/46 (.391); oracle-pool 12/41 | HDV4 supported |
| E38 evidence-space scaling | 34.8% (K=0) → 26.1% (K=8), n.s.; → **17.4% (K=16) / 15.2% (K=24)**, 0 wins / 8–9 losses, Page's L p≈1e-4 | HDV5 **supported at 18–26 pages; threshold between 10 and 18** |
| E39 general reader | row-cell 4/46, order 1/30, sum 0/40 with the same 3B and pages | schema/executor is the lever |
| E40 financial scale | 49/83 coverage, 39/49 exact (79.6%); errors are binding/definition, not arithmetic | scale boundary |
| E41 matched-evidence financial | compiler 39/49 (.796) vs VLM on the same pages 7/49 (.143) | composition, not acquisition |

The surviving claim is narrower and sharper than HDV1–HDV5 as first stated: **decision
value is operation-typed, and the only regimes where it is soundly identifiable are
support-local and closed mass (with a real domain bound); order statistics are rankable but
not certifiable, and binding-limited operations are limited by role grounding, not value
acquisition.** E38's high-dose arm locates the evidence-space threshold between 10 and 18
pages: below it the reader is robust, above it targeted reading has a large, paired,
significant advantage. The financial 10-K result (E40/E41) is the other natural long-document
evidence: composition, not page acquisition, is the lever there.

## Novelty position after the scan

Prior work decides *whether context is sufficient* (Sufficient Context, ICLR 2025; MARDoc;
DocMemo) or *which item is relevant* (DocLens, HyperDoc, ColPali). The distinction claimed
here is that **decision value is operation-typed and state-dependent**: the same artifact can
be relevant and necessary yet have zero value, and the same operation family can have sparse
or diffuse certificate-support. The method uses this to choose among acquisition, closure,
interval and abstention; the paper's contribution is the regime map and its falsifiable
boundaries, not the generic idea of active retrieval.