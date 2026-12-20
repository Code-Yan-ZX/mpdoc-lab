# What Would Change the Answer? Influence-Identifiable Evidence Acquisition for Long-Document Reasoning

Anonymous submission. Research manuscript, 2026.

## Abstract

A long-document reader observes only part of a document. When decisive evidence is missing,
systems often answer confidently and wrongly; yet adding more evidence can destroy answers
that were already correct. We ask which unobserved evidence could change the answer, and
whether a system can know that without seeing its content. Two properties of the query
govern the answer. First, the **influence cardinality** `k`—the number of artifacts whose
deletion changes the answer—predicts the answer-change probability as `1-(1-r)^k`; across
5,397 table columns and 12 operations the law holds within about one point. Second,
influence must be **identifiable**: support-local operations name their support and are
acquisition-optimal; order statistics are only partially identifiable; mass-dependent
operations have diffuse influence and require closure or calibrated intervals. The same
distinction explains the natural operation hierarchy: row-cell operations have the smallest
value-support but need three bindings, and on the correct benchmark images a schema-guided
reader recovers 18/46, rising to 23/46 at 82.6% precision under a 2-of-3 view consensus; a
learned certificate over view agreement predicts sufficiency with AUC .87. A parsed pipeline
on a mismatched PDF version recovers 7/46. We introduce AIRA, a
regime-aware policy that acquires the named support, ranks order-statistic blocks, returns
calibrated intervals for aggregates, and merges evidence only into named roles.
Binding-preserving merge is necessary: duplicate headers or row labels make a unique answer
ambiguous in 80–100% of cases, while uniquely named evidence never does. On natural
financial statements and PubTables-QA, the framework answers 24/25 ratio questions (96% vs
7–13%), 23/30 order-statistic questions (76.7% vs 3.6%), and 4/40 column sums at 100%
precision under closure; on gold table structures simple all-value sums reach 17/29, and a
deployable MinerU parser on the released images reaches 10/29, showing that the parsed sum
number was extraction-limited. When missingness is only semantic, no
tested device beats retrieval order; answer-set stability also fails. These boundaries are
reported, not hidden.

## 1. Introduction

Long-document QA is usually framed as retrieval: embed the question, rank pages, read the
top-k. This hides a precondition. An answer is determined only if the evidence that fixes it
has been observed. When the decisive page is absent, the reader is not merely uncertain—it
can produce a self-consistent, high-confidence wrong answer. On 837 answerable
MMLongBench-Doc questions, all annotated evidence pages are in ColPali's top-3 for 55.2% of
questions, and accuracy is 54.9% there versus 14.0% when they are not.

Acquiring more evidence is unreliable. On cross-page tables, applying a header-repair
operator unconditionally fixes 16 documents and breaks 15; applying it only when a structural
certificate fires fixes the same 16 with no losses at ~5% of the read cost. On a natural page
budget, k=2 beats k=3 and k=6. More evidence is not monotone.

We argue that two independent properties decide whether an unobserved artifact can change the
answer. **Sensitivity** is the probability that deleting artifacts changes the answer;
**identifiability** is whether the system can name which unobserved artifact matters.
Support-local queries name their support; order statistics do not; mass-dependent queries
spread influence over the whole scope. The natural operation hierarchy follows from the sum
of a **binding cost** (how many roles must be bound, and how ambiguous the vocabulary is) and
a **certificate cost** (how much evidence must be observed before the answer is determined).

We turn this account into AIRA (Acquisition under Influence-identifiability Regimes), which
compiles a question into an operation over typed artifacts, enumerates consistent bindings,
computes an answer set, and chooses among binding acquisition, support acquisition,
rank-guided block acquisition, closure, and calibrated interval output. It never appends
unbound evidence; acquisition may only extend a named role's candidate set. Adding a
duplicate header or row label makes a previously unique answer ambiguous in 80–100% of
cases, while adding a uniquely named artifact never does.

Contributions: (i) the answer-support / certificate-support distinction, the sensitivity law
`1-(1-r)^k`, and the influence-identifiability regimes; (ii) a content-free certificate
frontier and its soundness limits; (iii) AIRA with binding-preserving merge and calibrated
interval output; (iv) mechanism evidence that row-cell failures are binding failures and that
unconditional acquisition harms through binding competition; (v) natural evidence on
financial statements and PubTables-QA, including two benchmark-version corrections, and
negative boundaries on general semantic missingness, answer-set stability, and algebraic
constraints.

## 2. Related Work

**Adaptive and active retrieval.** Self-RAG (Asai et al., ICLR 2024), FLARE (Jiang et al.,
EMNLP 2023), Adaptive-RAG (Jeong et al., NAACL 2024), DRAGIN, SeaKR, Search-o1 and RL
browsing agents decide when to retrieve from confidence or a learned policy. They do not
name what is absent, and their stopping rule is a scalar or a budget. Active feature
acquisition (AFA; Aronsson et al., IJCAI 2026 survey, arXiv:2502.11067) is the mature ML
analogue, but it assumes features with known semantics and a learned predictive model.
AIRA's features are typed document artifacts; its answer is computed by an operation algebra
that yields exact answers, intervals or abstentions. Unlike AFA, acquisition in a document
can add a competing binding for the same feature, so more evidence can increase the answer
set. The influence score is a value-of-information estimate (Howard, 1966) specialized to a
deterministic operation over document artifacts.

**Context sufficiency and abstention.** Sufficient Context (Joren et al., ICLR 2025)
formalises answer-conditional sufficiency; RINSE (2026) detects an evidence gap before
generation; RBA (2026) removes support and trains abstention; AbstentionBench (NeurIPS 2025)
shows abstention is unsolved. These are scalar gates; none outputs a typed missing artifact,
a location, or an acquisition action. A schema ablation shows the gap is not a scalar
threshold but a missing program: the same reader on the same pages rises from 9.5% to 95.2%
when given the operand labels and computation.

**Structure-aware document systems.** ColPali/ColQwen, VisRAG, M3DocRAG, MoLoRAG, LAD-RAG,
MLDocRAG, G²-Reader, DocSeeker, PARES and DocPilot use visual page embeddings, graphs,
hierarchies or learned navigation. Structure is an index or a localisation aid for present
evidence. We use structure as a diagnostic of absence and as a stopping certificate.

**Calibrated QA.** Conformal QA work (CAS, EMNLP 2026; CURA, MICCAI 2026) calibrates model
confidence or prediction sets. Our intervals are conditioned on the operation and the
missingness; an operation-blind calibration cannot hold the risk target.

**Table QA and cross-page structure.** PubTables-QA (KDD 2026 workshop), PubTables-v2
(arXiv:2512.10888), POTATR (arXiv:2606.09788), OvisOCR3 (arXiv:2610.33066), LingDT-VL-OCR
(arXiv:2603.11044) and ExtractBench (arXiv:2607.29677) address table structure, continuation
and cell grounding. We use them as controlled/natural environments; the contribution is the
acquisition decision, not a new parser.

## 3. Theory

### 3.1 Objects

A question compiles to a deterministic program `y=f(x_S)` over a support `S` of typed
artifacts (cells, headers, row labels, line items, spans). The reader observes `O`; `U=A\O`.
A **binding** `b` maps each role to an artifact from the document's closed vocabulary;
`B(O)` is the set of bindings consistent with observed binding evidence. The **answer set** is
`Y(O)={f(b,x_O,x_U): b∈B(O), x_U∈Ω}`. A **certificate** is a predicate on `O` that holds
only if `Y(O)` is a singleton or the decision is invariant over it.

- **Answer-support** `S(b)`: artifacts `f` reads.
- **Certificate-support** `K(b)`: artifacts whose values could change `f`.
- **Influence cardinality** `k=|K\O|`.
- **Influence identifiability**: whether every member of `K\O` can be named from `O` and the
  query.

### 3.2 The sensitivity law

**Proposition 1.** Let `C⊆A` be the artifacts whose individual deletion changes the answer,
`|C|=k`. If deletions are independent with rate `r` and the answer changes whenever at least
one artifact in `C` is deleted, then `P(change)=1-(1-r)^k`.

*Proof.* The answer is unchanged iff no artifact in `C` is deleted; independent deletion
gives `(1-r)^k`. ∎

The premise holds exactly for support-local operations (the support cells are `C`) and for
mass operations with nonzero values (every cell is in `C`); for order statistics, duplicate
maxima and joint top-k entry make `C` deletion-set-dependent, so the law is a first-order
approximation. Exact enumeration shows: distinct/zero columns obey the law; duplicate maxima
require the multiplicity `c` (`P=1-(1-r)^c`); cancelling values make the law an upper bound.

### 3.3 Soundness limits

**Proposition 2 (aggregate closure).** For sum, mean or count over a scope of `n` artifacts
with an unbounded (or binary) domain, a sound exact certificate requires observing all `n`;
coverage under independent deletion is `(1-r)^n`.

*Proof.* Change an unobserved value by `δ>0` (sum) or set a count cell to 0/1; both
completions are feasible, so `Y(O)` is not a singleton. ∎

**Proposition 3 (order-statistic soundness).** For max/argmax with an unbounded domain, a
sound exact certificate also requires all `n`; with a known upper bound `U`, observing `U`
certifies the maximum.

*Proof.* An unobserved artifact can be set above the observed maximum. ∎

**Corollary.** Sound coverage of aggregates and order statistics under random deletion is
`(1-r)^n`. Useful coverage must come from domain/structural constraints (rare in general
tables: total identity 2.0%, percentage whole 0.2%), from calibrated risk, or from intervals.

### 3.4 Influence-identifiability regimes

| regime | operations | influence identifiable? | action |
|---|---|---|---|
| support-local | lookup, diff, ratio, compare | yes (query names support) | acquire the named cells |
| order-statistic | max, argmax, top-k | partial (AUC .65) | rank blocks; risk/interval |
| mass-dependent | sum, mean, count | diffuse (all cells) | closure or interval |
| support-uncertain | filtered | diffuse + unknown support | closure/interval/abstain |

Binding is a separate axis: a query with `m` roles needs `m` bindings, and the document's
vocabulary may be ambiguous.

### 3.5 Harm

**Proposition 4 (binding competition).** Suppose a unique correct binding has answer `y*` and
an acquisition adds a competing binding with a distinct answer. Then `|Y|≥2` and a uniform
selector errs with probability at least `1/2`; the gold answer is retained. A uniquely named
artifact leaves `B(O)` unchanged.

*Proof.* The competing binding contributes a second feasible answer. ∎

## 4. Method: AIRA

```
AIRA(q, D, O, delta, tol):
  P ← compile(q, D)
  B ← enumerate_bindings(P, O, D)
  Y ← answer_set(P, B, O)
  while budget and not certified(Y):
      a* ← argmax_a influence(a, Y, O) / cost(a)
      if influence(a*) <= 0: break
      O ← merge_preserving_bindings(O, reveal(a*))
      B ← enumerate_bindings(P, O, D); Y ← answer_set(P, B, O)
  return decide(Y, delta, tol)
```

Influence: binding action (`Δ|Y|` from partitioning `B`); support action
(`1[completes support]/cost`); order action (probability the block contains a missing
pivotal value, from within-table rank); mass action (expected missing mass / cost); interval
action (expected width reduction / cost).

Outputs: exact with a support certificate; risk-controlled answer at `δ`; conformal interval
at tolerance `tol`; abstention when binding is not identifiable or no action has positive
influence. The method's novelty over OCTA is that the acquisition decision is derived from
the operation algebra and identifiability, not a hand-written obligation library.

## 5. Experiments

### 5.1 Controlled tables

5,397 numeric columns from 4,977 PubTables-v2 tables in 1,813 documents; 12 operations;
deletion rates .05–.5; five masks.

| operation | k | r=.1 obs/law | r=.2 | r=.5 |
|---|---:|---:|---:|---:|
| lookup | 1.00 | .099/.100 | .198/.200 | .497/.500 |
| diff | 2.00 | .189/.190 | .356/.360 | .753/.750 |
| max | 0.80 | .081/.080 | .164/.159 | .421/.398 |
| top-2 diff | 1.63 | .157/.155 | .301/.296 | .650/.628 |
| sum | 26.7 | .818/.819 | .942/.942 | .988/.988 |
| count | 27.9 | .838/.838 | .960/.959 | 1.000/1.000 |

The law holds within ~1 point. The max/top-2 deviations at high `r` are joint-duplicate
effects.

**Certificates.** A per-operation risk model on observed features, fit on document-disjoint
dev and Platt-calibrated, raises coverage over the sound certificate at δ=.2: max
.262→.710 (risk .073), argmax .267→.594 (.075), top-2 .258→.563 (.086); sum .265→.270
(.016). An operation-blind model at δ=.5 reaches .662 coverage at .222 risk; the
operation-aware model reaches .576 at .082. Operation identity is necessary.

**Binding versus value.** With values complete, hiding row labels collapses
lookup/diff/ratio/compare binding uniqueness to .007–.020 and leaves max/top2/sum/mean/count
unchanged. With unique headers and row labels, binding is unique for every operation (1.000).
Row-cell answer sets grow from 22.8 (diff) / 39.1 (ratio) to 506.7 / 1004.8.

**Acquisition.** A block-reveal simulation: a content-free influence score reaches the oracle
for support-local queries (lookup .10, diff .19, ratio .20, compare .19 cost fraction;
random .24/.43/.43/.42). A within-table rank prior reduces order-statistic cost to .18–.29
against an oracle of .08–.15; unconditional acquisition costs 1.0. Aggregates are
irreducible. The regime-aware policy has macro cost .493 versus .508 for the best single
policy and .440 oracle.

**Capstone.** With header and row labels hidden and 50% of values observed, value-only
acquisition succeeds on 1.6%; AIRA matches binding-first success (lookup .398 vs .404;
compare .463 vs .466) at 5–25% lower cost (30.4 vs 31.7; 25.6 vs 34.1); all values raise
success to .433/.558 at 3–4x cost.

**Harm.** A duplicate header makes a unique answer ambiguous in 92–100% of cases (lookup
1.00, diff .92, ratio .94, max 1.00, top-2 .80, sum 1.00); a duplicate row label does the
same for lookup/diff/ratio (1.00) and compare (.28). Uniquely named controls harm 0.00.

**Intervals.** Split-conformal intervals at α=.1 cover 90.1% of 138,932 numeric answers
overall (90.6% strict). Coverage is rate-dependent; a two-dimensional Mondrian calibration on
the observed missing count × fraction raises r=.5 coverage to .88–.95 for every operation.

**Constraints.** On 6,352 general-table columns, a total row equals the sum of the others in
2.0%, a %-headed column sums to a whole in 0.2%, values are monotone in 12.3%. Algebraic
constraints are domain-specific.

### 5.2 Natural experiments

**Financial statements.** 25 ratio questions across 8 companies. A fully automatic obligation
compiler answers 24/25 (96%) versus 7–13% for an end-to-end reader and 9.5% on gold pages;
giving the reader the operand labels and computation raises it to 95.2%. Paired with the
reader on 15 questions: compiler .933 vs .067, +.867 [.600,1.000], 13/0, p=.00024.

**PubTables order statistics.** Column order statistics 23/30 (76.7%) versus 3.6% for the
paired reader; paired +.786 [.556,.941], 22/0, p<1e-4. On the gold table structures the same
family is 24/30; a deployable MinerU2.5 parser on the released QA images gives 21/30, three
below the ceiling, with column identity/format as the residual error.

**PubTables row-cell and a benchmark-version correction.** The PubTables-QA annotations and
released page images share one pagination; the PMC OA PDFs used in earlier work share
another. On the released images, a schema-guided Qwen2.5-VL-3B extracts the two named values
and the operation is executed programmatically: 18/46 full page (39.1%, CI [25.5,53.2]),
20/46 with the gold table crop, 22/46 with an 8B crop view. Full page beats the parsed 7/46
by +23.9 points (14/3, p=.013) and exceeds the 15/46 gold-cell annotation ceiling.

A **two-view certificate** (full page vs table crop) answers 17/46 at 76.5% precision
([53.3,94.4]) versus 39.1% for always answering. A **2-of-3 multi-view consensus** (3B full,
3B crop, 8B crop) answers 23/46 (50% coverage) at 82.6% precision; unanimous 3-of-3 answers
12/46 at 83.3%. A fourth, higher-resolution view (8B crop at 900 px) is the best single reader (25/46,
54.3%); a 3-of-4 majority answers 19/46 at 89.5% precision, and 2-of-4 answers 36/46 at
72.2%. A content-free learned predictor ranks necessary cells from the question and table labels
(AUC .9988 synthetic, .8868 natural support/control cells), complementing the sufficiency
certificate. A counterfactual deletion test confirms the mechanism: masking the two support cells
changes the answer in 20/20 cases and destroys accuracy, while masking neighboring control
cells changes 8/20 and leaves 70% accuracy; two-view agreement abstains more under support
deletion but can agree on a wrong answer, so it is a heuristic rather than a sound
certificate. A sequential policy (two 3B views, then 8B-900 on disagreement, then 8B-700 if still split)
matches the all-four plurality (78.3% coverage, 72.2% precision) with 3.09 instead of 4 views.
A **learned sufficiency certificate** over the same agreement features
(agreeing-view count, pairwise distances, spread, image count) predicts correctness with
leave-one-document-out **AUC .8705** and reaches 84.6% precision at 28% coverage, matching
the hard rule at 50% with a finer frontier. The consensus rule is a natural, content-free
stopping criterion.

**PubTables sums.** On the gold table structures, simple all-value sums are 17/29 (58.6%,
precision 1.0 on the answered set); subset/conditional sums are 0/11 because summing all
values is the wrong operation. The earlier parsed 4/40 (10%) was extraction-limited; a deployable MinerU parser on the
released QA images gives 10/29 simple sums (34.5%), more than doubling the parsed number but
still below the gold ceiling. A
closure certificate answers 4/40 at 100% precision (10% coverage) on the parsed grids.

**Binding policy on 1,407 natural tables.** A header-first / labels-only-if-informative
policy matches the oracle subset on every operation: 96–98% label acquisition for row-cell,
0% for order statistics/aggregates, saving ~27 binding units per case versus "both always"
with no accuracy change.

**Boundaries.** When missingness is only semantic, no tested device beats retrieval order:
query planning, contact-sheet screening, per-page verification, a deletion-trained
localiser, and full-text QA all fail. Answer-set stability across k=1,2,3,6 also fails
(10/40 stable; stable and unstable answers are both 30% correct at k=2). A learned operation
router distilled from 400 text-model labels reaches only 42% on held-out documents; the
learned-compiler route needs stronger supervision.

### 5.3 Figures

![Sensitivity law](figures/fig1_sensitivity_law.png)

*Figure 1. Observed answer-change probability and `1-(1-r)^k` for four operations.*

![Certificate frontier](figures/fig2_certificate_frontier.png)

*Figure 2. Coverage at δ=.2 for the sound, risk-controlled, and oracle certificates.*

![Interval coverage](figures/fig3_interval_coverage.png)

*Figure 3. Coverage by deletion rate for pooled and missingness-conditional intervals.*

![Natural paired results](figures/fig4_natural_paired.png)

*Figure 4. Paired accuracy difference (method − VLM) with document-clustered intervals.*

![Row-cell versions](figures/fig5_rowcell_versions.png)

*Figure 5. Row-cell accuracy by evidence version; the QA-image pipeline exceeds the gold-cell
ceiling.*

![Two-view certificate](figures/fig6_two_view.png)

*Figure 6. Risk–coverage of the two-view agreement certificate.*

![Consensus frontier](figures/fig7_consensus.png)

*Figure 7. Coverage–precision frontier for single views and multi-view consensus.*

## 6. Discussion and Limitations

Sensitivity explains how much an answer could change; identifiability explains whether the
system can act on it. The two are independent: row-cell operations are the least sensitive to
value loss and the hardest in practice because binding is unidentifiable; sums are sensitive
and unidentifiable, so only closure or intervals work.

Limitations. Controlled deletion is cell-level with a perfect executor; natural missingness
is page-level and parser-corrupted. Natural samples are modest (25 financial, 30
order-statistic, 46 row-cell, 52 clean simple-sum) and their intervals are wide. The 24/25
financial and 23/30 order-stat results are OCTA/T104 pipelines; the AIRA-specific natural
evidence is the binding policy (E6), the QA-image row-cell pipeline (E21–E24), and the
capstone. A deployable parser for order-stat/sum on the released images remains future work;
the gold grid is the ceiling. The operation compiler is still template-based; free-form
compilation is 8/21 in T104. A teacher-distilled operation router reaches 42% held-out; a
rule-supervised router reaches 81.9% but is dominated by the `other` class; explicitly
giving the learned role predictions to the reader is not better than the raw question
(17/42 vs 21/42, p=.42). The learned-compiler route needs balanced operation supervision or
execution feedback.

## 7. Conclusion

Ask not whether more context is sufficient, but which unobserved artifact would change the
answer and whether that artifact is identifiable. The sensitivity law, the certificate
frontier, the binding/value decomposition, and the harm mechanism give a single account of
when missing evidence is recoverable, when acquisition helps, and when the right output is
calibrated uncertainty. AIRA turns that account into a policy, and the natural row-cell
results—18/46, 23/46 at 82.6% precision under view consensus—show it is not only a
diagnostic.

## References

- Asai et al. Self-RAG. ICLR 2024.
- Jiang et al. FLARE. EMNLP 2023.
- Jeong et al. Adaptive-RAG. NAACL 2024.
- Joren et al. Sufficient Context. ICLR 2025.
- Aronsson et al. A Survey on Active Feature Acquisition Strategies. IJCAI 2026, arXiv:2502.11067.
- Howard. Information Value Theory. 1966.
- PubTables-QA. KDD 2026 workshop.
- PubTables-v2. arXiv:2512.10888.
- POTATR. arXiv:2606.09788.
- OvisOCR3. arXiv:2610.33066.
- LingDT-VL-OCR. arXiv:2603.11044.
- ExtractBench. arXiv:2607.29677.
- CAS: Conformalized Agentic Search. EMNLP 2026.
- CURA: Calibrated Uncertainty with Retrieval and Agents. MICCAI 2026.
- AbstentionBench. NeurIPS 2025.

## Appendix: Reproducibility

All controlled and natural results are computed from committed per-instance outputs. The
sensitivity law, certificate frontier, binding audit, acquisition simulation, capstone,
intervals, harm, constraints, QA-image pipeline, two-view/multi-view certificates, and
gold-grid re-evaluation each have a dedicated script and aggregate JSON; per-instance outputs
are committed or gzip-compressed. Numeric answers are scored deterministically with
rounding-aware tolerance; judged numbers use the standing gpt-6-luna evaluator.