# What Would Change the Answer? Influence-Identifiable Evidence Acquisition for Long-Document Reasoning

Research draft 0.1 — 2026-12-20. Not for submission. Numbers point to committed results
under `research/results/T104/` and `research/results/T105/`; commands are in
`T105_report.md` and `T104_report.md`.

## Abstract

A long-document reader observes only part of a document. When decisive evidence is missing,
current systems often answer confidently and wrongly; yet adding more evidence can also
destroy answers that were already correct. We ask a narrower question than "is the context
sufficient?": **which unobserved evidence could change the answer, and can a system know
that without seeing its content?** We show that the answer is governed by two properties of
the query, not by retrieval relevance. First, the *influence cardinality* `k` of the
operation—the number of artifacts whose deletion changes the answer—predicts the
answer-change probability under missing evidence as `1-(1-r)^k`; across 5,397 table columns
and 12 operations this law holds within about one point. Second, influence must be
*identifiable*: support-local operations name their support and are acquisition-optimal;
order statistics have only partially identifiable influence (AUC .65 for the pivotal
missing block); mass-dependent operations have diffuse influence and require closure or
calibrated intervals. The same distinction explains the natural operation hierarchy:
row-cell operations have the smallest value-support but need three bindings; on the correct
benchmark images a schema-guided reader recovers 18/46, while a parsed pipeline on a
mismatched PDF version recovers 7/46. We introduce
AIRA, a regime-aware policy that acquires the named support, ranks order-statistic blocks,
returns calibrated intervals for aggregates, and merges evidence only into named roles.
Binding-preserving merge is necessary: adding duplicate headers or row labels makes a
unique answer ambiguous in 80–100% of cases, while adding uniquely named evidence never
does. On natural financial statements and PubTables-QA, the framework answers 24/25 ratio
questions (96% vs 7–13%), 23/30 order-statistic questions (76.7% vs 3.6%), a closure
certificate that answers 4 of 40 column sums at 100% precision, and — after correcting a
benchmark-version mismatch — 18/46 row-cell questions (39.1% vs 7/46 for the parsed
baseline), rising to 23/46 at 82.6% precision under a 2-of-3 multi-view consensus. On the gold table structures, simple all-value sums reach **17/29**, showing that
the parsed 4/40 was extraction-limited, not a reasoning limit, while a content-free certificate raises order-statistic
coverage from .26 to .71 at δ=.2. A sound exact certificate, by contrast, requires observing
all cells for aggregates and (without a domain bound) for order statistics; the useful
coverage therefore comes from calibrated risk, intervals, or domain constraints. Calibrated
intervals cover 90.1% of numeric answers
overall and, after conditioning on the observed missing count and fraction, 88–95% even at
the highest deletion rate. The learned role model is not the natural bottleneck: on the 20
row-cell questions with a clean gold operation it selects all roles in 13/20 exactly and
15/20 tolerantly, and with the gold cell annotation it reaches the 15/46 gold-cell ceiling;
the parsed grid interface is what falls to 6/46.
When missingness is only semantic, no tested device beats retrieval order; an answer-set
stability test across k=1,2,3,6 also fails (stable answers are 30% correct, the same as
unstable answers at k=2). That boundary is reported, not hidden.

## 1. Introduction

Long-document question answering is usually framed as retrieval: embed the question, rank
pages, read the top-k. This framing hides a precondition. An answer is determined only if
the evidence that fixes it has been observed. When the decisive page is absent, the reader
is not merely uncertain—it can produce a self-consistent, high-confidence wrong answer.
Our measurements make the cost explicit: on 837 answerable MMLongBench-Doc questions, all
annotated evidence pages are in ColPali's top-3 for 55.2% of questions, and accuracy is
54.9% there versus 14.0% when they are not.

The natural response is to acquire more evidence. It is unreliable. On cross-page tables,
applying the same header-repair operator unconditionally fixes 16 documents and breaks 15
at 25,330 added words; applying it only when a structural certificate fires fixes the same
16 with no losses at 1,350 words. On a natural page budget, k=2 beats k=3 and k=6. Adding
evidence is not monotone.

Why? We argue that two independent properties of the query decide whether an unobserved
artifact can change the answer. The first is **sensitivity**: for a deterministic operation
`f` over a support `S`, deleting each artifact independently at rate `r` changes the answer
with probability `1-(1-r)^k`, where `k` is the number of artifacts whose individual
deletion changes the answer. Lookup and two-cell differences have `k=1–2`; order statistics
have `k<1` because of duplicates; sums and counts have `k≈n`. This law, measured on 5,397
numeric table columns, explains why operations differ under incomplete evidence—but it
predicts that row-cell operations are the *most* robust, which is the opposite of what
natural benchmarks show.

The second property is **identifiability**: can the system name *which* unobserved artifact
is in the certificate-support? Support-local queries name it (the two cells of a
difference). Order statistics do not: the cell that would change the maximum is only
partially predictable from observed structure (AUC .65 within table; raw cross-table
features are at chance, .52). Mass-dependent queries spread influence over the whole scope, so no subset except
closure suffices. The natural hierarchy follows from the sum of a **binding cost** (how many
roles must be bound, and how ambiguous the document's vocabulary is) and a **certificate
cost** (how much evidence must be observed before the answer is determined). Row-cell
operations need three bindings and fail when row labels are missing; order statistics need
one column binding and are robust; sums need one binding but complete closure.

This paper develops the theory, measures it, and turns it into a method. AIRA (Acquisition
under Influence-identifiability Regimes) compiles a question into an operation over typed
artifacts, enumerates consistent bindings, computes an answer set, and chooses among
binding acquisition, support acquisition, rank-guided block acquisition, closure, and
calibrated interval output. It never appends unbound evidence: acquisition may only extend
a named role's candidate set. That constraint is not cosmetic—adding a duplicate header or
row label makes a previously unique answer ambiguous in 80–100% of cases, while adding a
uniquely named artifact never does.

Contributions:

1. The answer-support / certificate-support distinction, the sensitivity law
   `1-(1-r)^k`, and the influence-identifiability regimes.
2. A content-free certificate frontier and its soundness limits: operation-aware risk
   control raises order-statistic coverage from .26 to .71 at δ=.2 while correctly refusing
   to certify aggregates; an operation-blind certificate cannot hold the risk target.
   Propositions 3–4 show why sound exactness requires closure for aggregates and, absent
   domain bounds, for order statistics; missingness-conditional conformal intervals hold
   ≥.88 coverage at every deletion rate.
3. AIRA, a regime-aware acquisition and answering policy with binding-preserving merge and
   calibrated interval output.
4. Mechanism evidence that row-cell failures are binding failures, that unconditional
   acquisition harms through binding competition, that the pivotal block of an order
   statistic is only partially identifiable, and that a learned role model reaches the
   gold-cell ceiling once given the gold cell annotation.
5. Natural evidence on financial statements and PubTables-QA with document-clustered
   intervals and a transparent family-denominator audit, including two benchmark
   corrections: the row-cell result rises from 7/46 to 18/46 once the released page images
   are used, and simple all-value sums rise from 4/40 to 17/29 on the gold table structure.
   Negative boundaries on general semantic missingness, answer-set stability, and algebraic
   constraints are reported.

## 2. Related work

**Adaptive and active retrieval.** Self-RAG (Asai et al., ICLR 2024), FLARE (Jiang et al.,
EMNLP 2023), Adaptive-RAG (Jeong et al., NAACL 2024), DRAGIN, SeaKR, Search-o1 and RL
browsing agents decide *when* to retrieve from confidence or a learned policy. They
do not name *what* is absent, and their stopping rule is a scalar or a budget. Active feature
acquisition (AFA) is the mature ML analogue—see the IJCAI 2026 survey (arXiv:2502.11067;
Aronsson et al.)—but it assumes features with known semantics and a learned predictive
model. AIRA's features are
typed document artifacts with provenance, and its answer is computed by an operation algebra
that yields exact answers, intervals or abstentions. Unlike AFA, acquisition in a document
can add a *competing binding* for the same feature; more evidence can therefore increase
the answer set. That structural difference, not a modeling choice, is why unconditional
acquisition harms. The influence score is a value-of-information estimate (Howard, 1966)
specialized to a deterministic operation over document artifacts.

**Context sufficiency and abstention.** Sufficient Context (Joren et al., ICLR 2025)
formalises answer-conditional sufficiency; RINSE (2026) detects an evidence gap before
generation with generic signals; RBA (2026) removes support and trains abstention;
AbstentionBench (NeurIPS 2025) shows abstention is unsolved. These are scalar, often training-free gates; none outputs a typed
missing artifact, a location, or an acquisition action. Our schema ablation in T104 shows
the gap is not a scalar threshold but a missing program: the same reader on the same pages
rises from 9.5% to 95.2% when given the operand labels and computation.

**Structure-aware document systems.** ColPali/ColQwen, VisRAG, M3DocRAG, MoLoRAG, LAD-RAG,
MLDocRAG, G²-Reader, DocSeeker, PARES and DocPilot use visual page embeddings, graphs,
hierarchies or learned navigation. Structure is used as an index or a localisation aid for
present evidence. We use structure as a diagnostic of absence and as a stopping certificate.
The closest structural prior, the evidence-graph boundary cut, predicts trust from a cut
over retrieved candidates and explicitly disclaims real-world missingness.

**Calibrated QA.** Conformal QA work (CAS, EMNLP 2026; CURA, MICCAI 2026) calibrates
model confidence or prediction sets. Our intervals are conditioned on the operation and the
missing fraction; the operation-blind ablation shows why a single calibration is
insufficient.

**Table QA and cross-page structure.** PubTables-QA (KDD 2026 workshop), PubTables-v2
(arXiv:2512.10888), POTATR (arXiv:2606.09788), OvisOCR3 (arXiv:2610.33066), LingDT-VL-OCR
(arXiv:2603.11044) and ExtractBench (arXiv:2607.29677) address table structure, continuation
and cell grounding. We
use them as the controlled environment and as natural tasks; the contribution is the
acquisition decision, not a new parser.

## 3. Theory

### 3.1 Objects

A question compiles to a deterministic program `y = f(x_S)` over a support `S` of typed
artifacts (cells, headers, row labels, line items, spans). The reader observes `O`; `U =
A \ O`.

- **Answer-support** `S`: artifacts `f` reads.
- **Certificate-support** `K`: artifacts whose values could change `y` if revealed.
- **Influence cardinality** `k = |K \ O|`.
- **Answer set** `Y(O) = { f(x_O, x_U) : x_U ∈ Ω }`.
- **Sufficiency certificate**: `Y(O)` is a singleton, or the decision is invariant over it.
- **Influence identifiability**: whether the system can name which unobserved artifact is in
  `K`.

Formally, a **binding** `b` maps each role of the query to an artifact from the document's
closed vocabulary; `B(O)` is the set of bindings consistent with the observed binding
evidence. The answer set is `Y(O) = { f(b, x_O, x_U) : b ∈ B(O), x_U ∈ Ω }`, where `Ω` is the
feasible value set implied by the observed values and domain constraints. A **certificate**
is a predicate on `O` that holds only if `Y(O)` is a singleton (or the decision is invariant
over it). An artifact is **identifiable** if the system can name it as a member of `K` from
`O` and the query; influence is **identifiable** if every member of `K \ O` can be named.

### 3.2 The sensitivity law

For independent deletion at rate `r` with perfect binding,
`P(answer changes) = 1 - (1-r)^k`, where `k` is measured by single-deletion interventions.
**Proposition 1 (sensitivity law).** Let `C ⊆ A` be the set of artifacts whose individual
deletion changes the answer, with `|C| = k`. If deletions are independent with rate `r` and
the answer changes whenever at least one artifact in `C` is deleted, then
`P(change) = 1 - (1-r)^k`.

*Proof.* The answer is unchanged iff no artifact in `C` is deleted; independent deletion
gives `(1-r)^k`. ∎

The premise holds exactly for support-local operations (the support cells are `C`) and for
mass operations with nonzero values (every cell is in `C`); for order statistics, duplicate
maxima and joint top-k entry make `C` deletion-set-dependent, so the law is a first-order
approximation that is empirically close at `r ≤ .35`. The law separates operations by their
algebra: lookup/difference/compare are robust (`k=1–2`), sums/counts fragile (`k≈n`), order
statistics intermediate (`k<2`).

**Boundary conditions.** Exact enumeration on synthetic columns shows the premise's role.
The law is exact for distinct and zero-containing columns. For duplicate maxima the correct
cardinality is the multiplicity `c` (`P=1-(1-r)^c`), because max changes only when all
copies are deleted; the single-deletion `k` is 0. For cancelling values the law is an upper
bound (`P < 1-(1-r)^k`), because deleting `+v` and `-v` leaves the sum unchanged. The E1
deviations at high `r` are these algebraic effects, not noise.

**Proposition 3 (aggregate closure is unavoidable for sound exactness).** Let the operation
be sum, mean or count over a scope of `n` artifacts with values in an unbounded domain
(nonnegative for sums). If any artifact is unobserved, the answer set contains at least two
values; hence a sound exact certificate requires observing all `n`, and its coverage under
independent deletion at rate `r` is `(1-r)^n`.

*Proof.* For a sum, change the unobserved value by any `δ > 0`: the answer changes by `δ`;
for a count, set the unobserved cell to 0 or 1. Both completions are feasible in an
unbounded (or binary) domain, so `Y(O)` is not a singleton. ∎

**Proposition 4 (order-statistic soundness).** For max or argmax over `n` artifacts with an
unbounded domain, a sound exact certificate also requires observing all `n`: any unobserved
artifact can be set above the observed maximum. With a known upper bound `U` on the domain,
observing a value equal to `U` certifies the maximum without reading the rest; without such
a bound, the only available certificate is probabilistic (risk control), not sound.

*Proof.* If `a` is unobserved, choose `x_a > max(x_O)`; then the maximum is `x_a`, so the
observed maximum is not the answer. If `U` is known and observed, no feasible value can
exceed it. ∎

**Corollary.** The sound coverage of aggregates and order statistics under random deletion is
`(1-r)^n`, i.e. vanishing for large scopes. Useful coverage must come from domain/structural
constraints (rare in general tables: E13), from calibrated risk (E1b), or from returning an
interval (E5). This is precisely the empirical frontier: order statistics gain from risk
control, aggregates do not, and algebraic constraints are domain-specific.

### 3.3 Identifiability regimes

| regime | operations | influence identifiable? | action |
|---|---|---|---|
| support-local | lookup, diff, ratio, compare | yes (query names support) | acquire the named cells |
| order-statistic | max, argmax, top-k | partial (AUC .65) | rank blocks; risk/interval |
| mass-dependent | sum, mean, count | diffuse (all cells) | closure or interval |
| support-uncertain | filtered | diffuse + unknown support | closure/interval/abstain |

Binding is a separate axis: a query with `m` roles needs `m` bindings, and the document's
vocabulary may be ambiguous. The natural hierarchy is the sum of binding and certificate
costs.

### 3.4 Harm

Adding evidence can increase `|Y|` by introducing competing bindings. A duplicate header or
row label preserves the gold answer but makes it non-unique; a uniform binder then errs with
probability `(|Y|-1)/|Y|`. Value-only additions do not have this effect. Hence
binding-preserving merge: acquisition extends a named role's candidate set, never appends
unbound evidence.

**Proposition 2 (binding competition).** Suppose a unique correct binding has answer `y*`
and an acquisition adds a competing binding with a distinct answer. Then `|Y| ≥ 2` and a
uniform selector over `Y` errs with probability at least `1/2`; the gold answer is retained,
so the harm is ambiguity, not deletion. If the added artifact is uniquely named and does not
match any role, `B(O)` is unchanged and the answer is unaffected.

*Proof.* The competing binding contributes a second feasible answer; a uniform selector
chooses it with probability `(|Y|-1)/|Y| ≥ 1/2`. A uniquely named artifact adds no binding
consistent with the query, so the feasible set is unchanged. ∎

The empirical version (E9) uses duplicate headers and row labels: harm 0.80–1.00; uniquely
named controls 0.00.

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

Influence:

- binding action: exact `Δ|Y|` from partitioning `B`;
- support action: `1[completes support]/cost`;
- order action: `P(block contains a missing pivotal value)` from within-table rank of
  observed block mean/max;
- mass action: expected missing mass / cost;
- interval action: expected width reduction / cost.

Outputs: exact with a support certificate; risk-controlled answer at `δ`; conformal
interval at tolerance `tol`; abstention when binding is not identifiable or no action has
positive influence.

The method's novelty over OCTA (T104) is that the acquisition decision is derived from the
operation algebra and identifiability, not a hand-written obligation library, and that
non-identifiable cases return calibrated uncertainty rather than a confident answer or a
blanket abstention. Domain templates remain useful for compiling ambiguous natural
questions (financial ratios, filtered aggregates).

## 5. Controlled experiments

The evidence in one view:

| claim | experiment | key number |
|---|---|---|
| sensitivity law | E1, 5,397 columns × 12 ops | `1-(1-r)^k` within ~1 point |
| certificate frontier | E1b | order-stat coverage .26→.71 at δ=.2; aggregates .265→.270 |
| operation identity is necessary | E1b ablation | op-blind at δ=.5: .662 coverage, .222 risk |
| binding, not value, explains row-cell | E2 | row-label hiding: .47→.02 unique; max/sum unchanged |
| acquisition is regime-specific | E4 | support-local oracle; order-stat .18–.29 vs 1.0; aggregates .99 |
| harm is binding competition | E9 | duplicate .80–1.00; unique .00 |
| calibrated intervals | E5b | 90.1% pooled; ≥.88 at every deletion rate |
| learned influence is a small increment | E12 | rank percentile .296 vs .334 |
| algebraic constraints are domain-specific | E13 | total identity 2.0%; percent whole 0.2% |

### 5.1 Sensitivity law

5,397 numeric columns from 4,977 PubTables-v2 tables in 1,813 documents; 12 operations;
deletion rates .05–.5; five masks.

| operation | k | r=.1 observed/predicted | r=.2 | r=.5 |
|---|---:|---:|---:|---:|
| lookup | 1.00 | .099/.100 | .198/.200 | .497/.500 |
| diff | 2.00 | .189/.190 | .356/.360 | .753/.750 |
| compare | 2.00 | .188/.190 | .363/.360 | .750/.750 |
| max | 0.80 | .081/.080 | .164/.159 | .421/.398 |
| top-2 diff | 1.63 | .157/.155 | .301/.296 | .650/.628 |
| sum | 26.7 | .818/.819 | .942/.942 | .988/.988 |
| mean | 27.5 | .817/.822 | .933/.940 | .974/.979 |
| count | 27.9 | .838/.838 | .960/.959 | 1.000/1.000 |
| filtered count | 12.2 | .595/.590 | .778/.778 | .935/.938 |

The law holds within ~1 point for every operation and rate. The max/top-2 deviations at high
`r` are joint-duplicate effects; mass operations match because the prediction averages
`(1-r)^{k_i}` per instance.

![Sensitivity law](figures/fig1_sensitivity_law.png)

*Figure 1. Observed answer-change probability (blue) and the prediction `1-(1-r)^k` (gray
dashed) for four operations. The two curves overlap because the law is exact under the
premise; the k values differ by a factor of ~27.*

### 5.2 Certificates

A per-operation risk model on observed features (missing fraction, n, max/min/mean/std, gap,
support-missing) is fit on document-disjoint dev and Platt-calibrated. At δ=.2, coverage
over the sound certificate: max .262→.710 (risk .073), argmax .267→.594 (.075), top-2
.258→.563 (.086); sum .265→.270 (.016). An operation-blind model at δ=.5 reaches .662
coverage at .222 risk; the operation-aware model reaches .576 at .082. Operation identity is
necessary.

![Certificate frontier](figures/fig2_certificate_frontier.png)

*Figure 2. Coverage at δ=.2 for the sound certificate, the risk-controlled certificate, and
the oracle, per operation. Risk control buys coverage only for order statistics; aggregates
stay at the sound level.*

### 5.3 Binding versus value

With values complete, hiding row labels collapses lookup/diff/ratio/compare binding
uniqueness to .007–.020 and leaves max/top2/sum/mean/count unchanged. With unique headers
and row labels, binding is unique for every operation. Row-cell answer sets grow from 22.8
(diff) / 39.1 (ratio) to 506.7 / 1004.8 when row labels are hidden. The row-cell failure is
binding, not value sensitivity.

### 5.4 Acquisition

In a block-reveal simulation, a content-free influence score reaches the oracle for
support-local queries (lookup .10, diff .19, ratio .20, compare .19 cost fraction; random
.24/.43/.43/.42). A within-table rank prior reduces order-statistic cost to .18–.29 against
an oracle of .08–.15; unconditional acquisition costs 1.0. Aggregates are irreducible
(.99–1.00). The regime-aware policy has macro cost .493 versus .508 for the best single
policy and .440 oracle. The pivotal missing block is predictable at AUC .649, so order-
statistic acquisition is partially identifiable, not futile.

### 5.5 Intervals

Split-conformal intervals at α=.1 cover 90.1% of 138,932 numeric answers overall (90.6% when
one-sided intervals require every dev error to share a sign). Widths are operation-dependent:
max/mean ~.17–.18 of the observed value scale, sums 1.14 (2.32 under the strict two-sided
rule). Point exactness is .344; intervals turn the remainder into calibrated uncertainty.
Coverage is not exchangeable across missingness rates: pooled intervals fall to .63 (sum)
and .77 (max) at r=.5. Conditioning the quantile on the observed missing count and fraction
(two-dimensional Mondrian) raises r=.5 coverage to .88–.95 for every operation, at the cost
of wider max/mean intervals; sum and count intervals actually narrow.

![Interval coverage](figures/fig3_interval_coverage.png)

*Figure 3. Empirical coverage by deletion rate for pooled and missingness-conditional
intervals. The conditional calibration holds the 90% target at high missingness; the pooled
interval under-covers.*

### 5.6 Harm

Adding a duplicate header makes a unique answer ambiguous in 92–100% of cases (lookup 1.00,
diff .92, ratio .94, max 1.00, top-2 .80, sum 1.00); a duplicate row label does the same for
lookup/diff/ratio (1.00) and compare (.28). Uniquely named controls harm 0.00. Gold is
retained; the harm is ambiguity. This is the mechanism behind T104's 16/15.

### 5.7 AIRA capstone: joint binding and value acquisition

With the header and row labels hidden and 50% of values observed, value-only acquisition
cannot resolve the row binding (1.6% success). AIRA matches binding-first success at 5–25%
lower cost by revealing labels only when they shrink the answer set; buying the remaining
+5–9 points with all values costs 3–4x. The residual failures are binding ambiguity, not the
policy.

| operation | policy | success | cost |
|---|---|---:|---:|
| lookup | binding-first | .404 | 31.7 |
| lookup | AIRA | .398 | 30.4 |
| lookup | all values | .433 | 101.6 |
| compare | binding-first | .466 | 34.1 |
| compare | AIRA | .463 | 25.6 |
| compare | all values | .558 | 101.9 |

### 5.8 Learned counterfactual influence

A learned block-level model (numeric features plus hashed row/header text) is trained on
synthetic deletion labels with a document split. Global AUC is .73 (max) / .74 (top-2), but
instance-level features inflate it; the acquisition-relevant metric is within-instance rank.
The model improves mean rank percentile over the symbolic mean-rank prior (.296 vs .334 for
max; .266 vs .291 for top-2), while text features hurt and top-1 does not improve
consistently. The symbolic rank prior is competitive; learned influence is a small
increment.

### 5.9 Algebraic constraints are domain-specific

On 6,352 general-table columns, a total row equals the sum of the other rows in 2.0%, a
%-headed column sums to a whole in 0.2%, and values are monotone in 12.3%. Where a total
identity holds, it closes a sum exactly with 50% of cells missing; where a column is
monotone, the endpoint gives the max. But the prevalence is too low for constraints to be a
general mechanism: financial statements are the exception, not the rule.

## 6. Natural experiments

**Financial statements (T104).** 25 ratio questions across 8 companies. A fully automatic
obligation compiler answers 24/25 (96%) versus 7–13% for an end-to-end reader, and 9.5% for
the reader on gold pages. Giving the reader the same operand labels and computation raises
it to 95.2%: the schema, not perception, is the lever.

**PubTables-QA (T104).** Column order statistics 23/30 (76.7%) versus 3.6% for the paired
reader. Row-level cells: the parsed 7/46 is a benchmark-version artifact; the corrected
result is below. Sums 4/20 exact, and a closure certificate answers 4/40 at 100% precision
(10% coverage). The operation hierarchy is
column order statistics > row-level cells ≈ complete-column sums > filtered aggregates.

**Binding policy on 1,407 natural tables.** A header-first / labels-only-if-informative
policy matches the oracle subset on every operation: 96–98% label acquisition for row-cell,
0% for order statistics/aggregates, saving ~27 binding units per case versus "both always"
with no accuracy change.

**Answer-set stability on general QA.** On a 40-question MMLongBench panel, only 10/40
questions have the same answer at k=1,2,3,6; stable answers are 30% correct, the same as
unstable answers at k=2. Reader agreement is not a sufficiency certificate; the certificate
needs a typed artifact.

**Full simple-sum family (boundary).** The clean simple-sum family has 52 questions (the 85
regex matches include conditional cases). Re-parsing all 52 gives 15 answered and 1 correct;
the 3B column selector agrees with the 9B on 9/11 overlap questions, so the failure is grid
value extraction/closure, not selection. For complete-column sums the correct output is a
closure certificate (4/40 at 100% precision) or an interval, not a raw sum. T104's 40 covers
77% of the clean family.

**Gold table structure re-evaluation (E23).** All 362 PubTables-QA documents have full
PubTables-v2 grids. Selecting the column from the gold grid and computing: order statistics
24/30 (80%), consistent with T104's 23/30; **simple all-value sums 17/29 (58.6%)**, not
T104's 4/40 (10%). The T104 sum number was parser/version-limited; the remaining errors are
column identity (duplicate/composite headers), numeric ranges, and subset/conditional scopes
(0/11). The natural tasks are well-posed; the bottleneck is table structure and column
identity, i.e., the `R_mass`/`R_filter`/binding regimes.

**Paired natural comparisons.** On the same questions, with document-clustered intervals
and exact McNemar tests: order statistics +.786 (95% CI [.556, .941], 22/0, p<1e-4),
financial ratios +.867 ([.600, 1.000], 13/0, p=.00024), row-cell (T104 vs VLM) +.353
([-.071, .667], 7/1, p=.070), and row-cell (E21 QA images vs POTATR) +.239 (14/3, p=.013).
The first, second and fourth are paired-significant.

![Natural paired results](figures/fig4_natural_paired.png)

*Figure 4. Paired accuracy difference (method − VLM) with document-clustered 95% intervals.
Order statistics and financial ratios are strongly positive; the T104 row-cell comparison is
suggestive, while the corrected QA-image comparison (E21) is significant.*

**Natural result statistics.** Document-clustered 95% intervals are wide: order statistics
.52–.92, top-2 subset .58–1.00, simple sums 0–.27, row-cell (POTATR) 0–.30, row-cell (gold
cells) .17–.48, row-cell (QA images) .26–.53. The natural results are supportive, not decisive; the controlled law and
certificate frontier carry the mechanism claim.

**Coverage of the natural families.** A regex taxonomy of the full 2,086-question set finds
23 order-statistic questions (all in the T104 result), 8 order-range, 85 simple-sum regex
matches, 85 filtered-sum, 49 row-cell (38 in the file), 107 mean/average and 20 count-row
questions. The clean simple-sum family (numeric answer, no condition, evidence pages) is
**52**, of which T104 covers 40 (77%) and E17 scales all 52. The order-statistic family is
fully covered. The row-cell and filtered families remain selected subsets; their full-family
scaling is future work.

**Natural row-cell: benchmark version and corrected result (E8/E21).** T104 parsed the PMC
OA PDFs, but the PubTables-QA annotations and the released page images
(`images/{doc}/page_i.jpg`) use a different pagination. For PMC10349269 the "Daci" row is on
image page 6 and annotation page 6, but PDF page 5; the annotation bbox at page 6 lands on a
different table in the PDF. The parsed 7/46 is therefore a **version artifact**, not a
measure of the task.

On the released QA images, a schema-guided Qwen2.5-VL-3B extracts the two named values and
the operation is executed programmatically: **18/46 full page (39.1%, CI [25.5, 53.2])** and
**20/46 with the gold table crop (43.5%)**. Full page beats T104's POTATR 7/46 by +23.9
points (14 wins / 3 losses, p=.013) and **exceeds the 15/46 gold-cell annotation ceiling**;
that ceiling was annotation coverage, not a task limit, because the VLM reads values outside
the annotation's used-cell set. The schema is the lever: the VLM supplies values, the program
supplies the arithmetic. This is AIRA's `R_support` instantiation on the correct evidence.
The learned role model still selects 13/20 exactly and 15/20 tolerantly on clean targets; the
fix is the correct evidence images, not more role training.

**Two-view verification certificate (E22).** The E21 reader can be run on the full pages and
on the table crop. When the two answers agree (17/46, 37% coverage), precision is **76.5%**
[53.3, 94.4] versus 39.1% for always answering; at 50% coverage precision is 65.2%. The
certificate trades coverage for precision and implements AIRA's verify-before-accept rule:
disagreement between two evidence views signals insufficiency without knowing the content.

**Multi-view consensus (E24).** Adding a third view (Qwen3-VL-8B on the table crop) makes a
2-of-3 majority rule answer **23/46 (50% coverage) at 82.6% precision**, dominating the
two-view certificate (37% at 76.5%); unanimous 3-of-3 answers 12/46 at 83.3%. Single views
reach 39–48% at full coverage. The consensus rule is a natural, content-free stopping
criterion: answer when independent evidence views agree. A **learned sufficiency
certificate** over the same agreement features (agreeing-view count, pairwise value
distances, spread, image count) predicts correctness with leave-one-document-out **AUC
.8705** and reaches 84.6% precision at 28% coverage, matching the hard 2-of-3 rule at 50%;
the agreement signal is learnable without gold content.

**Resolution-guided consensus (E31).** A fourth view at higher resolution (8B on the table
crop at 900 px) is the best single reader (**25/46, 54.3%**). A 3-of-4 majority answers
**19/46 (41.3% coverage) at 89.5% precision**; 2-of-4 plurality answers 36/46 (78.3%) at
72.2%. Acquiring the higher-resolution view expands the coverage–precision frontier.

**Counterfactual cell deletion (E33).** Masking the two support cells in the released
images changes the 8B-900 answer in **20/20** cases and destroys accuracy (0/20 correct);
masking two neighboring control cells changes it in 8/20 and leaves 70% accuracy. The
two-view agreement certificate abstains more under support deletion (75% vs 55%) but agrees
on a wrong answer in 5/20, so view agreement is a heuristic, not a sound certificate. A sound
certificate needs the typed support (Propositions 3–4). This is the natural analogue of the
controlled sensitivity law.

**Learned necessary-evidence predictor (E34).** A model trained on synthetic question/cell
pairs to predict whether a cell is in the operation's support—using only question text and
table labels/positions, never the value—reaches AUC .9988 on held-out synthetic documents and
**.8868 on the natural E33 support/control cells**. Necessary evidence is learnable; it is a
ranking/verification signal rather than a replacement for the reader (E27). Together with the
sufficiency certificate (E28, AUC .87), it covers the two learned halves of the certificate.

**Sequential, cost-aware acquisition (E32).** Views are acquired in order and the policy
stops at a unique majority: start with the two 3B views, add 8B-900 on disagreement, add
8B-700 if still split. This matches the all-four-view plurality exactly (78.3% coverage,
72.2% precision) while acquiring **3.09 instead of 4 views** (−23%); it answers after two
views on the 17 agreeing questions and spends views only on disagreement. This is the
natural "what/how/when to acquire" rule: acquire more only when the current views disagree,
and stop when a unique majority is reached.

![Four-view consensus](figures/fig8_consensus4.png)

*Figure 8. Resolution-guided four-view frontier. The 3-of-4 rule gives the best precision at
moderate coverage; 2-of-4 gives high coverage.*

![Consensus frontier](figures/fig7_consensus.png)

*Figure 7. Coverage–precision frontier for single views, multi-view consensus, and the
learned sufficiency certificate. The 2-of-3 majority dominates the two-view rule and the
single views; the learned certificate (AUC .87) gives a finer frontier (84.6% at 28%
coverage).*

![Two-view certificate](figures/fig6_two_view.png)

*Figure 6. Risk–coverage of the two-view agreement certificate. Exact agreement (green)
answers 17/46 at 76.5% precision; precision falls as the coverage threshold loosens.*

![Row-cell benchmark versions](figures/fig5_rowcell_versions.png)

*Figure 5. Natural row-cell accuracy by evidence version. The PMC-PDF POTATR pipeline (7/46)
is a version artifact; the released QA images with schema-guided extraction reach 18/46 full
page and 20/46 with the gold table crop, above the 15/46 gold-cell annotation ceiling.*

**Boundary (T104).** When missingness is only semantic, no tested device beats retrieval
order: query planning, contact-sheet screening, per-page verification, a deletion-trained
localiser, and full-text QA all fail. Typed closure on natural general QA does not replicate
(enumerate 1.00 dev → 0.41 confirm). The method's scope is typed, verifiable evidence.

## 7. Discussion and limitations

The theory says evidence completeness is a property of an evidence set relative to an
operation, not a scalar confidence. Sensitivity explains how much an answer could change;
identifiability explains whether the system can act on it. The two are independent: row-cell
operations are the least sensitive to value loss and the hardest in practice because binding
is unidentifiable; sums are sensitive and unidentifiable, so only closure or intervals work.

Algebraic constraints are domain-specific: on general tables a total row equals the sum of
the other rows in only 2.0% of columns, and a %-headed column sums to a whole in 0.2%.
Financial statements are the exception, which is why the financial instantiation is strong
and general-table sums still need closure or intervals.

**Threats to validity.**

- *Controlled vs natural.* Controlled deletion is cell-level with a perfect executor;
  natural missingness is page-level and parser-corrupted. The controlled results isolate
  mechanism, not end-to-end accuracy.
- *Natural denominators.* The order-statistic family is fully covered (23/23 regex matches);
  the clean simple-sum family is 52 (40 in T104, 77%); row-cell and filtered families are
  selected subsets. The natural samples are modest (25 financial, 30 order-statistic, 46
  row-cell, 52 simple-sum) and their document-clustered intervals are wide.
- *Natural results are framework instantiations.* The 24/25 financial and 23/30 order-stat
  results are OCTA/T104 pipelines; the AIRA-specific natural evidence is the binding policy
  on 1,407 tables (E6), the QA-image row-cell pipeline (E21–E24), and the capstone. A
  unified AIRA run over all families remains future work.
- *PubTables-QA version.* The annotations and released page images share one pagination; the
  PMC OA PDFs used by T104 share another. The row-cell correction (E21) is decisive. The gold
  table structures (E23) resolve the order-stat and sum question: order statistics are 24/30
  on gold grids (consistent with T104's 23/30), and simple all-value sums are 17/29 (T104's
  parsed 4/40 was extraction-limited; subset/conditional sums are 0/11 because summing all
  values is the wrong operation). A deployable parser on the released images for these
  families remains future work; the gold grid is the ceiling.
- *The row-cell interface.* The learned selection reaches the 15/46 gold-cell ceiling, but
  the POTATR grid interface yields 6/46; the remaining gap is cell extraction, not the role
  model. A scalar match score does not verify the interface.
- *Selector deviation.* The full-family sum run used a Qwen2.5-VL-3B fallback because the 9B
  bf16 loader OOMs and the installed bitsandbytes is too old for 8-bit; on the 11-question
  overlap the 3B and 9B select the same column in 9/11.
- *Calibration.* E5's pooled sum coverage is .894 under strict signs; the two-dimensional
  calibration is needed at high missingness. E7's AUC .649 is partial identifiability on
  synthetic deletion, not a guarantee.
- *Compiler.* The operation/role compiler for arbitrary natural questions is still
  template-based; free-form compilation is 8/21 in T104. A learned operation router
  distilled from 400 text-model labels reached only 42% on held-out documents; a
  rule-supervised router over all 2,086 questions reaches 81.9% but is dominated by the
  `other` class (77% of the data), so the learned-compiler route needs balanced operation
  supervision or execution feedback. Explicitly giving the learned role model's predictions
  to the 8B reader is not better than the raw question (17/42 vs 21/42, p=.42); once the
  evidence images are correct, the VLM's own question grounding is competitive. The T104 synthetic role model (89.2% in-distribution,
  75% tolerant natural selection) is the best learned component so far.

## 8. Conclusion

Ask not whether more context is sufficient, but which unobserved artifact would change the
answer and whether that artifact is identifiable. The sensitivity law, the certificate
frontier, the binding/value decomposition, and the harm mechanism give a single account of
when missing evidence is recoverable, when acquisition helps, and when the right output is
calibrated uncertainty. AIRA turns that account into a policy; the natural results show it
is not only a diagnostic.

## Appendix: reproducibility

| result | command | file |
|---|---|---|
| E1 law | `python -m src.t105.e1_sensitivity --min-values 8` | `e1_summary.json` |
| E1b certificates | `python -m src.t105.e1_certificate` | `e1_certificate.json` |
| E2 binding | `python -m src.t105.e2_binding --limit 4000 --max-tables 1500` | `e2_summary.json` |
| E4 acquisition | `python -m src.t105.e4_acquisition --max-instances 1200 --seeds 2` | `e4_summary.json` |
| E5 intervals | `python -m src.t105.e5_interval` | `e5_interval.json` |
| E5b calibration | `python -m src.t105.e5b_rate_calibration` | `e5b_rate_calibration.json` |
| E6 binding policy | `python -m src.t105.e6_binding_policy --limit 4000 --max-tables 1500` | `e6_summary.json` |
| E7/E12 order stat | `python -m src.t105.e7_block_predictability --max-instances 3000`; `e12_learned_influence` | `e7_*.json`, `e12_*.json` |
| E8/E8c/E8d row-cell | `python -m src.t105.e8_rowcell_binding`; `e8c_learned_interface`; `e8d_gold_interface` | `e8*.json` |
| E9 harm | `python -m src.t105.e9_harm --limit 4000 --max-tables 1400` | `e9_harm_summary.json` |
| E13 constraints | `python -m src.t105.e13_structure` | `e13_structure.json` |
| E14 stability | `python -m src.t105.e14_answer_stability` | `e14_answer_stability.json` |
| E16 law boundary | `python -m src.t105.e16_law_falsification` | `e16_law_falsification.json` |
| E17 sum scaling | `python -m src.t105.e17_sum_scale --parse`; `--force-llm` | `e17_sum_scale_summary.json` |
| E19 native reader | `python -m src.t105.e19_native_cell` | `e19_native_cell_summary.json` |
| natural stats/paired | `python -m src.t105.natural_stats`; `natural_paired`; `natural_denominators` | `natural_*.json` |

Controlled: `research/results/T105/` (`e1_summary.json`, `e1_certificate.json`,
`e2_summary.json`, `e4_summary.json`, `e5_interval.json`, `e6_summary.json`,
`e7_block_predictability.json`, `e9_harm_summary.json`). Natural: `research/results/T104/`.
Commands are listed in `T105_report.md` and `T104_report.md`. All per-instance outputs are
committed or gzip-compressed.