# What Would Change the Answer? Influence-Identifiable Evidence Acquisition for Long-Document Reasoning

Anonymous submission. Research manuscript, 2026.

## Abstract

A long-document reader observes only part of a document. When decisive evidence is missing,
systems often answer confidently and wrongly; yet adding more evidence can destroy answers
that were already correct. We ask which unobserved evidence could change the answer, and
whether a system can know that without seeing its content. The question is usually answered
by **relevance** (retrieval) or **necessity** (typed support). We show that neither is the
right target: the decision-relevant quantity is **decision value**—whether revealing an
artifact can change the answer from the current observation. Decision value is
operation-typed. Support-local operations name their support and are acquisition-optimal;
mass-dependent operations are diffuse (`96.5%` of cells are pivotal) and require closure or
calibrated intervals; order statistics are the sharp case: every cell is necessary, but only
`3.8%` are pivotal, and a *sound* content-free test cannot prune them—even an oracle column
bound keeps `86%` of order-statistic cells (`99–100%` for top-2). A content-free support
predictor with a perfect reader answers `10/41` row-cell questions that have a usable cell
pool, below full-page reading (`18/46`), so per-cell
"necessary evidence is learnable" does not imply an acquisition decision. Cross-column
dependencies rank the extremum (AUC `.688`) but cannot certify it. The sensitivity law
`P(change)=1-(1-r)^k` holds within about one point at `r≤.35` (2.5 points at `r=.5`)
across 5,397 columns and 12 operations.
AIRA turns the regime map into a policy that acquires named support, executes parsed columns
with closure or intervals, ranks order-statistic blocks with a risk certificate, reads the
table when binding is the bottleneck, and abstains otherwise. On natural tables, a
question-text router reaches `49/116` (`42.2%`) versus `5/116` (`4.3%`) for the same reader
without a schema, with fewer 3B calls per question. On 10-K annual reports, an obligation compiler
answers `39/49` (`79.6%`) on the same statement pages where a VLM answers `7/49` (`14.3%`);
an 8B reader reaches `10/49` and a text-layer reader `8/49`, so the gain is composition, not
page selection, scale or modality. On the 25 T104 financial questions, a DocLens-style
sampler/adjudicator on the same pages answers `3/25` (`12.0%`), the full official DocLens
phase-2 with a 3B reader answers `0/25`, and the **same 9B backbone DocLens uses** as a text
reader answers `11/25` (`44.0%`), versus the compiler's `24/25` (`96.0%`). AIRA-H, a doc+keyword router composing the two systems, answers `135/185` (`73.0%`) on a
mixed 185-question benchmark versus `115/185` (`62.2%`) for DocLens-style alone, and
`185/301` (`61.5%`) on a three-family, two-dataset union versus `120/301` (`39.9%`) for the
best single-system union; the oracle router is `73.5%` on the 185 set. On the semantic arm, a leave-one-document-out certificate over
cross-system agreement and question group raises precision to `90.6%` at 20% coverage and
`78.8%` at 50%, versus `70.0%` for always-DocLens on all 160 dev questions (the earlier
`87.1%`/`77.6%`/`73.2%` figures came from a 153-question `(doc_id, question)` join collision)—a
modest selective option, not a general-QA win. An exploratory scale-up to all 83 10-K
questions gives `59%` coverage at `80%` precision (`96%` on the pre-registered 25, `62.5%`
on the 24 new), with the residual concentrated in role-definition binding; the 58
non-pre-registered questions were used to specify the added templates, so the scale-up is
in-sample, and the original library answers only `2/58` of them.
Evidence-space scaling is flat up to eight distractor pages but becomes large and
significant at 18–26 pages (34.8% → 17.4/15.2%; zero wins against 8–9 losses; Page's L
p≈1e-4), locating a threshold between ten and eighteen pages; related table pages change the
curve, so the threshold is about unrelated context. On a judged 58-question cross-task sample,
removing a gold page changes 23/31 base-correct answers while adding a non-gold page changes
3/19 (p=.0001), so semantic page-level decision value is measurable when the base reader is
stable. The general-QA head-to-head is negative: adapted DocLens answers 112/160 (70.0%) on
the same 160 dev questions where our 3B general policy answers 50/152 (32.9%). The
contribution is the typed decision-value layer, not general-QA state of the art; on semantic
questions the right action is to defer to DocLens or abstain. These boundaries are reported,
not hidden.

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

We argue that two independent properties describe how an unobserved artifact can change the
answer. **Sensitivity** is the probability that deleting artifacts changes the answer;
**identifiability** is whether the system can name which unobserved artifact matters.
Support-local queries name their support; order statistics do not; mass-dependent queries
spread influence over the whole scope. The natural operation hierarchy follows from the sum
of a **binding cost** (how many roles must be bound, and how ambiguous the vocabulary is) and
a **certificate cost** (how much evidence must be observed before the answer is determined).

These properties are necessary but not sufficient for a decision. Active-retrieval and
sufficiency methods score whether evidence is **relevant** or whether the current context is
**sufficient**; typed systems test whether an artifact is **necessary**. None of these is
the quantity an acquisition rule needs. We separate four objects: relevance `R(a)`,
necessity `N(a)` (membership in the operation's support), sufficiency `Su(O)` (the observed
set determines the answer), and **decision value** `V(a|O)` (revealing `a` can change the
answer). `N(a)=1` does not imply `V(a|O)=1`: for a max question every cell is necessary, but
only the cell that could exceed the observed maximum is decision-relevant. Decision value is
computed from the operation algebra and the feasible value range, not from content. It is
soundly identifiable only in some regimes, and the regime determines whether the right action
is acquisition, closure, an interval, or abstention.

We turn this account into AIRA (Acquisition under Influence-identifiability Regimes), which
compiles a question into an operation over typed artifacts, enumerates consistent bindings,
computes an answer set, and chooses among binding acquisition, support acquisition,
rank-guided block acquisition, closure, and calibrated interval output. It never appends
unbound evidence; acquisition may only extend a named role's candidate set. Adding a
duplicate header or row label makes a previously unique answer ambiguous in 80–100% of
cases, while adding a uniquely named artifact never does.

Contributions: (i) the **necessity–decision-value separation**: every cell can be necessary
while few are pivotal, and the sound test cannot prune order statistics; the sensitivity law
`1-(1-r)^k` and the influence-identifiability regimes follow; (ii) the **soundness boundary**
of content-free decision value (support-local and closed mass are certifiable; order
statistics are rankable at AUC .688 but not certifiable; aggregates are diffuse), including
the impossibility that for top-k and unbounded sums the sound predicate is constant, so no
acquisition rule can prune; plus the certificate frontier; (iii) AIRA, a regime-routed policy with binding-preserving merge,
parsed-column execution, calibrated intervals and abstention; (iv) mechanism evidence that
row-cell failures are binding failures, that cell-level necessity selection loses to
full-page reading even with a perfect reader, and that unconditional acquisition harms
through binding competition; (v) natural evidence: a regime-routed policy at 49/116 (42.2%)
versus 5/116 (4.3%) for the same general reader, a matched-evidence financial compiler at
39/49 (79.6%) versus 7/49 (14.3%) for the VLM on the same pages, and a 59%-coverage,
80%-precision scale-up to all 83 10-K questions, with negative boundaries on general
semantic missingness and answer-set stability, and an evidence-space threshold between ten
and eighteen pages.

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
deterministic operation over document artifacts. Budget-controlled search agents
(arXiv 2605.05701) choose search actions by information value and stop on a budget; our stop
is operation-typed, and for top-k and sums the sound predicate is constant, so a
value-of-information score cannot license a stop—a different failure mode from budget
exhaustion.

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

**Recent long-document evidence systems.** DocLens (ACL 2026) localises evidence
hierarchically and adjudicates by sampling; MARDoc (arXiv 2606.05749) maintains structured
memory, checks sufficiency and iterates retrieval; DocMemo (arXiv 2608.07067) updates a
Bayesian belief over pages; Q-Guide (arXiv 2608.19739) judges missing evidence and calls
tools; HyperDoc (arXiv 2610.35542) selects structured evidence under a budget; and
Agentic-DocVQA (arXiv 2612.21446) tracks evidence, coordinates tools and controls a budget.
These systems establish active retrieval, sufficiency checking, budgeted stopping and
answer-supervised acquisition as prior art; none is claimed here. The difference is the
object being estimated. They decide *what is relevant* or *whether the current context is
sufficient*; we ask whether revealing an artifact can change the **answer**, and show that
this decision value is operation-typed. For an order-statistic question, every cell is
necessary and a sufficiency/relevance score cannot prune it soundly (E35); for a sum, every
cell is decision-relevant; for a support-local question, the named support is the decision.
A system that optimises relevance or sufficiency can therefore be correct in one regime and
systematically unable to stop in another. The Answer Knows Where to Look (arXiv 2610.32664)
learns pre-answer acquisition from answer-side supervision and counterfactual visual
operations; our E37 shows that a per-cell predictor with a perfect reader can still lose to
reading the table, because the decision also needs the binding and the operation.

**Dynamic feature selection.** Covert & Shwartz (ICML 2023) formalise dynamic feature
acquisition as maximising conditional mutual information. AIRA's features are typed document
artifacts with provenance, the answer is computed by a deterministic operation, and
acquisition can add a competing binding that enlarges the answer set. Influence is a
value-of-information estimate specialised to this algebra; the contribution is the
identifiability boundary, not the idea of value of information.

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

**Corollary.** For unbounded domains, sound coverage of aggregates and order statistics
under random deletion is `(1-r)^n`. Useful coverage must come from domain/structural
constraints (rare in general tables: total identity 2.0%, percentage whole 0.2%), from
calibrated risk, or from intervals.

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

### 3.6 Decision value is not necessity

Let `O` be observed and `a∉O`. Necessity is support membership, `N(a)=1[a∈S]`. **Decision
value** is the counterfactual:

`V(a|O)=1` iff there is a feasible value of `a` for which the answer set `Y(O∪{a})` differs
from `Y(O)`, holding the other unobserved artifacts at their feasible sets.

**Proposition 5 (separation).** `N(a)=1` does not imply `V(a|O)=1`.

*Proof.* For `max` with all other values observed at `M`, every cell is in the support
(`N=1`); an unobserved cell with a feasible upper bound `u≤M` cannot change the maximum, so
`V=0`. For `top-2` with an unbounded domain, any cell could exceed the second maximum, so
`V=1` for every cell; with a known cap and two observed values at the cap, `V=0`. For `sum`
over a scope with a nonzero feasible range, every cell has `V=1`. For support-local
operations, only the named cells have `V=1`. ∎

**Natural measurement (E35).** On 27 natural order-statistic columns (1,322 cells), every
cell is necessary but only **3.8%** are pivotal under single-cell deletion. A sound
content-free test flags 100% of cells; an oracle column bound still acquires 86%; only
`max−min` becomes sparse (3.2% with the bound). On 28 sum columns (2,029 cells), 96.5% are
pivotal and no bound prunes. The empirical bound (max of observed cells) prunes 15% but
misses 16% of real changes: it excludes exactly the hidden maximum. Sound pruning therefore
needs a **domain constraint**, not an observed statistic.

**Proposition 6 (no free pruning).** For top-k and for sum over an unbounded value domain,
`V(a|O)=1` for every unobserved `a` whenever `O` does not already determine the answer.
Hence the sound decision-value predicate is constant on the unobserved set, and no
content-free acquisition rule can prune the necessary support. For max/min/range with a
known bound, and for support-local operations, `V` is computable and can prune.

*Proof.* For top-k, any unobserved artifact can be assigned a value above the k-th largest
observed value, which changes the top-k set; the completion is feasible because the domain
is unbounded. For sum, any nonzero assignment changes the sum. For max with upper bound `U`,
an artifact whose feasible range lies at or below the observed maximum cannot change the
answer, so `V=0`; a range/argmax test is analogous. For support-local operations only the
named cells enter `f`. ∎

The proposition explains the natural measurement: order-statistic necessity is universal
(100%) while pivotal influence is 3.8%, but the sound predicate still flags 100%; sums are
pivotal 96.5% and cannot be pruned. The impossibility is not a limitation of the estimator;
it is a property of the operation and the domain.

**Consequence.** Relevance, necessity and sufficiency are proxies for `V`, and a stop rule
based on any of them can be wrong. Because sound `V` is uninformative for top-k and sums,
the practical object is either (i) a ranked `V` under a dependency prior—cross-column
features give argmax AUC .688; in a tie-aware acquisition simulation the model reads 33.5%
of rows versus 42.2% for random (50%-budget accuracy ties at .68), so the ranking is useful
but modest and cannot certify—or (ii) a risk-controlled certificate or conformal interval. This is why
the regime map in §3.4 has different actions rather than one acquisition score.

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
influence.

### 4.1 AIRA-H: composition with a general navigator

The typed layer is not a replacement for a general long-document system; it is a router
target in front of one.

```
AIRA-H(q, D, O):
  r ← route(q, D)        # typed if the document/question is a verifiable typed operation
  if r = typed:  return AIRA_typed(q, D, O)   # compiler / regime arms
  else:          return Navigator(q, D)       # e.g. DocLens
```

The router is a document + operation rule (10-K + ratio vocabulary) or the learned numeric
router (E46). On a mixed 185-question set, AIRA-H answers **135/185 (73.0%)** versus
**115/185 (62.2%)** for DocLens-style alone; the oracle router is 136/185 (73.5%). The typed
arm is 24/25 (96.0%) on financial questions versus 3/25 (12.0%) for a DocLens-style
sampler/adjudicator; the semantic arm is DocLens's 112/160 (70.0%) on general questions. The
contribution is the composition and the typed decision layer, not a claim that the typed layer
replaces the navigator. The method's novelty over OCTA is that the acquisition decision is derived from
the operation algebra and identifiability. The financial obligation library is a domain
instantiation of the compiler, not the decision rule; the numeric router is learned (E46),
and free-form compilation remains open.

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

The law holds within about one point at `r≤.35` and within 2.5 points at `r=.5`; the
max/top-2 deviations at high `r` are joint-duplicate effects.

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
router over the full 2,086-question, 11-class taxonomy (distilled from 400 text-model labels)
reaches only 42% on held-out documents, although the in-scope three-class numeric router is
learnable (96.6%, E46); the open compiler problem is the free-form taxonomy, not numeric
routing.

### 5.3 Decision value, natural scale, and matched evidence

**Necessity versus decision value (E35–E37).** Single-cell deletion on natural columns with
all other cells observed:

| operation | questions | cells | pivotal | sound acquisition | oracle-bound acquisition | empirical-bound FN |
|---|---:|---:|---:|---:|---:|---:|
| max−min | 4 | 185 | .032 | 1.000 | **.032** | **1.000** |
| max−second | 12 | 695 | .033 | 1.000 | .987 | .043 |
| max/second | 11 | 442 | .048 | 1.000 | 1.000 | .048 |
| sum | 28 | 2,029 | .965 | 1.000 | 1.000 | .000 |

Every order-statistic cell is necessary; 3.8% are pivotal; an oracle column bound prunes
only 14% across the order family (1–2% for top-2/max-second), and an empirical bound is
unsound. `max−min` is the exception: its
certificate-support is the two extremes, and a column bound prunes to 3.2% with no false
negatives. Sums are irreducible. Cross-column row features rank the argmax at AUC .688
(position-only .599). In a tie-aware acquisition simulation the model reads 33.5% of rows
to answer the max (random .422, position .633) and 51.6% for top-2 (random .638); the
model is best at every budget but the 50%-budget max accuracy ties random (.68), so the
ranking is useful, not oracle-like, and it does not certify.

The end-to-end consequence is negative for cell-level selection: the E34 content-free
predictor's top-2 cells, given a **perfect reader**, answer 10/41 row-cell questions
(24.4%), below the full-page reader's 18/46 (39.1%); the oracle selection inside the same
annotation pool answers 12/41. Per-cell AUC does not imply a decision.

**The general reader and a regime-routed policy (E39/E42).** With the same Qwen2.5-VL-3B and
the same pages, a general answer prompt (no schema or executor) scores 4/46 row-cell, 1/30
order-statistic and 0/40 sum questions. Routing on the question text (96.6% accuracy over
116 numeric questions) and applying the regime arm—schema-guided reader for row-cell,
MinerU column plus exact operation for order/sums—scores **49/116 (42.2%)** versus
**5/116 (4.3%)** for the general reader, at 0.40 3B calls + 0.60 parses per question versus
1.0 3B call. Over 48 documents the policy is 42.2% [31.7, 52.8] versus 4.3% [0.9, 8.8];
the paired delta is +37.9 pp [26.1, 49.0] with 45 wins and 1 loss. The policy matches the
best per-family arm on every family; no fixed arm does. The routing layer is learnable: a
softmax classifier on hashed n-grams, trained leave-one-document-out, reaches **96.6%
(112/116)**, exactly matching the keyword rules with the same four row-cell→sum confusions
(majority baseline 39.7%). The compiler bottleneck is therefore free-form/semantic questions,
not the numeric taxonomy.

**Matched-evidence financial compiler (E40/E41).** On all 83 MMLongBench-Doc 10-K
questions (8 companies), a company-independent obligation library answers 49 (59.0%) and
agrees exactly on 39/49 (79.6%; 40/49 within 4× rounding). The split is diagnostic:
**24/25 (96.0%) on the pre-registered T104 questions and 15/24 (62.5%) on the 24 new
questions**; the confirmatory subset replicates and the new questions expose the binding
boundary. On the same 49 questions and
**exactly the statement pages the compiler used**, the general 3B reader answers 7/49
(14.3%) and an 8B reader answers 10/49 (20.4%). Giving the reader the **native text layer**
of the same pages instead of images raises the 3B reader only to 8/49 (16.3%), so the gap is
neither model scale nor modality. The VLM also cannot replace the
parser for column extraction: asked to list the column values itself, it lists any values on
6/10 order questions and 3/10 sums and answers 0/10 in both, versus the parser's 21/30 and
10/40. The +65-point 3B gap and +59-point 8B gap are the typed obligation, question-aware role
grounding and programmatic composition, not page selection, scale or text access. The
**same 9B backbone DocLens uses**, run as a text reader on the same pages, answers
**11/25 (44.0%)** versus the compiler's 24/25 (96%), so the typed gain is not a model-scale
artifact either. A
**DocLens-style sampler/adjudicator** (4 samples at temperature .7, 8B, the same statement
pages) answers **3/25 (12.0%)** versus the compiler's **24/25 (96%)** on the same 25 T104
questions and judge; its candidates are often grounded on the wrong line or year (Nike
inventory 3.87 vs 3.46; receivables 1.87 vs 12.35), and adjudication cannot repair a shared
mis-grounding. The ten compiler misses are role-definition
binding (five Costco debt questions whose benchmark definition is not the balance-sheet
line, two Netflix advertising questions whose statement line is "Marketing", one Amazon DPO
and one Adobe ROA rounding/average convention, one Costco buyback unit). Scaling exposes the
**binding-limited regime** (`R_bind`), not an arithmetic one. The additional templates were specified from the
question taxonomy and evaluated on the same questions, so this scale-up is exploratory; the
confirmatory financial result remains the pre-registered 25-question set (24/25).

**Evidence-space scaling (E38).** Adding 2/4/8/16/24 same-document distractor pages to the 46
row-cell questions changes accuracy 34.8 → 28.3 → 26.1 → 26.1 → **17.4** → **15.2%**. The low
doses are individually non-significant, but at 18–26 pages the document-clustered CI excludes
zero and the paired outcomes are 0 wins / 8 losses (K=16, −17.4 pp) and 0 / 9 (K=24, −19.6
pp); a paired permutation Page test for an ordered alternative gives p≈1e-4. The benefit of
targeted reading therefore has a **threshold between ten and eighteen pages**: below it the
3B reader is robust to same-document distractors, above it reading everything degrades
sharply. Distractors drawn from the document's **table pages** are mixed: they are worse than
random at K=8 (.174 vs .261) but better at K=16 (.217 vs .174; 2 wins / 0 losses), so related
pages are not pure noise. The threshold is about **unrelated** context, not page count alone;
a real system should keep related pages and drop unrelated ones. This is the evidence-space
half of the decision: not every question is worth targeting, but a long enough document makes
the decision unavoidable.

**General long-document QA (boundary).** On 837 answerable MMLongBench-Doc questions,
ColPali's top-3 contains all annotated evidence pages for 55.2%; accuracy is 54.9% when
covered versus 14.0% when not. A page budget of k=2 beats k=3 and k=6, hybrid visual+text
retrieval raises coverage but not end-to-end accuracy, and zero-shot page localisation, a
contact-sheet reader, and a deletion-trained 3B localiser do not beat retrieval order (the
localiser reaches 19.1% hit@3 versus 43.6% for the next-3 baseline). These questions are
mostly semantic: the operation is not a typed numeric program, so `V` is not computable and
the sound certificate route does not apply. The correct action is retrieval plus a
sufficiency/abstention rule, not a claim of sound decision value.

**AIRA-H on a mixed benchmark.** The two systems are complementary, and the composition is
the deployment story. On a mixed 185-question set (160 general dev + 25 financial), a
doc+keyword router (10-K + ratio vocabulary → compiler; everything else → DocLens) answers **135/185
(73.0%)** versus **115/185 (62.2%)** for DocLens-style alone; the oracle router is 136/185
(73.5%). The router sends **25/25 financial** questions to the compiler and only **2/160
general** questions to it; the +10.8-point gain comes from the 21 financial questions the
semantic arm misses. On the typed side, a **full official DocLens phase-2 run** (Qwen2.5-VL-3B, 2 candidates +
adjudicator, the same statement pages) completed all 25 questions and answers **0/25**
judged, versus the compiler's 24/25 and the 8B DocLens-style proxy's 3/25. The 9B full run
remains blocked by the local vLLM/GLIBC environment, but the completed 3B pipeline confirms
the typed gap. The financial semantic arm in the hybrid remains the 8B DocLens-style proxy,
so that comparison is conditional. The result still shows the right
architecture: a typed compiler as a router target on top of a strong general navigator. On a
broader **301-question union** over two datasets—160 MMLongBench general + 25 financial + 116
PubTables tables—AIRA-H answers **185/301 (61.5%)** by routing each family to its arm; the
best single-system union answers 120/301 (39.9%). Each baseline is undefined on at least one
family and is scored 0 there, so this is a coverage/composition result, not a like-for-like
SOTA across families; the per-family head-to-heads are the fair comparisons.

**Head-to-head with DocLens.** On exactly the 160 MMLongBench-Doc dev questions where
T049's adapted DocLens was run (Qwen3.5-9B, same standing judge), DocLens answers
**112/160 (70.0%)**. Our general ColPali-top-2/top-4 policy with a 3B reader answers
**50/152 (32.9%)**; the agreement gate covers 63.2% at 45.8% precision; paired outcomes are
4 wins / 66 losses (−38.7 pp [−50.0,−31.6]). A 40-question 8B subset answers
**19/38 (50.0%)** versus DocLens 25/38 (65.8%; −16.7 pp [−32.4, 0]), so scale narrows but
does not close the general-QA gap; the full 160-question 8B arm was stopped at 100/160
because shared-GPU throughput fell to ~1 min/question. DocLens is the stronger general semantic system
by a wide margin. The decision-value layer is therefore **not a general-QA replacement**; it
is a typed layer for questions whose operation and obligation are verifiable (financial
10-K, tables), and on semantic questions the right action is to defer to a system like
DocLens or abstain. This scopes the contribution and is the honest comparison the problem
requires.

A page-level counterfactual
on 20 questions makes the identifiability problem concrete: the 3B reader with gold pages is
correct 8/20, and removing a gold page changes the answer in 16/20 drops, but 14 of those
changes occur on questions the reader already answered wrong; the one base-correct two-page
question changed under both drops. An 8B reader does not fix this (base 7/20; 13 of its 15
drop changes are on base-wrong questions). Page-level decision value cannot be measured when
the base reader is unstable. On a combined **58-question cross-task sample** (28 lookup + 30
count/enumerate/compare/derive; 8B base 19/58 judged correct), removing a gold page changes
a **base-correct** answer **23/31** times (74.2%), while adding a non-gold page changes
**3/19** (15.8%; Fisher **p=.0001**). By task, derive 20/20, count 16/22, compare 6/10,
enumerate 9/11. Gold pages are decision-relevant across task types, non-gold pages mostly
inert. The semantic boundary is therefore **reader capability**, not the concept: base
accuracy is 19/58, but the direction and significance now hold on a cross-task sample. A
further test asks whether page-level influence can be predicted **before** reading: on 151
counterfactual operations, a cheap predictor (ColPali rank, page position, op, task) reaches
AUC .773 versus .745 for ColPali rank alone, and within drop/add the rank is as good or better
(.678/.602 vs .656/.505). Semantic influence is largely explained by retrieval relevance plus
operation type, unlike the typed case where necessity is universal and decision value sparse.
Cheap page-text features (question-page overlap, page length, numeric/table words) add only
.032 AUC overall (.777 vs .745 for ColPali rank), help the drop case (.693 vs .678) and hurt
the add case (.571 vs .602). A direct pre-read test makes the boundary sharper: given a
300-px preview of an unread page and the provisional answer, the 8B model predicts answer
change at AUC **.552**, below ColPali rank **.616**, and predicts change on only 9.3% of
pages while 25.9% change the answer. At this scale the model cannot judge semantic page influence before reading better
than relevance. This is the semantic boundary of the decision-value account, and the reason
the typed layer is the contribution. Extending decision value to semantic operations is the main open problem.

### 5.4 Figures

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

![Decision value](figures/fig9_decision_value.png)

*Figure 8. Necessity is not decision value. Every cell is necessary (dashed line at 1.0),
but the pivotal share is 3–5% for order statistics and 96% for sums. An oracle column bound
prunes max−min to its 3% pivotal set, but keeps 99–100% of top−2/max-second cells; sums are
irreducible.*

![Evidence-space threshold](figures/fig10_context_scaling.png)

*Figure 9. Row-cell accuracy versus the number of same-document distractor pages (n=46;
bars are document-clustered 95% CIs). The effect is flat to ten pages and becomes large and
significant at 18–26 pages (Page's L p≈1e-4; zero wins against 8–9 losses).*

![Regime policy](figures/fig11_regime_policy.png)

*Figure 10. A question-text router selecting the regime's arm recovers the best per-family
arm on row-cell, order-statistic and sum questions, while the same 3B reader with a general
answer prompt stays near zero.*

## 6. Discussion and Limitations

Sensitivity explains how much an answer could change; **decision value** explains whether a
particular unobserved artifact can change it from the current state; **identifiability**
explains whether the system can name that artifact. The three are independent. Order
statistics are the sharp case: every cell is necessary, but only 3.8% are pivotal, and the
sound predicate cannot prune top-k; row-cell operations are the least sensitive to value loss
and the hardest in practice because binding is unidentifiable; sums are pivotal almost
everywhere and unidentifiable, so only closure or intervals work. This is why the method has
regime-specific actions rather than one acquisition score.

Limitations. Controlled deletion is cell-level with a perfect executor; natural missingness
is page-level and parser-corrupted. The natural panel is now larger but uneven: 83 10-K
questions (49 answered), 30 order-statistic, 46 row-cell and 40 sum questions; the financial
set is the only one with a full-denominator scale-up; its 79.6% is 96.0% on the
pre-registered 25 questions and 62.5% on the 24 new ones. Sound decision value is
uninformative for top-k and sums; cross-column ranking is modest (AUC .688; tie-aware reads
.335 vs .422 random, with 50%-budget accuracy tied), and cell-level necessity selection loses
to full-page reading even with a perfect reader. The general-reader baselines use a single
answer prompt, not a multi-step agent; the matched-evidence financial result is 3B and
8B (the 8B reader reaches only 10/49 on the compiler's pages, and T104's 8B reader on gold
pages is 9.5%). Evidence-space scaling is flat to ten
pages and significant only at 18–26 pages; the threshold is empirical, and the hard-distractor
arm is mixed. The operation
router is scoped to numeric questions; a learned document-disjoint router matches the keyword
rules at 96.6% (E46), and a closed-list template selector on the 25 financial questions
matches the hand matcher on 23/25 (92.0%), so constrained routing/selection is learnable.
Formula generation is not: a closed-vocabulary 8B compiler given the statement's own line
items answers only **2/25 (8.0%)**, below free-form 8/21 (T104) and far below the hand
library 24/25; the full 11-class router reaches 42% held-out (E25). The practical compiler is
the hand library with learned template selection; unconstrained generation remains open. The compiler's residual errors are
role-definition binding, so a binding certificate that abstains on ambiguous roles is the
natural next step. General semantic missingness remains a boundary: page-level influence is measurable only when
the base reader is stable (E49/E53: 58 cross-task questions, 23/31 gold-page drops vs 3/19
non-gold additions at 19/58 base accuracy), retrieval/localisation still fails on the general
set, and answer-set stability fails. The head-to-head is negative: adapted DocLens answers 112/160 (70.0%) versus 50/152
(32.9%) for our 3B general policy on the same questions (the 8B subset is 19/38; the full 8B
arm was stopped at 100/160). The typed layer should defer to DocLens on semantic questions
rather than claim general-QA parity. On the typed side the comparison is closed at three
reader scales: the same 9B backbone 11/25, the full official DocLens phase-2 (3B) 0/25, and
the DocLens-style 8B proxy 3/25, versus the compiler 24/25. Full end-to-end DocLens
navigation was attempted but reached only 1/25 at 396 s/doc with page_recall 0 and was
stopped; the 9B full run is blocked by the local vLLM/GLIBC environment.

## 7. Conclusion

Ask not whether more context is relevant or sufficient, but which unobserved artifact could
change the answer, and whether that artifact is identifiable. Relevance and necessity are
proxies; decision value is the quantity that licenses an acquisition or a stop. The
sensitivity law, the necessity–decision-value separation, the certificate frontier, the
binding/value decomposition and the harm mechanism give a single account of when missing
evidence is recoverable and when the right output is calibrated uncertainty. AIRA turns that
account into a regime-routed policy: schema acquisition for support-local questions, parsed
columns with closure or intervals for order statistics and sums, full-table reading when
binding is the bottleneck, and abstention when it is not identifiable. The natural results—
49/116 under regime routing versus 5/116 for the same general reader, and 39/49 versus 7/49
on matched financial pages—show the account is not only a diagnostic. The negative
boundaries are equally part of the method: sound decision value is constant for top-k and
sums, cell selection loses to reading the table, and general semantic missingness still
needs a better theory of absence. The page-level semantic result—gold-page removal changes
23/31 base-correct answers versus 3/19 non-gold additions on the 58-question cross-task
sample—shows the decision-value distinction extends beyond typed tables. On general semantic
QA, DocLens remains far stronger (112/160, 70.0%, versus our 32.9% on the same dev
questions); the contribution is the typed decision-value layer, and the right general-QA
action is to defer to a strong navigator/reader rather than claim parity. On the typed
financial task, the same 9B backbone as a text reader reaches 11/25 and the full official
DocLens phase-2 (3B) 0/25, versus the compiler's 24/25, so the typed gain is neither model
scale nor a reader artifact. Making the general semantic reader strong enough—and the
formula compiler learned—remains the open problem.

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
- DocLens. ACL 2026. https://aclanthology.org/2026.acl-long.1234/
- MARDoc. arXiv:2606.05749.
- DocMemo. arXiv:2608.07067.
- Q-Guide. arXiv:2608.19739.
- HyperDoc. arXiv:2610.35542.
- Agentic-DocVQA. arXiv:2612.21446.
- Covert & Shwartz. Learning to Maximize Mutual Information for Dynamic Feature Selection. ICML 2023.
- Inference-Time Budget Control for LLM Search Agents. arXiv:2605.05701.
- The Answer Knows Where to Look. arXiv:2610.32664.

## Appendix: Reproducibility

All controlled and natural results are computed from committed per-instance outputs. The
sensitivity law, certificate frontier, binding audit, acquisition simulation, capstone,
intervals, harm, constraints, QA-image pipeline, two-view/multi-view certificates, and
gold-grid re-evaluation each have a dedicated script and aggregate JSON; per-instance outputs
are committed or gzip-compressed.

The 2026-12-20 decision-value block: `e35_decision_value.py` (sound/empirical/oracle bounds
on natural columns), `e36_dependency_value.py` (leave-one-document-out cross-column rank),
`e37_selection_ceiling.py` (top-k + perfect reader), `e38_context_scaling.py` and
`e38_trend.py` (K dose, clustered CIs, Page test), `e39_general_reader.py` (same-model
general baseline; 8B subset via `--load-bits 8`), `e40_fin_scale.py` (83-question 10-K
coverage), `e41_fin_vlm.py` (matched-evidence images), `e42_regime_policy.py` (question-text
router), `e43_vlm_column.py` (VLM column listing), and `e44_text_reader.py` (matched-evidence
native text). Commands are in the corresponding report sections.

Numeric answers in E35–E44 are scored deterministically with unit- and rounding-aware
tolerance; these are programmatic agreement rates, not judge scores. The confirmatory
financial 25-question result (T104) and all QA numbers reported elsewhere use the standing
`gpt-6-luna` evaluator with `--add_notanswerable`; historical judges are labelled separately.
The exploratory 83-question scale-up (E40) is explicitly not a confirmatory judge-scored
result.