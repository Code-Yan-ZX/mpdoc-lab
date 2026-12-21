# T105 report — What would change the answer? Evidence influence, identifiability, and certificates

2026-12-20. Interim report for the user-directed long-term Goal. Protocols:
`research/protocols/T105_evidence_influence.md` (E0–E34) and
`research/protocols/T105_decision_value_amendment.md` (E35–E44). This report now covers the
full block: controlled influence, natural grids, the decision-value boundary, natural scale,
matched-evidence composition, and the regime policy.

**Current findings.** Decision value is not necessity. On natural order-statistic columns
every cell is necessary but only 3.8% are pivotal; a sound content-free test flags 100% and
an oracle column bound still acquires 86% (99–100% for top-2); sums are 96.5% pivotal and
cannot be pruned. This is an operation-level impossibility, not an estimator limitation
(Proposition 6 in the paper). A content-free support predictor with a perfect reader answers
10/41 row-cell questions, below full-page reading (18/46), so per-cell predictiveness does
not imply a decision. Cross-column dependencies rank the extremum (AUC .688) but cannot
certify. On natural tables, a question-text router applying the regime's arm reaches 49/116
(42.2%) versus 5/116 (4.3%) for the same 3B reader without a schema; on 10-K financial
statements, the obligation compiler answers 39/49 (79.6%) on exactly the pages where an
image VLM answers 7/49 and a native-text VLM answers 8/49, so the gain is composition, not
acquisition or modality. The VLM cannot list the column itself (0/10 order, 0/10 sum). The
evidence-space threshold is real but only at 18–26 pages: accuracy is flat to ten pages and
drops from 34.8% to 17.4/15.2% at 18–26 (0 wins / 8–9 losses, Page's L p≈1e-4). General
semantic missingness remains a boundary.

## 1. Question

T104 left three things unresolved: (a) the operation hierarchy (order statistics 76.7%,
row-cell 15.2–32.6%, sums 20%, filtered 2.5%) confounds value sensitivity, binding
difficulty and parser noise; (b) "sufficiency" is a hand-written obligation or a scalar, not
an operation-general calculus; (c) unconditional acquisition fixes 16 and breaks 15, but the
harm mechanism was asserted rather than isolated.

The question here is narrower and measurable: **from the observed evidence alone, can a
system know whether an unobserved artifact could change the answer, which artifact that is,
and whether acquisition can help at all — without knowing the hidden content?**

## 2. Theory

A question compiles to a deterministic program `y = f(x_S)` over a support `S` of typed
artifacts. The reader observes `O`; `U = A \ O`.

- **Answer-support** `S`: artifacts `f` reads.
- **Certificate-support** `K`: artifacts whose values could change `y` if revealed.
- **Influence cardinality** `k = |K \ O|`: how many individual cells matter.
- **Sufficiency certificate**: `Y(O) = {f(x_O, x_U)}` is a singleton, or the decision is
  invariant over `Y(O)`.
- **Influence identifiability**: whether the system can name *which* unobserved artifact is
  in `K`. This is the new axis. It is not implied by sensitivity.

Predictions:

1. **Sensitivity law.** With perfect binding, `P(answer changes) = 1-(1-r)^k` for deletion
   rate `r`, so lookup/difference/compare are the most robust to value loss, and
   sum/mean/count the least. This contradicts the natural hierarchy if value sensitivity
   alone explained it.
2. **Certificate frontier.** A content-free risk model can certify order statistics beyond
   the sound support certificate (because their answer often does not change), but cannot
   certify aggregates (because their missing mass always changes the answer).
3. **Binding, not value, explains the row-cell failure.** Row-cell operations need three
   bindings (column, two rows); aggregate/order operations need one (column). If binding is
   the bottleneck, hiding row labels should collapse row-cell binding while leaving max/sum
   untouched.
4. **Identifiability regimes.** Acquisition is oracle-optimal only for support-local
   queries; for order statistics the pivotal cell is not identifiable from observed
   structure; for aggregates every cell matters, so no subset is sufficient.

## 3. E1 — the sensitivity law (controlled, perfect binding)

**Data.** 4,977 PubTables-v2 tables in 1,813 test/val documents; 5,397 numeric column
instances (≥8 values) from 984 documents. Frozen manifest:
`research/results/T105/corpus_manifest.json`.

**Intervention.** For each instance and each of 12 operations, instantiate one query with
fixed row identities; delete each cell independently at rates `r ∈ {0, .05, .1, .2, .35,
.5}` with 5 masks; execute with a perfect executor on the observed cells. `k` is measured by
single-cell deletion.

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e1_sensitivity --min-values 8
```

Outputs: `research/results/T105/e1_summary.json`,
`e1_sensitivity_by_doc.jsonl.gz`, `e1_influence_by_doc.jsonl`, `e1_run.log` (71.9 s).

**Result.** Observed change rate / per-instance analytic prediction `1-(1-r)^k`:

| operation | k (mean) | r=.05 | r=.1 | r=.2 | r=.35 | r=.5 |
|---|---:|---:|---:|---:|---:|---:|
| lookup | 1.00 | .049/.050 | .099/.100 | .198/.200 | .352/.350 | .497/.500 |
| diff | 2.00 | .098/.098 | .189/.190 | .356/.360 | .579/.578 | .753/.750 |
| ratio | 2.00 | .095/.098 | .189/.190 | .360/.360 | .578/.578 | .752/.750 |
| compare | 2.00 | .095/.098 | .188/.190 | .363/.360 | .576/.578 | .750/.750 |
| max | 0.80 | .040/.040 | .081/.080 | .164/.159 | .288/.279 | .421/.398 |
| argmax | 1.94 | .082/.084 | .155/.154 | .273/.274 | .425/.431 | .570/.575 |
| top2diff | 1.63 | .079/.080 | .157/.155 | .301/.296 | .484/.479 | .650/.628 |
| sum | 26.74 | .631/.630 | .818/.819 | .942/.942 | .982/.982 | .988/.988 |
| mean | 27.47 | .634/.637 | .817/.822 | .933/.940 | .969/.974 | .974/.979 |
| count | 27.85 | .645/.648 | .838/.838 | .960/.959 | .995/.995 | 1.000/1.000 |
| filtered count | 12.22 | .395/.396 | .595/.590 | .778/.778 | .894/.893 | .935/.938 |
| filtered mean | 12.48 | .401/.404 | .596/.599 | .782/.787 | .896/.901 | .936/.946 |

The law holds within ~1 point at `r≤.35` and within 2.5 points at `r=.5`. The deviations at
high `r` for max/top-2 are joint-duplicate effects (two equal maxima; a third value entering the top-2);
mass operations match because the per-instance prediction averages `(1-r)^{k_i}` rather
than using the mean `k`. This is the quantitative version of "different operations differ
under incomplete evidence": they differ because their influence cardinality differs by a
factor of ~35 (1–2 cells vs ~28 cells).

**Boundary conditions (E16).** Enumerating all deletion subsets on synthetic columns
shows when Proposition 1 is exact:

| column | operation | k | r=.2 exact / law | r=.5 exact / law |
|---|---|---:|---:|---:|
| distinct positives | sum | 12 | .931/.931 | 1.000/1.000 |
| zeros present | sum | 9 | .866/.866 | .998/.998 |
| duplicate maximum (3 copies) | max | 0 (single) | .008/.000 | .125/.000 |
| cancelling pairs | sum | 12 | .888/.931 | .962/1.000 |

The law is exact when the premise holds (distinct/zero columns). For duplicate maxima the
correct cardinality is the multiplicity `c`: `P = 1-(1-r)^c`, not the single-deletion `k=0`.
For cancelling values the law is an upper bound: deleting a `+v` and a `-v` leaves the sum
unchanged. These are the deviations seen in E1 at high `r`; they are algebraic, not
statistical.

Command: `python -m src.t105.e16_law_falsification`. Output: `e16_law_falsification.json`.

**Implication.** Under perfect binding, row-cell operations are the *most* robust to value
loss, not the least. The natural row-cell failure therefore cannot be a value-sensitivity
phenomenon.

## 4. E1b — the certificate frontier

**Question.** Given only observed values and the known row scope, when can a system claim
the answer is determined? Two objects:

- **Sound certificate**: claim only when the support / certificate-support is fully observed
  (lookup/diff/ratio/compare: support observed; all others: no missing cells).
- **Risk-controlled certificate**: a per-operation model predicts `P(answer would change)`
  from observed features (missing fraction, `n`, observed max/min/mean/std, gap, max-z,
  support-missing); claim when `p ≤ δ`. Fit on document-disjoint dev, Platt-calibrated on a
  separate dev split, evaluated on test.

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e1_certificate
```

Outputs: `e1_certificate.json`, `e1_cert_run.log` (170.6 s).

**Frontier at δ (coverage / risk on test; oracle = claim iff unchanged):**

| operation | base error | sound cov | oracle cov | δ=.05 | δ=.1 | δ=.2 |
|---|---:|---:|---:|---:|---:|---:|
| lookup | .196 | .804 | .804 | .804/.000 | .804/.000 | .804/.000 |
| diff | .326 | .674 | .674 | .674/.000 | .674/.000 | .674/.000 |
| ratio | .333 | .667 | .667 | .667/.000 | .667/.000 | .667/.000 |
| compare | .332 | .668 | .668 | .668/.000 | .668/.000 | .668/.000 |
| max | .168 | .262 | .832 | .332/.007 | .554/.041 | .710/.073 |
| argmax | .248 | .267 | .752 | .302/.007 | .401/.031 | .594/.075 |
| top2diff | .282 | .258 | .718 | .276/.003 | .392/.031 | .563/.086 |
| sum | .725 | .265 | .275 | .269/.010 | .269/.010 | .270/.016 |
| mean | .722 | .266 | .278 | .268/.000 | .269/.000 | .270/.002 |
| count | .740 | .260 | .260 | .260/.001 | .260/.001 | .260/.001 |
| filtered count | .600 | .264 | .400 | .268/.000 | .270/.000 | .279/.010 |
| filtered mean | .599 | .261 | .401 | .262/.002 | .262/.002 | .269/.007 |

Overall: sound coverage .410 at risk 0; risk certificate .421 at δ=.05 (risk .0017), .457 at
δ=.1 (risk .0092), .502 at δ=.2 (risk .0256).

**Operation identity is necessary.** An op-aware model (one-hot) versus an op-blind model
on the same features:

| δ | op-aware cov/risk | op-blind cov/risk |
|---:|---:|---:|
| .05 | .448/.0078 | .410/.0000 |
| .10 | .480/.0178 | .410/.0004 |
| .20 | .507/.0303 | .478/.0760 |
| .50 | .576/.0816 | .662/.2217 |

The op-blind model either adds nothing (δ≤.1) or buys coverage by violating the risk target
(δ=.5: .222 risk). The operation's algebra is the certificate.

**Interpretation.** A content-free certificate can turn most order-statistic answers into
claims at low risk (max: .262 sound → .710 at δ=.2), but cannot help aggregates at all
(sound ≈ risk-certificate ≈ oracle). This is the first clean explanation of why sums need
closure and order statistics do not.

## 5. E2 — binding identifiability with complete values

**Question.** With values fully observed, hide only the evidence that identifies which
artifacts the question names. This isolates binding from value sensitivity.

**Design.** 1,407 tables / 4,000 column instances (1,400-table cap). Conditions: `full`
(header + row labels), row labels hidden (header available), header hidden (row labels
available), both hidden. Candidate bindings are enumerated by exact normalized matching
from the table's own vocabulary; the answer set is the set of answers over all candidates.
`unique` = answer set size 1; `unique|both` restricts to tables where the named header and
row labels are unique strings.

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e2_binding \
  --limit 4000 --max-tables 1500
```

Outputs: `e2_summary.json`, `e2_binding.jsonl.gz`, `e2_run.log` (88 s).

**Result (unique answer-set rate):**

| operation | full | row labels hidden | header hidden | both hidden | unique\|both |
|---|---:|---:|---:|---:|---:|
| lookup | .476 | .020 | .119 | .006 | 1.000 |
| diff | .466 | .020 | .123 | .008 | 1.000 |
| ratio | .455 | .007 | .124 | .003 | 1.000 |
| compare | .628 | .020 | .338 | .008 | 1.000 |
| max | .661 | .661 | .146 | .146 | 1.000 |
| top2diff | .679 | .679 | .169 | .169 | 1.000 |
| sum | .649 | .649 | .132 | .132 | 1.000 |
| mean | .649 | .649 | .132 | .132 | 1.000 |
| count | .870 | .870 | .609 | .609 | 1.000 |

**Three facts.**

1. **When the vocabulary is unique, binding is identifiable (1.000 for every operation).**
   The ambiguity is not intrinsic to tables; it is missing or duplicated binding evidence.
2. **Row labels matter only for row-cell operations.** Hiding them collapses lookup/diff/
   ratio/compare to .007–.020 and leaves max/top2/sum/mean/count exactly unchanged. Hiding
   the header hurts every operation. This is the binding-role-count prediction.
3. **Ambiguity explodes for row-cell operations.** With row labels hidden, the mean answer
   set is 33.7 (lookup), 506.7 (diff), 1004.8 (ratio); with full evidence it is 5.4, 22.8,
   39.1. A row-cell query is a three-binding query (column + two rows); an order statistic
   is a one-binding query (column). That, not value sensitivity, is why the natural
   hierarchy is inverted relative to the controlled law.

## 6. E4 — can content-free influence guide acquisition?

**Design.** Cells are revealed in contiguous row blocks (a page stand-in; block size 4).
Initial observation 40%; the policy sees only observed values, the query, row scope and
block membership. Policies: never, always, random, row order, support-first,
influence-greedy, oracle. Influence is a Monte-Carlo value-of-information score: sample a
block's missing values from its observed values (global if <3 local), estimate the
probability of resolving/changing the answer plus a support-completeness term, divide by
the block's missing-cell cost. Metric: fraction of initially missing cells revealed before
the answer first becomes correct (cap 1.0; never-correct pays 1.0).

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e4_acquisition \
  --max-instances 1200 --seeds 2
```

Outputs: `e4_summary.json`, `e4_acquisition.jsonl.gz`, `e4_run.log` (127.6 s).

**Cost-to-correct (mean cost fraction; lower is better):**

| operation | initial correct | never | random | row order | support-first | influence | rank prior | max prior | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lookup | .62 | .38 | .24 | .24 | .10 | **.10** | .25 | .25 | .10 |
| diff | .35 | .65 | .43 | .44 | .22 | **.19** | .43 | .44 | .22 |
| ratio | .35 | .65 | .43 | .44 | .22 | **.20** | .43 | .43 | .22 |
| compare | .37 | .63 | .42 | .43 | .22 | **.19** | .42 | .42 | .22 |
| max | .67 | .33 | .20 | .21 | .21 | .21 | **.18** | **.18** | .08 |
| argmax | .52 | .48 | .32 | .34 | .34 | .30 | **.28** | **.28** | .15 |
| top2diff | .45 | .55 | .35 | .35 | .35 | .33 | **.29** | .30 | .15 |
| sum | .01 | .99 | .99 | .99 | .99 | .99 | .99 | .99 | .98 |
| mean | .03 | .97 | .97 | .97 | .97 | .97 | .97 | .97 | .96 |
| count | .00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| filtered count | .07 | .93 | .83 | .82 | .82 | .81 | **.76** | **.76** | .60 |
| filtered mean | .07 | .93 | .83 | .82 | .82 | .81 | **.76** | .77 | .59 |

Harm (initial correct → final wrong) is 0.000 for every operation and policy: in the
value-only regime, acquisition is monotone. The T104 harm must therefore come from binding
competition, not from adding values.

Macro mean cost across the 12 operations: never .708, random .586, row order .587,
support-first .522, influence-greedy **.508**, rank prior .564, regime-aware (support-local
→ influence; order-stat/filtered → rank; mass → closure) **.493**, oracle .440. The
regime-aware rule is the best deployable policy; the single-policy alternatives lose on the
regimes they were not designed for.

**Three regimes.**

- **Support-local.** Influence-greedy matches or beats support-first and reaches the oracle:
  the query names the support, so influence is identifiable and acquisition is cheap
  (lookup 0.10 vs random 0.24; diff 0.19 vs 0.43).
- **Order statistics.** A content-free structural prior — rank blocks by their observed
  mean/max — reduces cost from 0.20–0.35 (random/support) to 0.18–0.29, versus an oracle of
  0.08–0.15. The pivotal cell is partially identifiable, not identifiable. Unconditional
  acquisition costs 1.0; the prior reaches the same final answer with ~5x fewer reads.
- **Aggregates.** Every missing cell matters; no ordering reduces the closure cost
  (0.99–1.00 for sum/mean/count). Filtered aggregates are intermediate: the rank prior
  reaches 0.76 vs an oracle of 0.60, because the support itself is uncertain.

## 7. E5 — calibrated intervals instead of abstention

**Design.** For numeric operations, return an interval around the observed answer with
split-conformal calibration on document-disjoint data. Scores are signed errors normalized
by the observed value scale; one-sided when ≥95% of dev errors share a sign, else two-sided.
Mondrian variant conditions on the missing-fraction bin. α=.1 (target 90% coverage).

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e5_interval
```

Outputs: `e5_interval.json`, `e5_run.log` (29 s collection, 4.2 min wall).

**Result at α=.1:**

| operation | point exact | sound cov | conformal cov (pooled / Mondrian) | width (column scale) | usable @20% scale |
|---|---:|---:|---:|---:|---:|
| max | .797 | .112 | .901 / .921 | .184 | 1.000 |
| top2diff | .671 | .113 | .908 / .914 | .628 | .000 |
| sum | .131 | .119 | .856 / .870 | 1.138 | .000 |
| mean | .127 | .111 | .898 / .907 | .168 | 1.000 |
| count | .112 | .112 | .921 / .932 | 17.0 (counts) | .000 |
| filtered count | .283 | .115 | .923 / .932 | 8.0 (counts) | .000 |
| filtered mean | .282 | .114 | .898 / .904 | .200 | .772 |

Overall coverage .901 (n=138,932), point exact .344. Coverage is calibrated for every
operation except sums, which under-cover by 4.4 points (.856); this is flagged, not hidden.

**Strict-sign sensitivity.** Requiring every dev error to share a sign before using a
one-sided interval raises sum coverage to .894 and overall coverage to .906; the sum
interval becomes two-sided and doubles in width (1.14 → 2.32 observed-scale units). Coverage
is rate-dependent even after this fix: at r=.05–.1 it is .97–1.0, but at r=.5 it is .63 for
sums and .77 for max. Conditioning the conformal quantile on the **observed missing count and missing fraction**
(a two-dimensional Mondrian calibration, with fallbacks) fixes this:

| operation | pooled cov | 2-D cov | pooled width | 2-D width | r=.5 coverage pooled → 2-D |
|---|---:|---:|---:|---:|---:|
| max | .901 | .922 | .184 | .354 | .77 → .89 |
| top2diff | .908 | .915 | .628 | .605 | .79 → .90 |
| sum | .894 | .909 | 2.322 | 1.795 | .63 → .88 |
| mean | .898 | .910 | .168 | .175 | .74 → .88 |
| count | .921 | .979 | 17.0 | 9.64 | .76 → .95 |
| filtered count | .923 | .957 | 8.0 | 4.97 | .78 → .91 |
| filtered mean | .898 | .909 | .200 | .215 | .76 → .89 |

Every operation now has ≥.88 coverage at every deletion rate. The cost is a wider interval
for order statistics and means (max .184 → .354), while sums and counts become narrower
because the 2-D bins avoid the conservative global quantile. Commands:
`python -m src.t105.e5_interval --strict-sign --out
research/results/T105/e5_interval_strict.json`;
`python -m src.t105.e5b_rate_calibration`. Outputs: `e5_interval_strict.json`,
`e5b_rate_calibration.json`.

**Interpretation.** Calibrated intervals convert abstention into usable uncertainty: max
answers are correct within a ~18%-of-scale interval for ~all cases, while sums remain wide
because their missing mass is genuinely unknown. The interval width is an operation
property, predicted by the certificate-support. This is the "when to stop" output: stop
when the interval meets the task's tolerance, not when a scalar confidence crosses a
threshold.

### E20 — AIRA capstone: joint binding and value acquisition

Initial state: header and row labels hidden, 50% of values observed; support-local
operations. Success = a unique known answer equal to gold; cost = header (1) + labels
(n_rows) + each revealed value (1).

| operation | policy | success | cost | cost on success |
|---|---|---:|---:|---:|
| lookup | value only | .016 | 73.5 | 43.7 |
| lookup | binding-first | .404 | 31.7 | 31.0 |
| lookup | **AIRA** | **.398** | **30.4** | 31.2 |
| lookup | all values + labels | .433 | 101.6 | 87.7 |
| lookup | oracle | .433 | 15.3 | 35.4 |
| compare | value only | .016 | 73.7 | 44.3 |
| compare | binding-first | .466 | 34.1 | 31.5 |
| compare | **AIRA** | **.463** | **25.6** | 31.6 |
| compare | all values + labels | .558 | 101.9 | 89.2 |
| compare | oracle | .558 | 25.1 | 45.1 |

Value-only acquisition cannot resolve the row binding (1.6% success). AIRA matches
binding-first success at 5–25% lower cost by revealing labels only when they shrink the
answer set; buying the remaining +5–9 points with all values costs 3–4x. The residual
failures are binding ambiguity (duplicate/empty labels), not the policy.

Command: `python -m src.t105.e20_capstone --max-tables 600 --seeds 2`.
Outputs: `e20_capstone_summary.json`, `e20_capstone.jsonl`.

## 8. E6 — binding acquisition policy on natural tables

**Design.** Values are complete; binding evidence is hidden. The sequential influence policy
reveals the column header (cost 1) because every operation needs it, then reveals row labels
only if they reduce the answer set, and stops when the answer set is a singleton containing
the gold answer. Baselines: header only, both always, labels first, and an oracle that picks
the cheapest subset of {header, labels} yielding a unique correct answer. 1,407 tables /
33,773 cases.

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e6_binding_policy \
  --limit 4000 --max-tables 1500
```

Outputs: `e6_summary.json`, `e6_binding_policy.jsonl`, `e6_run.log` (99.8 s).

**Result (success / cost / label-acquisition rate):**

| operation | oracle success | oracle cost | policy success | policy cost | both cost | label rate |
|---|---:|---:|---:|---:|---:|---:|
| lookup | .476 | 27.3 | .476 | 27.5 | 28.4 | .964 |
| diff | .466 | 27.3 | .466 | 27.5 | 28.4 | .962 |
| ratio | .455 | 27.5 | .455 | 27.7 | 28.5 | .978 |
| compare | .628 | 26.5 | .628 | 27.0 | 28.4 | .608 |
| max | .661 | 1.0 | .661 | 0.8 | 28.2 | .000 |
| top2diff | .679 | 1.0 | .679 | 0.8 | 28.2 | .000 |
| sum | .649 | 1.0 | .649 | 0.8 | 28.2 | .000 |
| mean | .649 | 1.0 | .649 | 0.8 | 28.2 | .000 |
| count | .870 | 1.0 | .870 | 0.3 | 28.2 | .000 |

**Result.** The policy matches the oracle's success and near-oracle cost on every
operation. It acquires row labels for 96–98% of row-cell cases (where they are necessary)
and for 0% of order-statistic/aggregate cases (where they are irrelevant), saving ~27
binding units per case versus "both always" with no accuracy change. The residual failure
(success .46–.87) is vocabulary ambiguity in the natural tables: with unique header and row
labels the binding is unique (E2), but many tables repeat or omit labels, so no acquisition
can make the answer unique. The correct action there is abstention, which the policy takes.

## 9. E7 — partial identifiability of the pivotal block

**Question.** The earlier block test used raw observed features and found AUC 0.519 for
"block contains the true maximum". That test conflated blocks whose maximum was already
observed (no acquisition needed) with blocks whose pivotal value was missing. It also used
raw block means, which are not comparable across tables.

**Design.** 3,000 column instances; 40% observed; label = block contains a **missing**
top-k value (so acquisition is actually required); features add within-table rank of the
observed block mean, observed min/max/std/fraction, block position, row-label tokens
(`total/sum/mean/overall`), header `%`/rate tokens, label diversity. Document-disjoint
logistic regression.

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e7_block_predictability \
  --max-instances 3000
```

Outputs: `e7_block_predictability.json`, `e7_missing_run.log` (19 s).

**Result.**

| target | positive rate | AUC model | AUC position | top single feature |
|---|---:|---:|---:|---|
| missing max block | .182 | **.649** | .491 | within-table mean rank .598 |
| missing top-2 block | .204 | **.655** | .480 | within-table mean rank .599 |

The pivotal block is **partially identifiable**: within-table rank of observed block mean is
a real signal (AUC .598 alone), and the model reaches .65. It is far from certain, which is
why the E4 rank policy halves the oracle gap but does not close it. This revises the earlier
chance-level conclusion: acquisition for order statistics is not futile, but content-free
structure alone cannot identify the pivotal cell with high confidence. The method should use
the rank prior to reduce reads and return a calibrated interval for the residual
uncertainty.

### E12 — learned counterfactual influence (follow-up to E7)

**Design.** 3,000 column instances, 40% observed, label = block contains a missing top-k
value. Features: E7's numeric block statistics plus `n_rows`, `n_cols`, global mean/std,
and hashed tokens of the block's row labels and the column header. Document-disjoint
logistic regression. The acquisition-relevant metric is the within-instance rank of the
pivotal block, not global AUC (instance-level features can inflate AUC).

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e12_learned_influence   --max-instances 3000
```

Output: `e12_learned_influence.json`, `e12_run.log` (87 s).

**Result.**

| target | AUC numeric | AUC + text | mean-rank AUC | model rank percentile | mean-rank percentile | model top-1 | mean-rank top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| missing max | .733 | .647 | .598 | .296 | .334 | .366 | .367 |
| missing top-2 | .743 | .685 | .599 | .266 | .291 | .384 | .416 |

The learned model improves mean within-table rank by ~10% relative over the symbolic
mean-rank prior, but text features hurt and top-1 does not improve consistently. The
symbolic rank prior is therefore competitive; a learned counterfactual-influence model is a
small increment, not the main lever. The global AUC (~.74) overstates acquisition value
because instance-level features separate tables rather than blocks.

## 10. E9 — why unconditional acquisition harms: binding competition

**Design.** Start from a table state whose full-evidence binding yields a unique correct
answer. Add one artifact: a duplicate header (same header, different values), a uniquely
named header, a duplicate row label, or a uniquely named row. Recompute the answer set over
the consistent bindings. Harm = the answer is no longer a unique correct answer. 27,840
cases over 1,407 tables.

**Command.**

```bash
/home/yzx/doct/artifacts/T061/env/bin/python -m src.t105.e9_harm \
  --limit 4000 --max-tables 1400
```

Outputs: `e9_harm_summary.json`, `e9_harm.jsonl.gz`, `e9_run.log` (2.7 s).

**Result (harm rate):**

| operation | duplicate header | unique header | duplicate row | unique row |
|---|---:|---:|---:|---:|
| lookup | 1.00 | .00 | 1.00 | .00 |
| diff | .92 | .00 | 1.00 | .00 |
| ratio | .94 | .00 | 1.00 | .00 |
| compare | .00 | .00 | .28 | .00 |
| max | 1.00 | .00 | — | — |
| top2diff | .80 | .00 | — | — |
| sum | 1.00 | .00 | — | — |

Gold retention is 1.00 everywhere: the added artifact does not delete the correct answer,
it makes the answer set ambiguous. A binder that selects one candidate then has a
`(|Y|-1)/|Y|` chance of being wrong. Duplicate binding evidence is harmful; unique/value
evidence is not. Compare is immune to header duplication because scaling both operands
preserves the comparison, which is the expected algebraic exception.

This is the mechanism behind T104's "16 fixes / 15 breaks": unconditional acquisition adds
competing headers/rows, not just missing values. E4's value-only acquisition has zero harm;
E2 shows duplicate binding evidence raises the answer set; E9 shows the causal step. The
method consequence is the **binding-preserving merge**: acquisition may only extend a named
role's candidate set, never append unbound pages/headers.

## 11. Natural acquisition capacity on financial statements (E10b)

On the 21 T104 financial cases, the 50 operands used by the formulas have a second
occurrence elsewhere in the document for 29, a value-matching second occurrence for 22, and
a unique matching occurrence for 12. But a verified acquisition policy changes the picture.
Requiring all observed occurrences to agree on one value recovers 10/50 and is wrong on 4;
taking the first occurrence recovers 18/50 and is wrong on 11. Requiring the alternative to
be on a page carrying the same statement title (income/balance/cash-flow) leaves 11
candidates, recovers 5/50, and is wrong on 2. The natural conclusion is that re-acquisition
of missing financial operands is limited and verification is necessary but not sufficient:
the financial advantage (24/25) comes from targeted first-pass reading, not repair. For the
remaining operands the correct action is abstention or an interval.

Commands: `python -m src.t105.e10b_fin_redundancy`; `python -m src.t105.e11_fin_verified`.
Outputs: `e10_fin_redundancy_summary.json`, `e11_fin_verified_summary.json`.

### E8 — natural row-cell pilot (boundary)

The 46 PubTables-QA row-cell questions were re-parsed with POTATR (46/46 grids cached) and
run through the binding certificate. Results:

| stage | answered | correct | precision |
|---|---:|---:|---:|
| certificate | 15 | 6 | .40 |
| acquisition | 13 | 7 | .54 |
| top-1 (certificate) | 10 | 1 | .10 |
| top-1 (acquisition) | 6 | 0 | .00 |

The T104 baseline on the same questions is 15 answered / 7 correct. Acquisition matches the
baseline's 7 correct but does not exceed it, and top-1 selection is unreliable. The parsed
row labels concatenate values from the leftmost columns and repeat across rows, so the
candidate set is large and the binding is not identifiable from the parse. This is a
parser/label-extraction boundary, not evidence that the binding policy is wrong: E6, on
1,407 of the same natural tables with clean vocabulary, matches the oracle subset choice.
End-to-end row-cell needs better row-label extraction before the acquisition gain can be
measured. A follow-up (E8b) scores every column as a candidate row-label column by question
coverage; the selected column changes in 16/36 non-empty grids, but gold-in-set stays 4/36
and top-1 stays 0/36. The bottleneck is fragmented row/cell parsing, not the label column
alone. Command: `python -m src.t105.e8_rowcell_binding`; grids in
`research/results/T105/rowcell_grids/`; E8b in `e8b_label_column_summary.json`.

### E13 — algebraic constraints are domain-specific

On 6,352 numeric column instances, a row labeled total/sum/overall exists in 14.5%, but it
actually equals the sum of the other rows in only **2.0%**; a %-headed column sums to a
whole (100 or 1) in **0.2%**; values are monotone in row order in **12.3%**. Where the total
identity holds, the total row closes a sum exactly even with 50% of the other cells deleted
(exact rate 1.0 over 640 masks); where a column is monotone, the endpoint gives the max
(1.0 over 3,910 masks), but monotonicity is known from the full values, not from a sound
observable certificate.

The scope conclusion is that algebraic redundancy is **domain-specific**. Financial
statements expose accounting identities; general scientific tables rarely do. This is why
the financial instantiation (24/25) is strong while general-table sums need closure or
intervals, and it warns against building the method around total/percentage constraints that
appear in only 0.2–2% of general columns.

Command: `python -m src.t105.e13_structure`. Output: `e13_structure.json`.

### Paired natural comparisons (document-clustered)

Merging the method and VLM outputs on the same questions, with rounding-aware numeric
scoring, document-clustered bootstrap intervals, and exact McNemar tests:

| family | n | docs | method | VLM | diff | 95% CI | McNemar b/c | p |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| order statistics | 28 | 17 | .821 | .036 | +.786 | [.556, .941] | 22/0 | <1e-4 |
| financial ratios | 15 | 6 | .933 | .067 | +.867 | [.600, 1.000] | 13/0 | .00024 |
| row-cell | 17 | 10 | .412 | .059 | +.353 | [-.071, .667] | 7/1 | .070 |

The order-statistic and financial advantages are large and paired-significant; the row-cell
advantage is suggestive but not significant, consistent with the parser/interface boundary.
Command: `python -m src.t105.natural_paired`. Output: `natural_paired.json`.

### Natural result statistics (document-clustered)

The natural families are small and clustered by document. Recomputing the headline numbers
from the committed T104 per-question files with a document-level bootstrap:

| family | n | correct | docs | rate | 95% CI |
|---|---:|---:|---:|---:|---|
| order statistics (extremes) | 30 | 23 | 19 | .767 | [.524, .923] |
| order statistics (top-2 subset) | 23 | 19 | 14 | .826 | [.579, 1.000] |
| simple column sums | 40 | 4 | 22 | .100 | [.000, .273] |
| row-cell, POTATR | 46 | 7 | 25 | .152 | [.000, .326] |
| row-cell, gold cells | 46 | 15 | 25 | .326 | [.152, .500] |

The order-statistic advantage is large but its interval is wide; the sum result is only
4/40 (4/6 among answered). The controlled law and certificate frontier carry the mechanism
claim; the natural results are supportive, not decisive. The paper must report these
intervals, not only point estimates. Command: `python -m src.t105.natural_stats`. Output:
`natural_stats.json`.

### E8c/E8d — learned selection versus the cell interface (correction to T104)

T104 reported the learned row/role model's natural transfer as 13/46 (28.3%). That number
is the count of value-correct answers through the **parsed grid**, not the model's role
selection accuracy. Decomposing the same predictions:

| pipeline | cell interface | answered | correct |
|---|---|---:|---:|
| LLM plan (T104 baseline) | POTATR grid | 15 | 7 |
| learned selection (T104 transfer) | POTATR grid | 14 | 6 |
| learned selection | gold `cell_values` annotation | 20 | 15 |
| LLM plan + gold cells (T104) | gold `cell_values` | 20 | 15 |

On the 20 questions with a clean gold operation, the learned model's selection is **13/20
exact (65%)** and **15/20 tolerant (75%)** across row_a, row_b, column and op. With the gold
cell interface it reaches the same 15/46 gold-cell ceiling as the T104 pipeline; with the
POTATR grid it falls to 6/46. The gap between 15/46 and 6/46 is the **cell interface**, not
the learned role model.

Binding-match confidence does not repair the parsed interface: thresholding the row-label
and column-header match scores from .5 to .9 leaves precision at .43 (14 answered, 6
correct). The parser selects wrong cells with high label scores. A structural constraint —
requiring the two named rows to share a label column and the value to come from a different,
header-matched column (E8e) — gives 16 answered / 7 correct (precision .44), no better than
the unconstrained interface. Structural verification (the gold cell annotation) or a better
cell extractor is required; scalar or label-column heuristics are not a certificate.

A content-based native-text reader (E19) tests whether the page indices are the problem. They
can be: PMC10349269's "Daci" row is on PDF page 5 while the annotation points to page 7.
Searching every page for the row label and the header x-position fixes that question
(diff 15) but fails generally — 9 answered / 1 correct over 46. The remaining failures are
column-boundary and wrapped-row assignment, which need a table-structure model, not a text
heuristic. The row-cell interface is a genuine open problem; the gold-cell ceiling remains
15/46.

The natural row-cell ceiling is 15/46 for this candidate set because only 20/46 questions
have a clean operation/cell annotation, and the annotation conventions (numeric row IDs,
composite headers, transposed tables) differ from the model's label vocabulary. This
reframes the learned-compiler route: the model is viable; the next requirement is a
binding-preserving cell interface (or a larger clean annotation), not more role training.
Commands: `python -m src.t105.e8c_learned_interface`; `python -m src.t105.e8d_gold_interface`.
Outputs: `e8c_learned_interface_summary.json`, `e8d_gold_interface_summary.json`.

### E14 — answer-set stability is not a sufficiency signal on general QA

The general-QA analogue of the influence certificate is: answer with k=1,2,3,6 retrieved
pages; if all four answers agree, the answer set is invariant and the system may stop. On
the 40-question MMLongBench dev panel, 10/40 questions are stable across all four budgets.
Stable answers are correct 30% of the time; unstable answers are also 30% correct at k=2.
Answer-set stability therefore does not certify an answer, consistent with T104's boundary
that semantic missingness is not recoverable by acquisition. The certificate needs a typed
artifact, not reader agreement.

Command: `python -m src.t105.e14_answer_stability`. Output: `e14_answer_stability.json`.

### E17 — full simple-sum family (boundary)

T104's sum result used 40 questions. The clean simple-sum family — numeric answer, no
condition, evidence pages available — has **52** questions (the 85 regex matches include
conditional/ambiguous cases). Re-parsing all 52 with POTATR and selecting the named column
with a heuristic plus a Qwen2.5-VL-3B fallback:

| selector | n | answered | correct | precision |
|---|---:|---:|---:|---:|
| heuristic | 10 | 5 | 0 | .00 |
| 3B LLM | 42 | 9 | 1 | .11 |
| all | 52 | 14 | 1 | .07 |

Raw full-family sums are not viable: 1/52 correct, 15 answered. The selector is not the
confound — on the 11-question overlap with the T104 9B run, the 3B selects the same column
in 9/11 — the bottleneck is grid value extraction and closure. This confirms the T104
conclusion: for complete-column sums the correct output is a closure certificate (4/40 at
100% precision) or an interval, not a raw sum. The full-family number also corrects the
denominator: the clean simple-sum family is 52, not 85; T104's 40 covers 77% of it.

Deviation: the 9B bf16 loader OOMs on the shared GPU and transformers 5.3 requires
bitsandbytes ≥0.46.1 (installed: 0.45.5), so the fallback selector is Qwen2.5-VL-3B. The
9/11 overlap agreement bounds the selector change; this is reported, not hidden.

Command: `python -m src.t105.e17_sum_scale --parse` then
`python -m src.t105.e17_sum_scale --force-llm`. Outputs: `e17_sum_scale.json`,
`e17_sum_scale_summary.json`, grids in `research/results/T105/sum_grids/`.

### E21 — benchmark-version correction: the QA images, not the PMC PDFs

The PubTables-QA annotations, the released page images (`images/{doc}/page_i.jpg`), and the
question metadata are internally consistent. The PMC OA PDFs used by T104 are a different
pagination/version: for PMC10349269 the "Daci" row is on image page 6 and annotation page 6,
but on PDF page 5; the annotation bbox at page 6 lands on a different table in the PDF. This
invalidates T104's parsed row-cell number (7/46) as a measure of the task.

Running a schema-guided Qwen2.5-VL-3B on the **released QA images** (the question names the
rows and column; the VLM extracts the two values; the operation is executed
programmatically):

| pipeline | evidence | correct / 46 | accuracy | 95% CI | vs POTATR (b/c, p) |
|---|---|---:|---:|---|---|
| T104 POTATR | PMC PDFs (wrong version) | 7 | .152 | [.000, .302] | — |
| T104 gold cells | annotation values | 15 | .326 | [.167, .480] | 8/0, .0078 |
| **E21 full page** | **released QA images** | **18** | **.391** | **[.255, .532]** | **14/3, .0127** |
| E21 gold table crop | QA images + gold table bbox | 20 | .435 | [.262, .604] | 15/2, .0024 |

The full-page QA-image pipeline is deployable and gives a paired +23.9 points over the
T104 parsed baseline (14 wins / 3 losses, p=.013). The gold-table crop adds 2 questions and
is not significantly better than full page (7/5, p=.774). The QA-image pipeline **exceeds the
15/46 gold-cell annotation ceiling**, so that ceiling was annotation coverage, not a task
limit: the VLM reads values outside the annotation's used-cell set.

The schema is the lever: the VLM is asked only for the two named values (no arithmetic),
and the difference/ratio is computed. This is AIRA's `R_support` instantiation on the
correct evidence. It also supersedes the E8/E8c/E8d interface discussion: those results
describe the wrong-PDF pipeline; the right fix is to use the benchmark's own images.

![Row-cell versions](../paper/figures/fig5_rowcell_versions.png)

Commands: `python -m src.t105.e21_vlm_images` (full page);
`python -m src.t105.e21_vlm_images --crop-table`; `python -m src.t105.e21_analysis`.
Outputs: `e21_vlm_fullpage.json`, `e21_vlm_crop.json`, `e21_analysis.json`.

### E22 — two-view verification certificate

The E21 pipeline can read the two values from two evidence views: the full page and the gold
table crop. If the two computed answers agree, the system accepts; otherwise it abstains or
acquires another view. This is AIRA's verify-before-accept rule with no gold answer.

| policy | coverage | precision | 95% CI |
|---|---:|---:|---|
| answer when the two views agree | 17/46 (.370) | **.765** (13/17) | [.533, .944] |
| always answer (full page) | 46/46 | .391 | — |
| always answer (table crop) | 46/46 | .435 | — |

The risk-coverage curve (sorted by the relative distance between the two views) is monotone:
at 50% coverage precision is .652 (full) / .565 (crop); at 74% it is .471; at 100% it falls
to .391/.435. The two-view agreement certificate therefore doubles precision at 37%
coverage. It is a natural, content-free stopping rule: the system does not know the missing
content, but disagreement between two evidence views signals insufficiency.

![Two-view certificate](../paper/figures/fig6_two_view.png)

Command: `python -m src.t105.e22_two_view`. Output: `e22_two_view.json`.

### E23 — gold table structure re-evaluation of the natural families

All 362 PubTables-QA documents have full PubTables-v2 `grid_con` tables locally. Selecting
the question's column from the gold grid and computing the operation gives a
table-structure ceiling with no PDF pagination or parser:

| family | n | answered | correct | accuracy | precision |
|---|---:|---:|---:|---:|---:|
| order statistics | 30 | 27 | 24 | .800 | .889 |
| simple sums (all values) | 29 | 17 | 17 | .586 | 1.000 |
| subset/conditional sums | 11 | 11 | 0 | .000 | .000 |
| all sums | 40 | 28 | 17 | .425 | .607 |

The order-statistic result (24/30) is consistent with T104's 23/30, so that family is
version-robust. The sum result is not: T104's 4/40 (10%) was parser/version-limited; with the
gold structure, **simple all-value sums are 17/29 (58.6%, precision 1.0 on the answered
set)**, while subset/conditional sums are 0/11 by construction (summing all values is the
wrong operation). The remaining order-stat errors are column identity/format (3 unanswered
header matches; 3 wrong: a specific-pair question, a duplicate column, and an "Age range"
column whose values are ranges).

Implication: the natural tasks are well-posed; the bottleneck is table structure, column
identity, numeric formats and condition/scope — exactly the `R_mass`, `R_filter` and binding
regimes. A parser that recovers the grid would turn the simple sums from 10% to ~59% and the
subset sums into a condition-parsing problem.

Command: `python -m src.t105.e23_gold_grid`. Output: `e23_gold_grid.json`.

### E24 — multi-view consensus certificate

Three independent evidence views: Qwen2.5-VL-3B on the full page, 3B on the table crop, and
Qwen3-VL-8B on the table crop. Policies answer always, on a 2-of-3 majority, or only when
all three agree.

| policy | coverage | correct | precision |
|---|---:|---:|---:|
| 3B full page | 1.00 | 18/46 | .391 |
| 3B table crop | 1.00 | 20/46 | .435 |
| 8B table crop | 1.00 | 22/46 | .478 |
| two-view (3B full + 3B crop) | .370 | 13/17 | .765 |
| **2-of-3 majority** | **.500** | **19/23** | **.826** |
| 3-of-3 unanimous | .261 | 10/12 | .833 |

The 2-of-3 consensus dominates the two-view certificate: it doubles coverage (50% vs 37%)
while improving precision (82.6% vs 76.5%), and nearly matches unanimous precision at twice
the coverage. A third view resolves disagreements that the two 3B views could not. This is a
natural, content-free stopping rule: answer when independent evidence views agree; otherwise
abstain or acquire another view.

![Consensus frontier](../paper/figures/fig7_consensus.png)

Command: `python -m src.t105.e24_consensus`; 8B view:
`python -m src.t105.e21_vlm_images --crop-table --model Qwen3-VL-8B-Instruct --max-width 700
--out e21_vlm_crop_8b`. Outputs: `e24_consensus.json`, `e21_vlm_crop_8b.json`.

### E27 — learned-schema-guided extraction (negative)

The T104 3B role model predicts (row_a, row_b, column, op) for the 46 natural questions.
E27 gives the 8B crop reader those predicted roles explicitly instead of the raw question.

| pipeline (same 42 questions) | correct | accuracy |
|---|---:|---:|
| raw question, 8B crop | 21 | .500 |
| learned schema, 8B crop | 17 | .405 |

Paired: 5 wins / 9 losses for the learned schema, p=.424. The learned compiler does not add
end-to-end value once the images are correct: its 75% selection is below the VLM's own
question grounding, and explicit wrong roles hurt. The lever is the evidence interface, not
the learned role model.

Command: `python -m src.t105.e27_learned_schema`. Outputs: `e27_learned_schema.json`,
`e27_learned_schema_summary.json`.

### E28 — learned sufficiency certificate from view agreement

A logistic model learns the probability that the consensus answer is correct from
view-agreement features only (agreeing-view count, pairwise value distances, value spread,
image count, magnitude). Leave-one-document-out predictions over the 46 questions give
**AUC .8705**. The risk–coverage frontier is finer than the hard 2-of-3 rule:

| coverage | .196 | .283 | .391 | .500 | .587 | .739 | 1.000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| learned accuracy | .778 | **.846** | .833 | .826 | .704 | .588 | .457 |

The hard 2-of-3 rule is .826 at .50 coverage. The learned certificate reaches .846 at 28%
coverage and matches the hard rule at 50%; it provides a calibrated ranking of borderline
cases rather than a fixed majority. This is a positive learned sufficiency component: the
agreement signal is learnable without gold content.

Command: `python -m src.t105.e28_learned_certificate`. Output: `e28_learned_certificate.json`.

### E29 — deployable MinerU parser on the released QA images (order statistics)

MinerU2.5-1.2B parsed the released QA page images for the 30 order-statistic questions into
table HTML; the named column was selected and the operation computed. This is a deployable
parser on the **correct** image version, not the gold grid.

| pipeline | evidence | correct / 30 |
|---|---|---:|
| T104 POTATR | PMC PDFs | 23 |
| gold grid (E23) | PubTables-v2 structure | 24 |
| **MinerU** | **released QA images** | **21** (24 answered) |

The deployable parser is 3 questions below the gold-grid ceiling; the remaining errors are
column identity/format (a "Participants" column with no numeric cells, an "Age and gender"
column whose values are composite, an "Age range" column, and a numeric header matched as a
column), consistent with E23. The order-statistic family is therefore robust across
parsers and versions; column identity is the residual bottleneck.

Command: `python -m src.t105.e29_mineru_order --parse` then `python -m
src.t105.e29_mineru_order`. Outputs: `e29_mineru_order.json`, grids in
`research/results/T105/mineru_qa/`.

### E30 — deployable MinerU parser on the released QA images (sums)

The same MinerU2.5 parse over the 40 sum questions' released QA images:

| pipeline | evidence | simple sums | all sums |
|---|---|---:|---:|
| T104 parsed | PMC PDFs | — | 4/40 (.10) |
| **MinerU** | **released QA images** | **10/29 (.345)** | **10/40 (.25)** |
| gold grid (E23) | PubTables-v2 structure | 17/29 (.586) | 17/40 (.425) |

Subset/conditional sums are 0/11 for MinerU, as expected: summing the whole column is the
wrong operation. The deployable parser more than doubles the parsed sum number (4→10/40) but
remains below the gold-grid ceiling; the residual gap is column identity (merged/duplicate
headers, composite cells) and numeric formats.

Command: `python -m src.t105.e30_mineru_sum --parse` then `python -m
src.t105.e30_mineru_sum`. Outputs: `e30_mineru_sum.json`, grids in
`research/results/T105/mineru_sum_qa/`.

### E31 — resolution-guided multi-view consensus (four views)

A fourth view is acquired at higher resolution: Qwen3-VL-8B on the table crop at 900 px.
The single-view and consensus results:

| policy | coverage | correct | precision |
|---|---:|---:|---:|
| 3B full / 3B crop / 8B-700 / 8B-900 | 1.00 | 18 / 20 / 22 / 25 | .391 / .435 / .478 / .543 |
| 2-of-3 (3B full + 3B crop + 8B-700) | .500 | 19/23 | .826 |
| 2-of-4 plurality | .783 | 26/36 | .722 |
| **3-of-4 majority** | **.413** | **17/19** | **.895** |
| 4-of-4 unanimous | .239 | 9/11 | .818 |

The higher-resolution view is the best single reader (25/46, 54.3%) and expands the
coverage–precision frontier: 3-of-4 agreement reaches 89.5% precision at 41% coverage, while
2-of-4 provides a high-coverage option (78% at 72.2%). This is a natural active-acquisition
policy: acquire a higher-resolution view and answer only when independent views agree.

![Four-view consensus](../paper/figures/fig8_consensus4.png)

Command: `python -m src.t105.e21_vlm_images --crop-table --model Qwen3-VL-8B-Instruct
--max-width 900 --out e21_vlm_crop_8b900`; `python -m src.t105.e31_consensus4`. Outputs:
`e21_vlm_crop_8b900.json`, `e31_consensus4.json`.

### E32 — sequential, cost-aware view acquisition

Views are acquired in a chosen order and the policy stops as soon as a unique majority
agrees. `seq_a` starts with the two 3B views, adds 8B-900 on disagreement, and adds 8B-700 if
still split.

| policy | coverage | precision | mean views |
|---|---:|---:|---:|
| 3B full + 3B crop only | .370 | .765 | 2.00 |
| **seq_a / seq_b** | **.783** | **.722** | **3.09** |
| all 4 views, plurality (2-of-4) | .783 | .722 | 4.00 |
| all 4 views, majority (3-of-4) | .413 | .895 | 4.00 |

The sequential policy matches the all-four-view plurality exactly (78.3% coverage, 72.2%
precision) while acquiring **3.09 instead of 4 views** (−23%). It answers after two views on
the 17 agreeing questions, then spends views only on disagreement. This is a natural
cost-aware acquisition rule: acquire more only when the current views disagree, and stop
when a unique majority is reached.

Command: `python -m src.t105.e32_sequential`. Output: `e32_sequential.json`.

### E33 — natural counterfactual cell deletion

For the 20 questions with clean gold cells, we masked either the two **support** cells (the
cells the operation reads) or two **control** cells (a neighboring row in the same column)
in the released page images, then ran the 8B-900 reader and a 3B crop view.

| condition | answer changed vs unmasked | correct | two-view agreement | precision on agreement |
|---|---:|---:|---:|---:|
| support masked | **20/20 (1.00)** | **0/20 (.00)** | 5/20 (.25) | 0/5 (.00) |
| control masked | 8/20 (.40) | 14/20 (.70) | 9/20 (.45) | 9/9 (1.00) |

The answer is sensitive to the necessary cells: deleting them changes the answer in every
case and destroys accuracy, while deleting neighboring cells preserves the answer in 12/20
and leaves 70% accuracy. The two-view agreement certificate abstains more under support
deletion (75% vs 55%) but **agrees on a wrong answer in 5/20 cases**, so view agreement is a
useful heuristic, not a sound certificate. A sound certificate needs the typed support
(Propositions 3–4), not reader consensus alone.

Commands: `python -m src.t105.e33_counterfactual --make-masks`;
`--run 8b`; `--run 3b`. Outputs: `e33_masks.json`, `e33_8b.json`, `e33_3b.json`,
`cf_images/` (regenerated by `--make-masks`).

### E34 — learned necessary-evidence predictor

Task: given a question and a candidate cell (row label, column header, position), predict
whether the cell is in the operation's support. Supervision: the T104 synthetic row-cell
questions (target cells positive, sampled others negative). Features use only the question
text and the table's labels/positions, never the cell value.

| evaluation | n | AUC | accuracy |
|---|---:|---:|---:|
| synthetic, held-out documents | 2,737 | .9988 | .9879 |
| **natural E33 cells** | 151 (32 positive) | **.8868** | **.8609** |

Necessary evidence is learnable from question + table structure and transfers to natural
support/control cells (AUC .887). It is a **ranking/verification** signal, not a replacement
for the reader: E27 showed that giving the learned schema to the VLM is not better than the
raw question. Used together, E28 (when is the evidence sufficient, AUC .87) and E34 (which
cells are necessary, AUC .89) cover the two learned halves of the certificate.

Command: `python -m src.t105.e34_necessary_cells`. Output: `e34_necessary_cells.json`.

### E35 — decision value is not necessity on natural columns

The literature scan (2026-12-20) makes relevance, necessity, sufficiency and decision value
distinct objects. This experiment measures decision value on natural columns: with all other
cells observed, reveal one missing cell and ask whether the operation's answer changes. The
**sound possible-influence test** asks whether any feasible value in the cell's range would
change the answer; it never reads the hidden value.

Data: 27 natural order-statistic columns (17 documents; three of the 30 questions have no
matching grid column) and 28 natural simple-sum columns (14 documents; 12 of 40 have no
matching column). 1,322 order-stat cells and 2,029 sum cells. One deletion at a time.

| operation | questions | cells | pivotal rate | sound acquisition | oracle-bound acquisition | empirical-bound acquisition | empirical FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| max−min (range) | 4 | 185 | .032 | 1.000 | **.032** | .000 | **1.000** |
| max−second (top-2) | 12 | 695 | .033 | 1.000 | .987 | .986 | .043 |
| max/second (ratio) | 11 | 442 | .048 | 1.000 | 1.000 | .998 | .048 |
| sum | 28 | 2,029 | .965 | 1.000 | 1.000 | 1.000 | .000 |

Key numbers:

- **Necessity is universal, decision value is sparse.** For order statistics every cell is in
  the typed support, but only **3.8%** are pivotal when revealed. The sound test flags 100%:
  without a bound, any unobserved cell could be the extremum.
- **An oracle column bound prunes only 14% for top-2/ratio** (98.7–100% still acquired).
  The reason is algebraic: a cell can change a top-2 answer whenever it could exceed the
  second maximum, and the true maximum is an upper bound for every cell.
- **max−min is the exception.** Its certificate-support is the two extremes; an oracle column
  range prunes to 3.2% with zero false negatives. An *empirical* bound (max of the observed
  cells) prunes everything but misses 100% of the real changes — the hidden maximum is
  exactly the cell the empirical bound excludes. Sound pruning needs a domain cap, not an
  observed statistic.
- **Sums are irreducible.** 96.5% of cells change the sum; no bound prunes anything. This is
  the mass-dependent regime, and it is why the correct output is closure or an interval.
- The domain-cap policy (percentage/year columns) prunes ~0.3% overall: natural columns
  rarely have an observed value at the cap, so a codomain constraint alone is weak.

Interpretation: a sound content-free decision-value test is useful only when the
certificate-support is sparse (support-local, max−min with a real cap). For top-2 and sums
it collapses to necessity. Existing relevance/sufficiency methods that claim to stop on
order statistics are therefore either using a learned risk certificate (not sound) or
acquiring the whole support.

Command: `python -m src.t105.e35_decision_value`. Output: `e35_decision_value.json`.

### E36 — cross-column dependencies give a modest non-sound ranking

If the operation algebra cannot identify the pivotal cell, the table's dependency structure
might: an unread target cell's magnitude is correlated with the other cells of the same row.
For 25 natural order-statistic questions (16 documents, 1,318 rows), the target column is
hidden and rows are ranked by features from the **other** columns only: row position,
row-label/question overlap, and the mean/max/min/sum/std of the row's per-column z-scores.
Leave-one-document-out logistic regression; no target value is a feature.

| target | position AUC | dependency AUC | both AUC | first-pivotal rank fraction (both) | random |
|---|---:|---:|---:|---:|---:|
| argmax | .599 | .619 | **.688** | **.335** | .500 |
| in top-2 | .557 | .550 | .612 | .251 | .500 |

Cross-column dependency adds ~.02–.03 AUC over row position alone and reduces the reads to
find the extremum by ~33% (argmax) / ~50% (top-2) versus random order. This is a real but
modest signal, and it is **not a certificate**: it ranks, it cannot prove that an unread row
is non-pivotal. The residual gap to the oracle (1/n ≈ 2.7%) is large.

Command: `python -m src.t105.e36_dependency_value`. Output: `e36_dependency_value.json`.

**Reads-to-answer (E45).** The rank fraction is not the same as the acquisition benefit:
multiple rows can tie the maximum, so a random order hits a maximum earlier than the unique-
positive rank fraction suggests. Simulating acquisition in ranked order, answering with the
observed maximum (or top-2), gives:

| target | method | mean reads | acc@25% | acc@50% | acc@75% |
|---|---|---:|---:|---:|---:|
| argmax | dependency model | **.335** | **.52** | .68 | **.88** |
| argmax | random | .422 | .48 | .68 | .84 |
| argmax | position | .633 | .20 | .40 | .56 |
| top-2 | dependency model | **.516** | **.32** | **.48** | .68 |
| top-2 | random | .638 | .00 | .40 | .64 |
| top-2 | position | .777 | .00 | .20 | .40 |

The model is best at every budget, but the gain is modest and the 50%-budget accuracy ties
random for the max. Cross-column dependency is a useful **ranking** prior, not a certificate;
the honest claim is "rankable and somewhat cheaper," not "oracle-like."

Command: `python -m src.t105.e45_order_acquisition`. Output: `e45_order_acquisition.json`.

### E37 — the end-to-end ceiling of content-free necessity selection

E34's per-cell AUC .887 does not answer the decision question. On the 46 natural row-cell
questions, we score every annotated candidate cell with the E34 content-free model, take the
top two, and execute the operation with a **perfect reader** (the selected cells' annotated
values). Selection error cannot be repaired downstream, so this is an upper bound on any
reader.

| pipeline | correct | n | accuracy |
|---|---:|---:|---:|
| top-1 cell is a support cell | — | 41 | .610 |
| top-2 recovers both support cells | 15 | 41 | .366 |
| **top-2 + perfect reader** | **10** | **41** | **.244** |
| oracle selection inside the same pool + perfect reader | 12 | 41 | .293 |
| full-page VLM reader (E21) | 18 | 46 | .391 |

Top-2 recovers both support cells in 15/41 questions (46.9% of the 32 questions where both
support cells are in the candidate pool). Even with perfect values, the decision layer is
**below the full-page reader**; the oracle-pool ceiling is also below it, so the annotation
interface — not only the ranker — limits the pipeline. This is the negative boundary of
cell-level acquisition on small evidence spaces: the reader's own grounding is stronger than
a content-free selector, consistent with E27's learned-schema negative.

Commands: `python -m src.t105.e37_selection_ceiling`; `python -m
src.t105.e34_necessary_cells`. Outputs: `e37_selection_ceiling.json`,
`e34_necessary_cells.json`.

### E38 — evidence-space scaling: flat at ten pages, significant at eighteen

The same 46 row-cell questions, the same Qwen2.5-VL-3B, the same prompt, and K same-document
distractor pages (shuffled with the evidence pages). The targeted arm is K=0. The run was
extended to K=16 and 24 after the low-dose arm was non-significant.

| K | images | correct / 46 | accuracy | document-clustered 95% CI | vs K=0 (win/loss; Δ, CI) |
|---:|---:|---:|---:|---|---|
| 0 | 2.1 | 16 | .348 | [.196, .514] | — |
| 2 | 4.1 | 13 | .283 | [.130, .444] | 1/4; −.065 [−.175,.021] |
| 4 | 6.1 | 12 | .261 | [.125, .421] | 2/6; −.087 [−.220,.023] |
| 8 | 10.1 | 12 | .261 | [.122, .409] | 1/5; −.087 [−.205,.000] |
| **16** | **18.1** | **8** | **.174** | **[.041, .333]** | **0/8; −.174 [−.294,−.074]** |
| **24** | **26.1** | **7** | **.152** | **[.039, .286]** | **0/9; −.196 [−.311,−.093]** |

The low doses are directionally negative but individually non-significant; at 18–26 pages
the drop is large, the document-clustered CI excludes zero, and there are **zero wins against
8–9 losses**. A paired permutation Page test for an ordered alternative gives
`p_decreasing ≈ 1e-4` (10,000 permutations; the minimum attainable). The evidence-space law
therefore holds at a genuinely long context but has a **threshold between 10 and 18 pages**:
below it the 3B reader is robust to same-document distractors, above it targeted reading has
a clear advantage.

Command: `python -m src.t105.e38_context_scaling --ks 0,2,4,8 --device cuda:0`; high dose
`--ks 16,24 --out e38_context_hi`; analysis `python -m src.t105.e38_trend`. Outputs:
`e38_context_scaling.json`, `e38_context_hi.json`, `e38_trend.json`.

**Hard distractors (table/evidence pages).** The random distractors are arbitrary
same-document pages. Sampling instead from the document's table/evidence pages (the pages
other questions annotate) changes the curve:

| K | hard | random | paired Δ (95% CI) | hard wins/losses |
|---:|---:|---:|---|---|
| 8 | **.174** | .261 | −.087 [−.182, .000] | 1/5 |
| 16 | **.217** | .174 | +.043 [.000, .115] | 2/0 |

Related table pages are not pure noise: at K=8 they hurt more than random pages, but at K=16
they help. The evidence-space law is therefore about **unrelated context**, not page count
alone; a real system should keep related pages and drop unrelated ones. This is consistent
with the E36 finding that cross-column structure carries a usable, if modest, signal.

Command: `python -m src.t105.e38_context_scaling --hard --ks 8,16 --device cuda:0 --out
e38_hard`; analysis `python -m src.t105.e38_hard_analysis`. Outputs: `e38_hard.json`,
`e38_hard_analysis.json`.

### E39 — the general reader baseline: schema and execution are the lever

The regime-specific arms in E21/E29/E30 give the reader a schema (extract two named values)
or a parser (select the column, execute the operation). This experiment gives the **same
Qwen2.5-VL-3B, the same page images, and a general answer prompt** on all three families;
the model must locate the evidence and do the arithmetic itself.

| family | n | general reader | schema/parser arm | gain |
|---|---:|---:|---:|---:|
| row-cell | 46 | **4** (.087) | 18 (E21 schema, .391) | +30.4 pp |
| order statistics | 30 | **1** (.033) | 21 (MinerU, .700) | +66.7 pp |
| simple sums | 40 | **0** (.000) | 10 (MinerU, .250) | +25.0 pp |

Removing the operation schema and the programmatic executor drops the same reader by 25–67
points. The model cannot reliably locate and execute multi-cell arithmetic from a general
prompt; the schema/obligation plus the executor is the lever, not the reader. This is the
natural analogue of E27's negative result (giving the learned schema to the VLM did not
help): what matters is the **typed operation and its execution**, not a hint about roles.

Caveat: this baseline is the "read everything and answer" policy, not a tool-using agent
with a scratchpad. A stronger agentic baseline is future work; the comparison isolates the
schema/executor contribution at fixed model and evidence.

**Model scale.** On a 10-question-per-family subset, Qwen3-VL-8B (8-bit) with the same
general prompt scores order 3/10, sum 0/10, row-cell 0/10; the 3B general reader on the same
questions scores 1/10, 0/10, 1/10. Scale improves order statistics slightly but does not
close the gap to the schema/parser arms (21/30, 10/40, 18/46). The general-reader failure is
not a small-model artifact.

Command: `python -m src.t105.e39_general_reader --families rowcell,order,sum`. Output:
`e39_general_reader.json`, `e39_general_reader_summary.json`; 8B subset:
`e39_8b_{order,sum,rowcell}.json` (8-bit via `--load-bits 8`).

### E40 — scaling the obligation compiler to the full 10-K set

T104's financial result is 25 questions on 8 companies. MMLongBench-Doc contains **83**
questions on the same 8 10-K documents. The obligation library was extended with
company-independent common obligations (line-item lookups; working-capital amount distinct
from the sales ratio; ROA alias; interest coverage; debt/EBITDA; debt/assets;
long-term-debt/liabilities; current-liabilities/liabilities; capex/revenue; operating margin
before depreciation; DPO; cash conversion cycle), and role grounding was made
question-aware with multiset token coverage. No per-question formula was added.

| status | n |
|---|---:|
| answered | **49 / 83 (59.0%)** |
| no template | 27 |
| null operand | 3 |
| unmatched role | 3 |
| eval error | 1 |

Numeric agreement on the 49 answered questions (deterministic unit- and rounding-aware
scoring, not judge-scored): **39/49 exact (79.6%)**, 40/49 within 4× the requested rounding
(81.6%). The split is diagnostic: **24/25 (96.0%) on the pre-registered T104 questions** and
**15/24 (62.5%) on the 24 new questions**. The confirmatory set replicates; the new
questions expose the binding/definition boundary below. Per company: Nike 9/9, Best Buy
10/11, Amazon 5/6, Activision 2/2, 3M 1/1, Adobe 1/2, Netflix 4/6, Costco 6/12.

Error taxonomy (the 10 misses):

- **5 Costco debt questions**: the benchmark's "long-term debt" (10,314) includes the
  current portion and debt not on the balance sheet; the balance sheet reports 6,692
  excluding current plus 799 current. "Total debt" (11,407) is likewise not the balance-sheet
  sum. This is a benchmark-definition mismatch, not an arithmetic error.
- **2 Netflix advertising questions**: the income statement line is "Marketing" (824,092
  thousand); the gold answer (714.3) uses a different advertising definition. The role
  binding is unambiguous but the benchmark's definition is not the statement label.
- **1 Amazon DPO** (97.70 vs 97.75) and **1 Adobe ROA** (0.0537 vs 0.053): rounding/average
  convention; the formula is structurally correct.
- **1 Costco buyback** (496 vs 495): a one-unit definitional difference in the repurchase
  line.

Scaling therefore exposes **binding/definition ambiguity, not value or arithmetic**. The
T104 96% was a curated 25-question subset; the full 10-K set gives 59% coverage at 80%
precision, and the residual is exactly the `R_bind` regime. A binding certificate that
abstains when the question's role definition does not match a unique statement line is the
natural next step; it would trade coverage for precision.

**Status of this scale-up.** The additional templates were specified from the question
taxonomy and evaluated on the same questions, so E40 is **exploratory**, not a confirmatory
generalization test. The confirmatory financial result remains T104's pre-registered
25-question set (24/25). E40's value is the denominator and the error decomposition, not a
new headline precision.

**T106 correction (2026-12-21).** A reanalysis splits the 83 questions into the 25
pre-registered T104 questions and the 58 others. The original T104 library (no `EXTRA`, no
question-aware `ground_best`) answers **2/58** of the others (1 correct); the extended
library answers 24/58 (15 correct). The extra 22 answered / 14 correct therefore come from
the newly added hand templates, not from generalisation of the original library. The only
confirmatory financial number is **24/25 (96.0%)**; 49/83 and 15/24 are in-sample
exploratory numbers and must not be presented as held-out scaling. Output:
`research/results/T106/t105_reaudit.json`.

Command: `python -m src.t105.e40_fin_scale`. Output: `e40_fin_scale.json`.

### E41 — matched-evidence comparison: compiler vs general VLM reader

E40's compiler and a general VLM reader can differ for two reasons: they read different
pages, or the compiler composes the answer differently. This experiment removes the first:
the Qwen2.5-VL-3B reader sees **exactly the statement pages the compiler used**, with the
same question and a general answer prompt.

| pipeline (same 49 questions, same pages) | correct | accuracy |
|---|---:|---:|
| obligation compiler | **39** | **.796** |
| general VLM reader, 3B | 7 | .143 |
| general VLM reader, 8B (8-bit) | 10 | .204 |
| general VLM reader, 8B near (±4× rounding) | 12 | .245 |

On identical evidence, the compiler's gain is +65 points over 3B and +59 over 8B; the gap is
not a small-model artifact. The advantage is therefore the
typed obligation, question-aware role grounding and programmatic composition, **not page
acquisition**. The VLM sees the right statement and still fails to select the operand and
execute the formula. This is the cleanest natural evidence for the mechanism: the lever is
the operation schema, not more context or a better retriever.

Caveat: the reader is 3B. T104's 8B reader on gold pages was 2/21 (9.5%), so the gap is not
a small-model artifact, but a same-8B matched-evidence run is the remaining check.

Command: `python -m src.t105.e41_fin_vlm --device cuda:1`. Outputs: `e41_fin_vlm.json`,
`e41_fin_vlm_summary.json`.

### E42 — a regime-routed policy over the three natural families

The arms above are separate. This experiment routes on the **question text only** (sum /
order-statistic / row-cell keywords, no gold answer or family label) and applies the
regime's arm: schema-guided 3B reader for row-cell, MinerU column + exact operation for
order statistics and sums.

| policy (116 questions) | correct | accuracy | model calls / question |
|---|---:|---:|---:|
| general 3B reader, no schema (E39) | 5 | .043 | 1.00 |
| **regime-routed policy** | **49** | **.422** | 0.40 3B + 0.60 parse |
| oracle arm per question | 49 | .422 | — |

Router accuracy is **96.6%**: 44/46 row-cell and 30/30 order questions are routed correctly;
38/40 sums are routed to sum, 2 to "other" (the general fallback). The two row-cell→sum
errors are questions that mention "total" inside a difference question. The policy matches
the best per-family arm on every family (row-cell 18, order 21, sum 10); no fixed arm does.
Document-clustered statistics (48 documents): policy **42.2% [31.7, 52.8]**, general
**4.3% [0.9, 8.8]**, paired delta **+37.9 pp [26.1, 49.0]**, 45 wins / 1 loss.

The cost comparison is not a FLOP-matched one: the policy replaces 70 of 116 3B reads with
MinerU parses, and the row-cell arm still uses the 3B reader. But the direction is clear:
the regime choice, not a stronger reader, is what recovers the table families.

**T106 routing-fallback audit (2026-12-21).** Every row is scored on the full 116-question
denominator. The router sends 2 row-cell questions to `sum` and 2 sum questions to `other`;
the policy falls back to the general reader for those 4. All 4 fallback answers are wrong,
so the 49/116 is not inflated by excluding them; the oracle arm is also 49. Output:
`research/results/T106/t105_reaudit.json`.

**The numeric router is learnable (E46).** A softmax classifier on hashed word
unigrams/bigrams (1,343 features), trained and tested **leave-one-document-out** over the 48
documents, reaches **96.6% (112/116)**, exactly matching the keyword router; the confusion is
the same four row-cell→sum questions (difference questions that mention "total"). The
majority-class baseline is 39.7%. Numeric operation routing is therefore not the compiler
bottleneck; the open problem is free-form/semantic questions that do not compile to a typed
operation. E25/E26's negative results were on the full 2,086-question, 11-class router with
teacher labels, not this in-scope taxonomy.

Command: `python -m src.t105.e46_learned_router`. Output: `e46_learned_router.json`.

Command: `python -m src.t105.e42_regime_policy`. Output: `e42_regime_policy.json`.

### E43 — the VLM cannot replace the parser for column extraction

The parser arms use MinerU to extract the column. A fair objection is that the VLM was never
asked to do the same extraction; E39 asks for the final answer directly. This experiment asks
the same Qwen2.5-VL-3B to list every numeric value in the question's column; the operation is
then executed programmatically. Subset: the first 10 order-statistic and first 10 sum
questions.

| family | n | listed any values | correct after execution |
|---|---:|---:|---:|
| order statistics | 10 | 6 | **0** |
| sums | 10 | 3 | **0** |

The VLM's value lists are incomplete or noisy (e.g., 25 listed values for a column whose
max−second answer is 4, computed 19); on sums it often lists no values at all. The parser is
doing real extraction work, not just duplicating the reader. This closes the "the VLM could
have listed the column itself" objection; the remaining gap is the extraction interface, not
the operation.

Command: `python -m src.t105.e43_vlm_column --device cuda:1`. Output:
`e43_vlm_column.json`, `e43_vlm_column_summary.json`.

### E44 — text modality does not explain the financial gain

E41 gave the VLM the compiler's page **images**. The compiler also has the native text layer,
so a reviewer can ask whether the gain is modality rather than composition. This experiment
gives the same Qwen2.5-VL-3B the **text layer of the same pages** and the same general
question.

| pipeline (same 49 questions, same page content) | correct | accuracy |
|---|---:|---:|
| obligation compiler | **39** | **.796** |
| general reader, page images (E41) | 7 | .143 |
| general reader, native page text | 8 | .163 |

Text access does not close the gap: the compiler still gains +63 points over a text reader
with the same evidence. The lever is the typed obligation and programmatic composition, not
the image/text interface.

Command: `python -m src.t105.e44_text_reader --device cuda:0`. Outputs:
`e44_text_reader.json`, `e44_text_reader_summary.json`.

### E47 — semantic page-level influence (pilot)

E33 tested support/control cell deletion on table images. This pilot asks the same question
at the page level on 20 MMLongBench-Doc questions with 1–2 annotated gold pages: run the
reader with all gold pages, with each gold page removed (2-page questions), and with one
non-gold page added.

| condition | 3B | 8B (8-bit) |
|---|---:|---:|
| base correctness with gold pages | 8/20 | 7/20 |
| gold-page removals that change the answer | 16/20 drops | 15/20 drops |
| … of those changes on base-correct questions | **2/16** | **2/15** |
| non-gold page additions that change the answer | 7/20 | 6/20 |
| … of those changes on base-correct questions | **1/7** | **0/6** |

The raw change rate is high, but it is **confounded by base errors**: 14 of the 16 gold-page
changes and 6 of the 7 non-gold changes occur on questions the reader already answered
wrong. The only base-correct two-page question changed its answer under both drops, which is
the one clean influence observation. The 8B reader does not fix this: base accuracy is 7/20,
and 13 of its 15 gold-page changes are on base-wrong questions. The semantic pilot therefore
does not establish page-level decision value with either reader; the base answer is too
unstable. An easier/easier-evidence sample or a substantially stronger reader is required.

Commands: `python -m src.t105.e47_semantic_influence --n 20 --device cuda:0`; 8B:
`PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 python -m
src.t105.e47_semantic_influence --n 20 --device cuda:1 --model
Qwen3-VL-8B-Instruct --load-bits 8 --out e47_semantic_influence_8b`. Outputs:
`e47_semantic_influence*.json`.

### E48 — semantic page influence on a strong-reader lookup sample

E47's random sample was confounded because the base reader was only 35–40% correct. T104's 12
dev lookup questions have a strong 8B base (9/12 judged correct on gold pages), so the same
page counterfactual is cleaner. Base answers come from a same-model 8-bit run; the 8-bit base
is 8/12 by normalized match (9/12 on the bf16 judge), so the analysis uses normalized
correctness.

| condition | count |
|---|---:|
| base correct (normalized) | 8/12 |
| gold-page drops that change the answer | 4/7 |
| … on base-correct questions | **2/5** |
| non-gold page additions that change the answer | 2/12 |
| … on base-correct questions | **0/8** |

The direction is the one decision value predicts: removing a gold page changes a
base-correct answer more often (2/5) than adding a non-gold page (0/8). The sample is small
and the 2/5 vs 0/8 difference is not significant (Fisher p≈.13), so this is a **pilot**, not
a headline. It does show that page-level decision value is measurable when the base reader is
strong enough; E47's failure is a reader-capability boundary, not evidence against the
concept.

Command: `PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 python -m
src.t105.e48_lookup_influence --device cuda:0 --model Qwen3-VL-8B-Instruct --load-bits 8`.
Outputs: `e48_lookup_influence.json`, `e48_lookup_influence_summary.json`.

### E49 — larger semantic page-influence sample (judged)

E48's 12-question pilot was too small. This experiment uses **28 lookup questions** (all 21
with 2–3 gold pages, plus 9 one-page questions) from T104's phase1 dev/confirm sample, the
8B (8-bit) JSON reader, and the standing `gpt-6-luna` judge for base correctness.

| condition | count |
|---|---:|
| base judged correct | 12/28 (42.9%) |
| base correct, multi-page / single-page | 6/16 / 6/8 |
| all gold-page drops that change the answer | 28/40 |
| all non-gold additions that change the answer | 5/28 |
| **base-correct gold-page drops** | **8/14 (57.1%)** |
| **base-correct non-gold additions** | **1/12 (8.3%)** |
| Fisher exact (drop vs add, base-correct) | **p=.0145** |

On questions the reader answers correctly, removing a gold evidence page changes the answer
more than half the time, while adding a non-gold page almost never does. This is the semantic
analogue of E33/E48 and the page-level version of the typed decision-value result: gold pages
are decision-relevant, non-gold pages are mostly inert. The base accuracy is only 42.9%, so
the conditional estimate rests on 12 questions and is wide; the direction and the Fisher test
are the evidence. E47's random sample was underpowered/confounded; E49 shows the concept is
measurable when the base reader is stable enough, and the semantic boundary is reader
capability, not the concept.

Commands: `python -m src.t105.e49_lookup_large --load-bits 8 --device cuda:0`; judge:
`python evaluation/evaluate_responses.py --results_file
research/results/T105/e49_lookup_large_toeval.jsonl --ground_truth_file
/home/yzx/doct/artifacts/data/MMLongBench/samples.json --output_file
research/results/T105/e49_lookup_large_judge.jsonl --model gpt-6-luna --api_key_file
/home/yzx/doct/artifacts/secrets/gpt6luna_key --base_url https://llm-api.net/v1
--add_notanswerable`; analysis `python -m src.t105.e49_analysis`. Outputs:
`e49_lookup_large.json`, `e49_lookup_large_judge.jsonl`,
`e49_lookup_large_analysis.json`.

### E50 — head-to-head with DocLens on the 160 dev questions

T049 ran an adapted DocLens (Qwen3.5-9B, standing gpt-6-luna judge) on 160 MMLongBench-Doc
dev questions: **112/160 (70.0%)**. This experiment runs our general decision policy on
**exactly those questions**: ColPali top-2/top-4 pages, a JSON answer prompt, answer from
top-2 at full coverage, and accept only when top-2 and top-4 agree (sufficiency gate). The
3B arm is complete; the 8B arm is running.

| arm | n | correct | accuracy | agreement coverage | agreement precision | vs DocLens |
|---|---:|---:|---:|---:|---:|---|
| DocLens (T049, 9B) | 160 | 112 | .700 | — | — | — |
| our general policy, 3B | 152 | 50 | **.329** | .632 | .458 | 4 wins / 66 losses; −38.7 pp [−50.0,−31.6] |
| our general policy, 8B | — | — | stopped at 100/160 | — | — | not reported |

By group (3B): single 30/65 vs DocLens 54/70; multi 8/50 vs 33/52; NA 12/35 vs 23/36;
unannotated 0/2 vs 2/2. The 3B reader is far below DocLens on every semantic group.

**Interpretation.** DocLens is the stronger general semantic system by a wide margin. A
simple ColPali-top-2 + reader + agreement gate is not competitive on MMLongBench-Doc. This
is the fair comparison the paper must report: the decision-value layer is **not a general-QA
replacement** for a multi-agent navigator/reader. Its contribution is scoped to typed
questions where the operation and obligation are verifiable (financial 10-K, tables); there
the compiler/regime arms beat same-backbone readers by 59–65 points. On semantic questions
the correct action is to defer to a system like DocLens, or abstain.

The 8B arm was stopped at 100/160 (~47 min) because the shared GPU was at 100% utility from
another user and throughput fell to ~1 min/question; it is not reported. The 3B arm is the
fair head-to-head; the 8B financial/table arms are separate and complete.

Commands: `python -m src.t105.e50_doclens_compare --load-bits 0 --device cuda:1` (3B);
judge with the standing evaluator; analysis `python -m src.t105.e50_analysis`.
Outputs: `e50_doclens_compare*.json`, `e50_doclens_judge*.jsonl`,
`e50_doclens_analysis*.json`.

### E51 — DocLens-style baseline on the 25 financial questions

The compiler's 24/25 needs a competitive typed baseline, not only a single-sample reader.
This experiment runs the DocLens recipe on the same 25 T104 financial questions: a 4-sample
answer sampler at temperature .7 with a concise prompt, followed by a temperature-0
adjudicator, with Qwen3-VL-8B (8-bit) on **exactly the compiler's statement pages**. The
adjudicated answers are judged by the standing gpt-6-luna evaluator.

| pipeline (same 25 questions, same pages, same judge) | correct | accuracy |
|---|---:|---:|
| obligation compiler | **24** | **.960** |
| DocLens-style sampler + adjudicator, 8B | **3** | **.120** |
| single-sample 8B reader (E41 subset) | 10/49 overall; 25 subset lower | — |

The baseline's failures are grounding, not arithmetic: Nike inventory turnover 3.87 vs 3.46,
receivables turnover 1.87 vs 12.35, Activision fixed-asset turnover 0.244 vs 24.26; all four
samples often share the same wrong line/year, so the adjudicator cannot repair them. The
compiler's exact line-item grounding + programmatic composition wins by 84 points on the
typed task. This is the fair head-to-head on the task where the method claims an advantage.

Caveat: the baseline uses an 8B reader while the compiler uses native text; the baseline is
given the same pages and four samples, which is generous on evidence acquisition. The result
does not say a stronger multimodal system could not do ratios; it says the typed compiler is
the right tool when the operation and obligation are verifiable.

Command: `PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 python -m
src.t105.e51_fin_doclens_style --load-bits 8 --samples 4 --max-new-tokens 64`; judge with
the standing evaluator after `fin_to_eval.resolve`. Outputs: `e51_fin_doclens_style*.json`.

### E52 — hybrid router on a mixed 185-question benchmark

The fair comparisons are complementary: DocLens wins general semantic QA (112/160), the
compiler wins financial 10-K (24/25 vs DocLens-style 3/25). This experiment builds the mixed
set—160 general dev questions with DocLens scores and 25 financial questions with
DocLens-style and compiler scores—and evaluates a router that sends typed financial
questions to the compiler and everything else to the semantic arm.

| policy (185 questions) | correct | accuracy |
|---|---:|---:|
| semantic arm on all | 115 | .622 |
| compiler on all | 24 | .130 |
| **oracle router** (subset membership) | **136** | **.735** |
| **keyword router** (10-K + ratio vocabulary) | **135** | **.730** |

The keyword router sends **25/25 financial** questions to the compiler and only **2/160
general** questions to it (both wrong for the compiler). The hybrid−semantic improvement is
+10.8 pp; the document-clustered bootstrap for the oracle hybrid is +6.9 pp [3.1, 20.9].
The gain comes from the 21 financial questions the semantic arm misses.

**Caveat.** The semantic arm on the financial 25 is the DocLens-style sampler/adjudicator
(E51), not the full DocLens; full DocLens on those questions was blocked by the broken local
vLLM/GLIBC environment. The hybrid comparison is therefore conditional on this proxy. Even
so, the composition is the deployment story: a typed compiler as a router target on top of a
strong general navigator, not a replacement for it.

**T106 join/routing audit (2026-12-21).** The two input tables were re-joined on
`(doc_id, question)` instead of list index; all 25 financial rows match (0 unmatched) and the
recomputed totals are unchanged (semantic 115/185, keyword router 135/185, oracle 136/185).
However, the keyword vocabulary was specified on the same 25 financial questions, so this is
not a blind router test; the 2/160 general questions sent to the compiler are both wrong and
are scored as such. Output: `research/results/T106/t105_reaudit.json`.

Command: `python -m src.t105.e52_hybrid_router`. Output: `e52_hybrid_router.json`.

### E53 — cross-task semantic page influence (combined with E49)

E49's 28 lookup questions were extended with 30 count/enumerate/compare/derive questions
(2–3 gold pages, not used by E49), same 8B (8-bit) base/drop/add counterfactual and
gpt-6-luna judge.

| sample | questions | base correct | gold-drop changes | non-gold-add changes | Fisher p |
|---|---:|---:|---:|---:|---:|
| E49 lookup | 28 | 12 | 8/14 | 1/12 | .0145 |
| E53 cross-task | 30 | 7 | 15/17 | 2/7 | .0086 |
| **combined** | **58** | **19** | **23/31 (74.2%)** | **3/19 (15.8%)** | **.0001** |

By task (base-correct drops): derive 20/20, count 16/22, compare 6/10, enumerate 9/11;
non-gold additions are 3/19 overall. The page-level decision-value pattern—gold pages
pivotal, non-gold pages mostly inert—generalizes across lookup, count, enumerate, compare
and derive when the base reader is correct. The semantic boundary is reader capability (base
accuracy 19/58), not the concept, and the sample is now large enough for a significant test.

Commands: `python -m src.t105.e53_semantic_large --load-bits 8 --device cuda:0`; judge with
the standing evaluator. Outputs: `e53_semantic_large*.json`, `e53_semantic_large_judge.jsonl`.

### E54 — closed-list learned template selection

T104's free-form compiler is 8/21 (38.1%): the model must invent the formula and operands.
This experiment separates template selection from generation: Qwen3-VL-8B (8-bit, text-only)
is given the closed list of the hand library's templates (name + formula) and must choose
one per question; execution is the same deterministic grounding/executor.

| compiler layer (25 financial questions) | correct | accuracy |
|---|---:|---:|
| hand regex template selection | 25/25 | 1.000 |
| **learned closed-list template selection, 8B** | **23/25** | **.920** |
| free-form formula compilation (T104, 9B) | 8/21 | .381 |

The learned selector matches the hand matcher on 23/25; with correct selection the executor
is the same hand compiler (24/25). The constrained compiler layer is therefore learnable;
the open problem is **unconstrained formula invention**, not template routing. This is the
constructive counterpart to E46's 96.6% numeric operation router.

Command: `PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 python -m
src.t105.e54_template_selector --load-bits 8`. Outputs: `e54_template_selector*.json`.

### E55 — 8B head-to-head on a 40-question subset

The full 160-question 8B arm was too slow on the shared GPU (stopped at 100/160). This
subset runs the first 40 DocLens formal questions with Qwen3-VL-8B (8-bit), ColPali
top-2/top-4 and the same judge.

| arm (40-question subset, 38 matched) | correct | accuracy | agreement coverage / precision |
|---|---:|---:|---|
| DocLens (T049, 9B) | 25 | .658 | — |
| our general policy, 8B | **19** | **.500** | .605 / .609 |
| our general policy, 3B (full 160) | 50 | .329 | .632 / .458 |

Paired delta 8B − DocLens: **−16.7 pp [−32.4, 0]**. Model scale narrows the general-QA gap
(33% → 50%) but does not close it; DocLens remains the stronger general semantic system. The
40-question subset is small, so this is a model-scale check, not a replacement for the full
3B comparison.

Command: `python -m src.t105.e50_doclens_compare --load-bits 8 --limit 40`; judge with the
standing evaluator; analysis `python -m src.t105.e50_analysis --results
e55_doclens_8b40.json --judge e55_doclens_8b40_judge.jsonl`. Outputs: `e55_doclens_8b40*`.

### E56 — page-level influence prediction versus relevance

E49/E53 provide 151 counterfactual page operations on 54 questions / 40 documents (drop a
gold page or add a nearby non-gold page; label = answer changed). This experiment asks
whether features available before reading the page predict answer change better than
ColPali rank alone. Features: inverse ColPali rank, page position/document length, operation
type (drop/add), answer length/shape, task one-hot. Gold identity and base correctness are
**not** features; the gold indicator is the non-deployable upper bound. Leave-one-document-out.

| predictor | AUC |
|---|---:|
| learned (rank + position + op + task) | **.773** |
| ColPali rank alone | .745 |
| gold-page indicator (upper bound, not deployable) | .771 |
| task only | .588 |

By operation: drop AUC learned .656 vs rank .678; add .505 vs .602. The overall learned gain
over rank is small and comes from mixing drop/add; **within** an operation type ColPali rank
is as good or better. Page-level influence is therefore largely explained by retrieval
relevance plus operation type: unlike the typed case, where necessity is universal and
decision value sparse, semantic relevance is a strong proxy. This is the semantic boundary
of the decision-value account.

Command: `python -m src.t105.e56_page_influence_predictor`. Output:
`e56_page_influence_predictor.json`.

### E57 — cheap VLM preview vs relevance for unread pages

E56 used feature-based prediction; this experiment gives the VLM a **300-px preview** of one
candidate unread page plus the provisional answer and asks whether the page could change the
answer. Labels are the E49/E53 add-page counterfactuals (the non-gold page was added to the
gold pages; did the answer change?).

| predictor (54 add-page counterfactuals) | AUC |
|---|---:|
| VLM preview + provisional answer (8B) | **.552** |
| ColPali rank alone | **.616** |
| actual change rate / predicted change rate | .259 / .093 |

The preview judgment is **worse than relevance** and conservative: it predicts change on only
9.3% of pages while 25.9% actually change the answer. At this scale, the model cannot judge
semantic page influence before reading better than a retrieval rank. This is the semantic
counterpart of the typed result: in typed questions decision value is computable and sparse;
in semantic questions the cheap pre-read signal is not there, and relevance is the best
available proxy.

Command: `python -m src.t105.e57_page_preview --load-bits 8 --width 300`. Output:
`e57_page_preview.json`.

### E58 — selective semantic QA with cross-system agreement

DocLens answers 112/160 (70.0%) at full coverage. This experiment asks whether a certificate
over **agreement between DocLens and our reader** can select a higher-precision subset.
Features (available at inference): answer Jaccard/exact agreement, our top2/top4 agreement,
answer lengths, not-answerable flag, question group. Label: DocLens correctness.
Leave-one-document-out.

**T106 correction (2026-12-21).** The original run joined on `(doc_id, question)`, which
collides on 7 duplicate question pairs and silently reduced the sample to 153. Joining on
`sample_id` recovers all 160. The original “always-DocLens on the same subset” column was
tautologically equal to the learned precision (both are the selected subset's DocLens base
rate). Corrected full-denominator results:

| coverage | n | learned precision | random-subset 95% | document-cluster 95% |
|---:|---:|---:|---:|---:|
| 20% | 32 | **.906** | [.563, .844] | [.813, 1.000] |
| 30% | 48 | .813 | [.583, .792] | [.708, .938] |
| 40% | 64 | .813 | [.609, .781] | [.703, .906] |
| 50% | 80 | .788 | [.625, .775] | [.688, .875] |
| 100% | 160 | .700 | .700 | [.613, .787] |

The learned ranking's AUC for DocLens correctness is .654. The certificate reaches 90.6% at
20% coverage and 78.8% at 50%, versus 70.0% for always-DocLens on all 160. The 20% point is
above the random-subset 95% interval; the 50% point is only marginally above it. The gain is
modest and comes mostly from easy groups and cross-system agreement; it does not close the
general-QA gap, but it gives AIRA-H's semantic arm a risk–coverage option instead of always
answering. The 7 previously dropped questions were duplicate `(doc_id, question)` pairs, not
missing data.

Command: `python -m src.t105.e58_selective_doclens` (original);
`python -m src.t106.e1_t105_reaudit` (corrected, `t105_reaudit.json`).

### E59 — AIRA-H across three families (301 questions, two datasets)

The mixed 185-question set is extended with the 116 PubTables-QA table questions, routed to
the regime policy. The union is 301 questions over two datasets and three families.

| family | n | arm | correct | accuracy |
|---|---:|---|---:|---:|
| MMLongBench general dev | 160 | DocLens | 112 | .700 |
| MMLongBench financial 10-K | 25 | compiler | 24 | .960 |
| PubTables-QA tables | 116 | regime policy | 49 | .422 |
| **AIRA-H union** | **301** | routed | **185** | **.615** |
| best single-system union | 301 | DocLens-style + general reader | 120 | .399 |
| general reader all | 301 | — | 55 | .183 |
| typed-only | 301 | — | 73 | .243 |

Each baseline is undefined on at least one family and is scored 0 there; the per-family rows
are the fair comparisons. AIRA-H is the only system that covers all three families, and the
union result (61.5% vs 39.9% for the best single-system union) is a coverage/composition
result, not a like-for-like SOTA across families. The 185-question subset and the per-family
head-to-heads remain the primary evidence.

**T106 labelling correction (2026-12-21).** The union table above treats an undefined family
as a score of 0. That is a coverage convention, not a per-family accuracy; the report and
paper must not read the 39.9% as a like-for-like cross-family score. The per-family rows and
the 185-question subset are the only fair comparisons.

Command: `python -m src.t105.e59_three_family`. Output: `e59_three_family.json`.

### E60 — closed-vocabulary learned compiler (negative)

E54 showed closed-list **template selection** is learnable (23/25). This experiment asks
whether a closed **line-item vocabulary** also makes free-form compilation work: the 8B
(text-only) is given the statement pages' own line items and values, chooses operands and a
Python formula, and the executor grounds the labels and evaluates.

| compiler | correct | n | accuracy |
|---|---:|---:|---:|
| hand regex library + executor | 24 | 25 | .960 |
| free-form compiler (T104, 9B) | 8 | 21 | .381 |
| **closed-vocabulary learned compiler, 8B** | **2** | **25** | **.080** |

Only 14/25 produced executable answers (precision 14.3%). The model still chooses wrong
operands/formulas even when labels cannot be invented (e.g., fixed-asset turnover 25.65 vs
24.26; gross-profit/assets 0.168 vs 0.627). Constraining the vocabulary does not make the
learned compiler competitive: the hand library's exact grounding is the lever, and the
learnable component is template **selection** (E54), not formula generation. The free-form
compiler remains open.

Command: `PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 python -m
src.t105.e60_closed_vocab_compiler --load-bits 8`. Outputs: `e60_closed_vocab_compiler*.json`.

### E61 — full DocLens phase-2 on the financial 25 (3B, completed)

The 8B phase-2 attempts were throughput-limited. A 3B server completes the official
DocLens phase-2 pipeline: Qwen2.5-VL-3B, 2 answer candidates + adjudicator, the compiler's
statement pages, 25/25 in **5:21**.

| pipeline (same 25 questions, same pages, same judge) | correct | accuracy |
|---|---:|---:|
| obligation compiler | **24** | **.960** |
| DocLens-style 8B sampler+adjudicator (E51) | 3 | .120 |
| **full DocLens phase-2, 3B** | **0** | **.000** |

The 3B official pipeline answers 0/25: its candidates are wrong or "Not answerable"
(e.g., sales/working-capital 2.47 vs 3.56; current ratio 3.02 vs 2.72; sales/equity 0.055 vs
3.049). The 8B DocLens-style proxy is 3/25. The 9B full run remains blocked by the local
vLLM/GLIBC environment, but the completed 3B official pipeline confirms the typed gap: the
structured compiler beats the strongest completed DocLens answer module by 96 points.

Command: 3B OpenAI-compatible server (`qwen_openai_server.py --model Qwen2.5-VL-3B
--load-bits 0 --max-new-tokens 512`), then DocLens `main.py --phase_name phase2
--phase2_candidate_num 2`; judge with gpt-6-luna after `fin_to_eval.resolve`. Outputs:
`e61_doclens_3b_toeval.jsonl`, `e61_doclens_3b_judge.jsonl`, DocLens result
`1221_0346_fin25_phase2_3b.json`.

### E63 — cheap page-text features for influence prediction

E56 used layout/retrieval features; E57 a VLM preview. This experiment adds **native page-text
features**—question-page token overlap, page length, numeric/table words—available before a
full high-resolution read. Same 151 counterfactual operations; leave-one-document-out.

| predictor | AUC |
|---|---:|
| text-aware learned | **.777** |
| ColPali rank alone | .745 |
| by operation: drop text / rank | .693 / .678 |
| by operation: add text / rank | .571 / .602 |

Text features give a small overall gain (+.032 AUC), help the drop case slightly, and **hurt**
the add case. The semantic boundary holds: cheap text does not materially beat relevance for
pre-read page influence. Combined with E57 (VLM preview .552 < .616), the evidence is that
page-level semantic decision value is not identifiable before reading at this scale.

Command: `python -m src.t105.e63_text_influence`. Output: `e63_text_influence.json`.

### E64 — same-backbone 9B text reader on the financial 25

DocLens uses Qwen3.5-9B; the compiler had only been compared to 3B/8B readers. This
experiment runs the **same 9B backbone** as a text reader on the compiler's statement pages
(thinking disabled, concise JSON prompt).

| reader (same 25 questions, same pages) | correct | accuracy |
|---|---:|---:|
| obligation compiler | **24** | **.960** |
| Qwen3.5-9B text reader | 11 | .440 |
| Qwen3-VL-8B image reader (E41) | 10/49 overall | — |
| DocLens phase-2 3B (E61) | 0 | .000 |

The 9B text reader is much stronger than the 3B/8B readers (6/6 single-page, 7/19 multi-page)
but still 52 points below the compiler. Because it is the **same backbone DocLens uses**, the
typed gain is not a model-scale artifact: it is the obligation schema, question-aware
grounding and programmatic composition.

Command: `PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 python -m
src.t105.e64_9b_text_fin --load-bits 8 --device cuda:1`; judge with gpt-6-luna after
`fin_to_eval.resolve`. Outputs: `e64_9b_text_fin*.json`, `e64_9b_text_fin_judge.jsonl`.

### Coverage of the natural families (validity)

A transparent regex taxonomy of the full PubTables-QA v3 set (2,086 questions, 362
documents) shows how much of each operation family the natural results cover:

| family | regex questions | documents | in the T104 result file |
|---|---:|---:|---:|
| order statistics (largest vs second) | 23 | 14 | 23 |
| order range (largest vs smallest) | 8 | 8 | in the 30-question extremes file |
| simple column sums (regex) | 85 | 51 | 30 of 85 (file has 40); clean family 52 |
| filtered/conditional sums | 85 | 52 | 2 of 85 (file has 40; different selection) |
| row-cell difference/ratio | 49 | 30 | 38 of 49 (file has 46) |
| mean/average | 107 | 41 | overlaps the filtered family |
| count rows | 20 | 20 | — |

The order-statistic family is fully covered; the sum and row-cell families are selected
subsets (numeric answers + evidence pages + clean column). The regex counts are upper bounds
on the clean operation, and the T104 candidate sets add filters, so the overlap is a lower
bound on what the files contain. The paper must report these denominators and must not
describe the 40 sums or 46 row-cell questions as the full family. Scaling the simple-sum and
row-cell families is the next natural experiment.

Command: `python -m src.t105.natural_denominators`. Output: `natural_denominators.json`.

### E25 — learned operation router (negative)

A Qwen2.5-VL-3B text teacher labeled 400 PubTables-QA questions into 11 operation classes;
a hashed n-gram Naive Bayes router was trained on 257 document-disjoint training questions
and evaluated on 143 held-out questions. The teacher labels are dominated by `other` (136)
and `count` (97); the router collapses to the majority class and reaches only **42.0%**
accuracy (macro behavior: `other` recall 1.0 but precision .31; `filtered` recall .09). This
is a teacher/supervision limitation, not evidence that operation induction is impossible:
the T104 synthetic 3B role model reaches 89.2% in-distribution and 75% tolerant selection on
clean natural targets. A learned compiler needs stronger operation-level supervision (or
execution feedback), not more of this teacher.

A second router uses the **rule-derived taxonomy** over all 2,086 questions as supervision
(1,477 train / 609 held-out, document split). It reaches **81.9%** overall, but 77% of the
data is the `other` class; the operation classes remain data-limited (simple sum 21,
filtered sum 15, row-cell 7 correct). Balanced operation supervision or execution feedback is
required for a real learned compiler.

Commands: `python -m src.t105.e25_router --n 400 --label`;
`python -m src.t105.e26_router`. Outputs: `e25_teacher_labels.jsonl`, `e25_router.json`,
`e26_router.json`.

## 12. Synthesis — influence identifiability regimes

| regime | operations | influence identifiable? | evidence | optimal action |
|---|---|---|---|---|
| support-local | lookup, diff, ratio, compare | yes (query names the support) | E2: 3 bindings; E4: oracle-optimal | acquire the named cells/anchors |
| order-statistic | max, argmax, top-2 | partial (pivotal block AUC .65) | E1 law; E1b risk certificate; E4 rank prior; E7 AUC .649 | acquire by within-table rank, then answer with calibrated risk/interval |
| mass-dependent | sum, mean, count | diffuse (all cells) | E1 k≈n; E1b no certificate gain; E4 closure irreducible | closure or calibrated interval |
| support-uncertain | filtered | partial (rank prior .76 vs oracle .60) | E1 k≈n/2; E4 rank prior; E1b no gain | acquire by rank, then closure or interval |

The operation hierarchy is therefore explained by **two independent costs**, not one:

- **Binding cost** = number/ambiguity of roles. Row-cell operations need 3 bindings and are
  destroyed by missing row labels; order statistics need 1 column binding and are immune to
  row labels. This is why row-cell is hard despite having the smallest value-support.
- **Certificate cost** = size and identifiability of the certificate-support. Order
  statistics have small answer-support but only partially identifiable certificate-support;
  aggregates have certificate-support equal to the whole scope. This is why sums are
  coverage-limited and order statistics are not.

T104's operation hierarchy (order stats > row-cell ≈ sums > filtered) is the sum of these
two costs, and the two costs predict different interventions: binding acquisition for
row-cell, closure/interval for sums, calibrated answering for order statistics.

### Positioning

Active feature acquisition (AFA) is a mature ML problem — see the IJCAI 2026 survey
(arXiv:2502.11067) — but it assumes features with known semantics and a learned predictive
model, and it optimizes a policy for classification/regression. AIRA differs in three ways:
the "features" are typed document artifacts with provenance; the answer is computed by an
operation algebra that yields exact answers, intervals or abstentions; and the acquisition
decision is gated by *influence identifiability* rather than a learned value function.
Conformal QA work (e.g. CAS, EMNLP 2026; CURA, MICCAI 2026) calibrates model confidence or
prediction sets; E5 conditions the interval on the operation and the missing fraction, and
E1b shows why an operation-blind calibration fails. The closest document-specific work
remains Sufficient Context (ICLR 2025), RINSE (scalar gap detection) and RBA (deletion-
trained abstention). None separates answer-support from certificate-support, none predicts
*which* unobserved artifact matters, and none shows that the acquisition value is
identifiable only in specific operation regimes.

## 13. Method sketch (next implementation)

**AIRA — Acquisition under Influence-Identifiability Regimes.** Compile the question to an
operation over typed artifacts; compute the answer set from observed bindings and values;
classify the regime from the algebra:

1. **Binding-ambiguous** (answer set >1 across candidate bindings): acquire the binding
   artifact with the largest expected answer-set reduction per cost (header vs row labels).
   If the answer set collapses despite binding ambiguity, answer without acquisition.
2. **Support-local and binding-identified**: acquire the named support cells; stop when
   observed; this is oracle-optimal (E4).
3. **Order-statistic**: rank candidate blocks by within-table observed mean/max and acquire
   the top block if its expected reduction exceeds cost; stop when the calibrated risk is
   ≤ δ, otherwise return a calibrated interval. Acquisition reduces reads ~5x versus
   unconditional acquisition but cannot close the oracle gap; a formal constraint (total,
   domain bound, sorted order) is the only route to certainty.
4. **Mass-dependent**: if the certificate-support is observed, answer exactly; otherwise
   return a calibrated interval (E5) or acquire the missing mass if the interval exceeds
   tolerance.
5. **Support-uncertain** (filtered): abstain unless the support column is closed.

The method's novelty over OCTA is that the acquisition decision is derived from the
operation algebra and identifiability, not from a hand-written obligation library, and that
non-identifiable cases return calibrated uncertainty instead of a confident answer or a
blanket abstention.

## 14. Limitations and deviations

- E38 reports the K=0..24 run at seed 0. A second-seed K=16 replication was started but
  stopped after 5/46 questions: the shared GPU was at 100% utility from another user and
  throughput fell to ~2 min/call. It is not reported; the seed-0 paired Page test (p≈1e-4)
  and 0 wins / 8–9 losses are the evidence.
- The 8B general-reader subset (E39) uses 8-bit bitsandbytes quantization (0.46.1 installed
  in a separate target directory) because bf16 8B does not fit the free GPU memory; the 3B
  runs are bf16. The 8B subset is a model-scale check, not a headline number.
- E40's 83-question scale-up is exploratory: the additional templates were specified from
  the question taxonomy and evaluated on the same questions. The confirmatory financial
  result remains T104's pre-registered 25 (24/25, judge-scored).
- E41/E43/E44 use the same 3B model as the table arms; the financial comparison is not
  replicated with the 8B/9B reader except T104's 2/21 gold-page baseline.
- E42's router is keyword-based and was specified from the question taxonomy; it is not a
  learned compiler. Its 96.6% accuracy is in-scope for the 116 numeric questions, not the
  full 2,086 PubTables-QA set.
- **Full DocLens on the financial 25 (attempted, not reported).** The local vLLM environment
  is broken by a GLIBC mismatch. A minimal transformers OpenAI-compatible server
  (`src/t105/qwen_openai_server.py`) was built, and the official DocLens phase-2
  sampler+adjudicator was run on the compiler's statement pages (`fin25_phase2.json`).
  It was stopped at 0/25 after ~17 min: two candidates × 1024 tokens plus adjudication
  serialize on the shared GPU, and no document completed. A second attempt with
  `--phase2_candidate_num 1` and a 512-token server cap also produced 0/25 in ~15 min. A
  third attempt at the **full end-to-end** pipeline (3B page navigation + phase 2) reached
  only 1/25 at 396 s/doc with `page_recall=0` on the first document (projected ~2.6 h) and
  was stopped. E51 remains the reported DocLens-style proxy; the official phase-2 answer
  module (3B) is the completed run (E61), and full navigation is not viable with the broken
  vLLM environment on the shared GPU. The local DocLens copy also needed a phase-2 tuple-unpacking fix and
  `google.genai`/`anthropic` import stubs; these are tooling changes, not method changes.

- Deletion is uniform at the cell level, not natural page loss. Page/part-level deletion
  and parser noise are tested next (E3/E6).
- The executor is perfect; no reader or parser error. E1/E2/E4 isolate mechanism, not
  end-to-end accuracy.
- E2 uses exact normalized matching, not an LLM binder; duplicate/empty labels are treated
  as ambiguity. This is the right controlled analogue but not the natural binder.
- The pivotal-block result is AUC .649 for a missing maximum (E7), not chance. It is a
  partial-identifiability result on 3,000 instances at 40% observation; it does not
  establish how much of the residual gap a stronger model or a formal constraint (totals,
  sorted tables, unit domains) can close.
- E5's original pooled sum coverage is .856; strict-sign calibration raises it to .894 and
  the two-dimensional missingness calibration to .909, with ≥.88 at every deletion rate.
  The cost is wider max/mean intervals. Do not claim exact sums at high missingness;
  intervals are the correct output.
- E1's analytic prediction at high `r` for max/top-2 has joint-duplicate deviations; the
  law is exact for support-local and mass operations.
- Natural row-cell end-to-end is not yet a gain: E8 matches T104's 7/46 but does not exceed
  it, because parsed row labels are noisy and repeated. The clean natural-table evidence is
  E6; the end-to-end gain is blocked on row-label extraction, not on the acquisition policy.
  T104's financial, order-statistic and sum results remain the natural method evidence.
- E8 imports POTATR's vendored `grits`/`pylcs` stack. The vendored `_pylcs` extension is
  cp310 and the T061 env is cp312; a shim supplies the unused `lcs_sequence_length` function
  so inference can run. This is an environment shim, not a method change.

## 15. Next experiments

1. **E8 — end-to-end natural pilot.** Apply AIRA to the 46 row-cell and 40 sum PubTables-QA
   questions: binding certificate + targeted row-label/header acquisition for row-cell;
   calibrated intervals for sums. Compare against T104's POTATR (7/46), gold-cell (15/46)
   and closure (4/40) baselines. Gate: row-cell ≥10/46 or sums answered with ≥90% interval
   coverage and ≤20% median relative width.
2. **E3 — parsed-grid certificate.** Apply the E1b risk certificate to T104's committed
   per-question parsed values; decompose residual errors into parser, binding and
   certificate; report the coverage–precision frontier against T104's closure policy.
3. **Formal structural constraints.** Test totals/accounting identities, percentage domains,
   sorted-table order and unit consistency as constraints that turn partial
   identifiability into a sound certificate. This is the natural bridge back to OCTA's
   financial instantiation.
4. **Learned counterfactual influence.** Given E7's AUC .649, train a small model on
   deletion labels with row-label/header text and structural constraints; evaluate whether
   it closes the rank-prior-to-oracle gap on held-out documents.
5. **Page-level deletion.** Replace cell/block deletion with table-part/page deletion and
   parser noise, so the controlled law is tested under the missingness process of real
   documents.

## Reproduction

All commands above run with
`/home/yzx/doct/artifacts/T061/env/bin/python` from the repository root. Aggregate JSONs are
committed; per-instance JSONLs are gzip-compressed (`*.jsonl.gz`). Corpus manifest and
hashes: `research/results/T105/corpus_manifest.json`. Protocol:
`research/protocols/T105_evidence_influence.md`.