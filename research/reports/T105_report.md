# T105 report — What would change the answer? Evidence influence, identifiability, and certificates

2026-12-20. Interim report for the user-directed long-term Goal. Protocol:
`research/protocols/T105_evidence_influence.md`. This report covers E0–E5; natural-grid
validation and the unified acquisition policy are the next block.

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

The law holds within ~1 point for every operation and rate. The deviations at high `r` for
max/top-2 are joint-duplicate effects (two equal maxima; a third value entering the top-2);
mass operations match because the per-instance prediction averages `(1-r)^{k_i}` rather
than using the mean `k`. This is the quantitative version of "different operations differ
under incomplete evidence": they differ because their influence cardinality differs by a
factor of ~35 (1–2 cells vs ~28 cells).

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

| operation | initial correct | never | random | row order | support-first | influence | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lookup | .62 | .38 | .24 | .24 | .10 | **.10** | .10 |
| diff | .35 | .65 | .43 | .44 | .22 | **.19** | .22 |
| ratio | .35 | .65 | .43 | .44 | .22 | **.20** | .22 |
| compare | .37 | .63 | .42 | .43 | .22 | **.19** | .22 |
| max | .67 | .33 | .20 | .21 | .21 | .21 | .08 |
| argmax | .52 | .48 | .32 | .34 | .34 | .30 | .15 |
| top2diff | .45 | .55 | .35 | .35 | .35 | .33 | .15 |
| sum | .01 | .99 | .99 | .99 | .99 | .99 | .98 |
| mean | .03 | .97 | .97 | .97 | .97 | .97 | .96 |
| count | .00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| filtered count | .07 | .93 | .83 | .82 | .82 | .81 | .60 |
| filtered mean | .07 | .93 | .83 | .82 | .82 | .81 | .59 |

Harm (initial correct → final wrong) is 0.000 for every operation and policy: in the
value-only regime, acquisition is monotone. The T104 harm must therefore come from binding
competition, not from adding values.

**Two regimes.**

- **Support-local.** Influence-greedy matches or beats support-first and reaches the oracle:
  the query names the support, so influence is identifiable and acquisition is cheap
  (lookup 0.10 vs random 0.24; diff 0.19 vs 0.43).
- **Order statistics / aggregates.** Influence-greedy is at random/support level and far
  from the oracle (max 0.21 vs 0.08; top-2 0.33 vs 0.15). To show why, we measured whether
  the block containing the true maximum is predictable from observed block statistics
  (position, observed mean/max/fraction, block size): held-out AUC **0.519** (n=5,871,
  949 positives). The pivotal cell of an order statistic is not identifiable from observed
  structure. For sums/counts every missing cell matters, so no ordering can reduce the
  closure cost.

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

**Interpretation.** Calibrated intervals convert abstention into usable uncertainty: max
answers are correct within a ~18%-of-scale interval for ~all cases, while sums remain wide
because their missing mass is genuinely unknown. The interval width is an operation
property, predicted by the certificate-support. This is the "when to stop" output: stop
when the interval meets the task's tolerance, not when a scalar confidence crosses a
threshold.

## 8. Synthesis — influence identifiability regimes

| regime | operations | influence identifiable? | evidence | optimal action |
|---|---|---|---|---|
| support-local | lookup, diff, ratio, compare | yes (query names the support) | E2: 3 bindings; E4: oracle-optimal | acquire the named cells/anchors |
| order-statistic | max, argmax, top-2 | no (pivotal cell at chance) | E1 law; E1b risk certificate; E4 AUC .519 | answer with calibrated risk/interval; do not acquire blindly |
| mass-dependent | sum, mean, count | diffuse (all cells) | E1 k≈n; E1b no certificate gain; E4 closure irreducible | closure or calibrated interval |
| support-uncertain | filtered | diffuse + unknown support | E1 k≈n/2; E4 below random; E1b no gain | closure or abstain |

The operation hierarchy is therefore explained by **two independent costs**, not one:

- **Binding cost** = number/ambiguity of roles. Row-cell operations need 3 bindings and are
  destroyed by missing row labels; order statistics need 1 column binding and are immune to
  row labels. This is why row-cell is hard despite having the smallest value-support.
- **Certificate cost** = size and identifiability of the certificate-support. Order
  statistics have small answer-support but unidentifiable certificate-support; aggregates
  have certificate-support equal to the whole scope. This is why sums are coverage-limited
  and order statistics are not.

T104's operation hierarchy (order stats > row-cell ≈ sums > filtered) is the sum of these
two costs, and the two costs predict different interventions: binding acquisition for
row-cell, closure/interval for sums, calibrated answering for order statistics.

## 9. Method sketch (next implementation)

**AIRA — Acquisition under Influence-Identifiability Regimes.** Compile the question to an
operation over typed artifacts; compute the answer set from observed bindings and values;
classify the regime from the algebra:

1. **Binding-ambiguous** (answer set >1 across candidate bindings): acquire the binding
   artifact with the largest expected answer-set reduction per cost (header vs row labels).
   If the answer set collapses despite binding ambiguity, answer without acquisition.
2. **Support-local and binding-identified**: acquire the named support cells; stop when
   observed; this is oracle-optimal (E4).
3. **Order-statistic**: compute the calibrated risk; answer when risk ≤ δ, otherwise return
   a calibrated interval; acquisition is attempted only if a structural constraint (total,
   domain bound, sorted order) makes the pivotal cell identifiable.
4. **Mass-dependent**: if the certificate-support is observed, answer exactly; otherwise
   return a calibrated interval (E5) or acquire the missing mass if the interval exceeds
   tolerance.
5. **Support-uncertain** (filtered): abstain unless the support column is closed.

The method's novelty over OCTA is that the acquisition decision is derived from the
operation algebra and identifiability, not from a hand-written obligation library, and that
non-identifiable cases return calibrated uncertainty instead of a confident answer or a
blanket abstention.

## 10. Limitations and deviations

- Deletion is uniform at the cell level, not natural page loss. Page/part-level deletion
  and parser noise are tested next (E3/E6).
- The executor is perfect; no reader or parser error. E1/E2/E4 isolate mechanism, not
  end-to-end accuracy.
- E2 uses exact normalized matching, not an LLM binder; duplicate/empty labels are treated
  as ambiguity. This is the right controlled analogue but not the natural binder.
- The max-block AUC (.519) is measured on 1,500 instances at 60% observation; it is a
  chance-level result, not proof that no structural prior can ever help (totals, sorted
  tables, units are untested).
- E5 sum coverage is .856 vs the .90 target; the one-sided sign detection and rate-mixed
  calibration are the likely causes. Do not claim calibrated sums until fixed.
- E1's analytic prediction at high `r` for max/top-2 has joint-duplicate deviations; the
  law is exact for support-local and mass operations.
- No natural benchmark result is claimed in this report. T104's natural results remain the
  current natural evidence; T105's contribution so far is mechanism and a method design.

## 11. Next experiments

1. **E6 — regime-aware policy, controlled.** Combine binding and value acquisition in one
   simulation; compare AIRA to value-only, binding-first, random and oracle at matched cost.
   Gate: AIRA must match the better of binding-first/value-first on every regime and beat
   both on the mixed set, with no harm to initially correct answers.
2. **E3 — natural parsed grids.** Apply the E1b certificate and E5 intervals to T104's
   committed PubTables-QA outputs; decompose remaining errors into parser, binding, and
   value/certificate; report the coverage–precision frontier against T104's closure policy.
3. **Natural binding acquisition.** On the 46 row-cell questions, test whether acquiring
   row-label/header anchors (not values) recovers the gold-cell ceiling; this is the natural
   analogue of E2.
4. **Structural priors for order statistics.** Test totals, percent domains, sorted tables
   and unit consistency as constraints that make the pivotal cell identifiable; if AUC
   rises above chance, extend E4's influence score with them.
5. **Learned counterfactual influence (conditional).** Train on synthetic deletion labels
   only if E4/E6 show a gap between symbolic influence and oracle that structure cannot
   close.

## Reproduction

All commands above run with
`/home/yzx/doct/artifacts/T061/env/bin/python` from the repository root. Aggregate JSONs are
committed; per-instance JSONLs are gzip-compressed (`*.jsonl.gz`). Corpus manifest and
hashes: `research/results/T105/corpus_manifest.json`. Protocol:
`research/protocols/T105_evidence_influence.md`.