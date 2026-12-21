# T105 method specification — AIRA: Acquisition under Influence-identifiability Regimes

2026-12-20. Working specification for the method supported by T105 E1–E44 and T104's
natural results. This is a research specification, not a polished manuscript. The
decision-value amendment (E35–E44) is in
`research/protocols/T105_decision_value_amendment.md`.

## Problem

A reader observes a subset `O` of a document's typed artifacts (table cells, headers, row
labels, statement line items, spans). It must answer a question whose answer is a
deterministic function `f` over a support `S`, or return calibrated uncertainty, while
acquiring as little additional evidence as possible. The system does not know the content
of unobserved artifacts.

## Objects

- **Artifact graph** `A`: typed artifacts with page/region provenance. Types: `cell`,
  `header`, `row_label`, `line_item`, `span`.
- **Query program** `P = (op, roles, scope, out)`:
  - `op ∈ {lookup, diff, ratio, compare, argmax, max, topk, sum, mean, count,
    filtered_count, filtered_mean}`;
  - `roles`: column role, row roles, filter role, threshold/operand constants;
  - `scope`: the row/column/statement extent over which an aggregate ranges;
  - `out`: exact numeric / categorical / interval.
- **Binding** `b`: an assignment of each role to a document artifact from the document's
  own closed vocabulary (headers, row labels, line items).
- **Candidate binding set** `B(O)`: all bindings consistent with observed binding evidence.
- **Answer set** `Y(O) = { f(b, x_O, x_U) : b ∈ B(O), x_U ∈ Ω }`, where `Ω` is the feasible
  value set for unobserved artifacts (domain bounds, calibrated intervals).
- **Answer-support** `S(b)`: artifacts `f` reads under binding `b`.
- **Certificate-support** `K(b)`: artifacts whose values could change `f`.
- **Decision value** `V(a|O)`: 1 iff some feasible value of unobserved `a` changes the
  answer set `Y(O ∪ {a})` relative to `Y(O)`; this is the quantity an acquisition rule
  needs. It is not necessity: every cell can be in the support while few are pivotal
  (E35; Proposition 6). For top-k and unbounded sums the sound predicate is constant on the
  unobserved set, so no content-free rule can prune; for max/min/range with a known bound and
  for support-local operations it is computable.
- **Influence** of action `a`: expected reduction in `|Y|` (or in interval width / decision
  entropy) per unit cost, where the expectation is over a prior on unobserved values
  estimated from `O`. Content of `a` is never used. `V` is the sound part; the expectation
  is the predictive part when `V` is not identifiable.

## Regimes

| regime | condition | identifiable object | action |
|---|---|---|---|
| `R_bind` | `|B(O)| > 1` or binding evidence missing | candidate bindings | acquire the binding artifact with max `Δ|Y|/cost` (header vs row labels) |
| `R_support` | `op` support-local, `b` identified | the named support cells | acquire the named cells; stop when support observed |
| `R_order` | max / argmax / top-k | pivotal cell, partially | rank blocks by within-table observed mean/max; acquire top block if `Δ > cost`; otherwise risk/interval |
| `R_mass` | sum / mean / count | no single pivotal cell | closure or calibrated interval |
| `R_filter` | filtered aggregate | support + values | rank blocks, then closure/interval; abstain if support unknown |

`R_bind` is decided first: if the answer set collapses despite binding ambiguity (all
candidate bindings agree), no acquisition is needed. This is the binding-sufficiency
certificate.

## Algorithm

```
AIRA(q, D, O, delta, tol):
  P ← compile(q, D)                       # operation + roles + scope
  B ← enumerate_bindings(P, O, D)         # closed-vocabulary candidates
  Y ← answer_set(P, B, O)                 # unknown / interval / set
  while budget and Y not certified:
      actions ← candidate_actions(P, B, O)
      scored ← [(influence(a, Y, O)/cost(a), a) for a in actions]
      a* ← argmax scored
      if score(a*) <= 0: break            # no evidence can help; stop
      O ← merge_preserving_bindings(O, reveal(a*))   # role-targeted merge
      B ← enumerate_bindings(P, O, D); Y ← answer_set(P, B, O)
  return decide(Y, delta, tol)

decide(Y, delta, tol):
  if |Y| == 1 and support_complete: return exact
  if calibrated_risk(Y) <= delta:  return answer_with_risk
  if interval_width(Y) <= tol:      return interval
  return abstain
```

### Influence scores

- **Binding action** (header or row labels): exact `Δ|Y|` by partitioning `B` with the
  revealed labels; cost = number of revealed binding tokens/cells. On natural tables the
  header (cost 1) is always worth trying; labels (cost = rows) only if they reduce `Y`
  (E6).
- **Support action** (cell/block containing a named support artifact):
  `1[revealing completes the support] / cost`. This is oracle-optimal for lookup/diff/
  ratio/compare (E4).
- **Order action** (block): `P(block contains a missing pivotal value)` estimated from the
  within-table rank of the block's observed mean/max, plus observed extremes. AUC .649 for
  a missing maximum (E7); cost = missing cells. This is a structural prior, not content.
- **Mass action** (block): expected missing mass in the block / cost. Under exchangeability
  every block ties; the score only helps when block-level observed means differ.
- **Interval action**: expected reduction in interval width / cost.

### Certificates

- **Binding certificate**: `|B(O)| = 1`, or all `b ∈ B(O)` yield the same answer.
- **Support certificate**: `S(b) ⊆ O`.
- **Risk certificate**: calibrated `P(answer would change if U revealed) ≤ δ`; per-operation
  model on observed features (E1b). Order statistics gain the most; aggregates gain nothing.
- **Interval certificate**: split-conformal interval with `1-α` coverage (E5).
- **Stop rule**: stop when any certificate holds at the requested risk/tolerance, or when no
  action has positive influence. The second condition is the "acquisition cannot help"
  certificate.

### Binding-preserving merge

Acquisition may only add candidates to a named role. It never appends an unbound page or
header. This is the hypothesized mechanism behind T104's harm (16 fixes / 15 breaks):
unbound evidence introduces competing bindings. E2 shows duplicate binding evidence raises
the answer-set size; E4 shows value-only acquisition has zero harm. A direct harm experiment
with distractor headers is the next test.

## Natural instantiation (E39–E44)

- **Table families.** A question-text router (96.6% over 116 numeric questions) selects the
  regime: schema-guided 3B reader for row-cell (18/46), MinerU column + exact operation for
  order statistics (21/30) and sums (10/40). Policy 49/116 (42.2%) versus 5/116 (4.3%) for
  the same reader without a schema.
- **Financial 10-K.** The obligation compiler answers 39/49 (79.6%) on the same pages where
  an image VLM answers 7/49 and a native-text VLM 8/49; the VLM cannot list the column itself
  (0/10 order, 0/10 sum). The gain is composition, not acquisition or modality. The
  exploratory full-10-K scale-up covers 49/83 (59%) at 79.6% exact; the residual is
  role-definition binding.
- **Evidence space.** Targeted reading is flat to ten distractor pages and drops sharply at
  18–26 pages (34.8% → 17.4/15.2%; 0 wins / 8–9 losses; Page's L p≈1e-4). The threshold is
  between ten and eighteen pages.

## Instantiation

### Controlled tables (E1–E7)

- Grid: PubTables-v2 `grid_con`, 4,977 tables / 1,813 documents; numeric columns ≥8 values.
- Operations as above; values parsed strictly.
- Influence and certificates computed symbolically; no learned parameters.
- Results: sensitivity law (E1); certificate frontier (E1b); binding ambiguity (E2);
  acquisition (E4); intervals (E5); binding policy (E6); order-stat prior (E7).

### Financial statements (T104)

- Operation: ratio/difference with accounting identities; roles are named line items and
  statement types; certificate-support = operands for the requested fiscal year.
- AIRA reduces to OCTA's obligation compiler here: the support is named and verifiable, so
  `R_support`; acquisition is the statement page. 24/25 (96%) vs 7–13% for the reader.
- New output: when an operand is missing and the page cannot be acquired, return an interval
  or calibrated risk instead of a bare abstention (not yet run).

### PubTables-QA (T104 + E8)

- Row-cell (`R_support` + `R_bind`): 3 bindings (column + two rows); E2 shows row labels are
  the bottleneck; E6 shows a header-first/labels-if-informative policy matches the oracle
  subset on natural tables. E8 tests this on the 46 natural questions.
- Order statistics (`R_order`): column binding + rank prior; T104 23/30 (76.7%); E7 explains
  why the remaining 7 are hard and predicts that a formal constraint (totals, percent
  domain, sorted order) is needed for certainty.
- Sums (`R_mass`): closure or interval; T104 4/40 at 100% precision; E5 predicts calibrated
  intervals for the rest, with wide intervals when missing mass is large.

## What is learned, what is symbolic

- Symbolic: operation algebra, answer-set enumeration, binding candidates, support and mass
  influence, certificates.
- Learned/estimated: the prior over unobserved values (block-local means, within-table
  rank), the risk model, conformal quantiles, and (future) a counterfactual-evidence-value
  model for `R_order`.
- No template library is required for the acquisition decision; the operation algebra
  replaces OCTA's hand-written obligation templates. Domain templates remain useful for
  compiling ambiguous natural questions into operations (financial ratios, filtered
  aggregates).

## Scope and failure modes

- Out of scope: missing evidence that is only "a relevant page" with no typed artifact;
  T104 shows no tested device beats retrieval order there.
- Vocabulary ambiguity (duplicate/empty headers or row labels) makes binding
  non-identifiable; the correct action is abstention (E2/E6).
- Parser noise can make the observed certificate-support wrong; interval coverage should be
  re-calibrated on parsed grids (E3).
- Mass operations with large missing mass produce wide intervals; no method can narrow them
  without reading the missing cells.
- The harm mechanism is supported by E9: duplicate binding artifacts raise the answer set
  (harm .80–1.00), while unique/value additions do not. This motivates the
  binding-preserving merge. The natural analogue (T104 always arm) is consistent.

## Evidence map

| claim | evidence |
|---|---|
| answer-change law `1-(1-r)^k` | E1, 5,397 instances, 12 ops, 5 rates |
| content-free risk certificate helps order stats, not aggregates | E1b |
| operation identity is necessary for calibration | E1b op-aware vs op-blind |
| row-cell failure is binding, not value sensitivity | E2, E6 |
| support-local acquisition is oracle-optimal | E4 |
| order-stat influence is partially identifiable (AUC .65) | E7, E4 rank prior |
| calibrated intervals replace abstention | E5 |
| binding policy chooses header vs labels and stops | E6, 1,407 natural tables |
| natural advantage | T104 financial 24/25; order stats 23/30; sums 4/40 precision 1.0; E8 pending |

## Implementation map

- `src/t105/common.py` — instances, operation algebra, deletion, influence cardinality.
- `src/t105/e1_sensitivity.py` — law.
- `src/t105/e1_certificate.py` — risk frontier.
- `src/t105/e2_binding.py` — binding identifiability.
- `src/t105/e4_acquisition.py` — acquisition policies.
- `src/t105/e5_interval.py` — conformal intervals.
- `src/t105/e6_binding_policy.py` — natural-table binding policy.
- `src/t105/e7_block_predictability.py` — pivotal-block predictability.
- `src/t105/e8_rowcell_binding.py` — natural row-cell certificate (running).