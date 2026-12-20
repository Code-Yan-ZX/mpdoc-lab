# T105 — Evidence Influence Calculus (preregistered protocol)

2026-12-20. User-directed long-term Goal. This protocol replaces the "more evidence helps"
framing with a measurable question: **which unobserved evidence can change the answer, and
how can a system know that without seeing its content?**

Status: preregistered before the main runs. E0 (below) is an exploratory observation already
run on 5,348 numeric table columns; it is reported as hypothesis-forming, not confirmation.

## 1. The question

T104 established that triggered acquisition (552/564, +16/0) dominates unconditional
acquisition (537/564, +16/15) on cross-page tables, and that evidence completeness is
recoverable when the observed evidence exposes a *verifiable obligation*. But T104 leaves
three things unexplained:

1. **The operation hierarchy is confounded.** Order statistics reach 76.7%, row-cell
   operations 15.2% (POTATR) / 32.6% (gold cells), sums 20%, filtered aggregates 2.5%. Is
   this difference caused by (a) how much the answer depends on unobserved values,
   (b) how hard it is to bind the question's roles to table artifacts, or (c) parser noise?
2. **"Sufficient" is treated as a scalar or a hand-written obligation.** There is no
   operation-general calculus that says *which* unobserved artifact matters, *how much*,
   and *when to stop*.
3. **Unconditional acquisition harms.** T104 shows 16 fixes and 15 breaks. The mechanism is
   asserted (binding competition) but not isolated: the same content is never inserted
   through two different interfaces.

Core scientific question: **Can a system decide, from the observed evidence alone, whether
an unobserved artifact could change the answer, rank acquisition targets by that influence,
and stop when the answer is determined — without knowing the unobserved content?**

## 2. Theory to test

Let a question compile to a deterministic program `y = f(x_S)` over a support set `S` of
typed artifacts (cells, headers, row labels, spans). The reader observes `O ⊆ A`; `U = A \ O`.

- **Answer-support** `S`: artifacts whose values `f` actually reads.
- **Certificate-support** `K`: artifacts whose values could change `y` if revealed, given
  what is observed. `S ⊆ K`; `K \ O` are the acquisition targets.
- **Influence** of an unobserved artifact `a` is the variability of `f` over feasible values
  of `a`, holding other unobserved artifacts at their current feasible set:
  `I(a) = E_{x_a}[ Δ(f; x_a) ]` (or a worst-case version).
- **Sufficiency certificate**: `O` is sufficient iff the answer set
  `Y(O) = { f(x_O, x_U) : x_U ∈ Ω }` is a singleton, or the decision (argmax / comparison /
  rounding bucket) is invariant over `Y(O)`.

The calculus is **content-free**: `I(a)` depends on the operation's algebra, the observed
values, and feasible domains, not on the hidden value of `a`.

### The sensitivity law (falsifiable)

For a column with `n` values and a deletion rate `r`, with perfect binding:

| operation | answer-support | P(answer changes) |
|---|---|---|
| lookup | 1 cell | `r` |
| difference / ratio / compare | 2 cells | `1-(1-r)^2` |
| max (value) | 1 cell | `r` (minus ties) |
| top-2 difference | 2 cells | `1-(1-r)^2` |
| sum / mean | all cells | `1-(1-r)^n` (any nonzero deletion) |
| count | all counted cells | `1-(1-r)^n` |
| filtered aggregate | support + qualifying cells | between the above; support uncertainty dominates |

Two different notions must be separated:

- **Sound certificate** (distribution-free): exact only when `K ⊆ O`. This is cheap for
  lookup/diff, impossible for max/sum unless the domain is bounded.
- **Risk-controlled certificate** (calibrated): claim sufficiency when the calibrated
  probability that the answer would change is below `δ`. This is the practical object, and
  it is *operation-aware*: order statistics can be answered with missing cells; sums cannot.

### Competing hypotheses

- **H1 (algebraic sensitivity).** Under perfect binding, answer-change probability and
  certifiable coverage are predicted by the operation's support size; row-cell operations
  are the *most* robust to value deletion, sums/counts the least.
- **H2 (binding identifiability).** Natural operation differences are dominated by how many
  roles must be bound and how ambiguous the binding is, not by value sensitivity. Given gold
  bindings, all operations execute similarly; given the same parser, the operation with more
  binding roles degrades more.
- **H3 (parser/grid noise).** Differences are dominated by missing cells and column
  misalignment in the parsed grid; with gold grids the hierarchy shrinks.

H1, H2, H3 are separable with a 2×2×k design: binding (gold / inferred) × grid (gold /
parsed) × operation family. They predict different cells of that design.

## 3. Experiments

### E0 — exploratory observation (done 2026-12-20, hypothesis-forming)

5,348 numeric columns from 4,977 PubTables-v2 tables (1,813 documents, test+val local
copies). Perfect binding, random cell deletion, deterministic executor. The measured
answer-change rates match the law (e.g. at r=0.2: lookup 0.197, diff 0.358, compare 0.359,
max 0.164, top-2 diff 0.295, sum 0.944, count 0.953, filtered count 0.786). This motivated
the protocol; it is not counted as confirmation.

### E1 — controlled sensitivity and certificates (CPU, no model)

- **Data.** All numeric columns in PubTables-v2 Full Documents test+val; frozen file list
  and SHA-256. A column instance needs ≥8 numeric values. Row labels are the first
  non-numeric column when available.
- **Operations.** lookup, diff, ratio, compare, max, top-2 diff, sum, mean, count,
  filtered count, filtered mean. Query instantiations fixed per instance (row ids), so the
  same question is evaluated across deletion masks.
- **Interventions.** Deletion rate r ∈ {0, 0.05, 0.1, 0.2, 0.35, 0.5}, 5 masks each.
- **Metrics.** Answer-change rate; exact-answer rate; unknown/abstain rate; document-clustered
  bootstrap 95% CI. Compare with the analytic law per operation.
- **Certificates.** (i) sound support certificate (claim only when `K ⊆ O`); (ii) risk-
  controlled certificate calibrated on a document-disjoint dev half, evaluated on the test
  half at δ ∈ {0.01, 0.05, 0.1}; features: operation, n, missing fraction, observed margin,
  duplicate count. Report coverage, risk, and the coverage–risk frontier.
- **Gate.** The law is supported if, for every operation, observed rates lie within the
  bootstrap CI of the analytic prediction at r ≤ 0.2 (ties handled as a stated exception).
  The risk certificate is useful if, at δ=0.05, coverage exceeds the sound certificate by
  ≥20 points on order statistics while test risk ≤ δ + 0.02.

### E2 — binding versus value decomposition (CPU + small LLM, no training)

- **Data.** Column instances from E1 plus the 46 row-cell / 30 order-stat / 40 sum natural
  questions already used in T104 (per-question outputs committed).
- **Binding interventions.** Provide (a) full header + row labels, (b) header only,
  (c) row labels only, (d) neither; candidate bindings are enumerated from the table's own
  closed vocabulary. Exact/alias matching first; a Qwen3.5-9B closed-vocabulary selection
  as the learned/prompted binder for the ambiguous cases.
- **Metrics.** Binding identifiability (fraction with a unique consistent binding), answer
  accuracy under perfect execution, and the **binding-attributable error**: cases where
  values are sufficient but the binding is not identifiable.
- **Gate.** H2 is supported if binding identifiability explains ≥50% of the gap between
  gold-cell execution and natural execution on row-cell operations, and if giving gold
  binding to gold cells lifts all operations to ≥80% while value deletion at r=0.1 does not.

### E3 — natural parsed-grid certificates (CPU)

- **Data.** T104's committed per-question outputs and POTATR grids for the PubTables-QA
  operation families; the 362-document set.
- **Method.** Recompute support/certificate on the parsed grid; classify each error as
  parser (value absent/misaligned), binding (wrong row/column), or value-sensitivity (correct
  binding, incomplete grid). Apply the E1 risk certificate to decide answer vs abstain.
- **Metrics.** Coverage, precision, and the decomposition; paired against the current T104
  policies (no closure 20% precision; closure 100% precision at 10% coverage).
- **Gate.** The certificate must raise coverage at ≥95% precision on sums by ≥10 points, or
  explain with the decomposition why the remaining loss is parser-limited.

### E4 — influence-guided acquisition (simulation, CPU; then natural)

- **Actions.** In the controlled setting, an action reveals a structural block (one table
  part / page / row block) with a word cost. Policies: never, always, relevance/row order,
  support-first (T104 obligation order), influence-greedy (max expected answer-set reduction
  per cost), oracle.
- **Metrics.** Accuracy at matched word budget; certified coverage; cost to certificate;
  **harm rate** (answers correct before acquisition that become wrong).
- **Predictions.** Influence-greedy dominates support-first at matched budget; always has a
  positive harm rate; never harms but is coverage-limited; the oracle gap bounds the value of
  better influence estimation.
- **Gate.** A method contribution is claimed only if influence-greedy beats support-first by
  ≥5 points accuracy or ≥15% word reduction at equal accuracy, with no increase in harm.

### E5 — learned counterfactual influence (conditional on E1–E4)

Train a small model (Qwen2.5-VL-3B or a text encoder) to predict, from the question and the
observed artifacts only, whether revealing candidate artifact `a` changes the answer.
Labels are generated by the E1 intervention machinery. Split by document. Compare with the
symbolic influence score and with a scalar-confidence baseline. This is the learned version
of the core question and the natural follow-up if E4 shows a gap between symbolic and oracle.

## 4. What would falsify the theory

- If, with gold binding and gold grids, sums/counts are as robust to deletion as lookup/diff,
  the sensitivity law is false.
- If binding identifiability does not explain the row-cell gap (E2), H2 is false and the
  remaining explanation must be parser or reader.
- If influence-greedy does not beat support-first at matched budget (E4), the practical value
  of the calculus is limited to diagnosis, and the method claim must be withdrawn.
- If the calibrated certificate cannot hold risk on document-disjoint data, the certificate
  is not deployable; report it as a negative.

## 5. Relation to prior work

T104's closest work remains RINSE (scalar gap detection), RBA (deletion-trained abstention),
Sufficient Context (answer-conditional sufficiency), and structure-as-index systems
(LAD-RAG, MoLoRAG, G²-Reader, DocSeeker). Newer 2026 work includes evidence-sufficiency
boundary learning (arXiv 2609.01687), size-matched memory sufficiency (2609.32269), and
agentic acquisition (InSight-doc, MM-Doc-R1, ACE-Cap). None provides an operation-general,
content-free influence calculus over typed document artifacts, nor isolates binding from
value sufficiency. Active-feature-acquisition and value-of-information theory are the
borrowed formal tools; the document-grounded support/certificate decomposition is the new
object.

## 6. Deliverables

- `src/t105/` reproducible scripts; `research/results/T105/` aggregate JSON + sampled
  per-instance jsonl + logs; `research/reports/T105_report.md` with commands per number.
- Frozen corpus list and SHA-256 for the controlled tables.
- A decision memo: continue to E5 / natural acquisition, or stop with a negative.