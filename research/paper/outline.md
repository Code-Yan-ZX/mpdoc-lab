# Paper outline — cross-page provenance identifiability and coverage

2026-12-18. Living draft; numbers are pointers to committed reports/results.

## Working title

**When Is the Evidence There? Coverage and Identifiability of Cross-Page Table Provenance**

Alternates: *Reading Until Found: Coverage-Aware Evidence Acquisition for Cross-Page Table Provenance*; *The Provenance Gap in Multi-Page Document Tables*.

## Thesis

In cross-page continued tables, whether a queried role can be bound to a physical source is often limited by **coverage**—the decisive header/value evidence is outside the read region—rather than by **ambiguity** among observed candidates. Observed ambiguity is common but largely benign under a geometric binder; residual failures are overwhelmingly coverage gaps. A closed-world identifiability certificate is therefore unsound: it certifies bindings whose correct evidence was never observed. Targeted, low-cost coverage repair (expand the crop, search the nearest unobserved page for the literal role, merge wrapped header fragments, rebind) yields a consistent ~2.7 pp strict gain on unseen splits with zero losses and ~3% marginal header words.

## Contributions

1. **Benchmark and metric.** 564 verified cross-page table documents (452 train-split + 112 fresh test/val), each with two ordered roles, two numeric values, two header source boxes, and two value source boxes. Strict joint metric requires all four boxes at IoU ≥ 0.5. Controlled stress variants: masked repeated headers, injected same-name competitors, page gaps, evidence ablation. Public PMC PDFs + PubTables-v2 annotations; new role-level annotations.
2. **Measurement and analysis.** Three identifiability levels (answer / source / correspondence). Observed correspondence ambiguity is common (251/452 non-unique) but correct at 97.2%, versus 97.4% for unique; all 21 residual failures have `gold_pairs=0` (correct evidence absent). Closed-world score-margin certificate has 2.9% risk; 12 failures are confidently certified. Five value-right/source-wrong residuals are multi-line header box fragments, not wrong columns. Answer-vs-provenance separation is real but rare in this corpus; it requires equal values or partial-role queries.
3. **Method: two-level coverage repair.** Row level: when the front end produces no target row, find it by literal row-label search (left-column filter, earliest page, token fallback, ≥2 numeric cells), rebuild the row/table segment. Header level: trigger on abstention or a ≥2-page source gap; expand readable crops upward 24 pt; search the nearest unobserved preceding page for the literal role; group wrapped/rotated matches into one header cell; rebind once. Frozen evaluation: train 431→444 (13 wins, 0 losses), fresh 112 (reference row): 105→108 (3 wins, 0 losses, +2.68 pp [0,6.25]). End-to-end: auto-row full 97/112 → row repair 8/8 found, 7 strict → header repair **106/112 (94.64%)**, vs 108/112 reference-row upper bound. Marginal header words 910/957 train, 440 fresh (~3.2–3.4% of full-evidence words). PyMuPDF table finder: 43/112; native same-window: 100/112; full: 105; repair: 108 (reference row).
4. **Certificate / acquisition analysis.** Score-margin early stopping saves ~60% header words at the cost of 2/112 fresh losses; token-level fallback recovers 2 extra cases but loses 1; both are reported as cost/risk trade-offs, not non-inferior defaults. Formalize coverage risk and the unsoundness of observed-only certificates; minimal witness; expected-information-gain acquisition as the principled extension.
5. **Mechanism.** Role-order equivariance 111/112 fresh; swapping the two literal header labels swaps the physical value cells in 92/108 fresh docs (T090 train: 426/426 under a controlled swap). Synthetic same-page competitor injection: full-evidence 62/107 vs upstream-first certificate 104/107, showing that reading a distractor can flip the binding; natural later-page duplicates are handled by the row-order prior (42/51 vs 41/51).

## Evidence table

| Claim | Evidence | Status |
|---|---|---|
| Role-level four-box task is measurable and hard | T089/T090: 456 docs, full 431 (95.35%), oracle 449 | confirmed, train |
| Header text controls role→cell binding | T090 swap 426/426; T095 fresh role-order 111/112, text swap 92/108 | confirmed, two splits |
| Observed ambiguity is benign | T091: 251/452 non-unique, 97.2% strict vs 97.4% unique | confirmed, train |
| Residual failures are coverage, not ranking | T091: all 21 failures `gold_pairs=0`; 9 no candidate, 12 confident | confirmed, train |
| Closed-world certificate is unsound | T091: 12/443 certified errors; 9 uncertified all wrong | confirmed, train |
| Coverage repair is non-destructive and consistent | T092 train 431→444/446; T093 test 35→37; T094 val 70→71; combined fresh 105→108 | confirmed, 3 splits |
| Effect size ~2.7–2.9 pp | train +2.88 pp; fresh +2.68 pp [0,6.25] | confirmed, but CI wide |
| Repair is cheap | 910/957 header words on train; 440 on fresh; ~3.2–3.4% of full | confirmed |
| Table finders are far below native/repair | PyMuPDF lines 43/112, text 14/112; native 100/112 | confirmed on fresh |
| A strong learned parser does not close the gap | POTATR 102/112 vs full 105, repair 108 | confirmed on fresh |
| Certificate-stop + token fallback are risky | fresh: cert 103/112 (0W2L), token 107/112 (3W1L) | confirmed as ablation |
| Remaining errors are row/column/numeric | train 6, fresh 4; no header-coverage residual | confirmed by audit |
| Repair helps under deployment noise | auto-row weak front end: 38→81/112 (43W0L); auto-row full front end: 97→99/112 (2W0L); 8 docs no auto row | confirmed, 112 |
| Row localization is the next bottleneck | auto-row 99/112 vs reference-row 108/112; 8 no-row, a few wrong rows | confirmed, 112 |
| Row coverage repair closes the gap | 8/8 no-row found, 7 strict; end-to-end 97→106/112 (94.64%), 0 extra losses; reference-row upper bound 108 | confirmed, exploratory on 8 rows |
| Multi-line header boxes inflate strict errors | T092: 4/5 value-right/source-wrong fixed by same-column match grouping | confirmed |

## Paper structure

1. **Introduction.** A concrete error: correct values, wrong source header (PMC11658854); why answer-only metrics hide it. Cross-page continued tables as a testbed. Thesis: coverage > ambiguity. Contributions.
2. **Task and benchmark.** Definitions; four-box strict; 564 docs; splits and exclusion; stress variants; annotation protocol; cost accounting.
3. **Identifiability framework.** Observation model; answer/source/correspondence; equivalence classes; closed-world certificate; coverage risk; counterexample to soundness; minimal witness; VOI acquisition objective.
4. **Measurement.** Identifiability profiles; ambiguity vs accuracy; failure taxonomy (coverage, row, column, numeric, box fragment); certificate calibration; stress results.
5. **Coverage repair method.** Triggers; expansion; literal search; same-column grouping; rebind; optional certificate stop; algorithm box; complexity/cost.
6. **Experiments.** Train, test, val; baselines (full, fixed-k, cert, token, PyMuPDF, native, POTATR/Ovis historical); ablations; mechanism checks; external 12.
7. **Discussion and limitations.** Medium effect; conditional row; exact role text; natural-question prevalence; learned parser baselines; remaining row/column/numeric work.
8. **Related work.** PubTables-QA/v2, DocAttriBench, CiteVQA, ExtractBench, POTATR, OvisOCR3, ActiveEvidence, FOVEA, InSight-doc, DocAtlas, DocLens, SymPE.
9. **Conclusion.**

## Related-work delta (from literature scan)

- **PubTables-QA** provides page-level evidence and only 26 cross-page header-carryover items; no role-level boxes.
- **PubTables-v2 / MPDocBench-Parse / LingDT / OvisOCR3** score table structure/merging (TEDS/GriTS), not ordered role→header→value links.
- **DocAttriBench / CiteVQA** score element-level answer attribution but not two ordered role-conditioned links across a page break.
- **ExtractBench** scores value+source at word/page granularity, not four boxes.
- **ActiveEvidence / FOVEA** formalize paid visual acquisition/stopping, but not symbolic provenance hypotheses at header/cell granularity; ActiveEvidence's own result was below always-on.
- **InSight-doc / DocAtlas / DocLens** are agentic readers; selection is page/crop-level, no provenance certificate.
- **SymPE** supplies symmetry/equivariance vocabulary; we use it as a mechanism test, not a contribution.

## Limitations / threats

- Reference-row conditioning on fresh splits; auto-row end-to-end not yet run there.
- Literal role text; natural paraphrases/derived roles untested.
- 112 fresh docs; combined CI lower bound 0; no claim of significance beyond direction/consistency.
- No learned parser baseline (POTATR/Ovis) re-run on fresh; PyMuPDF is a weak baseline.
- Medium effect; remaining row/column/numeric failures need separate methods.
- Benchmark documents are scientific PMC tables; natural-question prevalence is low (T090 audit: 4/37 comparison questions met the interface).
- Box IoU 0.5 penalizes multi-line header fragments; we report and partially repair this, but the metric choice matters.

## Next experiments (priority)

1. **Auto-row end-to-end on fresh 112** (no reference row) — closes the biggest deployment gap.
2. **POTATR and OvisOCR3 four-box baselines** on fresh 112 — strong learned parsers.
3. **Natural-question interface** — PubTables-QA v3 26 cross-page items; MMLongBench-Doc table/numeric subset.
4. **Row/column/numeric repair** — wrapped labels, full-grid column projection, merged numeric cells; target the 4 fresh + 6 train residuals.
5. **Coverage-risk gate** — predict whether a trigger will change the binding; reduce 7 fresh triggers / 3 wins to fewer reads.
6. **Theory** — write the coverage-risk definition and the closed-world unsoundness proposition; prove/argue greedy VOI submodularity.

## Venue

ACL/EMNLP main (document understanding, evaluation/analysis) or NeurIPS Datasets & Benchmarks (benchmark + measurement). The current evidence is strongest as an analysis/benchmark paper with a mechanism-validated method; a SOTA-method claim would require the row/column/numeric work and stronger parser baselines.