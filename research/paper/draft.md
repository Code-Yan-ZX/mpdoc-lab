# When Is the Evidence There? Coverage and Identifiability of Cross-Page Table Provenance

**Working draft — 2026-12-18. Not submission-ready. Numbers point to committed reports; TODO marks missing experiments.**

## Abstract

Document question answering systems increasingly return an answer together with the page or region that supports it. For tables that continue across a page break, however, the evidence is a *correspondence*: a queried column role must be linked to a header on an earlier page and to a numeric cell on the continuation page. We formalize this as a role-level provenance problem and introduce a benchmark of 564 evaluation documents (452 train, 112 fresh test/val) from verified cross-page tables scored by two ordered values, two header source boxes, and two value source boxes. We distinguish answer, value-source, header-source, and full-correspondence identifiability. On 452 documents, full correspondence is unique in only 110 cases; the 324 ambiguous cases are 99.4% correct, versus 99.1% for unique cases—observed ambiguity is benign. The 18 no-candidate cases are 0% correct, and all 21 residual failures have the correct evidence *outside the candidate set*. Injecting gold header edges fixes 13/21 failures (all 7 repeated-header cases); gold values add one, leaving 7 row/column failures. A closed-world score-margin certificate is therefore unsound: 13/443 certified bindings are wrong, 12 because the correct evidence was never observed and one because of early stopping. We propose two-level coverage repair: recover a missing target row by literal row-label search, and recover missing header evidence by expanding the crop, searching the nearest unobserved page for the queried role, merging wrapped header fragments, and rebinding. On fresh documents the header repair improves strict joint accuracy from 105/112 to 108/112 (three wins, zero losses; exact sign test p = 0.25); with automatic row localization and row repair, end-to-end accuracy reaches 106/112 (94.6%, exploratory). A strong POTATR parser reaches 102/112; a PyMuPDF table finder reaches 43/112. The effect is consistent but moderate (+2.7–2.9 pp); we report certificate-based early stopping and token fallback as cost/risk trade-offs, not free improvements, and identify row selection, numeric candidate extraction, and column projection as the remaining boundary. The four-box interface is rare in natural benchmarks (2 of 2,086 PubTables-QA questions); it measures a failure mode that answer-only and table-level metrics cannot see.

## 1. Introduction

Consider a clinical table that starts on page 7 and continues on page 8. Page 8 repeats no column headers. A question asks for the hazard ratio (HR) and standard error (SE) of a named row. A system can read the two numbers on page 8, yet to *attribute* them it must find the HR and SE headers on page 7 and establish which number belongs to which header. If it cites the HR header of a different table on page 9, the answer can be numerically correct while the evidence is wrong. Answer-only metrics cannot see this error. In our corpus this exact pattern is rare: on full evidence, 432 documents have both values correct but only 431 are strict, so one document has correct values and a wrong source. The dominant failure is broader—the decisive evidence is absent, so both value and source are wrong. The four-box metric is still necessary to expose the provenance failure mode, and the coverage diagnosis explains why most failures happen.

This paper studies that correspondence. We make four moves.

First, we define a strict role-level metric: two ordered values, two header source boxes, and two value source boxes, all at IoU ≥ 0.5. We build a benchmark of 564 evaluation documents from PubTables-v2 full-document PDFs, with 452 train-split documents and 112 fresh test/val documents that did not inform method design. The benchmark includes missing-header continuations, repeated-header continuations, and controlled stress variants.

Second, we separate four identifiability levels—answer, value source, header source, and full correspondence—and measure them. The surprising result is that observed ambiguity is not the main problem. Under the full evidence set at a 0.15 column-distance tolerance, full correspondence is unique in only 110/452 documents; the 324 ambiguous documents are 99.4% correct, essentially the same as the 99.1% for unique cases. The scoring prior resolves ambiguity well, and the pattern holds at 0.05 and 0.30 tolerances and with or without the row-order prior. The 21 residual failures are different: in every one, the correct binding is not in the candidate set at all (`gold_pairs=0`). Nine have no observed candidate; twelve have plausible but wrong candidates. Injecting gold header edges fixes 13/21, and gold numeric cells add one more, directly separating coverage from ranking. A score-margin certificate certifies the wrong candidates with high confidence; observed-only identifiability is thus unsound when the candidate generator is incomplete.

Third, we exploit the diagnosis. If the problem is coverage, the remedy is to read the missing evidence, not to re-rank. We propose two-level coverage repair. At the row level, when the front end produces no target row, we recover it by literal row-label search with a left-column filter and a token fallback. At the header level, when the binder abstains or its source is at least two pages away, we expand the readable crop upward by 24 pt, search the nearest unobserved preceding page for the literal role, merge multiple matches that belong to one wrapped or rotated header cell, and rebind once. The method has no learned parameters; its thresholds are fixed on train, it changes no scores, and it reads only triggered documents. On 452 train documents it improves strict accuracy from 431 to 444 (13 wins, 0 losses). On 112 fresh documents with a reference row it improves 105 to 108 (3 wins, 0 losses). End-to-end with automatic row localization, it improves 97 to 106/112; row repair finds 8/8 missing rows and 7 become strict.

Fourth, we report the boundary honestly. Certificate-triggered early stopping saves about 60% of header words but loses two fresh documents; token-level fallback recovers two extra cases but loses one. Neither is a free improvement. After two-level repair, the remaining six end-to-end failures are row selection (2), long-role header parsing (2), numeric candidate extraction (1), and column projection (1). The coverage mechanism has done its work; the next bottleneck is value/column extraction.

Our contributions are: (i) a role-level cross-page provenance benchmark and four-box metric; (ii) a measurement showing observed ambiguity is benign and coverage is the residual bottleneck; (iii) a two-level, no-learned-parameter coverage repair method with consistent non-destructive gains on unseen splits and an end-to-end result within two documents of the reference-row upper bound; (iv) an analysis of why closed-world provenance certificates are unsound, plus cost/risk curves for early stopping and token fallback.

## 2. Task and benchmark

### 2.1 Task

A document contains a table that starts on page \(s\) and continues on page \(t>s\). The continuation page contains a target physical row with a label and two numeric cells. The queried roles \(r_1,r_2\) are literal column titles. The system must output \((v_1,v_2)\), the physical boxes of the two header sources \(H_1,H_2\), and the physical boxes of the two value sources \(V_1,V_2\). A header source may be the original header on page \(s\) or a repeated header on page \(t\); either is accepted. Strict accuracy requires all values exact and all four boxes on the correct page with IoU ≥ 0.5.

### 2.2 Cohorts

| Cohort | Source | Documents | Missing header | Repeated header | Use |
|---|---|---:|---:|---:|---|
| Train | PubTables-v2 train projections | 452 | 150 | 302 | development + train evaluation |
| Test | PubTables-v2 test, new IDs | 39 | 13 | 26 | frozen confirmation |
| Val | PubTables-v2 val, new IDs | 73 | 26 | 47 | frozen confirmation |
| External | T090 budget/missing templates | 12 | 9 | 3 | self-selected sanity check (not benchmark) |

Test and val exclude every ID used in T083/T089/T090/T092. The official table annotations were downloaded from the PubTables-v2 archive and hash-checked; PDFs were downloaded from PMC OA. Full construction and audit commands are in the T093/T094 reports.

The train and fresh sets have zero overlap by document ID, PDF SHA-256, and first-page SHA-256. The train set contains 456 verified documents, of which 452 have an automatic target row and enter the main experiments (the other four are reported separately); the fresh set contains 112 (39 test, 73 val), all reference-row conditioned for the main table. The headline "564" is 452 train + 112 fresh evaluation documents, not 456 + 112 all-document total. The sets use 421 and 102 distinct role pairs, respectively; 46/912 train values and 11/224 fresh values are percentages. All 39 fresh missing-header documents have null target headers, and every reference has exactly two expected values and two source headers. A native-text check finds matching words in 224/224 expected-value boxes and non-empty text in 224/224 source-header boxes. This audit is in `research/results/T099/benchmark_audit.json`.

### 2.3 Observation model and cost

The train observations use the T090 detector/structure front end and a multiline header reader. Fresh reference-row observations use the same front end around the reference row. The end-to-end experiment uses the T087 front end's automatic row and then either its raw header views (weak front end) or the full T090-style header acquisition around the automatic row. Cost is reported as marginal native header words; page-index scans are reported separately. Detection and page indexing are shared upstream costs.

### 2.4 Stress variants

We use three controlled variants. (i) **Masking**: hide local repeated headers or upstream headers. (ii) **Competitor injection**: add a synthetic same-page header row that aligns each role with the wrong value. (iii) **Page gap**: select a source at least two pages before the target row. These isolate mechanisms; they are not estimates of natural prevalence.

## 3. Identifiability framework

### 3.1 Four levels

Let \(O\) be the set of read evidence regions. A binding \(h=(e_1,e_2)\) assigns each role a header cell and a numeric cell. Let \(H(O)\) be the bindings consistent with \(O\) under the observation model (literal role match, normalized column distance ≤ 0.15, table-number compatibility, and row-order precedence).

- **Answer identifiable**: all \(h\in H(O)\) give the same ordered value tuple.
- **Value-source identifiable**: all \(h\in H(O)\) give the same two numeric-cell boxes.
- **Header-source identifiable**: all \(h\in H(O)\) give the same two header-cell boxes.
- **Correspondence identifiable**: all \(h\in H(O)\) give the same role→(header, value) map.

For distinct ordered values and a unique header per role, answer and correspondence identifiability coincide. With duplicate or repeated headers—the 302 repeated-header documents—they do not: the value may be determined while the header source is not. In our natural corpus the two target values are never equal, so answer-without-value-source is empty; header-source and correspondence, however, differ sharply (189 vs 110 unique documents). The equal-value separation is real but rare; we leave a systematic equal-value benchmark to future work.

### 3.2 Closed-world certificates are unsound

A practical certificate uses the observed candidate set: certify if \(H(O)\) is a singleton or the score margin exceeds \(\tau\). This is sound only if the candidate generator is complete—if every possible evidence location is represented in \(O\). Real front ends are incomplete: headers may lie outside the crop, on an unread page, or in a wrapped/rotated cell. The correct binding can then be absent from \(H(O)\), and the remaining candidates can look perfectly coherent.

**Remark (why observed-only certificates are unsound).** A certificate that is a function of \(O\) alone cannot distinguish two documents with the same \(O\) but different true bindings, one of which is supported only by an unobserved region. This is close to definitional; its content is empirical. All 21 train residual failures have `gold_pairs=0`: the correct binding is not in the candidate set even after reading every detected region. Nine have no candidate and are correctly left uncertified; twelve have a coherent wrong candidate and are certified with margin up to 1.0. The empirical certificate risk is **13/443 = 2.93%**: twelve coverage failures plus one early-stopping ranking loss (PMC10591230). No observed-only certificate can remove the twelve without a coverage model.

A coverage-aware certificate adds an explicit term. Let \(U\) be unread regions and let \(A_U\) be the event that some \(u\in U\) supports a binding different from the chosen one. If the certificate requires \(P(A_U\mid O)<\delta\) in addition to observed uniqueness/score separation, its error is at most \(\delta\) plus the observed ranking error. The practical difficulty is estimating \(P(A_U\mid O)\); our repair actions are a deterministic proxy that reads the most likely supporting regions until the binder is stable.

### 3.3 Coverage risk and minimal witness

Let \(U\) be unread regions that could contain evidence. A coverage-aware certificate requires both (i) uniqueness/score separation within \(H(O)\), and (ii) a bound on the probability that some \(u\in U\) supports an alternative binding. The minimal witness is the smallest set of regions that makes the target binding unique; its cost is the read cost of those regions. On the train set, whenever any subset yields a strict binding, a single readable part suffices, and the oracle minimal subset averages 17.4–17.6 words versus 63.0 for reading all parts. This is the headroom that acquisition policies pursue.

### 3.4 Acquisition objective

Choosing the next region to read is a sequential experimental design problem. Expected entropy reduction is a useful organizing objective, but a formal submodularity guarantee requires conditional independence of region observations, which correlated headers and repeated tables violate. We therefore use VOI as motivation, not as a measured property, and do not claim an approximation guarantee. Our method has **no learned parameters**, but it does have hand-set thresholds (24 pt expansion, 8 pt match grouping, left-40% row filter, 0.15 column distance, margin τ = 0.05), all fixed on train. It reads in provenance order; triggers repair when the binder abstains or the source is far; expands and searches the nearest unobserved page; and stops when the candidate set is unique or the margin is high. We report the cost/risk frontier rather than optimality.

## 4. Measurement

### 4.1 Observed ambiguity is benign

| Observation level (0.15, row prior) | Unique | Multi | None | Strict rate (unique / multi / none) |
|---|---:|---:|---:|---|
| Answer | 192 | 242 | 18 | 99.0% / 99.6% / 0% |
| Value source | 192 | 242 | 18 | 99.0% / 99.6% / 0% |
| Header source | 189 | 245 | 18 | 98.9% / 99.6% / 0% |
| Full correspondence | 110 | 324 | 18 | 99.1% / 99.4% / 0% |

| Full correspondence | Unique | Multi | None | Strict (unique / multi / none) |
|---|---:|---:|---:|---|
| tolerance 0.05, row prior | 147 | 238 | 67 | 98.6% / 100% / 71.6%* |
| tolerance 0.15, row prior | 110 | 324 | 18 | 99.1% / 99.4% / 0% |
| tolerance 0.30, row prior | 39 | 397 | 16 | 97.4% / 99.0% / 0% |
| tolerance 0.15, no row prior | 96 | 347 | 9 | 96.9% / 97.4% / 0% |

\* The 0.05 "none" group is defined at 0.05 while the baseline binder uses 0.15; the 71.6% is a threshold artifact, not a contradiction.

The full-evidence binder is 431/452 strict. Non-unique cases are not more error-prone than unique ones; at 0.15 the multi group is 99.4% versus 99.1% for unique. The geometric score (literal match, column distance, same-page bonus, row-order prior) resolves ambiguity effectively, and the pattern is stable across tolerances and with/without the row prior. Treating ambiguity-set size as uncertainty would overstate risk. The only class with 0% strict is the no-candidate class.

### 4.2 Residual failures are coverage

All 21 full-evidence failures have `gold_pairs=0`: 9 have no candidate edge and 12 have a coherent but wrong candidate. To test whether this is coverage or ranking, we inject the reference header edges (text and boxes) into the candidate set and rebind with the same binder. Gold headers alone fix **13/21** failures; all 7 repeated-header failures are fixed. Adding gold numeric cells fixes one more (PMC11870438); seven remain even with both. Thus at least 13/21 are header-coverage failures, not ranking failures, and the repeated-header stratum is entirely coverage. The seven remaining are row/column/numeric errors (wrong row, column projection, table attribution).

This also corrects two prevalence impressions. First, value-only and heading-only counts show one document with correct values but a wrong header source, and one with correct headers but a wrong value; the dominant failure is that both are missing. The "correct answer, wrong table" pattern is real but rare (1/452 under full evidence). Second, five T092 residual "value-right/source-wrong" cases are multi-line header box fragments, not wrong columns; merging matches repairs four. The provenance metric remains necessary because it detects the rare wrong-source case and because box-level source errors are invisible to value-only scoring, but the paper does not claim that wrong-source is the dominant failure.

### 4.3 Box fragments masquerade as binding errors

Five residual failures have the correct column but a header box that covers only one line of a multi-line or rotated header. IoU with the full annotated header falls below 0.5, so the strict metric calls them wrong. Merging multiple literal matches that belong to one header cell repairs four of the five. This is a metric/reader interaction that any four-box benchmark must report separately from wrong-column errors.

The conclusions do not depend on the 0.5 cutoff. Re-scoring the train predictions at IoU 0.3, 0.5, and 0.7 gives base/repair 431/446, 431/446, and 430/445, with 15 wins and 0 losses at every threshold. Re-running the frozen fresh repair at the same thresholds gives 105/108 with 3 wins and 0 losses at all three (`research/results/T103/`).

### 4.4 Certificate calibration

Score margin is informative but not sufficient. Margin 0 gives 0% strict; margin > 0.05 gives 86–100%. However, the twelve coverage failures have margins up to 1.0 because their wrong candidates are internally coherent. The certificate's coverage is 98.0%, its risk is **13/443 = 2.93%** (twelve coverage failures plus one early-stopping ranking loss, PMC10591230), and all nine uncertified cases are failures. A selective system can abstain on the nine, but cannot detect the twelve without a coverage term.

## 5. Two-level coverage repair

### 5.1 Row level

Trigger only when the front end returns no target row. Search the literal row label on all pages; keep hits in the left 40% of the page; take a row band of ±5 pt; segment cells by horizontal gaps; require at least two numeric cells. If no exact hit, search label tokens of length ≥ 2, group hits by physical line, and keep a line covering at least two distinct tokens. Choose the candidate by matched-token count, left-column position, earliest page, and numeric-cell count. Rebuild the row and table segment; do not change the binder.

On the 112 fresh documents, 8 have no automatic row. Row repair finds 8/8 rows, 7 page-match, and 7 become strict after header repair. The one failure (PMC10503534) has the correct row but a column-mapping error.

### 5.2 Header level

Trigger when the row-order binder leaves a role without an edge, or when the selected source page is at least two pages before the row. Expand each readable crop upward by 24 pt, clamped to the page/table/row. Search the nearest unobserved preceding page for the literal role. Group multiple matches that vertically overlap or are separated by at most 8 pt into one header cell; this repairs wrapped and rotated headers. Merge original and new views, rebind once with the same binder.

On train, header repair improves 431→444 (13 wins, 0 losses; exact sign test p = 0.000244; 21 triggers, precision 61.9%; 910 added header words, 3.2% of the full-evidence word count, 70 words per win). On fresh reference-row documents, 105→108 (3 wins, 0 losses; exact sign test p = 0.25; 7 triggers, precision 42.9%; 440 added words, 146.7 words per win). Train is in-sample—thresholds and actions were designed on it—so the fresh result is the only independent estimate. End-to-end with row repair, 97→106/112; row repair was designed on the same eight no-row documents, so this number is exploratory.

### 5.3 Ablations

| Configuration | Train strict | Wins | Losses | Added words |
|---|---:|---:|---:|---:|
| Full evidence | 431 | — | — | — |
| Expansion only | 437 | 6 | 0 | 816 |
| Search only | 442 | 11 | 0 | 94 |
| Both (exact) | 444 | 13 | 0 | 910 |
| Abstain trigger only | 443 | 12 | 0 | 603 |
| Page-gap trigger only | 433 | 2 | 0 | 479 |
| Token fallback | 446 | 15 | 0 | 957 |

The two actions are complementary: expansion repairs headers just above the crop; search repairs headers on unread pages; match grouping repairs multi-line boxes. Page-gap alone contributes two wins. Token fallback adds two wins on train but loses one fresh document, so it is reported as an ablation, not a default. The train repair triggers 21 documents and wins 13 (precision 61.9%); fresh triggers 7 and wins 3 (42.9%). The cost per fresh win is 146.7 header words; the cost per train win is 70. These precision and cost-per-win numbers are the relevant deployment quantities, not the aggregate word ratio.

### 5.4 Cost and risk

| Policy | Train strict | Train words | Fresh strict | Fresh losses | Exact sign test (fresh) |
|---|---:|---:|---:|---:|---:|
| Full evidence | 431 | 63.0/doc | 105/112 | — | — |
| Certificate stop | 430 | 18.8/doc | 103/112 | 2 | p = 0.5 |
| Exact repair | 444 | +910 total | 108/112 | 0 | p = 0.25 |

Certificate stopping saves about 60–70% of header words but loses two fresh documents. It is a genuine cost/accuracy trade-off, not a non-inferiority result. Exact repair is the only policy that is non-destructive on both fresh cohorts, but its fresh effect is not statistically significant at n = 112 (p = 0.25); the interval and sign test are reported together.

### 5.5 Mechanism checks

Role-order equivariance holds in 111/112 fresh documents. Swapping the two literal header labels swaps the physical value cells in 92/108 fresh documents; T090's controlled single-frame swap gave 426/426 on train. The mechanism is strong but not universal; multiple views, duplicate headers, and ties explain the fresh exceptions. Synthetic same-page competitor injection is more discriminating: full evidence 62/107 vs upstream-first certificate 104/107, showing that reading a distractor can flip the binding. Natural later-page duplicates are largely handled by the row-order prior (42/51 vs 41/51), so the synthetic effect is a mechanism demonstration, not a natural prevalence estimate.

## 6. Experiments

### 6.1 Reference-row results

| Cohort | Full | Cert | Fixed 1 | Fixed 2 | Exact repair | Token |
|---|---:|---:|---:|---:|---:|---:|
| Train 452 | 431 | 430 | 361 | 420 | **444** | 446 |
| Test 39 | 35 | 34 | 29 | 34 | **37** | 36 |
| Val 73 | 70 | 69 | 51 | 65 | **71** | 71 |
| Fresh 112 | 105 | 103 | 80 | 99 | **108** | 107 |

Fixed 1/Fixed 2 read the top 1/2 table parts in the frozen T090 rank order (target part first, then table match, page distance). The train row is **in-sample**: thresholds, triggers, and actions were designed on it, so the train/fresh agreement (+2.88 pp and +2.68 pp) is consistency, not independent replication. Exact sign tests: train repair p = 0.000244; fresh repair p = 0.25; val p = 1.0; test p = 0.5. The combined fresh interval is [0.00, +6.25] pp; the lower bound is zero, so we claim direction and consistency, not significance. PyMuPDF `lines` finds 43/112 strict, `text` 14/112; same-window native reading finds 100/112 (native views within the same page window, no upstream reflow).

A learned parser baseline is stronger. POTATR v1.1-Pub (28.9M parameters, official page inference at 100 DPI, native word unions, same row placement and geometric binder) reaches **102/112 (91.07%)** strict, with 103/112 values and 102/112 four-box, on the same reference row and page window. It is far above PyMuPDF, but still below full native evidence (105/112) and two-level repair (108/112): +3 and +6 documents, respectively. The result rules out the explanation that a strong parser makes coverage/binding trivial; POTATR recovers table structure but still lacks an explicit role→previous-page-header correspondence. At the stratum level POTATR is 34/39 on missing-header and 68/73 on repeated-header, close to native full evidence on missing headers (35/39) but below it on repeated headers (70/73).

### 6.2 End-to-end

| Stage | Strict | Notes |
|---|---:|---|
| Auto-row full evidence | 97/112 | 8 no-row counted as failures |
| Auto-row + header repair | 99/112 | +2, 0 losses |
| + row repair | **106/112** | 8/8 rows found, 7 strict; reference-row upper bound 108 |

The weak T087 header front end (raw views only) gives 38/112 full and 81/112 after repair, with 43 wins, 0 losses and 51 triggers. This shows the repair layer can compensate for severe under-reading, but it also shows that a weak front end is not a substitute for full header acquisition. The row-repair step was designed on the same eight no-row documents it is evaluated on, so 106/112 is exploratory; a leave-one-out or new no-row sample is needed before claiming the end-to-end number as confirmatory.

### 6.3 External and template checks

The 12 external T090 templates go from 5/12 to 9/12 exact repair (5/12 to 10/12 with token fallback), with zero losses. The sample is small and self-selected, but the direction matches the fresh cohorts.

A natural-question audit of PubTables-QA v3 quantifies the interface gap (T097). The benchmark has 2,086 questions over 362 documents, including 224 "Cross-page Continuation" questions; 26 of those 224 are marked header-carryover. Manual audit of the 26 (T090) finds only two human-written items that annotate the same continuation row's two values and the previous-page header boxes (both from PMC10768938 Table 2); the others are table-level aggregation/counting or lack role-level boxes. The four-box interface therefore covers a small but important slice of natural table questions: it measures a failure mode that answer-only and table-level metrics cannot see, rather than most of the benchmark.

### 6.4 Remaining failures

After two-level repair, six end-to-end documents fail: two have the wrong row (the automatic row is on a later page than the reference), two have a long role whose header is not matched even by token search, one lacks a numeric cell in the row pool, and one has a column-mapping error. These are value/column/row-selection problems, not coverage. The coverage mechanism has reached its boundary.

## 7. Related work

**Cross-page table QA and parsing.** PubTables-QA provides page-level evidence for multi-page table questions, with only 26 cross-page header-carryover items and no role-level boxes. PubTables-v2, MPDocBench-Parse, LingDT-VL-OCR, and OvisOCR3 score table structure, merging, or TEDS/GriTS; they do not score ordered role→header→value links. POTATR is a strong page parser but cannot express cross-page header correspondence. Our POTATR comparison runs its official page inference with our row placement and geometric binder, so it measures parser quality plus the shared binding layer, not an end-to-end parser or agent; running the repair layer on POTATR outputs is a useful missing ablation.

**Evidence attribution.** DocAttriBench and CiteVQA score element-level answer attribution and expose reliability gaps hidden by answer-only metrics. Their evidence is an unordered set of layout elements; our object is two ordered role-conditioned links across a page break. ExtractBench jointly scores value and source at word/page granularity, not four boxes.

**Active reading.** ActiveEvidence models paid visual observations with verifiable acquisition gaps; FOVEA formalizes budgeted acquisition as Bayesian optimal experimental design. Both operate on crops/resolutions or remote sensing, not symbolic provenance hypotheses at header/cell granularity; ActiveEvidence's own result was below always-on acquisition. InSight-doc, DocAtlas, and DocLens are agentic readers with page/crop selection but no provenance certificate. Our contribution is the symbolic hypothesis space, the coverage-vs-ambiguity diagnosis, and the four-box evaluation.

**Symmetry.** SymPE supplies equivariance/symmetry-breaking vocabulary. We use role-order equivariance and header-text counterfactuals as mechanism checks, not as a theoretical contribution.

## 8. Limitations

- Fresh results are conditional on the reference row for the main table; the end-to-end section uses automatic rows but only on the 112 fresh documents.
- Role text is literal; natural paraphrases and derived roles are untested. The T090 natural audit found only 4/37 comparison questions that met the interface, and PubTables-QA v3 has only 2/26 header-carryover items with role-level two-value boxes (2/2,086 questions overall). The benchmark measures a rare but important failure mode, not the majority of natural table QA.
- The fresh sample is 112 documents; the combined interval lower bound is zero. The effect is consistent but moderate.
- POTATR is the only learned parser baseline re-run on the fresh 112; OvisOCR3 was not re-run (weights unavailable locally). POTATR is strong (102/112) but does not express role→previous-page-header links.
- The benchmark is scientific PMC tables; generalization to financial, legal, and form-like documents is untested.
- IoU 0.5 penalizes multi-line header fragments; we repair some and report the rest, but the metric choice matters. Train and fresh conclusions are stable at IoU 0.3/0.7 (train 431/446 and 430/445; fresh 105/108 at all three thresholds).
- Row repair was designed on 8 fresh no-row documents; confirmation on a new split is needed.
- Gold boxes come from PubTables-v2 cell annotations plus projection and physical verification; we have a native-text check (224/224 value boxes, 224/224 header boxes non-empty) but not a two-annotator IAA study or adjudication. The fresh cohorts are filtered convenience samples (T093: 90 projected → 60 downloaded → 39 admitted; T094: 92 → 90 → 73), so stratum proportions are not population estimates.
- No VLM/agentic grounding baseline was run; POTATR is a parser plus our binder, not an end-to-end document agent.

## 9. Conclusion

Cross-page table provenance is limited less by ambiguity among observed candidates than by whether the decisive evidence was read at all. Observed ambiguity is common but benign under a geometric binder; residual failures are coverage gaps, and observed-only certificates are unsound on them. Two-level coverage repair—recover the row, then recover the header—has no learned parameters, is non-destructive, and improves strict four-box accuracy by about 2.7–2.9 pp in the same direction on train and fresh splits; the fresh effect is not individually significant at n = 112 (p = 0.25). End-to-end it reaches 106/112 (exploratory), within two documents of the reference-row upper bound. The remaining failures are value, column, and row-selection errors. We hope the benchmark and the coverage framing move document provenance evaluation from answer-only metrics to evidence that is actually there.

## References (working list; author lists and exact venues TODO)

1. PubTables-QA: A Benchmark Toward Cross-Page Table Reasoning in Table VQA. KDD 2026 workshop. https://huggingface.co/datasets/pubpub/pubtables-qa_v3
2. PubTables-v2: A Large-Scale Dataset for Full-Page and Multi-Page Table Extraction. arXiv:2512.10888 (WACV 2027). https://arxiv.org/abs/2512.10888
3. DocAttriBench: Benchmarking Document Answer Attribution. BMVC 2026. arXiv:2609.20574. https://arxiv.org/abs/2609.20574
4. CiteVQA: Benchmarking Element-Level Citations for Document VQA. arXiv:2605.12882. https://arxiv.org/abs/2605.12882
5. ActiveEvidence: Decision-Focused Evidence Graphs with Verifiable Acquisition Gaps. arXiv:2610.20532. https://arxiv.org/abs/2610.20532
6. LingDT-VL-OCR / FinDocBench: Cross-Page Financial Document Parsing. arXiv:2603.11044. https://arxiv.org/abs/2603.11044
7. OvisOCR3: Cross-Page Table Reconstruction with a 0.8B OCR Model. arXiv:2610.33066. https://arxiv.org/abs/2610.33066
8. POTATR: Image-to-Graph Page Parsing. arXiv:2606.09788. https://arxiv.org/abs/2606.09788
9. ExtractBench: Joint Value, Source, and Cost Evaluation for Document Extraction. arXiv:2607.29677. https://arxiv.org/abs/2607.29677
10. MPDocBench-Parse: Multi-Page Document Parsing Benchmark. arXiv:2605.22100. https://arxiv.org/abs/2605.22100
11. AWM: Answerable Working Memory for Long-Document QA. EMNLP 2026 Findings. arXiv:2608.25618. https://arxiv.org/abs/2608.25618
12. Anchored Reasoning on Tables (V-tableR1). EMNLP 2026 Findings. https://aclanthology.org/2026.findings-emnlp.2306/
13. DocSEAM: Bidirectional Cross-Page Attention for Document QA. arXiv:2611.34420. https://arxiv.org/abs/2611.34420
14. FOVEA / The Perceptual Bandwidth Bottleneck. ICML 2026. arXiv:2605.01345. https://arxiv.org/abs/2605.01345
15. InSight-doc: Agentic Long-Document Perception. EMNLP 2026 Findings. https://aclanthology.org/2026.findings-emnlp.1151/
16. DocAtlas: Mutable-State Interaction for Long-Document QA. arXiv:2608.07527. https://arxiv.org/abs/2608.07527
17. DocLens: Multi-Agent Coarse-to-Fine Evidence Localization. arXiv:2511.11552. https://arxiv.org/abs/2511.11552
18. HyperDoc: Budget-Aware Evidence Selection over Document Hypergraphs. arXiv:2610.35542. https://arxiv.org/abs/2610.35542
19. SymPE: Probabilistic Symmetry Breaking for Equivariant Networks. arXiv:2503.21985. https://arxiv.org/abs/2503.21985
20. MMLongBench-Doc: Benchmarking Long-Context Document Understanding. NeurIPS 2024. https://arxiv.org/abs/2407.01523
21. AWS Textract Multi-Page Table Handling (`LINK`). https://aws.amazon.com/blogs/machine-learning/postprocessing-with-amazon-textract-multi-page-table-handling/
22. FinRule-Bench: Rule-Grounded Financial Statement Verification. arXiv:2603.11339. https://arxiv.org/abs/2603.11339

## TODO before submission

1. POTATR four-box baseline on the fresh 112. (Done: 102/112; OvisOCR3 still missing. Add a repair-on-POTATR-outputs ablation.)
2. Natural-question interface on PubTables-QA v3's 26 cross-page items and MMLongBench-Doc table/numeric questions. (Audit done: 2/26 have role-level two-value boxes; still need an end-to-end natural-question run and MMLongBench-Doc audit.)
3. Confirmation of row repair on a new split/templates, or a leave-one-out design on the eight no-row documents.
4. Value/column repair for the final six end-to-end failures.
5. Two-annotator human audit (≈60 documents: 20 missing-header, 20 repeated, 20 failures), Cohen's κ, and IoU 0.3/0.5/0.7 sensitivity. Native-text check is done (224/224), IAA is not.
6. VLM/agentic grounding baseline on a 50-document subset.
7. Exact McNemar/sign tests are in the text; add a single table of all paired tests and cost-per-win.