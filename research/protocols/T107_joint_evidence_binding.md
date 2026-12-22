# T107 — Where is recoverable error mass in semantic-role → document-evidence binding?

Status: pre-registered 2026-12-22 (executor). User directive of 2026-12-21/22 in
`USER_DIRECTIVES.md`. This protocol is frozen before any T107 outcome is computed.

## Why this task exists

T106 concluded that, under a frozen parser/template stack, one more read does not rescue
numeric-QA residuals. That conclusion is narrower than it looks, and the user identified
three reasons not to generalise it:

1. In the financial blind set (25 questions, 5 unseen companies) **every `ambiguous` flag is
   false**. The interpretation-disambiguation trigger therefore never fired; the hypothesis
   was not tested on ambiguous items.
2. **TRIG1 has different candidate-page permissions** from REL/ADJ/RND/IDR: its page is
   derived from the gold `target_page` and the model's selected header pages, not from the
   same unobserved-page pool as the other arms. Its +2 gain cannot be attributed to page
   selection.
3. The frozen **oracle truncates each role to Top-6** (`role_candidates(..., limit=6)`), so
   "0/17 rescues" only rules out rescues inside that truncated pool.

The user's directive is to re-open the core method question: are the residual errors caused
by **independent per-role matching producing jointly inconsistent combinations**, and can a
**learnable joint evidence binding** (or a better mechanism) recover them? Before building a
method, measure how much recoverable mass exists and where.

## Scientific question and competing hypotheses

**Question.** In long-document numeric QA, when several semantic roles (field, row anchor,
period/column, table part) must be bound to document evidence, what fraction of errors is
recoverable by changing the *binding algorithm* rather than the parser/template?

Competing explanations, each with a different predicted intervention:

| id | explanation | predicted recoverable mass | intervention |
|---|---|---|---|
| H1 | **Combinatorial binding**: the correct candidates exist, but independent per-role matching chooses a jointly inconsistent tuple (wrong row/period/table pairing) | gold cells are in the candidate pool; an assignment satisfying all cues reproduces the answer | joint/constrained binding |
| H2 | **Candidate generation**: the correct label/value never enters the candidate set (parser, line-item segmentation, schema, page locator) | gold cells absent or unparsable | structured candidate generation / parser |
| H3 | **Semantic mapping**: candidates exist, but the question→label/role mapping is wrong even when the correct label is visible | gold label present, model selects another | question→schema induction / learned role linking |
| H4 | **Annotation/definitional**: the gold answer is not derivable from the document under any binding (benchmark convention, rounding, external definition) | no assignment reproduces the answer | out of scope; report and exclude |
| H5 | **Operation/algebra**: binding is right but the operation/formula is wrong | gold cells bound, answer wrong | operation induction |

The four-way decomposition the user asked for maps to H2 (candidate missing), H3/H1
(candidate present but wrong selection), H1 (multiple-role combination error), and
H2/parser (parse failure). H4 is a ceiling term and must be measured, not assumed.

## Frozen assets and scope

- **Primary natural benchmark**: PubTables-QA v3 official test (`2,086` questions, `362`
  documents, `research/results/T104/pubtables_qa_v3`-equivalent local copy at
  `artifacts/T104/pubtables_qa_v3`) joined to PubTables-v2 full tables
  (`artifacts/T079/corpus/pubtablesv2/Full Documents`, `grid_con`, `parts`, `cells`).
  The annotation `cell_values` give gold `(table_id, row_idx, col_idx, role, value)` and the
  corpus `grid_con` gives the **full candidate grid with no truncation**. This isolates
  H1/H3/H5 from parsing (H2) and has page/table structure for cross-page and cross-table
  questions. It is biomedical, i.e. cross-domain from the 10-K work.
- **Secondary real end-to-end**: MMLongBench-Doc 10-K subset already used by T104–T106
  (83 questions, 8 seen companies) and the 25-question 5-unseen-company blind set, for
  external validity only. No new company/template rules.
- **Optional cross-domain check**: FinQA / TAT-QA / MultiHiertt if downloaded; they add
  gold programs and text-table joint evidence. They are not required for the primary claim.
- **Models**: Qwen2.5-VL-3B-Instruct, Qwen3-VL-8B-Instruct (8-bit), Qwen3.5-9B (text/8-bit)
  are available. GPU 2/3 are free at registration; use `CUDA_VISIBLE_DEVICES` and one GPU
  per run. No model is used as a judge for a reported number; the standing judge is
  `gpt-6-luna` with `--model gpt-6-luna --add_notanswerable` where judged accuracy is needed.
- **Gold**: used only for scoring, decomposition, and oracle diagnostics. It is never an
  input to a method's candidate generation, page selection, binding, or answer.

## Stage 0 — measurement and re-audit (no method claim)

### S0.1 T106 caveat audit (read-only)
- Count `ambiguous` true/false in `fin_blind_rows.jsonl`; show the exact definition and the
  trigger rate of IDR_SEL.
- Recompute the frozen oracle with **no per-role truncation** (full candidate list) on the
  same 83 financial questions; report whether any of the 17 template-bearing residuals
  becomes reachable, and the rank of the gold candidate when it exists.
- Audit TRIG1's page pool vs the other table arms: for each document, list whether TRIG1's
  page was in the same `all_pages` set available to REL/ADJ/RND/IDR, and whether it used gold
  `target_page`. Report the paired result with TRIG1 excluded from causal page-selection
  claims.

### S0.2 Gold-binding benchmark construction (PubTables-QA + PubTables-v2)
- Map every annotated operative cell to its `grid_con` coordinate; verify the value string
  matches. Report unmapped cells and why (table-index mismatch, value normalisation).
- Derive the **gold program** for each question from its annotated cell set: test a fixed,
  pre-registered operation vocabulary (lookup, diff, ratio, sum, count, max, min, max−min,
  argmax/argmin, mean) over the annotated cells and keep the question only if exactly one
  operation reproduces the gold answer within the benchmark tolerance. Report the excluded
  set by reason (no op reproduces, multiple ops, non-numeric answer, annotation missing).
- Freeze two splits by **document** (no document in both): development (50%) and held-out
  (50%), stratified by case_name and operation. All thresholds/tuning use development only.
- Candidate space: every numeric cell of the gold table(s), **untruncated**, including
  pages/parts from `parts`. Candidate identity is `(table_id, row_idx, col_idx)`.

### S0.3 Error decomposition (the decisive measurement)
For every question in the development split, compute:

1. **Candidate availability**: are the gold operative cells present in the full grid? (By
   construction yes; this validates the join.) Then repeat on a **parsed interface**
   (PyMuPDF line/row reconstruction on the 141 documents with local PDFs) to estimate H2:
   is the gold cell's value present in the parsed candidate set, and is its row/column
   identity recoverable? Report the gap between gold-grid and parsed-grid availability.
2. **Independent selection**: a pre-registered lexical scorer (BM25 / token-overlap) scores
   each cell by the question vs `row_label + column_header + row anchor text`; each role slot
   takes its own top-1. Record exact binding match and answer correctness.
3. **Combination recoverability**: enumerate assignments that satisfy the joint constraints
   (same table; column consistency for diff/ratio; row-anchor conjunctions for filters;
   one value per slot; no cell reuse unless the operation requires it). Report, at per-cue
   top-k for k=1,3,5,10,all, whether the gold assignment is inside the Cartesian product and
   whether a **consistent** assignment reproduces the gold answer. The gap between
   independent top-1 and joint-constrained search is the H1 headroom.
4. **Error type** for every independent failure: wrong row anchor, wrong column/period,
   wrong table/page, wrong operation, unparsable/format, or no-op-reproduces (H4).

The decisive statistic is the **joint-recoverable fraction of independent errors** on the
development split, with a document-cluster bootstrap interval. H1 is supported only if the
gold assignment is reachable under the joint constraints for a substantial fraction of
independent errors, and the failures are combination-type rather than wrong-single-cue.

### S0.4 Literature check
Search recent top-venue and preprint work on table/numeric QA, joint cell/header binding,
schema linking, structured decoding, and evidence interfaces (e.g. ACL/EMNLP/NAACL/ICLR/
NeurIPS 2024–2026). Record the closest 5–10 methods, what they already solve, and at least
one experiment that could falsify H1 against them. Do not claim novelty before this check.

## Stage 1 — method (conditional on Stage 0)

Pre-registered decision rule:

- If joint-recoverable fraction of independent errors is **< 20%** on development, or if the
  failures are dominated by a single wrong cue rather than a combination, **do not build a
  joint binder**; pivot to the dominant term (candidate generation / semantic mapping) and
  report the negative for H1.
- If joint-recoverable fraction is **≥ 20%**, build the simplest joint binder that acts on
  exactly that gap: constrained assignment over the full candidate grid with
  (a) role-slot scoring, (b) document-structural consistency (table/part, column/period,
  row-anchor conjunctions, units), and (c) an execution check. Compare against:
  independent per-role top-1, the strongest available generic reader (Qwen3.5-9B text,
  Qwen3-VL-8B on the page image), DocLens-style sampling where applicable, and the frozen
  compiler on 10-K. A learned joint scorer is allowed only if the constrained version
  already shows headroom; training data must come from development documents only.
- Success gate for a method claim: on held-out documents, exact answer accuracy improves by
  **≥ 3 points** over the strongest independent baseline with a paired document-cluster 95%
  CI excluding 0, and the gain is not explained by more candidates, more compute, or gold
  information. Binding exact-match and rescue/regression counts are reported alongside.

## Metrics and reporting

- Full-denominator exact answer accuracy (all questions, not answered-only), binding exact
  match, coverage/abstention, rescues and regressions, per-`case_name` and per-operation
  breakdown, document-cluster bootstrap 95% CI, McNemar exact test for paired arms.
- Every number has a command and an output file. Per-question jsonl is committed. Gold is
  never an input. Any deviation from this protocol is listed under `## DEVIATIONS`.

## Falsification commitments

- H1 is rejected if the joint-constrained oracle cannot recover independent errors at the
  pre-registered rate, or if the joint binder does not beat independent top-1 on held-out
  documents.
- H2 is rejected if parsed-grid availability is close to gold-grid availability and errors
  remain selection errors.
- H3 is rejected if, when the gold label is present in the candidate set, the failure is not
  a label-choice error.
- H4 is reported as a ceiling and never counted as method headroom.
- A negative on H1 does not generalise to "binding is not the bottleneck" unless the
  candidate pool is untruncated, the gold grid is used, and the page/table permissions are
  equal across arms. The T106 caveats above are binding on every claim.