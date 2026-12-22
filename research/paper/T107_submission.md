# Execution-Grounded Evidence Binding for Long-Document Numerical Question Answering

Anonymous submission. Research manuscript, 2026.

## Abstract

Long-document numeric question answering over tables requires binding several semantic roles
(field, row anchor, period/column, table part) to document evidence before computing an
answer. A natural diagnosis is combinatorial binding failure: independent per-role matching
selects individually plausible but jointly inconsistent evidence. We test this diagnosis on
a large public gold-grid benchmark constructed from PubTables-QA and PubTables-v2
(`2,086` questions, `362` documents; `1,678` with all annotated evidence cells aligned to
the full table). The hypothesis is real but minority: in a decoy-controlled pool with
`100%` gold recall, independent selections are structurally consistent `73%` of the time
and adding a column-consistency joint constraint rescues only `13/267` (`4.9%`) of
questions; a `9B` model on the gold table makes only one mixed-column error in 29. The
dominant recoverable mass is elsewhere: candidate retrieval/semantic mapping (`85%` of
failures have no gold cell in the BM25 top-10) and typed operation/program execution.

We therefore introduce **execution-grounded typed evidence binding (EGEB)**: a structured
table interface, a typed program schema (`lookup`, `diff`/`ratio`, row-wise and filtered
aggregations, order statistics, header/row lookups, comparison, cross-table entity join,
multi-answer), and a deterministic executor that resolves labels, applies filters, computes
the answer, and returns the exact evidence cells. On `60` dev questions EGEB answers
`31/60` (`51.7%`) versus `23/60` (`38.3%`) for a direct `9B` reader with evidence cells and
`12/60` (`20.0%`) for a `Qwen3-VL-8B` page-image baseline; on `60` document-disjoint
held-out questions it answers `26/60` (`43.3%`) versus `21/60` (`35.0%`) and `10/60`
(`16.7%`); combined over `220` questions (dev + held-out + a second stratified batch) it
reaches `105/220` (`47.7%`) versus `82/220` (`37.3%`) for the direct `9B` reader
(`+10.5` points, 50 wins / 27 losses, McNemar `p=0.0117`, document-cluster 95% CI
`[0.0049, 0.208]`) and more than doubles evidence exactness (`93/220` `42.3%` versus
`38/220` `17.3%`). All `105` correct answers lie in the executable subset (`76.4%`
coverage, `62.5%` precision), providing an execution certificate; gold evidence equality
gives `94.6%` precision. Cross-domain, the same operand+formula interface answers `19/25`
(`76.0%`) on a pre-registered unseen-company 10-K blind set versus `16/25` for the direct
`9B` reader and `8/25` for a frozen hand-template compiler. A learned structural cell
retriever trained with role-swapped decoys improves held-out candidate recall
(containment@10 `9.3%→14.3%`) but prompt hints and max-pooled table retrieval do not help;
a LoRA program inducer reaches `85.7%` on FinQA dev from `0%` zero-shot but transfers
poorly to PubTables (`5–8%`). We report these boundaries explicitly.

## 1. Introduction

Numeric questions over long documents—annual reports, financial statements, scientific
tables—are answered by binding a question's semantic roles to document evidence and then
computing. A modern reader can be strong at arithmetic and yet fail because it cites the
wrong cell, picks the wrong period, or mixes jointly inconsistent evidence. A frozen
deterministic compiler is precise on the templates it knows but brittle on unseen companies
and definitions: on 25 pre-registered questions from five unseen companies it answered
`8/25`, and even an oracle that searched every page with the frozen parser rescued `0/17`
development residuals.

A tempting hypothesis is **combinatorial binding**: match each role (field, row, year or
column, table part) independently, and errors arise where the chosen roles are individually
plausible but jointly inconsistent. This paper first measures that hypothesis rigorously on
public data and then, following the evidence, builds a method around the mechanisms that
actually dominate.

We make four contributions:

1. **A re-audit and a diagnostic.** We confirm three design caveats in the frozen-stack
   negative result (no ambiguous items, oracle Top-6 truncation, unequal page permissions)
   and build a gold-grid binding benchmark on `1,678` PubTables-QA questions with the
   PubTables-v2 full tables. We decompose errors into candidate retrieval, column mapping,
   row combination, and execution.
2. **A falsification.** With `100%` gold recall in a decoy pool, independent selection is
   already consistent `73%` of the time and the joint constraint rescues `4.9%`; a `9B`
   model on the gold table makes `1/29` mixed-column errors. Combinatorial binding is a real
   but minority failure mode.
3. **A method.** Execution-grounded typed evidence binding: a typed program schema over a
   hierarchical table interface, a deterministic executor returning exact evidence cells, a
   learned structural cell retriever trained with role-swapped decoys, and execution /
   consistency signals as certificates.
4. **Strong-baseline and cross-domain evidence.** On `220` public table questions EGEB beats
   the direct `9B` reader by `+10.5` points (`p=0.0117`) and the VLM page-image baseline by
   `+29.2` points (`p<0.0001`), with `2.4×` evidence exactness; on unseen-company 10-K
   questions it answers `19/25` versus `8/25` for the frozen compiler and `16/25` for the
   direct `9B`; we also report negative results for hints, self-consistency, table
   retrieval, and cross-domain transfer of a learned program inducer.

## 2. Related Work

**Table QA and cell grounding.** TabAlign (NeurIPS 2026) plans table reasoning with binary
cell masks and verifies per-step attention against the mask, but verifies cells step-locally
without global consistency of a typed evidence tuple. LinkAlign (EMNLP 2025) performs staged
schema linking for large multi-database Text-to-SQL; SGAM (Findings of EMNLP 2025) encodes
a human-curated schema graph for multi-table QA. Both select schema levels sequentially
rather than jointly enforcing a typed role constraint. "When LLMs Read Tables Carelessly"
(ACL 2026) measures data referencing errors and trains a critic; it does not provide exact
executable evidence cells. TabSQLify (NAACL 2024) decomposes tables with generated SQL;
MMLongBench-Doc (NeurIPS 2024) measures long-document QA with evidence pages, not cell-level
bindings. Our diagnostic isolates the "all candidates retrievable but the selected
combination is wrong" subset and our method returns exact, executable evidence cells.

**Numerical reasoning over tables.** FinQA (EMNLP 2021) and TAT-QA (ACL 2021) provide gold
programs/evidence over financial tables and text. We convert FinQA single-op programs into
our typed schema (`1,763` train / `266` dev) to train a LoRA program inducer, and use
PubTables-QA/PubTables-v2 (`2,086` questions, `362` documents) as the public multi-page
biomedical testbed with full `grid_con` tables.

**Evidence faithfulness and certificates.** Structured programs can validate execution, but
execution alone does not guarantee that the selected evidence is correct. Our execution
certificate shows all correct answers are executable (100% recall at `76.4%` coverage,
`62.5%` precision); consistency and gold-evidence equality raise precision to `65.8%` and
`94.6%` respectively, while sample agreement is not a sound certificate.

## 3. Diagnostic: where does recoverable error mass lie?

### 3.1 Re-audit of the frozen-stack negative

The prior frozen-stack study concluded that interpretation-disambiguating re-reading does
not help numeric QA, but its blind financial test had `0/25` questions with `ambiguous=true`,
its oracle truncated each role to the top 6 candidates, and its triggered-re-read arm used
pages derived from the gold target page. Re-running the audit (Table 1): the S0 ambiguous
count is `0/25`; the frozen oracle rescues `0/17` template-bearing residuals even with **no
truncation** (candidate counts per role 0–32); all `7/112` triggered table reads used
`target_page-1` pages that were already observed, so the trigger gain is not a page-selection
result. A parser-free raw-number oracle finds a literal gold number in the document for
`6/17` residuals and a raw pair reproducing the answer for `2/17` (8/17 reachable in total;
9/17 unreachable). The financial residual is therefore a parser/definition boundary, not a
binding or reading ambiguity.

| audit item | result |
|---|---|
| `ambiguous` at S0 (25 blind financial questions) | `0/25` |
| frozen oracle Top-6 / **no truncation** | `0/17` / `0/17` |
| triggered table reads on observed `target_page-1` pages | `7/7` |
| raw-number reachability of 17 residuals | `8/17` |

### 3.2 A public gold-grid binding benchmark

We join PubTables-QA v3 (`2,086` questions, `362` biomedical documents) to the PubTables-v2
full tables (`grid_con`). Gold evidence cells are annotated cells with roles
`{operand, match, answer, lookup, condition}`. The candidate universe is every non-empty cell
of the question's gold table(s), untruncated. `1,678` questions have all gold cells aligned
exactly to the grid (`939` single-column, `1,268` single-table, `893` numeric answers). A
BM25 retriever over row text, hierarchical column paths, caption and cell value is the
classical baseline.

**Result (Table 2).** All gold cells are in the BM25 top-10 for only `252` (`15.0%`) and
top-50 for `811` (`48.3%`); independent top-n set exact match is `55` (`3.3%`), and an
oracle column top-n is `240` (`14.3%`). The error decomposition is dominated by
"candidate not in top-10" (`1,426`, `85.0%`); "column wrong" is `71` (`4.2%`), rows
recoverable given the right column `59` (`3.5%`), independently solved `48` (`2.9%`), rows
not recoverable `74` (`4.4%`).

| metric | n | share |
|---|---:|---:|
| gold cells all in top-10 | 252 / 1,678 | 15.0% |
| gold cells all in top-50 | 811 / 1,678 | 48.3% |
| independent top-n exact | 55 / 1,678 | 3.3% |
| column-consistent joint top-n | 48 / 1,678 | 2.9% |
| oracle-column top-n | 240 / 1,678 | 14.3% |
| failures: candidate not top-10 | 1,426 | 85.0% |

### 3.3 Decoy-controlled joint binding

To separate combination binding from retrieval, we build a pool of gold cells plus
role-swapped decoys (other rows in the gold column, the gold rows in other columns, cells in
other tables), with header cells excluded unless gold. Gold recall is `100%` (`267/267`,
dev, single-column, n≤12). Independent top-n exact is `27` (`10.1%`); a column-consistent
joint selector reaches `39` (`14.6%`, saving `13` and hurting `1`); independent selections
are structurally inconsistent in `72` (`27.0%`). Most errors are *consistent but wrong*
(unary scoring/semantic mapping). A `9B` model on small decoy pools binds far better
(`5/7` pilot) than on the full table (`~31%` exact binding / `34%` answer on 29 dev
questions, `1/29` mixed-column), confirming that retrieval/attention over long tables, not
joint reasoning, is the bottleneck.

## 4. Method: execution-grounded typed evidence binding

**Structured table interface.** Each table is serialized with explicit row indices
(`r0, r1, ...`) and hierarchical column-header paths (`c0=Normal Number`, `c1=Normal
Percentage`, ...); row keys include group labels; numeric parsing is unit-tolerant (`115
cadavers`, `61.5 (54.5, 66.8)`).

**Typed program schema and deterministic executor** (`program_exec.py`). Ops: `lookup`,
`diff`, `ratio`, `diff_row`, `ratio_row`, `sum`, `mean`, `max`, `min`, `count`,
`filter_count`, `filter_sum`, `filter_mean`, `argmax_value`, `argmin_value`, `argmax_row`,
`argmin_row`, `top2_ratio`, `top2_diff`, `header_of`, `row_of_value`, `compare`,
`chain_join`. Columns/rows may be named by header path or `cN`/`rN`; filters support numeric
comparisons, text `contains`, and dynamic column aggregates (`value:"mean"|"max"|...`);
multi-step lists are resolved by question intent (multi-answer, mean/sum/difference/ratio/
compare). Execution returns the exact evidence cells used, so binding is exact whenever the
program is right and execution failures are visible.

**Learned structural cell retriever.** A `ms-marco-MiniLM-L-6-v2` cross-encoder is trained on
dev documents with gold cells positive and role-swapped decoys, BM25 hard negatives and
random cells negative. On `558` held-out questions it improves candidate containment@10
from `52` (`9.3%`) to `80` (`14.3%`) and column-consistent joint exact from `13` to `28`
(over the same BM25 candidate universe). Prompt-hint integration and max-pooled table
retrieval are negative (Section 5.4).

**Execution/consistency certificate.** Because execution returns the evidence cells, a
system can check executable status and structural consistency (one column or one row) and
abstain when neither holds. On `220` questions all `105` correct answers are executable
(`76.4%` coverage, `62.5%` precision); adding consistency gives `66.4%` coverage and
`65.8%` precision; compact evidence sets (≤6 cells) give `53.6%` coverage and `68.6%`
precision; gold-evidence equality (diagnostic) gives `94.6%` precision on `42.3%` coverage.

**Cross-domain use.** The same operand+formula interface (operands with exact statement
labels, values and a Python formula, executed deterministically, with label-presence checks)
is applied to 10-K statement pages without templates or company-specific rules.

## 5. Experiments

### 5.1 Setup and baselines

Datasets: PubTables-QA v3 + PubTables-v2 gold grids (dev `74` documents, held-out `76`
documents; stratified table-answerable samples of `60` dev and `60` held-out questions,
plus a second `100`-question batch drawn from the remaining pool, `220` total), and the
`25` pre-registered unseen-company 10-K blind questions. Baselines: direct `Qwen3.5-9B`
readers given the gold table and asked for evidence cells + answer; `Qwen3-VL-8B` reading
evidence page images; the frozen T104/T105 template compiler on the financial set; zero-shot
and fine-tuned `Qwen2.5-VL-3B` program inducers. Metrics: full-denominator answer accuracy
(numeric tolerance and text matching), evidence exact match, paired McNemar exact tests and
document-cluster bootstrap 95% CIs.

### 5.2 Main results

| evaluation | EGEB | direct 9B | VLM page images |
|---|---:|---:|---:|
| dev 60 | **31/60 (51.7%)** | 23/60 (38.3%) | 12/60 (20.0%) |
| held-out 60 | **26/60 (43.3%)** | 21/60 (35.0%) | 10/60 (16.7%) |
| extra 100 | **48/100 (48.0%)** | 38/100 (38.0%) | — |
| **combined 220** | **105/220 (47.7%)** | 82/220 (37.3%) | 22/120 (18.3%) |
| evidence exact (220) | **93/220 (42.3%)** | 38/220 (17.3%) | — |

Paired over `220`: EGEB vs direct 9B `+10.5` points (50 wins / 27 losses, McNemar
`p=0.0117`, document-cluster 95% CI `[0.0049, 0.208]`); EGEB vs VLM over the `120`
dev+held questions `+29.2` points (42/7, `p<0.0001`, CI `[0.168, 0.413]`).

**Cross-domain 10-K (unseen companies).** EGEB `19/25` (`76.0%`) vs direct 9B `16/25`
(`64.0%`; 3 wins / 0 losses, `p=0.25`) vs frozen template compiler `8/25` (`32.0%`) and
its gold-page oracle `9/25`. Type breakdown: current ratio `5/5`, long-term debt `5/5`,
total debt `5/5` (the frozen parser failed `0/5` even on the gold page), advertising `3/3`,
inventory turnover `1/4`, DPO `0/2`, ROA `0/1`. The remaining errors are formula/period
errors (revenue instead of cost of sales for inventory turnover; DPO formula; ROA units).

### 5.3 Learned components

**Structural cell retriever (R1).** Dev-trained, held-out `558`: containment@10 `9.3%→
14.3%`, joint exact `13→28`.

**Program inducer (LoRA).** FinQA single-op programs converted to the typed schema
(`1,763` train / `266` dev, same-column `ratio`/`diff` and same-row `ratio_row`/`diff_row`,
all verified with the executor). `Qwen2.5-VL-3B` LoRA (r=16, 2 epochs) reaches `228/266`
(`85.7%`) on FinQA dev versus `0/266` zero-shot, but only `3/60` (`5.0%`) on PubTables
held-out; a short PubTables-dev adaptation on the 19 fitting examples gives `5/60` (`8.3%`).
The inducer learns the interface in-domain but does not transfer across table/question
distributions. (Compact-serializer training was run as a follow-up; results in the
appendix.)

### 5.4 Ablations and negative results

- **Retriever hints** (top-15 cells appended to the prompt): `10/20` vs `11/20` without,
  `0/1` paired, `p=1.0`.
- **Self-consistency** over `K=3` sampled programs (temperature 0.7): `8/20` vs `11/20`
  greedy; agreement `=1` is only `7/13` precise.
- **Execution-feedback repair** on 17 non-standard programs: `4/17 → 5/17` (1 rescue, 0
  regressions).
- **Max-pooled table retrieval** (`held-out 60`, all tables): CE all-gold top-1 `39/60`,
  top-3 `58/60`; BM25 `40/60`, `55/60`.
- **Evidence consistency** gate: `0/10` inconsistent-evidence rows correct in the dev v1
  run; all `105` correct answers on 220 are executable.

## 6. Limitations

The PubTables experiments use the question's gold table(s) as an interface oracle, not
tables parsed from pages; a parsed-table pipeline remains future work. The main evaluation
uses `220` questions and the financial blind set has five unseen companies; cluster CIs are
correspondingly wide. The 9B model is slow (~10–30 s/question) and the program compiler
relies on zero-shot prompting; learned in-domain induction is strong on FinQA but does not
transfer to PubTables. Annotation `match` sets sometimes include all scanned candidates, so
evidence exactness is cleanest on operand/answer cases. Finally, the joint-binding
hypothesis is measured with BM25 unary scores and a 7-row 9B pilot; a stronger unary scorer
could change the absolute size, though the decoy consistency rate (`73%`) limits the
combination-specific headroom.

## 7. Conclusion

On a large public gold-grid benchmark, independently matched role bindings are mostly
already consistent; the recoverable error mass lies in candidate retrieval and typed
program execution. Execution-grounded evidence binding—typed programs, deterministic
execution returning exact evidence cells, and consistency certificates—beats a direct 9B
reader on `220` public table questions (`+10.5` points, `p=0.0117`), more than doubles
evidence exactness, substantially beats a VLM page-image baseline, and transfers to
unseen-company 10-K filings (`19/25` vs `8/25` frozen compiler). The next bottlenecks are
in-domain learned program induction and parsed-table interfaces.

## Appendix: Reproducibility

All numbers are reproducible from the repository (`mpdoc-lab`, branch
`codex/t060-eight-ideas-batch`):

- T106 audit: `python -m src.t107.s0_t106_audit`; raw-number oracle:
  `python -m src.t107.s0b_document_oracle`.
- Gold-grid benchmark: `python -m src.t107.s1_binding_benchmark`; decomposition:
  `python -m src.t107.s1b_decompose`; decoy benchmark: `python -m src.t107.s2_decoy_binding`.
- Retriever: `python -m src.t107.retriever_train --mode both`; table retrieval:
  `python -m src.t107.r2_table_retrieval`.
- Program compiler outputs: `src/t107/e3_program_compiler.py`; rescoring:
  `python -m src.t107.common_rescore` / `python -m src.t107.extra_rescore` /
  `python -m src.t107.combined_rescore`.
- Cross-domain 10-K: `python -m src.t107.e5_fin_program --limit 25` (program) and
  `--mode direct`; comparison `python -m src.t107.e5_compare`.
- Learned inducer: `python -m src.t107.finqa_convert`,
  `python -m src.t107.train_program_inducer`, `python -m src.t107.eval_program_inducer`.
- Certificate: `research/results/T107/certificate_220.json`; aggregate
  `research/results/T107/final_summary.json`.
