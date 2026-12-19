# Recovering Missing Evidence in Long Documents: Obligations, Not Relevance

Draft 0.2 — 2026-12-19. Research draft, not for submission yet; the empirical evidence is
complete and the remaining gaps are data/infrastructure. All numbers point to
committed per-sample results under `research/results/T104/`; commands are in
`research/reports/T104_report.md`.

## Abstract

A long-document reader sees only a subset of the document. When decisive evidence is
outside that subset, current systems often answer confidently and wrongly; when it is
inside, they can still fail because they do not know what to extract or how to combine it.
We ask when missing evidence is recoverable at all. Across controlled cross-page tables,
financial statements, and an independent multi-page table-QA benchmark (PubTables-QA,
2,086 questions over 362 documents), we find a sharp criterion: **missing evidence is
recoverable when the observed evidence exposes a verifiable obligation**—a typed artifact
whose presence can be checked and whose satisfier can be located structurally—and not when
missingness is only semantic. We introduce OCTA, an obligation-template compiler that
translates a question into an evidence program, grounds its roles against the document's
own line items/headers/rows, acquires only the missing satisfier, and verifies a closure
condition before answering. On cross-page tables, certificate-triggered acquisition gains
16 documents with zero losses at 1,350 added words, whereas the same operator applied
unconditionally gains 16 and loses 15 at 25,330 words. On financial statements, a fully
automatic compiler answers 24/25 ratio questions (96%) versus 7–13% for an end-to-end
vision-language reader, and supplying the same reader with the obligation schema raises it
from 9.5% to 95.2%, identifying the schema—not perception—as the lever. On PubTables-QA,
column order-statistic obligations answer 23/30 unique questions (76.7%) versus 3.6% for
the paired reader; row-level and complete-column operations remain coverage-limited, and a
closure certificate converts wrong sums into sound abstentions (100% precision on the
answered subset at 10% coverage). We argue that evidence completeness should be treated as a typed,
verifiable property of an evidence set, and that acquisition should be triggered by an
unmet obligation rather than by relevance or confidence.

## 1. Introduction

Long-document question answering is usually framed as retrieval: embed the question, rank
pages, read the top-k. This framing hides a precondition. An answer is determined only if
the evidence that fixes it has actually been observed. When the decisive page is not read,
the reader is not merely uncertain—it can produce a self-consistent, high-confidence wrong
answer. Our controlled measurements make the cost explicit: on 837 answerable
MMLongBench-Doc questions, all annotated evidence pages are in the ColPali top-3 for 55.2%
of questions, and accuracy is 54.9% there versus 14.0% when they are not.

The natural response is to acquire more evidence. We show that this response is
unreliable without a criterion for *what* is missing. Reading three more relevance-ranked
pages changes no answer on a 40-question panel (25.0% at k=3 and k=6); a broader
multi-view retrieval does not move accuracy either; an end-to-end reader handed the gold
evidence pages still fails on financial and table questions because it does not know which
operands to extract or how to combine them. Conversely, when the missing evidence is bound
by a structural or domain obligation, acquisition is cheap and effective: a cross-page
table header can be fetched only when a row binding lacks a role, and an accounting
operand can be fetched from a named statement and combined programmatically.

This paper develops and tests a single criterion:

> Missing evidence is recoverable when the observed evidence exposes a *verifiable
> obligation*: a typed artifact (statement line item, table cell/column, header role, set
> scope) whose presence can be checked and whose satisfier can be located structurally.
> Semantic relevance alone does not supply such an obligation.

We operationalize the criterion as OCTA (Obligation-template Compilation and Targeted
Acquisition). A question is compiled into an obligation schema—a reusable template, a set
of roles with document-side types, a computation, and a closure condition. Roles are
grounded against the document's own closed vocabulary (line items, headers, rows). If a
role is ungrounded or closure fails, the system acquires the specific satisfier (the
statement page, the preceding table page, the scope pages), not "more pages". The answer is
computed when the obligation is numeric/set-structured, and abstained otherwise.

We evaluate the criterion in three settings chosen to separate mechanism from domain:

1. **Controlled cross-page tables (564 documents).** The same repair operator is applied
   with and without an unmet-obligation trigger. Triggered: 552/564 strict (+16/0) at 1,350
   added words. Untriggered: 537/564 (+16/−15) at 25,330 words. Acquisition must be
   triggered.
2. **Natural financial statements (25 ratio questions, 8 companies).** A fully automatic
   compiler (LLM template selection + closed-vocabulary role grounding + execution) answers
   24/25 (96%); a paired end-to-end reader answers 1–2/15, and even with gold pages 2/21.
   Giving the reader the schema raises it to 20/21. The schema is the lever.
3. **Independent PubTables-QA (362 documents).** Column order-statistic obligations answer
   23/30 unique questions (76.7%) versus 1/28 (3.6%) for the paired reader. Row-level cell
   operations reach 7/46 (15.2% vs 2/36, 5.6%), and complete-column sums are 4/20 (20% vs 0%);
   a closure certificate answers 4/40 with 100% precision at 10% coverage.

A fourth study marks the boundary. When missingness is only semantic—no typed artifact can
name it—zero-shot localisation lands exactly at the next-ranked-page baseline (12/24), a
deletion-trained 3B localiser is near random (hit@3 19.1% vs 43.6% for the next ranks), and
query planning, global visual screening, per-page verification, and full-text reading do
not beat retrieval order. Recoverability is not a property of effort; it is a property of
the obligation.

Contributions: (i) the recoverability criterion and its empirical boundary; (ii) the OCTA
framework and its automatic compiler; (iii) controlled evidence that untriggered
acquisition is non-monotonic while triggered acquisition dominates at ~5% of the read cost;
(iv) two independent natural-task results with paired baselines and an operation-family
hierarchy (column order statistics > row-level cells > complete-column sums); (v) a closure
certificate that trades coverage for soundness and eliminates confident wrong answers.

## 2. Related work

**Adaptive and active retrieval.** Self-RAG (Asai et al., ICLR 2024) learns reflection
tokens; FLARE (Jiang et al., EMNLP 2023) retrieves on token confidence; Adaptive-RAG (Jeong
et al., NAACL 2024) routes by query complexity; DRAGIN, SeaKR, Search-o1, and RL browsing
agents trigger retrieval from model state. These decide *when* to retrieve from confidence
or a learned policy. They do not name *what* is absent, and their stopping rule is a scalar
or a budget. Our finding that scalar sufficiency is miscalibrated and that count agreement
alone passes wrong-column sums is consistent with this literature's difficulty.

**Context sufficiency and abstention.** Sufficient Context (Joren et al., ICLR 2025)
formalises answer-conditional sufficiency and selective generation; RINSE (2026) detects an
evidence gap before generation with three generic signals; AbstentionBench (NeurIPS 2025)
shows abstention is unsolved and that reasoning fine-tuning can reduce it. These are
scalar, training-free gates; none outputs a typed missing artifact or a location, and none
drives acquisition. Our schema ablation shows that the gap is not a scalar threshold but a
missing program.

**Page retrieval and structure-aware documents.** ColPali/ColQwen, VisRAG, M3DocRAG,
MoLoRAG, LAD-RAG, MLDocRAG, G²-Reader, DocSeeker, PARES, and DocPilot use visual page
embeddings, graphs, hierarchies, or learned navigation. Structure is used as an index or a
localisation aid for present evidence. We use structure as a *diagnostic of absence* and as
a stopping certificate. The closest structural prior, the evidence-graph boundary cut
(2026), predicts trust from a cut over retrieved candidates and explicitly disclaims
real-world missingness; our certificate is grounded in document/domain obligations and
drives acquisition.

**Counterfactual deletion and table continuation.** RBA (2026) removes gold support and
trains abstention; Context-DPO/ConFiQA use counterfactual contexts; SSFO contrasts context
with no context; PubTables-v2 (2025/2026) learns cross-page table continuation for parsing.
None combines deletion with localisation and acquisition in multi-page documents. Our
deletion-trained localiser is a negative result at the tested scale, which we report.

## 3. Framework

**Obligations.** For a question `q` and document `D` with pages `P`, an obligation schema is
`S = (τ, R, f, C)`: a reusable template `τ` (e.g., inventory turnover, cross-page header
binding, column order statistic); roles `R = {r_i}` with a document-side type and a natural-
language description; a deterministic computation `f` over role values; and a closure
condition `C` under which the answer is determined.

**Grounding.** `g: R → artifacts(D)` maps each role to an exact line item, table column, or
row, with page provenance. Grounding uses the document's own closed vocabulary: for a
statement, the printed line items; for a table, the header and row texts. The model selects
from that list rather than generating a label.

**Closure.** `closed(S, observed)` holds when every role is grounded to an artifact in the
observed set and `C` holds: all operands present for the requested year/unit; all set
members enumerated and the scope ended; every value bound to a header role; or the answer
supported by a cited span.

**OCTA.** Compile the question into `S`; locate the statement/table/scope; ground roles from
the closed vocabulary; if a role is ungrounded, acquire its satisfier (the statement page,
the preceding table page, the scope pages) and retry; if closure fails, acquire or abstain;
otherwise compute `f` and answer. Numeric and set-structured obligations are composed
programmatically; only the remainder is answered by a reader.

## 4. Experimental setup

**Controlled tables.** T090–T094's 452 train and 112 fresh PubTables-v2 documents, each with
a target row, two ordered roles, two values, and two header/value source boxes; strict
success requires all four boxes at IoU ≥ 0.5. Views, binding, and repair operators are
frozen from T092.

**MMLongBench-Doc.** 837 answerable questions over 135 documents after removing invalid
page annotations; the V2 question types (lookup 487, count 234, derive 122, enumerate 122,
compare 89, verify 17) and evidence sources are used for stratification. Frozen ColPali
top-20 rankings and historical gpt-6-luna judgments are used for the diagnostic.

**PubTables-QA v3.** 2,086 questions over 362 multi-page scientific documents; we downloaded
all 362 PMC OA PDFs. Evidence pages are given by the dataset in the pilots (acquisition is
isolated); questions are grouped by operation family.

**Readers and judge.** Qwen3-VL-8B (primary reader), Qwen3.5-9B (planning/grounding),
POTATR v1.1-Pub (table structure). Reported accuracy uses the standing gpt-6-luna judge via
`evaluation/evaluate_responses.py --add_notanswerable`; numeric table/financial answers are
also scored deterministically (|pred−gold| ≤ max(1e-6, 1e-4|gold|)) because the judge flips
on formatting.

## 5. Controlled study: triggered vs untriggered acquisition

We apply T092's expand-24pt + previous-page role search to every document (`always`) and
compare with applying it only when the structural certificate fires (row binding lacks a
role, or the source page is too far).

| arm | train 452 | fresh 112 | combined | wins / losses | added words |
|---|---:|---:|---:|---:|---:|
| never | 431 | 105 | 536/564 | — | 0 |
| certificate-triggered | 444 | 108 | 552/564 | 16 / 0 | 1,350 |
| always acquire | 431 | 106 | 537/564 | 16 / 15 | 25,330 |

The same operator, applied without an unmet obligation, fixes 16 and breaks 15 at ~19× the
read cost; triggered, it gains all 16 with no losses at ~5% of the words. Losses concentrate
in missing-header documents, where an extra header row competes with the true one. Untriggered
acquisition is non-monotonic, matching the natural page-budget finding below.

## 6. Natural study 1: financial statements

Twenty-five financial-ratio questions across NIKE, NETFLIX, ACTIVISION, AMAZON, COSTCO,
BESTBUY, ADOBE, and 3M. A formula obeys an accounting identity: each operand is a named line
item in a named statement for a named fiscal year. The compiler selects a template from 25
descriptions, grounds each role to an exact line item from the statement's own list, and
computes.

| method | dev 21 | held-out 4 | total |
|---|---:|---:|---:|
| fully automatic compiler (LLM selection + grounding) | 20 | 4 | 24/25 (96%) |
| hand-specified formula library | 20 | 4 | 24/25 (96%) |
| LLM free-form compile + document-grounded repair | 8 | — | 8/21 (38%) |
| VLM on gold evidence pages | 2 | — | 2/21 (9.5%) |

Paired with the reader on the same 15 judgeable development questions: compiler 14/15
(93.3%), reader top-2 1/15 (6.7%), top-6 2/15 (13.3%). The **schema ablation** is decisive:
the same reader on the same pages with the exact operand labels and computation reaches
20/21 (95.2%). The missing ingredient is the obligation schema, not perception or retrieval.
A pre-registered held-out set of four unseen questions is 4/4; the paired VLM on the same
four questions with gold pages is 0/4.

## 7. Natural study 2: PubTables-QA

**Column order statistics.** For questions asking for a difference/ratio between extreme
values in a named column across a multi-page table, POTATR parses each page, headers carry
column indices, the model grounds the named column per page, values are merged across pages,
and the statistic is computed. On the full 362-document set, the unique order-statistic
family is **23/30 (76.7%)**, versus a paired reader on the same questions at **1/28
(3.6%)**. The top-2 subset alone is 19/23; the 23 overlap the 30-question family, so the
unique union is the honest denominator.

**Operation-family hierarchy.** Row-level cell operations ("difference between row A and row
B in column X") reach **7/46 (15.2%)** on the full candidate set (the first 20 were an easier subset at
35%) with closed-vocabulary row-ID selection and left-column labels; paired reader 2/36
(5.6%). Exact
column sums reach **4/20 (20%)**, paired reader 0/18 (0%). A closure certificate over column
identity, row scope, and per-column token/grid agreement, with an improved LLM scope prompt,
answers 4/40 and is correct on all 4 (**100% precision, 10% coverage**), abstaining on 36. A VLM table-transcription alternative produces clean grids but both the low-budget (0/20)
and full-budget (0/8) compilers fail on row-cell questions. With gold annotated cells the
same plan answers 15/46 (32.6%) versus 7/46 for POTATR: parsing accounts for about eight
questions and the operation model for the rest; fuzzy label matching is worse (12/46), so
exact labels are best. The annotation fields also mix header rows and label columns, so gold
structures still require role resolution; an explicit orientation prompt raises the gold
ceiling only from 15/46 to 16/46. Both the parser and the operation/role model are
bottlenecks, and supervision is data-limited (about 50 genuine row-cell questions in the
annotations), so a learned operation model needs synthetic generation from clean table
structures. A 3B LoRA trained on 2,354 synthetic row-cell questions built from gold cells
reaches **107/120 (89.2%)** held-out operation selection, but zero-shot transfer to the 46
natural gold-cell questions is **13/46 (28.3%)**, below the prompted plan (15/46). Searching
each natural gold grid for the operation that reproduces the answer finds only **20/46**
clean examples (16 train / 4 test), so in-domain fine-tuning is infeasible: the family is
data-starved as well as format-shifted. Higher-resolution re-parsing (200 dpi) recovers a
few cells but closes
no sum: the missing evidence is structural, and the
acquisition operator must match the type of missingness.

Filtered/conditional aggregates are 2/80 (2.5%), and an explicit condition schema does not
help (1/40): the failures are structural row/column extraction, so the scope classifier
abstains on them. The hierarchy—column
order statistics 76.7% > complete-column sums 20% ≈ row-level cells 15.2% > filtered
aggregates 2.5%—is itself a mechanism result: our obligations are strong where the document exposes a column-level,
noise-robust statistic; row structure and grid closure are the frontier.

## 8. Boundary: general semantic missingness

On MMLongBench-Doc, when missingness is only "a relevant page was not retrieved", no tested
device beats retrieval order. Typed and generic query planning reach 53.7/57.6 coverage@5
versus 55.0 for the raw question and 62.1/63.0 for visual/hybrid retrieval. A contact-sheet
VLM screen has recall@5 0.36 versus ColPali 0.72. A zero-shot deletion probe finds withheld
pages at 12/24, exactly the next-three-ranked baseline, and its own search strings find 7/24.
A deletion-trained Qwen2.5-VL-3B LoRA (83 documents, 1,854 variants) reaches hit@3 19.1%
versus 43.6% for the next ranks and 17.0% for random; it learns a "next page" prior and
defaults to sufficient. Per-page map-reduce is 31.2% versus 44.0% for joint top-2; full-text
QA is 27.5%; hybrid retrieval is 25.0% at both k=2 and k=6. Reading more relevance-ranked
pages hurts (k=2 30.0% > k=3/6 25.0%).

Typed closure does not rescue this setting: on a 70-question held-out confirm pool, the
dev advantage of typed artifact closure on enumerate (1.00) falls to 0.41, while holistic
sufficiency is the more stable signal (lookup 0.77, precision 0.85). We report this as a
falsified hypothesis.

## 9. Discussion

**Why the criterion works.** A verifiable obligation converts absence into a *typed,
checkable* predicate. The system can ask "is this role grounded?", "is the scope closed?",
"do the page tokens agree with the grid?"—questions with observable answers—instead of "am I
confident?", which is miscalibrated. The schema ablation shows the value is in the program,
not the reader.

**Why untriggered acquisition fails.** Added evidence can compete with the correct evidence.
A second header row, a nearby table, or an extra page introduces alternative bindings; the
binder or reader then selects the wrong one. The controlled 16/15 result and the natural
k=2 > k=3/6 result are the same phenomenon. Completeness is a property of the set, not a
monotone function of its size.

**Why some operations remain hard.** Column-level statistics are robust to parser noise: a
missing cell rarely changes the maximum. Complete-column sums and row-level cells are not:
they require every row/cell, and the parser's many-to-many column assignment and fragmented
row labels break that requirement. Closure detects some of this (identity, scope, token
agreement) but not missing rows, so coverage, not precision, is the current limit.

## 10. Limitations

- The template/operation libraries are hand-designed (25 financial templates, five table
  operations). The compiler is automatic in selection and grounding, but not in library
  induction. A learned compiler is the main open method problem: free-form compilation is
  8/21, and constrained compilation is 24/25, so the constraint is doing the work.
- Natural samples are modest (25 financial; 30 unique order-statistic; 46 row-cell; 40
  sums; 80 filtered). The full 2,086-question benchmark is available and partially used;
  scaling is next.
- Row-cell operations are jointly limited by parsing and by the operation/role model. With
  gold annotated cells the same plan reaches 15/46 (32.6%) versus 7/46 for POTATR; fuzzy
  matching (12/46) and explicit orientation resolution (16/46) do not close the gap. The
  annotations also mix row and column roles and contain only about 50 genuine row-cell
  questions, so a learned operation model requires synthetic generation from clean table
  structures or a larger annotated set.
- Naive VLM table transcription is not a drop-in parser: full-budget transcription is
  promising but costs minutes per page, and the low-budget version answers 0/20 row-cell
  questions. A dedicated optimized parser (e.g. MinerU) is required.
- PubTables pilots use gold evidence pages; the financial compiler locates statement pages
  by title, so acquisition is tested there but not at scale on tables.
- The judge is noisy on exact numerics; deterministic scoring is primary for numeric tasks
  and the judge is secondary.
- The single reader (Qwen3-VL-8B) caps at ~50% on hard lookup questions even with gold
  pages; a stronger reader could change the natural general-QA boundary, though full-text
  and resolution controls suggest it is not only a rendering issue.

## 11. Conclusion

Evidence completeness in long documents should be treated as a typed, verifiable property of
an evidence set, not a scalar confidence. When the observed evidence exposes an obligation—
a statement line item, a table column, a header role, a set scope—the system can detect what
is missing, acquire exactly that, verify closure, and compose the answer; this yields large,
paired advantages on cross-page tables and financial statements, and a 76.7%-vs-3.6%
advantage on an independent multi-page table benchmark for robust column statistics. When
missingness is only semantic, effort does not substitute for structure. The frontier is
row-level grounding and complete-column closure; the method problem is learning the
obligation library rather than specifying it.

## Appendix: reproducibility

Per-sample outputs and commands are listed in `research/reports/T104_report.md`, the claim-
evidence map in `T104_paper_claims.md`, the method specification in `T104_method_spec.md`,
and the unified synthesis in `T104_synthesis.md`. Key result files:
`diagnostic.json`, `T092/summary.json` (train triggered), `controlled_acquire.json` (train
always), `controlled_acquire_fresh.json` (fresh both arms),
`fin_auto_dev_gpt6luna.jsonl`, `fin_template_holdout_gpt6luna.jsonl`,
`fin_oracle_gpt6luna.jsonl`, `fin_vlm_extract_gpt6luna.jsonl`,
`pubtables_top2_full.json`, `pubtables_extremes.json`, `pubtables_cell.json`,
`pubtables_sum_colcheck20.json`, `pubtables_vlm_paired.jsonl`, `pubtables_vlm_sets.jsonl`,
`pubtables_reparse.json`, `pubtables_sum_policy.json` (combined closure policy),
`closure_probe_confirm.jsonl`.