# T104 synthesis — What makes missing evidence recoverable?

2026-12-18. Status: interim research memo for the new long-term Goal. Supersedes the
"where is the missing page" framing with the evidence below.

## The question

In a partially observable long document, when can a reader know that decisive evidence is
missing, and what acquisition action actually recovers it?

## The answer that survived the experiments

**Recoverability is determined by whether the observed evidence exposes a *verifiable
obligation*, not by semantic relevance.** When missing evidence is bound by an obligation
that can be checked against artifacts already in hand — a table body without its header,
an accounting identity with an absent operand, a set with an open scope — the gap is
detectable, localisable, and cheap to close. When missingness is only "a relevant page was
not retrieved", relevance expansion, query planning, global visual screening, per-page
verification and a deletion-trained predictor all fail to beat the retrieval order.

**Method result (new, 2026-12-18):** a reusable obligation-template compiler with
document-grounded role selection answers 20/21 development financial questions and 4/4
pre-registered held-out questions (24/25, 96%), matching a hand-written formula library
with no per-question formulas. Template selection by the model is 21/21 (after alias normalisation), closed-vocabulary
role selection is 20/21, and the fully automatic pipeline (`fin_auto.py`) is 20/21 on the
development questions and 4/4 on the pre-registered held-out questions (24/25, 96%). The compiler is automatic given the template library
and role descriptions. A free-form LLM compiler reaches 8/21; the constrained, closed-vocabulary compiler
is the working design. It also explains the non-monotonicity of context:
untriggered acquisition adds distractors and breaks correct answers.

## Evidence

### A. Controlled: cross-page tables (564 documents)

T092/T093/T094 views and binding are frozen; T104 adds an `always` arm applying the same
expand-24pt + previous-page role search to every document.

| arm | train 452 | fresh 112 | combined | wins / losses | added words |
|---|---:|---:|---:|---:|---:|
| never | 431 | 105 | 536/564 | — | 0 |
| certificate-triggered | 444 | 108 | **552/564** | **16 / 0** | 1,350 |
| always acquire | 431 | 106 | 537/564 | 16 / 15 | 25,330 |

The same operator without a trigger fixes 16 and breaks 15 at ~19x the read cost. The
trigger is the structural certificate (row binding lacks a role; source page too far). This
is the cleanest demonstration that *when* to acquire matters more than *what* operator is
used.

### B. Natural positive: financial-ratio questions (17 questions, 6 companies)

Formula obligations (accounting identities) are verifiable: each operand is a named line
item in a named statement for a named fiscal year. The pipeline locates the statement page
by its title, parses the native text, and computes the ratio. No gold answer or page is
used. 21 questions across 8 companies; exact ground-truth strings resolved before judging.

| method | correct | n | accuracy |
|---|---:|---:|---:|
| template compiler + grounding (dev) | 20 | 21 | **95.2%** |
| template compiler + grounding (held-out) | 4 | 4 | **100%** |
| obligation pipeline, hand library, all | 20 | 21 | 95.2% |
| obligation pipeline, paired 15 | 14 | 15 | 93.3% |
| Qwen3-VL-8B, ColPali top-2, paired 15 | 1 | 15 | 6.7% |
| Qwen3-VL-8B, ColPali top-6, paired 15 | 2 | 15 | 13.3% |
| Qwen3-VL-8B on gold evidence pages | 2 | 21 | 9.5% |

The gold-page arm isolates the mechanism: even with the correct pages the VLM reaches only
9.5%. Giving the same VLM the exact operand labels and pages, then computing, raises it to
20/21 (95.2%) — identical to the compiler. The obligation schema, not perception or
retrieval, is the missing ingredient; free-form compilation fails because the schema is
wrong. A pre-registered held-out set of four questions (Amazon, Best Buy ×2, Netflix) not used to
design the library is **4/4** correct (`protocols/T104_financial_holdout.md`). The one
substantive pipeline miss is a definition error. Two additional questions have no V1 ground truth (V2 corrections).
This is the natural analogue of A: obligation-bound evidence is recoverable and composable.

### B2. Independent natural task: PubTables-QA (cross-page top-2)

462 PubTables-QA v3 test questions on 43 locally available PMC documents. VLM with gold
evidence pages: 1/20 (5%). A POTATR-grid obligation compiler that grounds the named column,
merges values across pages, and computes the top-2 difference/ratio: **8/11 (72.7%)** on a
43-document pilot and **19/23 (82.6%)** on the full 362-document set (all remaining PMC
PDFs downloaded from PMC OA). Generalising to all extreme-value operations (max−second,
max−min, and ratios) adds 30 questions at 23/30 (76.7%); the unique order-statistic
family is **23/30 (76.7%)** (the top-2 questions are a subset; duplicate values agree), and
a paired VLM baseline on 28 of them scores **1/28 (3.6%)**. Filtered/conditional aggregates are 2/80 (2.5%); an explicit condition schema (ge/le/
between/contains) gives 1/40 (2.5%), so condition parsing alone does not help—table structure
and row/column extraction are the bottleneck. Abstaining on them is correct; layout-aware
parsing is the next method problem. Row-level cell operations ("row A vs row B in column X") reach 7/46 (15.2%) on the full candidate set (paired VLM 2/36, 5.6%); the first 20 were an
easier subset (35%). This uses closed-vocabulary row-ID selection and left-column labels (4/20 free-text matching; 5/20
with all-cell labels; 6/20 with a top-10 shortlist; 6/20 with automatic label-column
detection): column grounding works, row grounding is the bottleneck. The failures are structural:
transposed tables (entities as columns) and labels embedded in middle columns; layout-type
detection and label-column identification are required. VLM table transcription yields
clean grids at full budget but is too slow (~3-10 min/question); the optimized 900 px/700
token version is too lossy and answers 0/20 row-cell questions (POTATR: 7/20). The full-budget version is also 0/8 on a subset, so the failure is downstream planning and
row matching, not only transcription. The naive VLM-parser path is closed for row-cell operations. With gold annotated cells the
same plan answers 15/46 (32.6%) versus 7/46 for POTATR: parsing accounts for ~8 questions,
and the operation model (plan, label matching, annotation coverage) accounts for the rest.
Fuzzy matching is worse (12/46), so exact labels are best. The annotation's used row/
column fields mix header rows and label columns, so gold structures still require role
resolution; both the parser and the operation/role model are bottlenecks. Explicit orientation
resolution raises the gold ceiling only 15->16/46, so it is real but marginal. Supervision
is data-limited: only ~50 genuine row-cell questions exist in the annotations (32 train),
with role-noisy used labels, so a learned operation model requires synthetic generation
from clean structures or a larger annotated set. Column sums
are 4/20 (paired VLM 0/18) and 4/4 precision on the closed subset. The operation-family hierarchy is order statistics > row-cell ≈ sums.
Failures: one value-grid error and one cross-page split where only one page's values were
recovered. This is an independent natural task with a large advantage and is the strongest
evidence that the framework generalises beyond financial statements.

Column-sum questions (12) are 0/12 exact with a global column index but 4/12 after per-page
header alignment; the remaining four are within 1% of gold (missing cells). Operations
needing a complete column therefore require a grid-completeness certificate; robust order
statistics do not. Numeric pilots are scored deterministically, with the standing judge as a
secondary check.
This is the table analogue of the evidence-completeness thesis and the next method step.
Count agreement alone is insufficient (20 sums: 11 answered, 4 correct). Adding column
identity and row-scope checks gives 6 answered / 4 correct; adding per-column agreement
gives 4/4 on 20 questions and **4/4 (100% precision, 10% coverage) on 40** with an improved
scope prompt that abstains on filter/group/subset aggregates. Closure is sound on this set
and far more precise than unclosed sums (20%); coverage is the limit. This mirrors the controlled certificate's precision/coverage trade-off.

### C. Boundary: natural general QA (MMLongBench, 837 answerable; 40-question dev panel)

- Coverage (all gold pages in ColPali top-3) 55.2%; accuracy 54.9% covered vs 14.0%
  uncovered.
- Task types: count 40.2% coverage / 22.7% accuracy; enumerate 54.2/38.3; lookup
  63.8/51.2; derive 69.0/15.5; compare 68.8/35.9. Derive/compare are reasoning-limited.
- Page budget: k=2 30.0% > k=3 25.0% = k=6 25.0% (lookup 44.0% vs 37.5%). More retrieved
  pages hurt.
- Typed vs generic query planning: cov@5 53.7 / 57.6 vs raw 55.0; ColPali 62.1; hybrid
  63.0. Query wording is not the lever.
- Contact-sheet VLM screening: recall@5 0.36 vs ColPali 0.72.
- Zero-shot deletion probe: withheld-page hit 12/24, exactly next-3 ColPali; own search
  strings 7/24; sufficiency accuracy 59%.
- Deletion-trained Qwen2.5-VL-3B LoRA (83 docs): test hit@3 19.1% vs next-3 43.6%, BM25
  35.1%, random 17.0%; sufficiency 67.6%. It learned a "next page" prior and defaults to
  sufficient.
- Map-reduce per-page support: 31.2% vs joint top-2 44.0%. Per-page verification loses
  correct answers.
- Full-text QA (14k tokens): 27.5%, same ceiling.

Conclusion for C: general semantic missingness is not recoverable with these devices; the
reader itself caps at ~50% on hard lookup questions even with gold pages.

### D. Closure signals: dev vs confirm (typed advantage falsified)

H = holistic sufficiency; T = typed artifacts. Dev n=40; confirm n=70.

| task | H dev / confirm | T dev / confirm |
|---|---|---|
| lookup | 0.72 / **0.77** (prec 0.85) | 0.70 / 0.71 |
| enumerate | 0.50 / **0.62** (prec 1.00) | **1.00 / 0.41** |
| count | 0.53 / **0.65** | 0.50 / 0.54 |

The typed-closure advantage on 8 dev enumerate questions did not replicate. Holistic
sufficiency is the more stable signal on the confirm pool and is sound for lookup. Generic
closure prompting on natural documents is therefore pool-dependent; the stable methods are
the verifiable structural/domain obligations (cross-page certificate, formula templates).

## Method sketch — Obligation Certificate and Targeted Acquisition (OCTA)

1. **Type and decompose.** From the question derive obligations: set membership + scope
   (count/enumerate), named operands + operation (derive/compare; formulas when available),
   continuation/header role binding (tables), or a single supporting span (lookup).
2. **Check closure against observed artifacts.** For each obligation ask a verifiable
   question: are all set members enumerated and is the scope closed? are all operands
   present with matching year/unit? is every value bound to a header role? is the answer
   supported by a cited span?
3. **Acquire the satisfier, not "more pages".** The unmet obligation names the target:
   the statement page for an operand, the previous page for a continuation header, the
   scope pages for a set, a literal anchor for a citation.
4. **Compose.** When the obligation is numeric/set-structured, compute programmatically
   from extracted artifacts; otherwise answer from the focused, closed evidence set.
5. **Stop/abstain.** Stop only when closure holds; if the satisfier is not found within
   budget, abstain rather than answer from an open set.

## Positioning

Closest work and the delta:

- **RINSE (2609.37469)** detects a scalar evidence gap before generation; no location, no
  type, no action. OCTA outputs typed unmet obligations and a target.
- **RBA (2609.37491)** removes support and trains abstention; no localisation, no document
  structure, no acquisition.
- **PubTables-v2 (2512.10888)** learns cross-page continuation for parsing; we use the
  obligation to decide reading and binding, and show untriggered acquisition is harmful.
- **LAD-RAG / MoLoRAG / G²-Reader** use structure as an index; we use structure as a
  *diagnostic* of missingness and as a stopping certificate.
- **Evidence-graph boundary cut (2610.24030)** predicts trust from a cut over retrieved
  candidates and explicitly disclaims real-world missingness; our certificate is grounded
  in document/domain obligations and drives acquisition.
- **Coverage-aware context construction (2610.40314)** covers sub-questions for text RAG;
  ours is document-native, typed, and includes a recoverability boundary.

## Scope of the verifiable obligations

On the 859 answerable MMLongBench-Doc V2 questions: 107 are financial-report questions and
36 are financial-ratio questions (4.2%); the 25-question compiler covers 25/36 of the ratio
subset (69%) but only 2.9% of the benchmark. Table-evidence questions are 212 (24.7%) and
are the natural next extension of the obligation library. A feasibility check on 40 sampled
table questions with PyMuPDF `find_tables` found a multi-row table on 55% but the gold
answer inside the extracted cells on only 17%, so the extension needs a stronger table
parser (POTATR/MinerU) rather than a template change. Figures/charts (294/172) are much
harder to make verifiable. The method is therefore a component with a precisely stated
scope, not a general long-document QA solution.

### E. Learned grounding pilot

A Qwen2.5-VL-3B LoRA trained on 408 synthetic line-item questions (5 companies) reaches
93/93 on 3 held-out companies, identical to the 9B zero-shot. Line-item grounding is
learnable and cheap but not discriminative; the open method problem is template/operation
induction and row grounding, not candidate selection.

### F. Learned operation selection (partial)

On 1,104 synthetic T090 row/role questions, a 3B LoRA selects `{row, role_a, role_b, op}`
at 52/52 on the first held-out test batch (full eval stopped). A unified row-cell generator
from PubTables-QA gold cells (2,354 train / 433 test) gives **107/120 (89.2%)** held-out
selection, but zero-shot transfer to the 46 natural gold-cell questions is **13/46
(28.3%)**, below the prompted plan (15/46). Synthetic supervision works in-distribution but
does not yet beat prompting on natural annotations; the transfer gap is the annotation/
format convention. Searching the gold grids for the operation that reproduces the answer
finds only 20/46 clean natural examples (16 train / 4 test), so in-domain fine-tuning is
infeasible: the family is data-starved, not only format-shifted.

## Limitations

- The financial pipeline uses a hand-specified formula library (20/21 correct). An LLM
  compiler with document-grounded repair reaches 8/21; free-form obligation compilation is
  the main open method problem.
- Natural general-QA results come from one reader (Qwen3-VL-8B) at ~50% gold-page accuracy;
  a stronger reader could change the boundary, though full-text and resolution controls
  suggest it is not only a rendering issue.
- Small natural panels (15-40 questions). Confirm-pool and cross-dataset replication are
  pending.
- The controlled certificate is rule-based; its trigger precision/recall are measured, but
  a learned trigger is future work.

## Next experiments (priority order)

1. Expand the financial obligation library to ≥30 questions / ≥8 companies, including
   BESTBUY and ADOBE; report formula coverage and definition errors separately.
2. Fair strong baseline: a tool-using VLM agent given the same retrieved pages and a
   calculator, plus a VLM given gold pages, to separate acquisition from composition.
3. Confirm the typed-closure calibration on the held-out confirm pool (85 questions).
4. Learn the obligation compiler: question → template + closed-vocabulary labels, with
   execution feedback; this is the natural learned component and converts the framework
   into a general method. A template library (15 ratios) plus grounded label selection is
   the immediate next experiment; SFT on execution feedback follows.
5. Cross-dataset check: PubTables-QA / LongDocURL financial and table subsets.

## Paper sketch

Title: *Recovering Missing Evidence in Long Documents: Obligations, Not Relevance.*

Contributions: (1) the recoverability thesis and its boundary; (2) the OCTA framework and
certificate; (3) controlled evidence that untriggered acquisition is non-monotonic and
triggered acquisition dominates at ~5% of the read cost; (4) a natural financial-ratio
result (93% vs 7-13%) and a rigorous negative boundary on general long-document QA.