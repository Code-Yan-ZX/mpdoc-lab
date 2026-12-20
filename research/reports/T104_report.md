# T104 Report — Evidence completeness and active evidence recovery

- Status: PARTIAL (Phase 0 + first pilot results; Phase 1 planner finishing)
- Commit of code used: see end of file
- GPUs used / wall time: GPU0/GPU1, ongoing; see logs in `research/results/T104/logs/`

## SUMMARY

Phase 0 (frozen data, no new model calls) establishes the target phenomenon on
MMLongBench-Doc: with ColPali top-3 evidence, strict coverage of the annotated gold pages
is 55.2%; accuracy is 54.9% when covered (n=466) and 14.0% when not (n=371). The gap is
not explained by question difficulty alone: coverage is lowest for count (40.2%) and
enumerate (54.2%), which are also the lowest-accuracy task types (22.7%, 38.3%), whereas
derive/compare are reasoning-limited even when covered. Gold evidence is spatially
compact (count median span 2 pages, enumerate median 1), so the bottleneck is *locating*
a small evidence region, not exhaustive reading.

Pilots test the mechanism. (i) A VLM reading a contact sheet of all pages retrieves
withheld evidence far worse than ColPali (recall@5 0.36 vs 0.72). (ii) A prompted model
given the observed pages, their text and a page directory judges sufficiency at 59%
accuracy and localises withheld gold pages at 12/24 — exactly the "read the next three
ColPali pages" baseline, and above its own BM25 search strings (7/24). Zero-shot
structural/global inference therefore does not beat retrieval order. (iii) The reader
must be Qwen3-VL-8B with a concise JSON answer prompt: on 12 dev lookup questions with
gold pages it scores 75% (gpt-6-luna), versus 66.7% for Qwen3.5-9B and 42%/33% for a
simple prose prompt.

## RESULTS

### Phase 0 — frozen diagnostic (`research/results/T104/diagnostic.json`)

Command: `python -m src.t104.diagnose`. Inputs: V1 samples, V2 `question_types.json` /
`evidence_sources`, T008 ColPali rankings, T008 gpt-6-luna base judgments, PyMuPDF text.

| metric | value | n | source |
|---|---:|---:|---|
| ColPali coverage @1/@3/@5/@10 | 33.7 / 55.2 / 62.6 / 75.3% | 837 | `diagnostic.json` |
| accuracy when covered @3 | 54.9% | 466 | T008 gpt-6-luna |
| accuracy when uncovered @3 | 14.0% | 371 | T008 gpt-6-luna |
| count coverage @3 / accuracy | 40.2% / 22.7% | 194 | V2 types + T008 |
| enumerate coverage @3 / accuracy | 54.2% / 38.3% | 107 | V2 types + T008 |
| lookup coverage @3 / accuracy | 63.8% / 51.2% | 340 | V2 types + T008 |
| derive coverage @3 / accuracy | 69.0% / 15.5% | 84 | V2 types + T008 |
| compare coverage @3 / accuracy | 68.8% / 35.9% | 64 | V2 types + T008 |
| visual∪text coverage @3 / @10 | 62.8% / 83.4% | 837 | `diagnostic.json` |
| count gold span median / ≤5 pages | 2 / 69% | 194 | `diagnostic.json` |
| enumerate gold span median / ≤5 | 1 / 82% | 107 | `diagnostic.json` |

### Reader and prompt ablation (12 dev lookup, gold pages, gpt-6-luna)

Command: `python -m src.t104.ablate_reader`; judged with `evaluation/evaluate_responses.py
--model gpt-6-luna --add_notanswerable`.

| reader | prompt | accuracy | n |
|---|---|---:|---:|
| Qwen3-VL-8B | concise JSON | **75.0%** | 12 |
| Qwen3.5-9B | concise JSON | 66.7% | 12 |
| Qwen3-VL-8B | simple prose | 41.7% | 12 |
| Qwen3.5-9B | simple prose | 33.3% | 12 |

### Zero-shot localisation and sufficiency

| probe | metric | value | n | source |
|---|---|---:|---:|---|
| contact sheet → pages | recall@5 / coverage@5 | 0.359 / 0.222 | 9 | `contact_smoke_eval.json` |
| ColPali on same questions | recall@5 / coverage@5 | 0.717 / 0.625 | 9 | same |
| deletion probe (text) | sufficiency accuracy | 59% | 39 | `delprobe_smoke.jsonl` |
| deletion probe (text) | withheld page hit@any | 12/24 | 24 | same |
| next-3 ColPali baseline | withheld page hit@any | 12/24 | 24 | same |
| model's own search string → BM25@3 | withheld page hit@any | 7/24 | 24 | same |

### Standing-judge oracle (gold pages, current SET prompt)

| task | accuracy | n | note |
|---|---:|---:|---|
| lookup | 25.0% | 20 | 3 GT-resolution errors |
| enumerate | 42.9% | 14 | |
| compare | 20.0% | 10 | 2 GT-resolution errors |
| all | 29.5% (33.3% excluding errors) | 44 | mixed hard types |

This run used the verbose SET prompt (items + sufficiency + answer), which the ablation
shows is inferior to the concise answer prompt; it is not the reader configuration for
the end-to-end comparison.

### Phase 1 — typed vs generic query planning

229 frozen questions (dev 144 / confirm 85; document-level split), three BM25 arms: raw
question, generic rewrite, typed obligation planner (Qwen3.5-9B, `plans.jsonl`).
Evaluation command: `python -m src.t104.eval_plans`. Full numbers pending planner
completion; partial (n≈70 per arm) showed enumerate gains for both rewrites
(cov@5 0.60 raw vs 0.80 generic / 0.75 typed) and no gain for count (0.37 vs 0.32).

### Closure signals: dev vs held-out confirm (k=3/6)

Command: `python -m src.t104.closure_probe [confirm]`. Dev n=40, confirm n=70
(document-level split). Ground truth for completeness: all gold pages observed. H =
holistic "is the evidence sufficient"; T = typed artifacts (citation support; enumerated
members + explicit scope-continuation).

| task | signal | dev acc | confirm acc | confirm precision | confirm recall |
|---|---|---:|---:|---:|---:|
| lookup | H | 0.72 | **0.77** | **0.85** | 0.78 |
| lookup | T | 0.70 | 0.71 | 0.69 | 1.00 |
| enumerate | H | 0.50 | **0.62** | **1.00** | 0.50 |
| enumerate | T | **1.00** | 0.41 | 0.64 | 0.43 |
| count | H | 0.53 | **0.65** | 0.64 | 0.47 |
| count | T | 0.50 | 0.54 | 0.39 | 0.58 |

**The dev typed-closure advantage did not replicate.** The 8-question dev enumerate
result (precision/recall 1.00) falls to 0.64/0.43 on 29 confirm questions. Holistic
sufficiency is the more stable signal on this pool and is sound for lookup (precision
0.85). Closure prompting on natural general QA is therefore pool-dependent and cannot be
claimed as a stable method; the reliable contribution is the verifiable domain/structural
obligation (templates, certificates). This is recorded as a falsified hypothesis, not a
result.

### Local counting decomposition (dev count, gold pages, gpt-6-luna)

Command: `python -m src.t104.local_count`; per-page "count only this page's contribution",
sum programmatically, versus one global count over the same pages.

| method | accuracy | n |
|---|---:|---:|
| per-page local count + sum | **37.5%** | 16 |
| one global count | 31.2% | 16 |
| earlier SET-prompt oracle count | 33.3% | 24 |

A small positive signal (+6.3 pp on 16 questions), not yet significant; it motivates a
larger count-only test.

### Fixed-budget reading does not help (dev, 40 questions, gpt-6-luna)

Same reader/prompt, only the page set varies:

| arm | pages | accuracy | count | enumerate | lookup |
|---|---:|---:|---:|---:|---:|
| ColPali top-3 | 3 | 25.0% | 12.5% | 25.0% | 37.5% |
| ColPali top-6 | 6 | 25.0% | 12.5% | 25.0% | 37.5% |
| BM25 top-6 | 6 | 22.5% | 6.2% | 25.0% | 37.5% |
| hybrid BM25∪ColPali top-6 | 6 | 25.0% | 6.2% | 37.5% | 37.5% |

Reading three more relevance-ranked pages changes no answer, and hybrid retrieval does
not move lookup. Coverage on this sample does predict lookup accuracy (covered top-3
8 questions, 50%; uncovered 8, 25%), but enumerate accuracy is 25% whether covered or
not, and count is 0–20% regardless of coverage: for these types the failure is answer
construction, not only location. The gold-page ceilings are higher (lookup 75% on 12,
enumerate 42.9% on 14, count 33.3% on 24), so both acquisition and construction have
headroom.

### Page-budget ablation: more is worse (dev, 40 questions, gpt-6-luna)

| pages (ColPali top-k) | all | lookup | count | enumerate |
|---|---:|---:|---:|---:|
| k=1 | 20.0% | 25.0% | 12.5% | 25.0% |
| k=2 | **30.0%** | **44.0%** | **18.8%** | 25.0% |
| k=3 | 25.0% | 37.5% | 12.5% | 25.0% |
| k=6 | 25.0% | 37.5% | 12.5% | 25.0% |

Two pages are the best fixed budget; adding relevance-ranked pages hurts. Three
minimal-diverse variants (ColPali top-1 + BM25 top-1, RRF top-2, ColPali top-2) are
identical at 30.0% — they select the same pages. This is a distractor effect, not a
coverage gain.

### Deletion-trained completion model (document-level split)

Data: 1,854 training variants from 83 docs (967 insufficient / 887 sufficient), LoRA on
Qwen2.5-VL-3B, 2 epochs, final loss 0.164. Input: question + observed page text + a
120-character page directory. Target: sufficient bit, missing pages, missing type.

| split | method | hit@1 | hit@3 | recall@3 | sufficiency acc |
|---|---|---:|---:|---:|---:|
| dev | model | 0.111 | 0.148 | 0.110 | 0.59 |
| dev | next-3 ColPali | 0.167 | 0.426 | 0.310 | — |
| dev | BM25 question@3 | 0.315 | 0.537 | 0.388 | — |
| dev | random 3 | 0.074 | 0.241 | 0.140 | — |
| test | model | 0.160 | 0.191 | 0.133 | 0.676 |
| test | next-3 ColPali | 0.181 | 0.436 | 0.328 | — |
| test | BM25 question@3 | 0.202 | 0.351 | 0.274 | — |
| test | random 3 | 0.064 | 0.170 | 0.098 | — |

The deletion-trained model is only marginally above random and far below retrieval.
Inspection shows it defaults to "sufficient" and, when it does predict, emits the page
next to an observed page rather than the withheld page. Counterfactual deletion did not
teach usable localisation at this scale.

### Other construction pilots (dev, gpt-6-luna)

| pilot | result |
|---|---|
| per-page local count + sum vs global (16 count, gold pages) | 37.5% vs 31.2% |
| per-page set extraction + merge vs global (8 enumerate, gold pages) | 50% vs 50% |
| select-then-answer pruning (8 enumerate) | 25% (no gain) |
| hybrid BM25∪ColPali top-6 vs ColPali top-6 | 25% vs 25% |
| BM25 top-6 | 22.5% |

### Per-page support verification and resolution (lookup, dev)

- Map-reduce over ColPali top-4: first-supported answer 31.2% (16 lookup), majority 31.2%,
  with 8/16 questions yielding no supported page; mean pages read 2.8. Joint top-2 reading
  was 44.0%. Per-page support verification is too conservative and loses correct answers.
- Full-resolution rereading of top-2 pages (1280/1500 px vs 900 px) changes nothing on the
  same 14 questions (50.0% both). Failure is not an image-resolution artifact.

### Where the natural-document study lands

Across 40 dev questions the reader is stable at ~25-30% with retrieved pages, 44% on the
best fixed lookup budget (k=2), and 75% on gold lookup pages. Changing retrieval views,
query planning, global visual screening, per-page verification, deletion-trained
localisation, or resolution does not move it. The limiting factors are (i) locating the
decisive pages beyond relevance rank and (ii) reader competence on hard financial/table
questions; neither is solved by the inference-side devices tested here.

### Controlled cross-page tables: certificate-triggered vs always-acquire (452 docs)

Command: `python -m src.t104.controlled_acquire`; reuses T092's frozen views/binding/repair
operators and adds an `always` trigger that performs the same expand-24pt + previous-page
role search on every document.

| arm | strict | wins | losses | added words | scanned words |
|---|---:|---:|---:|---:|---:|
| never (observed only) | 431/452 | — | — | 0 | 0 |
| certificate-triggered (T092) | **444/452** | **13** | **0** | 910 | 9,354 |
| always acquire | 431/452 | 13 | 13 | 19,446 | 208,705 |

This is the clearest mechanism result in T104. The same acquisition operator, applied
without an unmet-obligation trigger, fixes 13 cases and breaks 13 at 20x the read cost;
triggered by the structural certificate it gains all 13 with no losses at 5% of the words.
Losses concentrate in missing-header documents (10/13), where an extra header row competes
with the true one. Untriggered acquisition is therefore non-monotonic, exactly as seen in
the natural page-budget ablation (k=2 > k=3/6). Evidence completeness is not "read more";
it is "read when an obligation is unmet".

### Fresh-split confirmation of the acquisition certificate (112 docs)

Command: `python -m src.t104.controlled_acquire_fresh` (T093 39 + T094 73 documents).

| arm | strict | wins | losses | added words | scanned words |
|---|---:|---:|---:|---:|---:|
| never | 105/112 | — | — | 0 | 0 |
| certificate-triggered | **108/112** | 3 | 0 | 440 | 50,953 |
| always acquire | 106/112 | 3 | 2 | 5,884 | 50,953 |

Combined train+fresh (564 docs): triggered 552/564 (+16/0) vs always 537/564 (+16/15),
at 1,350 vs 25,330 added words. On the independent split, always-acquire is *worse* than
triggered because it breaks 2 missing-header cases; the trigger's value replicates.

### Natural positive result: obligation-driven financial-ratio acquisition

**Held-out confirmation (pre-registered):** four questions not used to design the library
(Amazon interest/average LT debt, Best Buy after-tax ROE, Best Buy capitalization ratio,
Netflix EBITDA margin) were mapped from the question text before running; all **4/4** are
correct under the standing judge (`research/protocols/T104_financial_holdout.md`,
`research/results/T104/fin_holdout_gpt6luna.jsonl`).

Questions whose missing evidence is bound by an accounting identity (a formula over named
line items and fiscal years) are structurally checkable, unlike semantic relevance. On 13
MMLongBench financial-ratio questions across NIKE, NETFLIX, ACTIVISION, AMAZON and 3M:

Expanded to 21 questions across NIKE, NETFLIX, ACTIVISION, AMAZON, COSTCO, BESTBUY, ADOBE
and 3M. Exact ground-truth question strings were resolved before judgement (the evaluator
matches strings exactly); all 21 are judgeable against V1.

- `python -m src.t104.fin_statements`: a formula library maps the question to operand
  obligations; the statement page is located by its title; operands are parsed from the
  native statement text; the ratio is computed and rounded. No gold answer or gold page
  is used.
- VLM baseline (`python -m src.t104.fin_baseline`): the same Qwen3-VL-8B reader with
  ColPali top-2 / top-6 pages and the concise answer prompt.

| method | correct | judgeable | accuracy |
|---|---:|---:|---:|
| obligation pipeline, all questions | 20 | 21 | **95.2%** |
| obligation pipeline, paired 15 | 14 | 15 | 93.3% |
| VLM top-2, paired 15 | 1 | 15 | 6.7% |
| VLM top-6, paired 15 | 2 | 15 | 13.3% |
| VLM on gold evidence pages | 2 | 21 | 9.5% |

The one pipeline miss is a definition error (Netflix "advertising expense" is not the
"Marketing" line); two questions have no V1 ground truth (V2 corrections). The gap is not
a reader-capability artifact: the baseline is the same reader used everywhere in T104.
This is the natural analogue of the controlled certificate result: when the obligation is
verifiable, targeted acquisition plus programmatic composition recovers evidence that
end-to-end reading misses by ~80 points.

### Obligation compilation: from hand library to generated programs

Can the per-question formula library be replaced by a model-generated obligation program?

- `fin_compiler.py`: Qwen3.5-9B turns the question into `{formula, operands{name, statement,
  label, year_offset}}`; a generic executor locates the statement, parses the named line,
  and evaluates the formula. Zero-shot: only ~2/21 produce a correct value; schemas use
  non-existent labels ("Cash and cash equivalents" vs Nike's "Cash and equivalents") or
  undefined names.
- `fin_repair.py`: after locating the statement pages, the executor extracts the actual
  line items and asks the model to repair its program against that closed vocabulary.
  Value produced on 16/21; judged correct on **8/21 (38.1%)**.
- A second repair pass (`fin_repair2.py`) does not fix the residual undefined-name and
  wrong-operand cases.

| compiler | correct | n |
|---|---:|---:|
| hand-specified formula library | 20 | 21 |
| LLM compile + document-grounded repair | 8 | 21 |
| LLM compile, no repair | ~2 | 21 |

This is the main open method problem: an obligation compiler with execution feedback could
turn the hand library into a general component, but free-form generation is far below the
hand specification. The next phase should constrain generation with formula templates and
closed-vocabulary label selection, and/or fine-tune the compiler on execution feedback.

### Template compiler with document-grounded grounding (the method result)

`fin_template.py` replaces per-question formulas with a reusable template library (23
ratio templates) plus closed-vocabulary role grounding: for each role the executor selects
the exact line item from the located statement's own line-item list, then evaluates a
company-independent formula. No per-question formula is written.

| compiler | dev 21 | held-out 4 | total |
|---|---:|---:|---:|
| template + grounding, fully automatic | **20** | **4** | **24/25 (96.0%)** |
| hand-specified formula library | 20 | 4 | 24/25 (96.0%) |
| LLM free-form compile + repair | 8 | — | 8/21 (38.1%) |
| VLM on gold evidence pages | 2 | — | 2/21 (9.5%) |

**Schema ablation (decisive):** give the same VLM the same statement pages and the exact
operand labels, but let it read each value; the executor computes. `fin_vlm_extract.py`
scores **20/21 (95.2%)**, identical to the compiler. The end-to-end VLM with gold pages
scores 9.5%. Therefore the missing ingredient is the *obligation schema* — which operands,
which statement pages, and what computation — not perception or retrieval. Free-form LLM
compilation fails (8/21) because it produces the wrong schema; the constrained compiler
produces the right one.

Template selection is automatic too: `fin_select_llm.py` chooses among the 25 template
descriptions with the model; after alias normalisation it is correct on **21/21** questions
(the three surface differences are name aliases such as `working_capital` vs
`sales_to_working_capital`). The compiler therefore needs a template library and role descriptions, with the model
selecting and grounding them. The fully automatic pipeline (`fin_auto.py`) is 4/4 on the
pre-registered held-out questions.

Grounding is also automatic: `fin_ground_llm.py` asks the model to pick each role's exact
line item from the statement's own candidate list, with no hand-written synonyms, and also
reaches **20/21 (95.2%)**, failing only the same advertising definition. The compiler
therefore needs only reusable templates plus role descriptions.

The only template miss is the same definition error (Netflix "advertising expense" vs the
"Marketing" line), not a grounding failure. The held-out set was pre-registered before the
template compiler existed, so 4/4 is a genuine generalisation check. This is the central
method contribution: an obligation template plus document-grounded role selection turns a
question into a verifiable program and recovers evidence that end-to-end reading misses.

### Independent natural task: PubTables-QA cross-page top-2 obligation

PubTables-QA v3 test questions exist locally for 43 PMC documents (462 questions; 43 of
362 test docs). Evidence pages are printed in the data. The VLM baseline on 20
single-table retrieval-computation questions with gold evidence pages scores **1/20 (5%)**.

A programmatic obligation compiler (`pubtables_top2.py`) targets the 12 questions asking
for the difference/ratio between the largest and second-largest value in a named column
across a multi-page table:

1. parse each evidence page with POTATR (learned table parser);
2. collect header cells with column indices and numeric body values;
3. ground the named column with a closed-vocabulary LLM choice over the header list;
4. merge values across pages, take the top two, compute difference or ratio.

| method | correct | n | accuracy |
|---|---:|---:|---:|
| top-2 column obligation, 43-doc pilot | 8 | 11 | 72.7% |
| top-2 column obligation, full 362-doc set | **19** | 23 | **82.6%** |
| Qwen3-VL-8B, gold pages | 1 | 20 | 5.0% |

The two failures are informative: one value-grid error (2.37 vs 2.09) and one cross-page
split where the gender counts appear on different pages and only one value was recovered.
Scaled to the full 362-document PubTables-QA set (all 319 remaining PMC PDFs downloaded
from PMC OA), the same template answers **19/23 (82.6%)**; the four misses are one
value-grid error and three cross-page/split-table cases. Generalising the template to all
extreme-value operations (largest−second, largest−smallest, and their ratios) adds 30
questions at **23/30 (76.7%)**. The 23 top-2 questions are a subset of the 30-question extremes family (all duplicate
values agree), so the unique order-statistic set is **30 questions at 23/30 (76.7%)**.
A paired VLM baseline on 28 of these questions with gold pages scores **1/28 (3.6%)**.

**Filtered aggregates are the coverage boundary.** A first filtered-aggregate compiler
(LLM plan: filter column/value + target column + sum/average/count; per-page column
grounding) answers only **2/80 (2.5%)**. An explicit condition schema (eq/contains/ge/le/
between + numeric threshold) does not help: **1/40 (2.5%)**. The failures are structural,
not semantic—row/column fragmentation and value extraction dominate—so condition parsing
alone cannot recover this family. This is why the scope classifier abstains on subsets;
the next step is layout-aware table structure, not more condition templates.

**Row-level cell operations are the next bottleneck.** Questions of the form "difference/
ratio between row A and row B in column X" score **7/46 (15.2%)** on the full candidate set (the first 20, an easier
subset, were 7/20 = 35%; paired VLM on the full set: **2/36, 5.6%**) when the model chooses row
IDs from the full row list (closed vocabulary) and labels are the left two columns; free-text
row matching was 4/20, and building labels from all non-numeric cells was worse (5/20,
because group/unit text adds noise). Column
grounding is reliable, but rows are fragmented across cells/pages and the model still picks
the wrong row or cell in about half the cases. The operation-family hierarchy on this
benchmark is therefore: column order statistics 76.7% (unique, paired VLM 3.6%) >
exact column sums 20% ≈ row-cell 15.2% (paired VLM 5.6%), with a sound 100%-precision
closed subset for sums. This is the first independent
natural task with a large, stable advantage for the obligation framework, and it directly
exercises cross-page continuation.

**Column sums are the boundary.** Twelve "total of all values in column X" questions scored
**0/12 exact with a global column index**, but **4/12 exact after per-page header alignment**
(POTATR column indices shift across pages: e.g. PMC11140013 uses index 8/7/8 on pages 3/4/5).
The remaining four are within 1% of the gold sum (5,958/6,153.9; 4,391/4,404; 4,048/4,084;
1,545/1,555), i.e. missing cells, not wrong columns. The failures are not arithmetic: POTATR column indices shift
between pages, some continuation pages/rows are missed, and repeated headers can add or drop
values. An operation that requires a complete column (sum, count) is unsafe without a
**grid-completeness certificate**; a robust order statistic (max/second-max) tolerates the
same noise. A first certificate (flag a body row that has numeric values elsewhere but no
value in the target column, abstain if any) answers 8/12, of which 4 are correct; it
abstains on 4 incomplete grids but fails to catch the four near-misses, because there the
missing values are missing *rows*, not empty cells. A per-column bbox-restricted agreement check (numeric tokens whose center lies in the
grounded column's x-range vs values assigned to that column) is the working signal:

| sum policy | answered | correct | abstained | precision on answered |
|---|---:|---:|---:|---:|
| per-page alignment, no closure | 12 | 4 | 0 | 33.3% |
| per-column agreement closure | 4 | 4 | 8 | **100%** |

The four near-miss grids are now abstained (their page-5 column has 2-3 token/value
disagreements), while the four exact tables pass with zero disagreements.

**The larger 20-question run falsifies the count-only precision claim** (11 answered,
4 correct). Adding two checks — **column identity** (distinctive tokens of the chosen
header must appear in the question) and **row scope** (reject unhandled filters such as
"whose"/"within"/"section") — gives 6 answered, 4 correct (66.7%). Combining identity,
scope and the per-column token/grid agreement gives:

| sum policy | answered | correct | abstained | precision |
|---|---:|---:|---:|---:|
| no closure | 20 | 4 | 0 | 20.0% |
| identity + scope | 6 | 4 | 14 | 66.7% |
| identity + scope + agreement (20 questions) | 4 | 4 | 16 | **100%** |
| identity + scope + agreement + improved LLM scope (40 questions) | 4 | 4 | 36 | **100%** |

Paired VLM on 18 of the same sum questions: **0/18 (0%)**.

**Re-acquisition at higher resolution does not close the gap.** Re-parsing the eight
incomplete grids at 200 dpi (POTATR) recovers a few cells (e.g. 80 -> 92 values on
PMC11275359; 553.7 -> 24.8 on PMC10768938) but no sum becomes exact, and the four
PMC10920352 near-misses are essentially unchanged (+1 to +3 values). The missing evidence is
structural (missing rows/cells or many-to-many column assignment), not a resolution artifact:
the acquisition operator must match the type of missingness.

On the 40-question run the improved scope prompt answers 4 and is correct on all 4 (100%
precision, 10% coverage). The prompt explicitly treats named groups ("for the groups X, Y"),
conditions ("whose", "published in", "below/above") and other-column restrictions as subset
operations and abstains; this removes the grouped-aggregate error (210.09 vs 98.13) that the
earlier prompt missed. The 20-question 4/4 was a small sample; the 40-question 4/4 with the
scope prompt is the confirmatory result. This is the same precision/coverage trade-off as the controlled certificate. Numeric answers are scored deterministically for these pilots (|pred-gold| <=
max(1e-6, 1e-4|gold|)); the standing judge is reported alongside but flips on exact values
(e.g. 646.06 and 360) because of answer formatting. This is the table analogue of the paper's central claim and defines the next
experiment: align columns by header per page, detect continuation, and only aggregate when
the grid is closed.

### Learned compiler pilot: line-item grounding

Synthetic data: for each of 8 companies, line items on the income/balance/cash-flow
statements produce questions ("what is the value of <item> for FY<year>?") with a shuffled
12-candidate list; paraphrases (COGS, revenue, R&D, etc.) are included. Split by company:
5 train (408 examples), 3 held-out (93 examples).

| model | held-out accuracy |
|---|---:|
| Qwen2.5-VL-3B + LoRA (3 epochs, loss 0.0019) | **93/93 (100%)** |
| Qwen3.5-9B zero-shot | **93/93 (100%)** |

Closed-vocabulary line-item grounding is learnable by a small model, but the task is too
easy to discriminate from the zero-shot LLM: verbatim and common-paraphrase labels are
matched perfectly by both. The learned component therefore offers cost/speed, not accuracy.
The open method problem is not line grounding but **template/operation induction** (free-form
compilation 8/21 vs constrained 24/25) and **row grounding** (35%), which are program-
synthesis and table-structure problems, not candidate selection.

### Learned operation selection on synthetic clean structures (partial)

T090 clean cross-page tables provide a row x role grid (two roles per document, one target
row). We generated 1,573 synthetic questions (1,104 train / 469 test over 277/118
documents) with four templates (lookup each role, difference, ratio) and trained a
Qwen2.5-VL-3B LoRA to select `{row, role_a, role_b, op}` from the question and the closed
lists of roles and row labels.

On the first **52 held-out test questions** the selection is **52/52 (100%)**; the full
469-question evaluation was stopped for time. A unified row-cell schema (two rows in one
column) built from the same gold cells gives 2,354 train / 433 test questions over 82/35
documents; a 3B LoRA reaches **107/120 (89.2%)** held-out selection. Zero-shot transfer to
the 46 natural gold-cell row-cell questions is **13/46 (28.3%)**, slightly below the
prompted LLM plan (15/46): synthetic training works on its own distribution but does not
yet beat prompting on natural annotations. Searching each natural gold grid for the
operation that reproduces the gold answer finds only **20/46** questions with a unique
row-pair/column match (16 train / 4 test by document), so in-domain fine-tuning is
infeasible on this benchmark. The natural row-cell family is data-starved (~20 clean
examples), not only format-shifted. The transfer gap is the annotation/format
convention, not the selection task.

**Transfer is blocked by a schema mismatch.** The synthetic schema compares two roles in
one row (`row + role_a + role_b`), while the natural PubTables-QA row-cell questions compare
one role across two rows (`row_a + row_b + role`). A direct zero-shot transfer is therefore
undefined; the next data design must generate row-cell questions from multi-row grids (or
reformulate the operation schema) before transfer can be tested.

### Project B — MinerU2.5 parser on the row-cell set (gate not met)

The separate MinerU environment was built on `/DataDisk1` (see `research/ENV.md`): torch
2.6.0+cu124, transformers 5.27.1, `mineru-vl-utils` 2.1.0; single-page transformers
backend on GPU0. All 46 row-cell evidence pages (after 12 out-of-range annotation pages
were skipped exactly as in the POTATR run) were rendered at 200 dpi and parsed in 47.5 min
(62 s/page). MinerU's table HTML was converted to the same cell schema used for POTATR
(header/column_nums/row_nums), with two adapter rules required by MinerU output: a
repeated-subheader cycle realigns group headers when MinerU miscounts a colspan (it emitted
`colspan="4"`/`colspan="2"` for a 3+3 table), and table kind ("Univariate"/"Multivariate")
plus section ("Model before/after Stepwise Selection") prefixes are attached to row labels.

Command: `CUDA_VISIBLE_DEVICES=0 /DataDisk2/yzx/doct/artifacts/T061/env/bin/python -m
src.t104.pubtables_cell_mineru`; per-question output `research/results/T104/
pubtables_cell_mineru.json`; comparison `mineru_rowcell_summary.json`.

| parser | correct | n | answered | wall time/page |
|---|---:|---:|---:|---:|
| POTATR (existing) | 7 | 46 | 10 | 17.7–25.5 s (100 dpi, CPU) |
| MinerU2.5 (200 dpi) | **10** | 46 | 18 | **62 s** |

Paired: 3 wins, 0 losses. The wins are `PMC10572221__table2__diff_col5` (univariate 4.031
vs after-stepwise 2.153 → 1.878, exact; POTATR had no value), and two
`PMC10178809_manual_3952416b` variants. Failure decomposition of the MinerU arm: 20
`rows=None`, of which 10 are questions whose annotated pages all exceed the PDF length and
10 are selection failures on valid pages; 8 valid rows but no value in the grounded column;
8 wrong values (2 of them correct magnitude with a reversed diff sign); 10 correct.

**Gate.** The pre-registered Project B gate required +5 row-cell questions over POTATR at
<=2x per-page cost. The observed gain is **+3 (7 → 10)** and the cost is **2.4–3.5x**.
Both conditions fail, so POTATR remains the default parser; MinerU is retained as a
high-quality fallback for tables whose multivariate/continuation section POTATR drops
(the controlled example above). The parser is not the main row-cell bottleneck: 28 of 46
questions still have no answer, and the gold-grid search shows the operation is ambiguous
in most grids, so selection/role resolution remains the limiting component.

## DEVIATIONS

- Page image cache from the MoLoRAG reproduction was incomplete: 1,450 of 6,522
  MMLongBench pages had no 150-dpi PNG. Rendered all missing pages with PyMuPDF
  before any page-reading comparison (`src/t104/render_pages.py`).
- Phase 1 planner is Qwen3.5-9B. Its hybrid linear attention falls back to a slow torch
  path (no flash-linear-attention), so planning is ~10-60 s/question; a pause/resume was
  used and the model did not change.
- Image width for VLM reads is scaled by page count (900 px for ≤4 pages, 740 px for 5–10)
  to fit a 24 GB 4090; this is constant across arms.
- The local Qwen3.5-9B pilot judge was abandoned for reported numbers after validating
  only 73.3% agreement with gpt-6-luna (30 historical T008 cases, systematically
  stricter). The standing judge credential was restored from node01 and is used instead.
- First oracle run (24 count/enumerate questions) used the verbose SET prompt; it is
  reported only as a prompt-sensitivity observation, not as the method's oracle.
- Project B MinerU arm uses a structure-labeling adapter (table-kind and
  before/after-stepwise section prefixes) that the original POTATR row-cell pipeline did
  not have; it is applied uniformly to all MinerU pages. Without this adapter the known
  cross-page case is answered with the wrong section pair (6,9)/(7,17) unless the labels
  disambiguate them. The reported +3 is therefore an end-to-end parser+adapter comparison,
  not an isolated parser effect.
- MinerU was run at 200 dpi, POTATR at 100 dpi (its original configuration). The cost
  comparison is therefore not resolution-matched; at 150 dpi MinerU's smoke passed the same
  table but per-page cost was not measured for the full set.
- 12 annotated evidence-page references exceed the actual PDF length (e.g. page 1527 of a
  16-page PDF) and were skipped for both parsers; those questions remain in the 46-question
  denominator as unanswered dataset errors.

## ANOMALIES

- 3 questions annotate evidence page 0; 6 annotate pages beyond the document length;
  837 answerable questions survive filtering. These are dataset errors, recorded not
  silently dropped.
- 5 of 44 oracle2 samples had no ground truth in V1 `samples.json` (V2 corrections);
  the evaluator scores them 0 with `error` set. Excluding them raises accuracy from
  29.5% to 33.3%.
- Four `plans.jsonl` rows were lost to a `kill -INT` pause; the file was validated and
  resumed by hash.

## OWN ANALYSIS

The experiments resolve the phase's hypotheses:

- **H1 (typed obligations)**: partially supported only where the obligation is verifiable.
  The financial obligation schema raises end-to-end accuracy from 1-2/15 (VLM) to 24/25
  (compiler), and the schema ablation (VLM + labels = 20/21 vs VLM + gold pages = 2/21)
  shows the schema is the missing ingredient. Generic typed closure on natural QA did not
  replicate on the confirm pool (enumerate T: 1.00 dev → 0.41 confirm).
- **H2 (structural localisation)**: supported in the controlled table setting
  (certificate-triggered +16/0 at 1,350 words vs always +16/15 at 25,330) but weak in
  natural docs (adjacency +1.3 pp).
- **H3 (complementary relevance)**: not supported; hybrid retrieval is 63.0% cov@5 but does
  not move end-to-end accuracy (25% vs 25%), and k=2 beats k=3/6.
- **H4 (training)**: a deletion-trained 3B localiser failed (hit@3 19.1% vs next-3 43.6%,
  near random 17.0%); no evidence for this route at the tested scale.

The surviving thesis is narrow and positive: **recoverability is determined by verifiable
obligations, and the obligation schema, not retrieval or perception, is the lever.**
Untriggered acquisition is non-monotonic; triggered acquisition is sound and cheap.

## NEXT

1. Extend the template library to the remaining clear financial questions and to a second
   financial dataset; keep the pre-registration practice.
2. Table extension: a stronger parser (POTATR/MinerU) is required; PyMuPDF recovers an
   answer-bearing table on only ~17% of sampled MMLongBench table questions.
3. Learn the compiler (template selection + grounding) with execution feedback if a larger
   labelled set is built; the current LLM compiler already needs no training.
4. Paper: obligation-bound recoverability, OCTA, controlled certificate, financial
   compiler, and the negative boundary. See `research/reports/T104_synthesis.md` and
   `T104_method_spec.md`.

## QUESTIONS

None blocking. The standing judge credential is restored.
