# T104 method specification — Obligation-Template Compilation and Targeted Acquisition (OCTA)

2026-12-18. Status: working specification for the method supported by the T104 experiments.

## Problem

A reader observes a subset of a long document. It must decide whether the observed
evidence determines an answer, and if not, acquire the missing evidence with minimal cost.
The T104 finding is that this is tractable exactly when the missing evidence is bound by a
*verifiable obligation*: a relation that can be checked against artifacts already in hand or
retrieved by a structured locator. Semantic relevance alone does not supply such a relation.

## Objects

- Document `D` with pages `P = {1..n}`; each page has native text and an image.
- Question `q` with answer format `fmt`.
- **Obligation schema** `S = (τ, R, f, C)`:
  - `τ`: a reusable template (e.g., inventory turnover, cross-page header binding, set
    scope enumeration);
  - `R = {r_i}`: roles, each with a statement/section type and a natural-language
    description (e.g., `cogs: cost of sales`);
  - `f`: a deterministic computation over role values (arithmetic expression) or a
    binding/closure predicate;
  - `C`: closure conditions under which the answer is determined.
- **Grounding** `g: R → artifacts(D)`: an exact line item, table cell, or row/column
  binding, with page provenance.
- **Closure** `closed(S, observed)` iff every role is grounded to an artifact in the
  observed set and `C` holds (e.g., all operands present with matching year/unit; all set
  members enumerated and scope ended; every value bound to a header role).

## Compiler algorithm

```
compile(q):
  τ ← select_template(q, template_library)          # model, closed vocabulary
  S ← instantiate(τ, q)                             # roles, formula, closure
  for r in S.roles:
      page_r ← locate_statement(D, r.statement, year(q))
      candidates ← line_items(D, page_r)
      artifact_r ← select_artifact(r, candidates)    # model, closed vocabulary
      if artifact_r is missing:
          artifact_r ← structural_fallback(r, D)     # search the literal line/cell
  if any role ungrounded:
      acquire(locate_statement(...)) and retry
  if not closed(S, observed):
      acquire(satisfier of the first unmet obligation)
  value ← eval(S.f, grounded_values)
  return value
```

`select_template` is 21/21 on the financial set after alias normalization;
`select_artifact` is 20/21; the full compiler is 24/25 (20/21 dev + 4/4 pre-registered
held-out). A free-form LLM compiler that emits formulas and labels without closed-vocabulary
grounding reaches 8/21, and an end-to-end VLM on gold pages reaches 2/21. Giving the VLM the
same schema reaches 20/21: the schema is the lever.

## Instantiation A — financial-ratio questions

- Templates: 25 reusable ratio definitions (inventory/receivables/payables turnover, cash
  and current/quick ratios, ROA/ROE/ROCE, effective tax, EBITDA margin, capitalization,
  OCF ratios, capex, R&D/assets, …).
- Roles: statement type (`income`, `balance`, `cashflow`) + line-item description.
- Locator: statement title near the page top; structural fallback over all pages.
- Grounding: exact line item chosen from the page's own line items; values parsed from the
  native text (or read by a VLM; both reach 20/21).
- Closure: all operands present for the requested fiscal year; formula evaluable.
- Result: 24/25 (96%) versus 1-2/15 for end-to-end VLM retrieval and 2/21 for VLM on gold
  pages.

## Instantiation B — cross-page table headers

- Template: header-role binding for a continued table.
- Roles: column header labels; observed body cells with values.
- Locator: the target row's page and the preceding page(s) of the same table.
- Grounding: literal role search in native text, merged wrapped fragments.
- Closure: every numeric cell bound to exactly one role, columns aligned.
- Acquisition is **certificate-triggered**: only when a role is unbound or the source page
  is too far. On 564 documents, triggered acquisition gains +16/0 at 1,350 added words;
  untriggered acquisition gains +16/15 at 25,330 words.

## Instantiation C — PubTables-QA cross-page column obligations

- Templates: top-2 difference/ratio over a named column; column sum; filtered aggregate
  (planned).
- Acquisition: the table's continuation pages (gold pages in the pilot).
- Parsing: POTATR cell grid per page; header cells carry column indices.
- Grounding: the named column is selected from each page's header list by closed-vocabulary
  LLM choice; column indices are re-grounded per page because they shift.
- Closure: for order statistics (max/second-max), no completeness check is needed; for sums,
  the grid must be closed. Cell-level and parser-agreement certificates are implemented; a
  per-column bbox-restricted token/grid agreement is the current check.
- Result: top-2 8/11 (72.7%) vs 5% for the VLM; sums 4/12 exact after per-page alignment.

## Verifiability criterion and boundary

A question is in scope when its missing evidence can be named as a typed artifact:
a statement line item for a fiscal year, a header role, a set member with a closed scope.
When the only description of the missing evidence is "a relevant page", no tested device
recovers it: relevance expansion, typed/generic query planning, contact-sheet screening,
per-page support verification, deletion-trained localisation, and full-text QA all fail to
beat retrieval order on MMLongBench, and k=2 beats k=3/6 because of distractors.

## Costs and failure modes

- Reads: only statement/scope pages, typically 1-3 per question; the compiler does not read
  the whole document.
- Template coverage is the main limit: 25 ratio templates cover 25 of 48 MMLongBench
  financial-ratio questions with clear definitions; the rest need notes or disambiguation.
- Definition ambiguity (e.g., "advertising expense" vs the "Marketing" line) is the one
  observed substantive error.
- Grounding can fail on dotted leaders, curly apostrophes, or index/audit pages; the
  structural fallback resolves most cases.
- No learned parameters are required beyond the base model; an SFT compiler could replace
  the template/grounding prompts but is not necessary for the current accuracy.

## Implementation map

- `src/t104/fin_template.py` — template library + synonym grounding + executor.
- `src/t104/fin_select_llm.py` — automatic template selection.
- `src/t104/fin_ground_llm.py` — closed-vocabulary role grounding.
- `src/t104/fin_auto.py` — fully automatic pipeline.
- `src/t104/controlled_acquire.py`, `controlled_acquire_fresh.py` — table certificate arms.
- `research/results/T104/fin_*.json(l)` — per-question outputs and judgments.