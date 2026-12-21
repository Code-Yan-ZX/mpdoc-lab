# T106 — Interpretation-disambiguating re-read under a frozen numeric-QA stack

Status: pre-registered 2026-12-21 (executor). User directive of 2026-12-21 in
`USER_DIRECTIVES.md`. This protocol is frozen before any T106 outcome is computed.

## Question

In long-document numeric QA, when two or more plausible interpretations of a field, year,
header or accounting definition lead to different answers, does spending the next read on
the original text that **discriminates those interpretations** beat, at the same read
budget:

1. the strongest relevance-retrieval read,
2. a structured-execution baseline that answers from the initial evidence only,
3. a continuation/adjacent-page read, and
4. a random read?

The answer is a negative if the gain is explained by a parser change, a new hand template,
or extra read budget.

## Frozen assets (no changes after this file)

- Financial stack: the T104/T105 obligation library as of commit `fa353a01`
  (`src/t104/fin_template.py` `SYN`/`TEMPLATES`, `src/t105/e40_fin_scale.py`
  `SYN_EXTRA`/`EXTRA`/`ground_best`/`run_case`), PyMuPDF native page text, deterministic
  executor. No new templates, synonyms, formulas, or per-company rules.
- Table stack: T088 reader, T090 binding, T092 study operators and T104
  `controlled_acquire` as of `fa353a01`. No parser or binding changes.
- Models: none of the deterministic arms calls a model. Where a learned selector is used,
  it is the frozen 8B closed-list selector (E54) and is reported separately.
- Initial evidence: the statement page(s) located by the frozen financial locator; the
  observed table views for the table stack.
- Gold: used only for diagnostics (audit, oracle page, scoring). It is never an input to
  any method's read-selection or answer.

## Definitions

- **Interpretation**: a feasible binding of a question role to a document line item and a
  fiscal-year column (financial), or of a value/residual column to a header view/part
  (tables).
- **Answer ambiguity**: at least two feasible interpretations yield values that differ
  beyond the question's requested rounding.
- **Evidential ambiguity**: some unobserved page/part contains text that selects one
  interpretation. **Definitional ambiguity**: no document text selects one; the gold follows
  an external convention or benchmark annotation.
- **One extra read**: exactly one page (financial, ≤800 words added) or one header view /
  table part (tables, ≤120 added words), the same budget for every method arm.

## Stage 0 — T105 evaluation corrections (read-only reanalysis)

1. **E40 sample split.** Only the T104 pre-registered 25 financial questions are
   confirmatory. The 24 additional questions were used to specify the `EXTRA` templates, so
   E40's 49/83 coverage and 15/24 are exploratory/in-sample. Recompute the original T104
   library (no `EXTRA`, no `ground_best`) on the 58 non-pre-registered questions to
   separate template-library gain from generalisation.
2. **E42 routing fallback.** Report the full 116-question denominator, the exact fallback
   for `other` and for cross-family routes, and the two fallback questions individually.
3. **E52 router join.** Join DocLens-style and compiler rows on `(doc_id, question)`, not
   list index; report unmatched rows and recompute.
4. **E58 selective evaluation.** The reported “always-DocLens on the same subset” is
   tautologically the selected subset's base rate. Replace it with: full 160-question
   DocLens denominator, matched-153 denominator, random-subset expectation, oracle upper
   bound, document-clustered bootstrap CI, and a leave-one-document-out risk–coverage curve
   that counts the 7 unmatched questions as unselectable/wrong for the selective system.
5. **E59 union.** Mark undefined per-family arms as undefined, not zero; keep the union as
   a coverage/composition statement only.

## Stage 1 — development audit (no new model calls)

Financial 10-K (8 seen companies, 83 questions):

- Classify every answered error and every non-answered question into: definitional,
  evidential, extraction/rounding, or out-of-scope (qualitative).
- Oracle one-extra-read: allow the frozen executor to see the page that contains the gold
  evidence (identified with gold, diagnostics only), re-run the same frozen grounding and
  executor, and record rescue/no-rescue.
- Compute the rescue ceiling: cases where a single additional page can make the frozen
  system produce the gold answer.

Cross-page tables (48 seen documents, 116 questions):

- Classify errors as empty parse, wrong header, wrong value, or wrong cell.
- Oracle one-extra-read: add the adjacent/continuation page's values/header from the
  frozen parser; record rescue/no-rescue.

Gate: run the blind stage for a domain only if Stage 1 finds at least 3 evidential cases
with a non-zero oracle rescue. Otherwise report that the residual is definitional/extraction
and stop that domain (negative result).

## Stage 2 — blind financial test (only if the gate passes)

- Five companies not in the T104/T105 eight: TGT, WMT, LOW, PEP, PG; 2024 annual reports
  downloaded 2026-12-21; none was used to write any template.
- Pre-register 3 questions per company (15 total) from note/statement disclosures before
  running any arm. Gold is audited from the filing; XBRL is a cross-check only.
- Arms, paired within question, same initial evidence and same one-read budget:
  - `S0` frozen structured executor, no extra read;
  - `REL` one page by BM25(question) over unobserved pages;
  - `ADJ` one adjacent page;
  - `RND` one random unobserved page (seed fixed);
  - `IDR` one page maximizing a pre-declared interpretation-discrimination score:
    number of distinct competing role labels/definition cues present, minus question-only
    relevance terms; re-bind only when the page contains a discriminating definition;
  - `ORACLE` the page containing the audited gold evidence (diagnostic, not a method).
- Full-denominator accuracy, rescues, regressions, paired document-clustered bootstrap CI,
  trigger rate, added words, wall time, and per-question traces.

## Stage 3 — blind cross-page-table test (only if the gate passes)

- Cohort: the 112 PubTables-v2 test documents not used by T083/T089/T090/T092
  (`T104/controlled_acquire_fresh.json`); document-disjoint from method design.
- Initial evidence and parser frozen. One extra read = one header view/part.
- Arms: `S0`, `REL` (BM25 of role labels vs part text), `ADJ`, `IDR` (part whose header
  maximizes discrimination between the current candidate headers), `T092` certificate
  trigger (existing), `ORACLE` (gold part).
- Same metrics. The T092 certificate and the relevance arm are separated so the value of
  *which* page is read can be distinguished from *whether* to read.

## Decision rule

`IDR` is a positive only if its paired full-denominator gain over the best of
`S0/REL/ADJ/RND` has a 95% document-clustered CI excluding zero and is not explained by a
parser/template change or extra budget. Otherwise the conclusion is negative for that
domain, and the report states which residual causes (definitional, extraction, parser,
coverage) account for the errors.

## Deviations / reporting

Any change is listed under `## DEVIATIONS` in `research/reports/T106_report.md`. Every
number has its command and output file. Per-question traces are committed as `*.jsonl`.