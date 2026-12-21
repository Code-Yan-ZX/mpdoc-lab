# T106 report — interpretation-disambiguating re-read under a frozen numeric-QA stack

- Status: **DONE — negative answer**
- Date: 2026-12-21
- Protocol: `research/protocols/T106_interpretation_disambiguation.md`
- Code: `src/t106/`
- Results: `research/results/T106/`
- Models/GPUs: none. All reported arms are deterministic over frozen parsers and
  executors; no model call was made for any T106 number. No GPU was used.
- Frozen commit: `fa353a01` (T104/T105 template library, synonyms, PyMuPDF/MinerU parsers,
  T088/T090/T092 table binding, executors).

## SUMMARY

The question was whether, when several plausible field/year/header/definition
interpretations of a long-document numeric question lead to different answers, spending the
next read on the **text that discriminates those interpretations** beats relevance
retrieval, adjacent/continuation reading, random reading, and structured execution at the
same budget.

**Answer: no, under the frozen stack.** The residual errors are not evidential ambiguities
that one more read can resolve; they are definitional conventions, parser/line-item limits,
synonym coverage, and page-locator misses. The disambiguating page sometimes exists (the
Netflix advertising note is the clearest case), but the frozen parser cannot extract it, so
the read is useless without changing the parser or the templates.

- **Development audit (83 financial 10-K questions).** 49 are answered, 39 correct, 10
  answered errors, 34 non-answered. Of the 17 residuals that have a template, a frozen-stack
  oracle that searches **every page** with the frozen synonyms/parser/formula rescues
  **0/17**. The 10 answered errors are 5 Costco debt-definition cases whose gold value is
  nowhere in the filing, 2 Netflix advertising-definition cases whose note sentence the
  frozen line-item parser cannot bind, 2 rounding cases (Amazon DPO, Adobe ROA), and 1
  one-unit extraction case (Costco buyback). No amount of reading fixes these without a
  parser/template change.
- **Blind financial test (5 unseen companies, 25 pre-registered questions).** The deployed
  frozen compiler—the strongest structured baseline—answers 8/25 (32.0%); the restricted
  initial-page structured baseline answers 7/25 (28.0%). Relevance, adjacent and random
  one-page arms all 7/25. IDR 8/25 (1 rescue, 0 regressions; McNemar p=1.0; company-cluster
  CI [0.00, 0.12]): it ties the deployed compiler and beats the restricted baseline by one
  rescue. Oracle gold-page 9/25 (2 rescues; CI [0.00, 0.24]). Both oracle rescues are
  page-locator/title-variant cases (PepsiCo's singular statement titles), not interpretation
  disambiguation. Advertising 0/3 and total debt 0/5 remain wrong even with the gold page.
- **Blind cross-page-table test (112 unseen PubTables-v2 documents, one scanned page per
  arm).** Base 105/112. Expansion-only, relevance, adjacent, random and IDR are all 106/112
  (one expansion rescue, zero regressions); IDR equals relevance/adjacent/random exactly.
  The T092 certificate that decides **whether** to read, at one page, reaches 108/112
  (3 rescues, 0 regressions, McNemar p=0.25), reads only 6.25% of documents, and scans 3,840
  words versus ~51,000–65,000 for the always-read arms. The gain is from the trigger, not
  from choosing the disambiguating page.

The only positive signal is that a **selective certificate** can decide when to read at a
small fraction of the budget. That is a T092 result, not evidence for
interpretation-discriminating page selection. If the method is allowed to change the parser
or the template library, the residual can be reduced, but those gains are explicitly outside
the frozen comparison and are a negative for the stated hypothesis.

## 1. What was checked from T105 first (avoiding rework)

T105 already contains the typed compiler, the regime router, the AIRA-H composition, the
DocLens comparisons, the semantic-influence results and the decision-value theory. T106
inspected the committed T105 outputs (E39–E64: general reader, regime policy, financial
scale-up, DocLens head-to-heads, AIRA-H, closed-vocabulary compiler, semantic influence,
selective QA) and did not rerun them. It re-read the committed outputs and corrected three
evaluation problems:

### 1.1 E40 sample split — the scale-up is in-sample

`research/results/T106/t105_reaudit.json` (`e40_split`):

| group | n | answered | correct | accuracy on answered |
|---|---:|---:|---:|---:|
| pre-registered T104 25 | 25 | 25 | 24 | **.960** |
| other 58 | 58 | 24 | 15 | .625 |
| other 58, original T104 library only | 58 | 2 | 1 | .500 |

The other 58 questions were used to specify the added `EXTRA` templates. The original
library answers only **2/58**; the extension answers 24/58. The extra 22 answered / 14
correct therefore come from the new hand templates, not from generalisation. Only **24/25**
is confirmatory; 49/83 (59.0%) and 15/24 are exploratory/in-sample and must be labelled as
such.

### 1.2 E42 routing fallback — full denominator, no exclusion

`t105_reaudit.json` (`e42_fallback`): 116 rows, all scored. The router sends 2 row-cell
questions to `sum` and 2 sum questions to `other`; those 4 fall back to the general reader
and are all wrong. The policy is **49/116 (42.2%)** on the full denominator; the oracle arm
is also 49. The fallback does not inflate the result.

### 1.3 E52 router — join by key, and it is not a blind router test

`t105_reaudit.json` (`e52_join`): joining the DocLens-style and compiler rows on
`(doc_id, question)` matches all 25 financial rows (0 unmatched) and reproduces the reported
totals (semantic 115/185, keyword router 135/185, oracle 136/185). The 2/160 general
questions sent to the compiler are both wrong and are counted. Caveat: the keyword
vocabulary was specified on the same financial 25, so this is a composition demonstration,
not a blind router test.

### 1.4 E58 selective QA — the 153 was a key collision, and the baseline was tautological

`t105_reaudit.json` (`e58_corrected`): the original E58 joined on `(doc_id, question)`, which
collides on 7 duplicate question pairs and silently reduced 160 to 153. Joining on
`sample_id` recovers all 160. The original “always-DocLens on the same subset” column was
identically equal to the learned precision (both are the selected subset's DocLens base
rate). Corrected full-denominator results:

| coverage | n | learned precision | random 95% | document-cluster 95% |
|---:|---:|---:|---:|---:|
| 20% | 32 | **.906** | [.563, .844] | [.813, 1.000] |
| 30% | 48 | .813 | [.583, .792] | [.708, .938] |
| 40% | 64 | .813 | [.609, .781] | [.703, .906] |
| 50% | 80 | .788 | [.625, .775] | [.688, .875] |
| 100% | 160 | .700 | .700 | [.613, .787] |

AUC of the learned ranking for DocLens correctness: **.654**. The certificate is real at 20%
coverage (above the random 95% interval) and marginal at 50%; it does not close the general
QA gap. The old 87.1%/77.6%/73.2% numbers are superseded by 90.6%/78.8%/70.0% on 160.

### 1.5 E59 union — undefined is not zero

The 301-question union scores a baseline as 0 on any family where it is undefined. That is a
coverage convention, not a per-family accuracy. The 185-question subset and the per-family
rows remain the fair comparisons; the 61.5% vs 39.9% union is a composition result.

## 2. Frozen stack and definitions

- **Financial**: T104 `TEMPLATES`/`SYN`, T105 `EXTRA`/`SYN_EXTRA`/`ground_best`, PyMuPDF
  `page_text`, `block_numbers`/`year_order`, deterministic formula executor. No template,
  synonym or formula was changed for T106.
- **Tables**: T088 reader, T090 binding, T092 `_prediction`/`_profile`/`_expand`/`_search`,
  T104 `controlled_acquire_fresh` cohort. No parser or binding change.
- **Interpretation**: a binding of a question role to a line item and year (financial), or
  a value column to a header view/part (tables).
- **Answer ambiguity**: at least two feasible bindings yield values differing beyond the
  requested rounding.
- **One extra read**: exactly one page (financial, ≤~800 words) or one header page/part
  (tables, one page scanned). All arms get the same budget.
- **Gold**: never an input to a method; used only for scoring, the oracle page diagnostic,
  and the development audit.

## 3. Development audit — where the rescue space is

### 3.1 Financial 10-K (8 seen companies, 83 questions)

`research/results/T106/dev_audit_financial.jsonl`, `frozen_oracle.jsonl`,
`frozen_oracle_summary.json`.

The frozen-stack oracle enumerates every `(label, page, value)` the frozen synonym list and
line-item/number parser can produce on **any** page, evaluates the frozen formula over all
combinations, and asks whether the gold is reachable. Among the 17 actual residuals that
have a template, the oracle rescues **0**. (The 38 “rescues” in the oracle file are all
questions the deployed compiler already answers correctly; the oracle's all-page search does
not change a residual.)

| residual group | n | frozen-oracle rescue |
|---|---:|---:|
| answered errors (10) | 10 | 0 |
| null operand | 3 | 0 |
| unmatched role | 3 | 0 |
| eval error (NameError) | 1 | 0 |
| **total with a template** | **17** | **0** |
| no template (mainly qualitative/one-off) | 27 | out of scope |

The 10 answered errors decompose as:

- **Definitional (7):** 5 Costco debt questions whose gold (10,314 / 11,407) is not in the
  filing at all—the benchmark uses a debt definition that includes items not on the balance
  sheet; 2 Netflix advertising questions whose gold (714.3) is the note's “advertising
  expenses”, not the income statement's “Marketing” line. The note sentence *is* on page 47:
  “Advertising expenses were $714.3 million…”. The frozen line-item parser cannot bind a
  sentence, so the read cannot rescue it without a parser/template change.
- **Rounding/average (2):** Amazon DPO (97.703 vs 97.75) and Adobe ROA (.053686 vs .053).
- **One-unit extraction (1):** Costco buyback 496 vs 495.

A heuristic that searched for the gold number literally flagged 13 “evidential” cases, but
those were coincidental matches of ratios such as 0.25 elsewhere in the document. The
frozen oracle, which requires the frozen parser to reconstruct the answer, is the
authoritative audit and gives 0/17.

### 3.2 Cross-page tables (48 seen documents, 116 questions)

`dev_audit_tables.json`: 49 correct, 28 wrong cell, 20 empty parse, 19 wrong value.

All 116 questions have PubTables-v2 annotations that contain the gold values and the
column/row identities; the 67 errors are the frozen parser's (or the row-cell VLM's)
failure to extract them, not missing evidence. The E29/E30 parser already spans the
multi-page table; a zero `n_values` means the frozen parser failed on every page, not that
an unread page holds the values. The residual is parser/extraction (and, for the row-cell
arm, VLM cell reading), not a page-selection ambiguity. The fresh binding cohort in §4.2
gives the direct one-page test.

## 4. Blind paired tests

### 4.1 Financial: five unseen companies, 25 pre-registered questions

Companies: Lowe's (LOW), PepsiCo (PEP), Procter & Gamble (PG), Home Depot (HD), Kroger (KR).
These five were not used to write any template; Target and Walmart were used only for a
harness smoke test and are excluded. Questions and audited gold:
`research/results/T106/blind_fin_questions.json` (frozen at 2026-12-21 06:30 +08:00, before
any T106 arm ran on these companies). Five types: current ratio, long-term debt, total
debt, inventory turnover (or ROA for Kroger), and advertising expense (or DPO for HD/KR).

| arm | correct | accuracy | rescues | regressions | extra-page words | time |
|---|---:|---:|---:|---:|---:|---:|
| deployed frozen compiler | 8 | .320 | — | — | its own fallback | — |
| S0 structured (initial pages only) | 7 | .280 | — | — | 0 | <0.01 s |
| REL (BM25 page) | 7 | .280 | 0 | 0 | 15,469 | 0.15 s |
| ADJ (adjacent page) | 7 | .280 | 0 | 0 | 11,086 | 0.13 s |
| RND (random page) | 7 | .280 | 0 | 0 | 11,916 | 0.13 s |
| **IDR (discrimination score)** | **8** | **.320** | **1** | **0** | 14,701 | 0.14 s |
| IDR_SEL (trigger 56%) | 8 | .320 | 1 | 0 | 8,509 | 0.07 s |
| ORACLE (gold page) | 9 | .360 | 2 | 0 | 7,545 | 0.18 s |

Paired statistics (`paired_stats.json`): IDR 1 win / 0 losses, McNemar exact p=1.0,
company-cluster 95% CI [0.00, 0.12]; ORACLE 2/0, p=0.5, CI [0.00, 0.24]. Five clusters are
very few; the intervals are correspondingly wide.

By type (`fin_blind_summary.json`):

| type | n | S0 | IDR | ORACLE |
|---|---:|---:|---:|---:|
| current ratio | 5 | 4 | 5 | 5 |
| long-term debt | 5 | 1 | 1 | 2 |
| total debt | 5 | 0 | 0 | 0 |
| inventory turnover | 4 | 1 | 1 | 1 |
| advertising | 3 | 0 | 0 | 0 |
| DPO | 2 | 1 | 1 | 1 |
| ROA | 1 | 0 | 0 | 0 |

The single IDR rescue is PepsiCo's current ratio: the frozen `locate` cannot find
“Consolidated Balance Sheet” (singular, not in `TITLES`), so S0 has no page; IDR picks the
balance sheet page (77) and recovers 25,826/31,536 = 0.819. This is a page-locator rescue,
not an interpretation-disambiguation rescue. The oracle's second rescue is PepsiCo's
long-term debt on the same page; IDR picks a different page with a wrong “long-term debt”
line. Advertising (3/3) and total debt (5/5) remain wrong even with the gold page: the
frozen parser/synonyms cannot bind the note sentence or the short-term/current-debt labels.

Per-question traces with the selected page, the bound labels, the alternatives and the
values: `fin_blind_rows.jsonl`.

### 4.2 Cross-page tables: 112 unseen documents

Cohort: `T104/controlled_acquire_fresh.json` (T093_fresh 39 + T094_val 73), PubTables-v2
test PDFs not used by T083/T089/T090/T092. A further attempt to build a brand-new cohort
from the ~287 remaining PubTables PDFs admitted only 2 documents, because the T090
projection requires a verified target-row/table pair; the 112-document cohort is therefore
the largest available document-disjoint set. One page scanned per arm; every arm also
applies the same expansion region (`_expand`, delta 24) so the only difference is which page
is searched (except EXP, which searches none).

| arm | correct | accuracy | rescues | regressions | read rate | scanned words | time |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 observed views | 105 | .938 | — | — | 0 | 0 | — |
| EXP expansion only | 106 | .946 | 1 | 0 | 100% | 60,704 | 1.44 s |
| REL BM25 page | 106 | .946 | 1 | 0 | 100% | 50,921 | 1.19 s |
| ADJ adjacent page | 106 | .946 | 1 | 0 | 100% | 57,831 | 1.30 s |
| RND random page | 106 | .946 | 1 | 0 | 100% | 65,107 | 1.51 s |
| **IDR discrimination page** | **106** | **.946** | **1** | **0** | 100% | 60,704 | 1.42 s |
| **TRIG1 T092 certificate, one page** | **108** | **.964** | **3** | **0** | **6.25%** | **3,840** | **0.16 s** |
| ORACLE gold header page | 105 | .938 | 0 | 0 | 3.6% | 2,100 | 0.06 s |

Paired statistics: IDR 1 win / 0 losses, McNemar p=1.0, cluster 95% CI [0.00, 0.0268];
TRIG1 3/0, p=0.25, CI [0.00, 0.0625]. The T092 full triggered run is 108/112 at a larger
expand+search budget (`T104/controlled_acquire_fresh.json`).

The decisive comparison is that IDR equals relevance, adjacent and random **exactly** (all
106/112, same single rescue PMC11140013, which is an expansion rescue). Choosing the page
that contains the missing role labels adds nothing once the expansion is applied. The
selective certificate adds two more missing-header rescues while reading 16 times fewer
words (3,840 vs 60,704). The value is in **whether** to read, not **which** page.

## 5. Decision

**Negative for the stated hypothesis.** At equal one-page budget, interpretation-
discriminating page selection does not beat the strongest relevance retrieval, adjacent
reading, random reading or structured execution on either blind domain. It ties the deployed
financial compiler (8/25) and is only +1 over the relevance/adjacent/random arms (7/25); on
tables it is exactly equal to those arms (106/112). The point estimates are +1/25
(financial, p=1.0, CI includes 0) and +1/112 (tables, p=1.0, CI includes 0) over the
restricted baselines. The only larger signal (the T092 certificate, +3/112) comes from the
read/stop decision and a much smaller read rate, not from page selection.

The residual causes are:

1. **Definitional convention** (5 Costco debt + 2 Netflix advertising = 7/10 financial
   answered errors): the gold follows a benchmark definition that the filing does not state
   or that requires a different parser than the frozen line-item extractor.
2. **Parser / line-item / synonym coverage** (16/25 blind errors: 13 synonym or line-item
   misses plus 3 advertising note sentences; the 7 non-answered development residuals that
   have a template; the 1 Costco buyback one-unit extraction; and most of the 27
   no-template questions): the frozen parser cannot bind the right line, or the synonym list
   does not include the face label.
3. **Page locator/title variants** (2/25 blind errors; the only oracle rescues): the
   statement title is singular or otherwise absent from `TITLES`.
4. **Rounding/average conventions** (2/10 development answered errors): Amazon DPO, Adobe
   ROA.
5. **Table parser/extraction** (67/116 development table errors; the one-page table arms
   cannot recover them): wrong cell, empty parse, wrong value.

If a future method wants a gain here, it must change the parser or the template/synonym
library (e.g., a sentence-level definition extractor for advertising notes, a debt-note
reader that adds current maturities and lease liabilities, or a title-variant locator). Those
are exactly the changes the user asked to exclude from the causal claim. The honest
conclusion is that the gain is **not** from prioritising disambiguating original text under
the frozen stack.

## 6. Deviations

- The pre-registered gate required ≥3 evidential dev cases before a blind stage. The frozen
  oracle found **0/17** financial rescues and no table unread-page rescue, so the gate
  failed. We nevertheless ran the two blind tests as **pre-registered validation of the
  negative** (not as a search for a positive), without changing any parser, template,
  synonym or formula. This is a deviation from the gate, recorded here.
- The financial blind set uses LOW/PEP/PG/HD/KR. Target and Walmart were downloaded and used
  only for a harness smoke test before the blind questions were frozen, and were then
  excluded so the reported set remained unseen by the arms. The questions/gold were frozen
  before any T106 arm ran on the five reported companies.
- No model was called and no GPU was used. The deployed frozen compiler's 8/25 is reported
  separately from the restricted S0 7/25; its extra correct answer is LOW's advertising
  expense via the compiler's all-page structural fallback, which is not a one-page arm.
- The table blind cohort was used in T104's certificate evaluation; it is document-disjoint
  from T092's design but not from T104's evaluation. The arms in §4.2 are new and were not
  tuned on this cohort.

## 7. Reproducibility

| number | command | file |
|---|---|---|
| T105 E40/E42/E52/E58/E59 corrections | `python -m src.t106.e1_t105_reaudit` | `results/T106/t105_reaudit.json` |
| financial dev audit | `python -m src.t106.e2_dev_audit` | `results/T106/dev_audit_financial.jsonl`, `dev_audit_tables.json`, `dev_audit_summary.json` |
| frozen-stack oracle | `python -m src.t106.e3_frozen_oracle` | `results/T106/frozen_oracle.jsonl`, `frozen_oracle_summary.json` |
| blind financial arms | `python -m src.t106.e4_fin_blind` | `results/T106/fin_blind_rows.jsonl`, `fin_blind_summary.json` |
| blind table arms | `python -m src.t106.e5_table_blind` | `results/T106/table_blind_rows.jsonl`, `table_blind_summary.json` |
| paired statistics | `python -m src.t106.e7_paired_stats` | `results/T106/paired_stats.json` |

All runs use `/home/yzx/doct/artifacts/T061/env/bin/python` and `sys.path.insert(0, ".")`
from the repo root. Gold is in `blind_fin_questions.json`; the arithmetic was independently
recomputed from the printed statement lines (see the report table and the `gold_definition`
fields).

## 8. Limitations

- The relevance arm is BM25 over page text, not ColPali. The frozen financial stack is a
  text-layer parser; adding a vision retriever would change the modality and is outside the
  frozen comparison. The table relevance arm uses BM25 over the exact role labels that the
  binder consumes, which is the strongest text relevance signal available to it.
- The financial blind set has five companies / twenty-five questions and only five
  document clusters. The cluster intervals are wide; the negative is supported by the
  point estimates, the oracle ceiling and the development audit, not by a powered
  superiority test.
- The table cohort is document-disjoint from T092's design but was used in T104's
  certificate evaluation. A brand-new cohort could not be built at scale from the remaining
  PubTables PDFs (2 admitted documents).
- No model was called. A learned reader could, in principle, extract the note sentences or
  the face labels that the frozen parser misses; that is a parser/model change, and the
  user's question explicitly excludes it from the causal claim.

## 9. One-line answer

Reading the page that disambiguates competing interpretations does not beat relevance,
adjacent or random reading at the same budget under the frozen stack; the residual is
definitional/parser coverage, and the only reproducible gain is a selective certificate that
decides **when** to read, not **which** page.