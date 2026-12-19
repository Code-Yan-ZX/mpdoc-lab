# T104 paper claims and evidence map

2026-12-19. Each claim points to a committed result file and the command that produced it.
This is a research record, not a polished manuscript.

## Claim 1 — Recoverability criterion

**Claim.** In a partially observable long document, missing evidence is recoverable exactly
when the observed evidence exposes a *verifiable obligation*: a typed artifact (statement
line item, table cell/column, header role, set scope) whose presence can be checked and
whose satisfier can be located structurally. Semantic relevance alone does not supply such
an obligation.

Evidence:
- Natural general QA, where missingness is only semantic: no tested device beats retrieval
  order (query planning cov@5 53.7/57.6 vs raw 55.0; contact sheet recall@5 0.36 vs ColPali
  0.72; deletion probe 12/24 = next-3 baseline; deletion-trained model hit@3 19.1% vs
  next-3 43.6%). `T104_report.md` §§ Phase 1, deletion probe, deletion model.
- Verifiable obligations: controlled table certificate 552/564 (+16/0); financial compiler
  24/25 (96%); PubTables top-2 19/23 (82.6%). Same report.

## Claim 2 — The obligation schema, not perception or retrieval, is the lever

**Claim.** Given the same reader and the same evidence pages, supplying the obligation
schema (which operands, which pages, what computation) is what turns failure into success.

Evidence (`fin_vlm_extract.py`, `fin_oracle.py`):
| condition | correct / n |
|---|---:|
| VLM, gold evidence pages | 2/21 |
| VLM, same pages + exact operand labels + computation | 20/21 |
| fully automatic obligation compiler | 20/21 dev + 4/4 held-out |

Free-form LLM compilation without closed-vocabulary grounding reaches 8/21, confirming that
the *constrained* schema is the operative ingredient.

## Claim 3 — Triggered acquisition dominates untriggered acquisition

**Claim.** Applying the same repair/expansion operator without an unmet-obligation trigger is
non-monotonic; the certificate is what makes acquisition safe and cheap.

Evidence (`controlled_acquire.py`, `controlled_acquire_fresh.py`):
| arm | train 452 | fresh 112 | wins/losses | added words |
|---|---:|---:|---:|---:|
| never | 431 | 105 | — | 0 |
| certificate-triggered | 444 | 108 | 16 / 0 | 1,350 |
| always acquire | 431 | 106 | 16 / 15 | 25,330 |

## Claim 4 — Cross-task advantage on independent natural tasks

**Claim.** The framework yields stable, large advantages on two independent natural tasks
(MMLongBench financial statements; PubTables-QA cross-page tables), not only on the
controlled testbed.

Evidence:
- Financial: 24/25 (96%) vs VLM top-2/top-6 6.7%/13.3%, gold-page VLM 9.5%, and on the
  four pre-registered held-out questions 4/4 vs paired VLM 0/4
  (`fin_auto_dev_gpt6luna.jsonl`, `fin_template_holdout_gpt6luna.jsonl`, `fin_base*_gpt6luna.jsonl`).
- PubTables-QA: order-statistic family 23/30 (76.7%) on the full 362-document set (top-2
  is a subset; unique union), paired VLM on gold pages 1/28 (3.6%)
  (`pubtables_top2_full.json`, `pubtables_extremes.json`, `pubtables_vlm_paired.jsonl`).
- PubTables-QA operation-family hierarchy (full 362 documents):
  | operation | accuracy | n | mechanism |
  |---|---:|---:|---|
  | column order statistics (max/second, max/min, ratios) | 76.7% | 30 unique | column grounding reliable, robust to parser noise; paired VLM 3.6% |
  | row-cell difference/ratio (closed-vocabulary row IDs) | 15.2% (POTATR) / 32.6% (gold exact) / 34.8% (gold + orientation) / 26.1% (gold fuzzy) | 46 | paired VLM 2/36 (5.6%); parser and operation/role model both limit; annotations mix row/column roles; only ~50 annotation-row-cell questions and ~20 answer-matching grid operations (data-limited) |
  | exact column sum, no closure | 20% | 20 | paired VLM 0/18; missing rows / wrong columns |
  | filtered aggregate | 2.5% | 80 (1/40 with condition schema) | structural row/column extraction, not condition parsing |
  | exact column sum, closed | 100% precision | 4 answered / 40 | identity + improved LLM scope + per-column agreement; 10% coverage; filtered/grouped aggregates abstained |
  This hierarchy is itself a mechanism result: column-level obligations are tractable now;
  row grounding and grid closure are the frontier.

## Claim 5 — Closure is sound but coverage-limited

**Claim.** For operations that require a complete evidence set (column sums), a closure
check over column identity, row scope and per-column token/grid agreement eliminates wrong
answers at the cost of coverage.

Evidence (`pubtables_sum_verify.py`, `pubtables_sum_colcheck.py`):
| sum policy | answered | correct | precision | coverage |
|---|---:|---:|---:|---:|
| no closure | 20 | 4 | 20% | 100% |
| identity + scope + agreement | 4 | 4 | **100%** | 20% |

The four near-miss sums (within 1% of gold) are abstained. This mirrors the controlled
certificate's precision/coverage trade-off.

## Claim 6 — Boundary and falsifications

- Typed closure on natural general QA did not replicate: enumerate typed 1.00 (dev) → 0.41
  (confirm); holistic sufficiency is the more stable signal (lookup 0.77, precision 0.85).
- Reading more relevance-ranked pages hurts: k=2 30% > k=3/6 25% (lookup 44% vs 37.5%).
- Full-text QA (14k tokens) 27.5%; map-reduce 31.2% vs joint top-2 44%; hybrid 25%.
- A deletion-trained 3B localiser failed (hit@3 19.1%, near random 17.0%).
These are reported as boundaries, not hidden.

## Threats to validity

- Template/operation libraries are hand-designed (25 financial templates, 5 table
  operations); the compiler is automatic in selection/grounding but the library is not
  learned.
- PubTables-QA pilots use gold evidence pages (acquisition is isolated); the financial
  compiler locates statement pages by title, not gold pages.
- Natural samples are still modest (25 financial; 23 top-2; 20 sums); the full benchmark
  offers 2,086 questions and 362 documents, now downloaded, for scaling.
- Numeric answers are scored deterministically; the standing judge is a secondary check and
  is noisy on exact values.

## Next experiments

1. Scale order statistics to all matching questions in the 2,086-question set and report
   confidence intervals by document cluster.
2. Add cell lookup by row+column (two-cell difference/ratio) with row-label grounding.
3. Add filtered aggregate (filter column/value + target column) with closure.
4. Strengthen grid completeness: per-column bbox token counts, missing-row detection, and
   re-acquisition (higher-resolution re-parse) when closure fails.
5. Learn the operation/template selector and grounder with execution feedback; the current
   LLM compiler needs no training but a learned compiler is the path to generality.
6. Paper: write the claim-evidence chain (this file), with the controlled certificate,
   financial compiler, PubTables order statistics, and the operation-family boundary.