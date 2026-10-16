# T006 Report — Evidence-sufficiency tracking pilot (user-directed, 2026-10-11)

> 2026-10-16 recount: on the same 604 pilot samples, count only `score == 1`:
> loop **349/604=57.78%**, R2 **314/604=51.99%**; NA improvement **11.89 pp**.
> Historical percentages below subtracted parse failures. This remains a deepseek-flash
> pilot with extra calls and consolidation, not a gpt-6-luna result or isolated ledger gain.
> See [current review](EXPERIMENT_REVIEW.md).

- Status: DONE (pilot on 604-sample subset)
- Commit of code used: a47ddfa (src/t006/run_sufficiency_pilot.py, src/t006/sufficiency_ledger_prompt.txt)
- GPUs used / wall time: GPU2 (vLLM Qwen3.5-9B, port 8020) / 2.4 h run + ~3 min judge

## SUMMARY

Pilot of idea 2 ("根据问题类型判断证据是否找齐"): an evidence-ledger controller classifies the
question (single_fact / count_all / argmax_compare / unanswerable_check), tracks confirmed
evidence vs unchecked candidates, adaptively adds up to 4 pages per round from the remaining
top-30 candidates (same 9-page budget as baseline R2, max 3 QA rounds), and consolidates a
final answer from confirmed evidence when the QA output is unparseable. On the 604-sample
pilot (all 244 GT-Not-answerable + all 360 answerable with >=2 evidence pages), the loop beats
R2 by **+5.8 pts overall (57.6 vs 51.8, deepseek-flash judge)**, driven by **+11.5 pts on
Not-answerable (63.9 vs 52.5)**; multi-evidence answerable only +1.9 (n.s.). Sign test:
all p=0.001, NA p=0.0003.

## RESULTS

| metric | T006 loop | R2 baseline | paired W/L | n |
|---|---|---|---|---|
| accuracy, subset all (deepseek-flash) | 57.62% | 51.82% | 75/39 (p=0.001) | 604 |
| accuracy, GT Not-answerable | 63.93% | 52.46% | 45/16 (p=0.0003) | 244 |
| accuracy, answerable multi-evidence | 53.33% | 51.39% | 30/23 (p=0.41) | 360 |
| pages used (mean, budget 9) | 7.12 | 9 (always) | - | 604 |
| QA calls (1/2/3) | 245/298/61 | 1 (always) | - | 604 |

Ledger question-type distribution (first round): single_fact 303, count_all 183,
unanswerable_check 67, argmax_compare 42. 245/604 samples stopped after round 1 with 5 pages
(all single_fact-style); count_all/argmax rounds expanded to the full 9.
Files: `research/results/T006/sufficiency_results.jsonl`, `sufficiency_eval_deepseekflash.jsonl`,
`compare_metrics.json` (scripts/t006_compare.py), smoke `smoke_pilot.jsonl`.

Reproduce:
```
# run
env -u http_proxy -u https_proxy -u all_proxy <envs/mpdoc>/bin/python src/t006/run_sufficiency_pilot.py
# judge (same for both arms)
... evaluation/evaluate_responses.py --results_file research/results/T006/sufficiency_results.json \
  --model deepseek-flash --base_url https://api.deepseek.com --api_key_file .deepseek_api_key \
  --max_tokens 4096 --add_notanswerable --n_jobs 256 ...
... scripts/t006_compare.py
```

## DEVIATIONS

- Pilot subsets only (244 NA + 360 multi-evidence); the remaining 487 single-evidence answerable
  questions were NOT run (they are where the loop should help least; left for a full run).
- Treatment uses up to 3 QA calls + up to 3 text-only ledger calls + 1 optional consolidation
  call vs baseline's 1 QA call — more compute at the SAME 9-page budget. Page-budget parity
  holds; call-budget parity does not.
- Round-1 QA reuses R2's document_summary (so round-1 context matches baseline); rounds 2-3
  keep that same summary (no retrieval refresh — the ledger replaces the query_update loop).
- Judge for BOTH arms = deepseek-flash (max_tokens 4096). R2's published 74.3% is GPT-4.1
  scale and NOT comparable to the numbers above.
- "Not answerable" is forced as final answer only when ledger says insufficient +
  question_type=unanswerable_check + QA unparseable; otherwise the QA protocol's own
  <not_answerable> tag decides.

## ANOMALIES

- Judge-side NA scoring is fuzzy: 59/244 NA samples were scored correct without an explicit
  "Not answerable" final answer (97/244 were explicit) — the flash judge accepts some
  "cannot determine"-style answers as matching the NA ground truth. Symmetric across arms
  (baseline benefits identically), but absolute NA accuracies on this judge should be
  read as "accepted-as-NA", not "declared NA".
- 1 sample ended response_type=original (consolidation also unparseable), 2 no_response, 0 errors.

## OWN ANALYSIS

The stopping mechanism does exactly what the idea predicted: type-conditional stopping
recovers +11.5 pts where stopping logic dominates (unanswerable detection), while
multi-evidence answerable questions — where the binding constraint is retrieval recall of the
candidate list, not stopping — barely move. The ledger's confirmed-evidence consolidation also
converts 199 garbage (truncated-thinking) QA outputs into clean answers, which is worth a
chunk of the NA/subset gain on this strict judge. Before scaling up: (1) ablate consolidation
alone (no ledger) to separate answer-hygiene from stopping gains; (2) run the remaining 487
single-fact answerable questions; (3) add object-inventory annotations for count_all to test
the coverage-conditioned stopping properly (current version relies on summaries of unchecked
candidates, which under-represents photo/table pages).

## QUESTIONS

- Compute-parity ablation (same #QA-calls for baseline) not run — is call-budget parity wanted
  before any writeup, or is page-budget parity the intended control?
