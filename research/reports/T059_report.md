# T059 Report — DocLens 来源回查受控小试

- Status: DONE
- Code used: frozen plan `be4e551aa096a8c4258303904910762d92736e532ff50d6c75bbac313cf026b0`; controller `8fc1190bedda4bea81b7f43cca9aeac8f42ce256b2c8dcbf6dc041aed1fe57b1`; generation implementation committed at `1352847c`, controller/release at `7de7c607`; audit at `3f69e7a4`.
- GPU / wall time: GPU 1, owned service; controller 2794.924 s including startup, generation, release, judging and analysis. GPU released after generation.

## SUMMARY

26 previously exposed development PDFs (2 interface, 24 formal), with eight fixed historical DocLens candidates per sample. The historic text adjudicator A scored 18/24; B, which directly re-read all originally sampled full pages, scored 19/24; C, ordinary one-page re-reading, scored 16/24; D, disagreement-targeted one-page verification, scored 15/24. D versus C was 3 wins and 4 losses, net −1, not the preregistered net ≥2 with D ≥ A and B. Stop this implementation's expansion/training; this does not rule out all source-grounded adjudication.

130 generation calls and 12 new judge calls settled. Interface gate passed with 5/6 valid terminal outputs. Independent replay and provenance audit PASS, including actual images, the standing judge outputs, inherited labels and release of owned processes. The sample is not independent and does not establish SOTA.

## RESULTS

| Metric | Value | n | Source file | Command |
|---|---:|---:|---|---|
| A historical DocLens | 18 (75.0%) | 24 | `research/results/T059/summary.json` | `python -m src.t059.analyze` |
| B direct full-page re-read | 19 (79.2%) | 24 | same | same |
| C ordinary one-page re-read | 16 (66.7%) | 24 | same | same |
| D dispute-targeted one-page re-read | 15 (62.5%) | 24 | same | same |
| D−C | 3 wins / 4 losses, −1 (−4.17 pp) | 24 | `research/results/T059/paired.json` | same |
| D−C PDF-paired bootstrap 95% interval | [−25.00, +16.67] pp | 24 | `research/results/T059/summary.json` | same |
| Known formal terminal failures B/C/D | 1 / 3 / 5 | 24 per arm | `research/results/T059/results.jsonl` | see extraction and finish fields |
| New generation / judge HTTP calls, including interface | 130 / 12 | 26 × 3 outputs | `research/results/T059/generation_requests.jsonl`, `judge_requests.jsonl` | `scripts/t059_closeout_audit.py` |
| Independent replay and provenance audit | PASS | 26 | `research/results/T059/completed_cpu_audit.json` | `/home/yzx/doct/artifacts/T057/venv/bin/python scripts/t059_closeout_audit.py --out /tmp/t059_closeout_audit.json` |

All 78 new judgments settled: 12 from standing evaluator calls, 56 exact-identity same-answer cache hits and 10 known execution-failure zeros, including interface. There are no unresolved judgments. Interface cases are excluded from the 24-question metrics. D−C's formal wins are 0401, 0994, 0665; losses are 0527, 0548, 0093, 0208; 17 scores tie. Pairwise intervals are PDF-unit paired bootstrap, 20,000 draws, seed 20261111; the small, exposed development cohort precludes a general effectiveness or SOTA claim.

Formal added generation costs, **excluding the shared historical candidate production**, are B: 24 requests, 182 transmitted full-page images, 329,847 total tokens, 534.27 HTTP seconds; C: 48 requests, 24 images, 212,928 tokens, 697.79 HTTP seconds; D: 48 requests, 24 images, 217,159 tokens, 803.82 HTTP seconds. Image pixel areas are B 155,237,786, C and D each 20,057,753. C/D match call count and image count, but not necessarily selected page, tokens or latency. B reads more pages and makes fewer calls, so its comparison is not equal visual budget. Historical navigation plus sampling cost on these formal cases is 55 requests and 1,721,114 tokens, shared prerequisites to each new arm; old A's full historical DocLens run was 79 requests and 1,821,469 tokens. These are logged sums, not exclusive GPU time; historical image pixel area is unknown, not zero.

## DEVIATIONS

The initial `nohup` controller dispatch exited before controller state, service ownership or any model/judge request existed. A durable tmux launch was then used; it did not alter the frozen plan, code, cohort or seeds. The failed dispatch must not be counted as a model execution or omitted from operational history.

No scientific protocol change after freeze. Interface 5/6 valid met the predeclared threshold of 5; 10/10 calls received, and one selection used the predefined deterministic first-page fallback. The interface 0431 B terminal exceeded 4096 tokens and was truncated. An independent audit verified the interface receipt as well as all formal wires.

For the historical A comparison, the original adjudicator limit was 16384 tokens, while B/C/D final calls used 4096 (C/D planning calls 1024). A's actual outputs in these 24 formal cases were at most 2430 tokens, but the configured limit still differs; historical A also differs in visual input and prompt. B/C/D removed the historical contradictory statement that the adjudicator lacked document access. C/D differ in both planning/check prompts and sometimes selected page, so D−C estimates the complete strategies, not an isolated causal effect of page selection.

## ANOMALIES

Formal B: 0994 length truncation. C: 0381, 0994, 0495 length truncation; 3/24 selections fell back to the first original page. D: 0527, 0381, 0548, 0304 length truncation; 0208 returned JSON with an array answer but did not satisfy the predeclared terminal-field parser, so it was a known execution failure despite `finish_reason=stop`. D had no selection fallback. Every failed final is retained as zero under the standing protocol; no fabricated or manually repaired answer was substituted.

The benchmark source/reference conflict for 0381 remains: the existing reference says 6, while the original PDF contains Quiz #7. All four arms receive their standing scores without regrading. The formal cohort includes 0898, whose supplied file was previously identified as an NYU guide under the `mi_phone.pdf` identity. All four arms answered Not answerable and receive zero under the unchanged standing score; do not treat this as a clean test of device-document reasoning.

## OWN ANALYSIS

D−C does not meet the predefined investment rule; do not scale or train this exact recipe. One-page image access alone did not protect final output reliability. The format failure on 0208 shows that an output contract/typed answer parser can lose a semantically present answer; truncation and source selection are different failure mechanisms and require separate future controls. Fixing the parser or raising the cap after seeing results would be a new experiment, not a revised T059 score. The full-page B point estimate is 1/24 above historical A, but different visual budget, configured output cap and wide uncertainty prevent claiming a reliable gain or a new SOTA.

Detailed review of all seven D/C score discordances and three equal-score answer differences is in `research/results/T059/source_case_review.md`: 0401 ordinary planning fell back to page 3 while D used page 4 containing the three steps; 0093 C saw a page containing Bluetooth while D saw a page that listed Vision but not Bluetooth; 0994 D received a correct standing score while its single selected image could not itself verify the full scholarship section; 0208 both arms misread an aggregate percentage in their reasoning despite outputting the same categories. These single-review observations describe what the model was actually shown and cannot replace the standing score or establish sole causality. All 20 reviewed C/D final image bytes match the historical sampled pages; the independent audit checked all sample wires. Full compressed request/response wires remain in `/home/yzx/doct/artifacts/T059/wire`, with paths and checksums recorded in the journals; the repository records do not embed those external image-bearing artifacts.

## QUESTIONS

None. A future independently frozen study may separately test output-contract reliability and candidate-grounded source access against a matched control, with a fresh held-out cohort and retained prior costs. No such additional run is claimed here.
