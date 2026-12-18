# T063 Report — Official InSight-doc agent and PEAR routing component

- Status: DONE — bounded 2+12 development reproduction and independent source/wire/cost/owner review complete.
- Generation code commit: `9fe50de8`; frozen-plan commit: `3e8eee44`.
- Plan SHA256: `1a11da8f0b2561bcf1423c054944773744b2b4deae451a113acbbfb0a97402f6` (1,822 frozen paths).
- GPU: physical GPU0, single BF16 model at a time. Four owned phases total 1,485.538 seconds; workflow 1,587.606 seconds. All owned GPU processes released.
- Protocol: [T063_open_source_reproduction.md](../protocols/T063_open_source_reproduction.md).

## SUMMARY

The official InSight-doc agent runs end to end locally. Under the same unmodified author zoom core, released InSight-doc-8B scores 6/12 versus its original Qwen3-VL-8B-Instruct backbone 4/12 on a fixed, historically exposed development cohort. The paired result is 3 wins, 1 loss, 8 ties, net +2 (+16.67 percentage points); the descriptive PDF-paired 95% bootstrap interval is [-16.67, +50.00] points. This is a small positive checkpoint signal, not stable generalization or a reproduction of the paper's benchmark table.

Formal model input/output tokens decrease from 569,765 to 446,768 (-21.59%), physical generations from 52 to 48, crops from 40 to 36, and exactly repeated source boxes from 19 to 0. Two base-model trajectories repeatedly crop and reach the assistant-turn cap with an unfinished tool call. The trained checkpoint finishes those cases but still scores zero on both; these cases do not explain the accuracy gain.

All 28 outputs/labels and 118 physical generations are settled, with 26 standing-judge requests and two explicit execution-failure zeros. No unknowns or retries remain. Every received backend-expanded prompt matches the original author processor IDs exactly. The original 9B baseline and standing evaluation code are unchanged.

PEAR is a separate official CPU component reproduction: 14,400 score/relabeling pairs pass, but its full public QA entrypoint lacks `data.tasks`. A finite-candidate equivariance counterexample remains. No PEAR QA performance is reported.

## RESULTS

All model correctness below comes from unchanged standing `evaluation/evaluate_responses.py`, gpt-6-luna, add_notanswerable, 512 tokens, temperature zero. Known execution failures are distinguishable zero overlays.

| Formal metric (12 different PDFs per arm) | Original Qwen3-VL-8B | InSight-doc-8B | Source |
|---|---:|---:|---|
| Correct / selected | 4/12 (33.33%) | 6/12 (50.00%) | `results/T063/summary.json`, `judgments.jsonl` |
| Known execution failures | 2 | 0 | `results.jsonl`, author output references |
| Unknown generations / labels | 0 / 0 | 0 / 0 | `summary.json` |
| Physical model generations | 52 | 48 | `generation_requests.jsonl` |
| Actual input tokens | 561,594 | 441,782 | native response token IDs and end.usage |
| Actual output tokens | 8,171 | 4,986 | native response token IDs and end.usage |
| Input + output tokens | 569,765 | 446,768 | `summary.json` |
| Executed crops | 40 | 36 | original author turn traces |
| Exact repeat source boxes | 19 | 0 | original page ID + identical original-coordinate bbox |
| Cases with crops | 11/12 | 12/12 | original author turn traces |
| Initial context shrinks | 0 | 0 | original author fit metadata |

These are descriptive costs for this small cohort. Re-reading the same page can reveal a new region or resolution; neither a repeated-page count nor geometric box overlap proves absence of information gain. Exact repeats here are a narrow structural metric, distinct from the paper's IoU-based redundancy metric. Token counts include repeated context and are not unique-token counts; submitted collapsed placeholder counts are retained separately.

Smoke is separate: each checkpoint scores 1/2, both paired outcomes tie. All four interface records pass, with 14 successful crops and correct full-page provenance. Smoke uses 18 generations; formal uses 100. In total: 118/118 native requests received, 1,154,688 input tokens + 15,699 output tokens = 1,170,387 tokens; 514.803 seconds summed native-request time. The 26/26 standing requests use 5,771 input and 908 output tokens. All 28 labels are present (26 actual standing labels + 2 predefined execution zeros), no pending or failed physical request, no automatic resends.

The four owned phases all exit 0 and release their processes: base smoke 258.517 s, trained smoke 160.323 s, base formal 569.909 s, trained formal 496.790 s. Owner time includes input verification/model load/warmup and differs from inference time. Weight acquisition separately took 2,193.290 s for 18 files / 17,550,303,122 bytes; data preparation (including full-page rendering, identity checks and writes) took 67.814 s. CPU audit, download, workflow and native-request times are not added as disjoint costs.

### Paired source review

Standing wins are `mmlb-0458`, `mmlb-1035`, `mmlb-0638`; the loss is `mmlb-0606`. Two wins are abstention outcomes; one is a numerical financial reading. Original-page review qualifies them as follows:

| Case | Standing base → trained | Original-page/trajectory observation |
|---|---|---|
| 0458 | 0 → 1 | Physical PDF pages 5/6 label the 79.9/63.2 results GPT-4, not GPT-4o. The trained output preserves model identity and abstains. |
| 1035 | 0 → 1 | Physical page 40 contains 2015 Technology and development = 650,788, in thousands. The trained model crops the table then recursively narrows to the row; the base makes seven page-bottom strip crops and asserts 834,962,000. Its text claims external research, although this run's only tool is zoom. |
| 0638 | 0 → 1 | Physical page 5 is printed 6985 and includes Figure 2 templates and Figure 3 QA diagrams. Base crops physical page 4 and asserts two examples. Trained inspects pages 5/18/20 and abstains. This matches the standing NA label; the question's bottom/complete-example referent remains ambiguous, so this is not certified evidence-sufficiency or count recovery. |
| 0606 | 1 → 0 | Physical pages 42/43 show the logos and contacts: only IHL has a phone number; other company contacts are emails. Trained misidentifies the excluded companies, repeats IHL across its own excluded/other sets, and supplies just one phone number; its output finishes normally. This is a scope/relationship error. |

The loss is an unsupported phone-number answer where the base abstains. Detailed source qualifications are in `results/T063/paired_discordance_review.md/json`; none of these readings changes standing labels. The +2 net score must not be described as three demonstrated visual-binding repairs.

### CPU/source reproduction

All 494 physical pages of the fixed 2 smoke + 12 formal PDFs are rendered at 200 DPI with no dropped pages, no extra page selection, 0 render errors and 14 retained native PDF warnings. Both checkpoints produce identical initial token IDs on all 14 cases (4,105–19,268 tokens), all at initial rescale .25 with zero shrink. All 494 pages' processed pixel_values/image_grid_thw match exactly between processors, plus three synthetic shape checks. Both full vocabularies and chat templates match. All 750 trained checkpoint tensors are BF16, 8,767,123,696 parameters.

The official core/crop CPU audit has 14 passing checks; runtime preflight 51; durable native journal 16; owned-session release 12; synthetic offline analysis 8. These checks are not QA accuracy. PEAR's 14,400 relabeling checks have maximum absolute error 1.1102230246251565e-16; its finite candidate construction is not unconditionally exactly equivariant (the fixed identity candidate gives a counterexample). The canonical PEAR CLI fails before inference due to missing public `data.tasks`/loading modules. Other public implementation findings and license limits are in `open_source_audit.json`.

## REPRODUCTION AND ARTIFACTS

From `/home/yzx/doct/mpdoc-lab`, use the following environment for the commands below:

```bash
export PYTHONPATH=/home/yzx/doct/artifacts/T063/deps:/home/yzx/doct/artifacts/T057/extractor_deps:/home/yzx/doct/mpdoc-lab
export CUDA_VISIBLE_DEVICES=
```

Offline recomputation of every score, paired bootstrap interval and cost in the table:

```bash
/home/yzx/doct/artifacts/T057/venv/bin/python -m src.t063.analyze
```

This reads `plan.json`, `results.jsonl`, `judgments.jsonl`, `generation_requests.jsonl`, `judge_requests.jsonl`, original author artifacts, and phase receipts; writes `summary.json`, `paired.csv`, `decision.json`. The existing generation workflow does not resend finished or interrupted case attempts. The exact executed GPU command was `bash scripts/t063_launch.sh --execute`, inside `tmux:t063_repro`; frozen engine configuration and all four phase commands are in the plan/phase starts. No repeat generation is needed to recompute the report.

CPU audits can be recomputed with the same Python and paths `research/results/T063/{author_core_cpu_audit,runtime_preflight_audit,journal_cpu_audit,owner_cpu_audit,analyze_cpu_audit,open_source_audit}.py`. These historical audit commands write their own receipt names: use a separate checkout/copy to reproduce them without overwriting frozen receipts. The actual generation/judge wire, lossless PNG inputs, model shards and original author output dataclasses stay under `/home/yzx/doct/artifacts/T063`; their paths, lengths and SHA256 are in the committed per-request records. Private ground truth and model weights are not committed.

## INDEPENDENT CLOSEOUT

`final_audit_preparation.json` verifies preparation/frozen source identity. `final_audit_execution.py/json` passes 13 checks: 118 received native requests, exact original/expanded tokens and sampling, 1,054 unique lossless PNG identities/pixels, 494 unique initial pages and 90 crop reconstructions including five recursive crops, 26 original standing payload/HTTP response replays, two failure overlays, 28 settled labels, independent paired statistics and all four owner/session exits. The eight large weight payload hashes were fully checked by acquisition/freeze/runtime; the independent auditor avoids rereading them during inference and separately checks their headers, sizes and manifests. The unchanged 9B baseline and evaluator SHA pass.

`report_consistency_review.json` independently recomputes metrics in 28 checks. Its single wording correction (preparation time, not rendering-only time) is applied. Original-source diagnosis is in `execution_failure_review.md/json` and `paired_discordance_review.md/json`.

The final raw auditor corrects two of its own reconstruction assumptions, preserved in `final_audit_execution.json`: author image-patch inference and qwen_vl_utils together round model-facing images on a 64-pixel grid, and independent bootstrap arithmetic needs floating-point tolerance at 1e-14. Original frozen code/data, scores and model requests are unchanged. These are audit corrections, not unrecorded experiment retries.

## DEVIATIONS

Author code is pinned at `25c630fc1f73eca54fec0b25d0c95b48edbfd822`, verl at `f8b775807f16341c1e970050624bf6b025c90cd1`, author HF checkpoint at `8821a721652050a1e85116939fea6f3a6215a0ea`. Original tracked author sources are unchanged. Ray scheduling is replaced by one native local vLLM pool; original prompts, Hermes parser, tool schemas, image preparation, repeated-crop source mapping, context clamp, placeholder collapse and cumulative budget remain. Native expanded IDs are checked against author IDs after every received request.

Single-GPU BF16 context is 131072 versus release default 262144, one replica/sequence rather than four/64, batch tokens 4096, memory .85, multimodal processor cache off, synthetic maximum-image profiling skipped. Actual data require no context shrinking. Sampling is released temperature .7/top_p .8/top_k 20/presence penalty 1.5/repetition 1, with common explicit seed 63019. Runtime versions (Python3.10.21, torch2.13, vLLM0.30, transformers5.17) differ from the tested author environment (Python3.12, torch2.9.1, vLLM0.14rc2, transformers4.57.6); full installed versions are frozen in `runtime_environment.json`.

The judge and final-message validity overlay are this repository's standing contract, not the paper's evaluator. The last assistant message is passed verbatim; full decoded author trajectories remain available. Nonempty outputs with no critical failure/truncation/remaining tool-call markup count as successful execution. This conservatively marks a capped tool-call response as failed, even if its earlier trajectory contains useful content. These changes prevent direct comparison with the published table. This new 8B checkpoint comparison does not replace historical Qwen3.5-9B results or identify the separate benefit of zoom versus no zoom.

## ANOMALIES

- Base `mmlb-0688` and `mmlb-0022` reach the original max-assistant-turn limit: 11 generations and 10 successful crops each. The final message is still a closed tool-call instruction, so the predefined wrapper labels execution failed. Both response_truncated and critical_failure are false; they do not exhaust the 16384 cumulative response budget and have no transport failure. All actual work is included in costs. Trained outputs finish but both remain standing-incorrect. See the independent execution-failure review.
- Preferred proxy7890 fails TLS and direct HF times out; mirror and alternate working proxy7897 acquisition routes, including mirror503 small-file attempts, are retained in events/logs. The official HF metadata independently matches the mirror's 18 file identities. All 13 git blobs and 5 LFS objects verify.
- Author config declares float32 while all checkpoint tensors are BF16; both arms explicitly use BF16. Processor serialized defaults differ in two keys but actual cohort tensors match. The first identity validator falsely rejects tuple/list JSON representation; its failed receipt/log/source and correction are preserved. Only canonical full-dictionary comparison is corrected before freeze; no model input/policy is changed.
- PDF native warnings, JIT warmup latency and all generation/judge usage remain recorded. No silent retry, model-case replacement, training, or full-1091 expansion occurred.

## OWN ANALYSIS

This establishes an executable official document-agent baseline with genuine visual actions. The trained checkpoint shows a small positive accuracy/cost signal and avoids the observed repeated-box loops. Much of the paired behavior concerns abstention and entity/scope matching; one win is a numerical financial reading. This is not evidence that the proposed complementary multi-agent exploration or an equivariance penalty works.

The appropriate next hypothesis is task/evidence-conditioned division: actions should differ because evidence gaps differ, while arbitrary agent renaming should transform assignments consistently. The PEAR check shows why a label-compatible score alone does not certify the finite router. Preserve true page identities and order semantics when defining a transformation. Use this official agent as a strong control and inspect new evidence relations per action; do not infer information gain from crop diversity alone. No new scheduler is implemented or evaluated in T063, and no expansion is automatic.

Primary sources: [InSight-doc paper](https://arxiv.org/html/2608.10628), [official source](https://github.com/m-Just/InSight-doc), [weights](https://huggingface.co/InSight-doc/InSight-doc-8B), [PEAR paper](https://arxiv.org/html/2606.20621v2), [official PEAR source](https://github.com/EVIEHub/PEAR). TierMem/ASEN/CGDP/MARDoc/GRAM/Theory of Scene findings are bounded public-source checks; unlocated code is not proof of absence. The exposed 12-PDF sample, unknown author-training overlap, single stochastic seed and wide interval limit generalization claims.

## QUESTIONS

None requiring user input. Independent source/wire/cost/owner review passed; no new inference is needed.
