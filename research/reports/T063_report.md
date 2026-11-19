# T063 Report — Official InSight-doc agent and PEAR routing component

- Status: RUNNING — checkpoint acquisition and CPU identity checks; no GPU inference yet.
- Protocol: [T063_open_source_reproduction.md](../protocols/T063_open_source_reproduction.md)
- Preparation implementation commit: `0a0b9b80`; final pre-inference code commit and plan hash will be recorded in `results/T063/plan.json`.
- GPUs used / wall time: no GPU launched at this draft stage.

## SUMMARY

The user's authorized next step is to reproduce available author implementations before adding a new exploration policy. InSight-doc supplies an executable standalone zoom agent, full source and a public trained 8B checkpoint. T063 compares that checkpoint against its original Qwen3-VL-8B-Instruct backbone under the same author core. All 494 physical pages of 2 smoke and 12 formal development PDFs have been rendered at 200 DPI, with no selected-case replacements. This is a small checkpoint comparison under local resource and evaluator differences, not the paper's full benchmark reproduction or a new equivariance result.

PEAR is a separate CPU component reproduction: its official scoring/router code executes, but the official QA entrypoint fails because `data.tasks` and data-loading modules are absent from the public checkout. Its routing-score relabeling check passes; a finite-candidate sampler counterexample remains. No PEAR QA accuracy is reported.

## RESULTS

Natural QA results are pending. CPU checks are interface and provenance checks; they provide no model-correctness evidence.

| Executed CPU item | Result | Source | Recompute |
|---|---|---|---|
| Selected complete physical PDF pages | 494/494; 0 render errors | `results/T063/selection.json` | `python -m src.t063.prepare prepare --dpi 200` (immutable replay verifies existing assets) |
| Official crop/context helper contracts | 14 checks pass | `results/T063/author_core_cpu_audit.json` | `python research/results/T063/author_core_cpu_audit.py` |
| Public source/runtime preflight | 51 checks pass | `results/T063/runtime_preflight_audit.json` | `python research/results/T063/runtime_preflight_audit.py` |
| Durable generation and input-contract checks | 16 checks pass | `results/T063/journal_cpu_audit.json` | `python research/results/T063/journal_cpu_audit.py` |
| Owned process-session release | 12 checks pass | `results/T063/owner_cpu_audit.json` | `python research/results/T063/owner_cpu_audit.py` |
| Offline analysis synthetic cases | 8 checks pass | `results/T063/analyze_cpu_audit.json` | `python research/results/T063/analyze_cpu_audit.py` |
| PEAR routing-score relabelings | 14,400 pairs pass, maximum absolute error 1.1102230246251565e-16 | `results/T063/open_source_audit.json` | `python research/results/T063/open_source_audit.py` |

## DEVIATIONS

The checkpoint comparison uses original author source at `25c630fc1f73eca54fec0b25d0c95b48edbfd822`, pinned verl code at `f8b775807f16341c1e970050624bf6b025c90cd1`, and the author's trained HF revision `8821a721652050a1e85116939fea6f3a6215a0ea`. Ray scheduling is replaced by one local native vLLM pool while preserving original tokens, tool policy, parser, crop implementation and cumulative budget. The author's placeholder collapse and context clamp are reused; actual backend-expanded input IDs must match the original processor IDs.

One 48 GiB GPU uses BF16 and 131072 context rather than the released 262144 default, one replica/sequence instead of four replicas/64 sequences, 4096 batched tokens, .85 GPU fraction, processor cache disabled and synthetic maximum-image profiling skipped. Sampling is the released .7/.8/20/presence-1.5/repetition-1 policy with explicit seed 63019. The existing Python3.10.21/torch2.13/vLLM0.30/transformers5.17 environment differs from the author's tested Python3.12/torch2.9.1/vLLM0.14rc2/transformers4.57.6. Exact installed versions are frozen separately.

Standing evaluation remains unchanged `evaluation/evaluate_responses.py`, `gpt-6-luna`, `add_notanswerable`, 512 tokens and temperature zero, rather than the author's judge. Input is the last assistant message verbatim. The predefined execution-failure overlay excludes empty, critically failed, truncated or unfinished tool-call outputs; those zeros are distinguishable from actual standing correctness labels. Full author decoded trajectories are retained. These differences preclude direct comparison to published benchmark numbers.

## ANOMALIES

Acquisition: the preferred 7890 proxy failed TLS and direct HF access timed out; mirror and successful alternate proxy routes, including small-file mirror 503 responses, are recorded rather than hidden. The author's config declares float32 while checkpoint tensor headers declare BF16; engine dtype is explicitly BF16 for both arms. Processor/tokenizer serialization differences are being checked against actual model inputs before freeze. All 14 native PDF rendering warnings remain in the preparation receipt, with 0 render errors.

## OWN ANALYSIS

The next scientific question is whether local evidence changes the next action, and whether extra calls acquire useful evidence. A successful author-agent reproduction supplies real crop/action trajectories for that analysis. It does not establish that multiple agents, complementary assignment, symmetry breaking or equivariance improve results.

The PEAR component check identifies an implementation boundary relevant to this direction: a relabeling-compatible scoring function alone does not certify an exactly equivariant finite candidate generator. A later document scheduler should define the permissible relabeling explicitly, preserve true page identity and order semantics, and test how actions transform. Task/evidence-conditioned division can coexist with invariance to arbitrary agent names; arbitrary ID-based role privileges need separate scrutiny. No new scheduler is trained or evaluated here.

Primary sources: [InSight-doc paper](https://arxiv.org/html/2608.10628), [official code](https://github.com/m-Just/InSight-doc), [released weights](https://huggingface.co/InSight-doc/InSight-doc-8B), [PEAR paper](https://arxiv.org/html/2606.20621v2), [official PEAR code](https://github.com/EVIEHub/PEAR). TierMem, ASEN, CGDP, MARDoc, GRAM and Theory of Scene implementation findings are bounded public-source checks in `results/T063/open_source_audit.json`; an unlocated implementation is not proof that none exists.

## QUESTIONS

None requiring user input. GPU execution follows verified acquisition and the frozen interface gate; no automatic full-benchmark expansion.
