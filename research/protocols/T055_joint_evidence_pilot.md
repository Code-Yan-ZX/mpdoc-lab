# T055 — reader-supervised cross-page gain pilot

User authorization (2026-11-08): “去实验室尝试一下”. This implements the proposed
cross-page joint-gain scorer, with the original Qwen3.5-9B BF16 reader and unchanged
standing gpt-6-luna evaluator. No historical experiment or evaluation code changes.

## Fixed population and scope

Select one multi-page-labelled question per physical PDF from T053, by the
SHA256 order of [20261108, sample_id], never by previous correctness, answers,
evidence-page values, or retrieval success. Retain the first 66 different PDFs
having at least three pages: 2 interface, 40 train, 24 heldout. The heldout PDFs
are disjoint from this pilot's training PDFs, but all MMLongBench questions were
historically exposed: this is a development pilot, not independent confirmation.
Multi-page annotations are only a population stratum; they never choose pages
or enter features/model inputs. No overall or natural-NA performance claim.

Take the top three pages of the frozen T053 MaxSim ranking, without oracle
substitution. Read each of the 3 singletons, 3 pairs, and full triple: 7 actual
requests/question, 462 total including interface. Same question, seed,
150dpi full PNG, physical ascending page order and available legacy PDF text
for every subset. A new shared terminal-only prompt replaces the old navigation
prompt for every arm; this is a reader-interface correction, not an innovation.
All completions use max_tokens=4096, temperature=.1, top_p=.001,
repetition_penalty=1.05, thinking=false, n=1; no retries for generation.
These scores are not directly comparable with historical 16k-output T053.

## Frozen features and selectors

Use existing query/page multi-vectors and official ViSAR similarity matrices on
CPU; no new encoder, other generative backbone, or answer/evidence labels enter
features. Store per-query-token MaxSim scores for the three pages. Singleton
features: token-score mean, std, minimum, median, p90 and physical-page fraction.
Symmetric pair features: elementwise min/max of singleton features, query-token
union-coverage mean, incremental coverage over the better singleton, score
disagreement, balanced ownership, and official symmetric page similarity.

All learned regressions use train-only standardization, intercept unpenalized,
ridge lambda=1, closed-form solution; clip predictions to [0,1] only for utility
models, and to [-1,1] for gain. No hyperparameter search or test-feedback tuning.

Compare five selectors, all choosing exactly two pages from the same three:

* R: original MaxSim top2.
* C: maximize query-token union coverage (ordinary set-coverage control).
* I: maximize the sum of independently learned singleton utilities.
* U: predict pair correctness directly, using exactly the same pair features,
  pair labels and regression family as J's gain head (strong supervision control).
* J: max(predicted singleton utilities) + predicted counterfactual gain,
  where gain = y(pair) - max(y(singleton A), y(singleton B)).

Tie-break by lexicographically ordered rank indices. Actual y comes only from
the standing judge, with known terminal failures scored zero. No manual answer
grading. The full triple is diagnostic, not a selector candidate. Fitting uses
only train labels. Persist and hash all heldout selections BEFORE generating or
grading heldout responses. Then collect the same seven heldout interventions
without consulting selections or scores. These are costly offline supervision
and evaluation trajectories, not an inference-time oracle; report their costs
separately from the hypothetical deployed one-pair reader cost. No deployment
latency/speedup claim is supported by cached selection evaluation.

## Execution and interpretation

One owned GPU0 service (first free GPU at inspection), port8055, same T053
64k/32-image/eager/cache0, memory fraction .47, concurrency2. Check capacity and
weights before launch, never kill foreign processes. Maximum 500 generation
attempts, 1000 physical judge attempts (up to3 exact-payload technical retries
under the existing T053 standing-judge policy); unknown generation stops without
scoring zero or automatic resend. All starts/ends/wire/usage saved durably.
Service maximum 4h; study/judging deadline 6h from preparation's saved anchor.
Release service immediately after final generation or an abort. Finite independent
service owner remains active if the workflow dies. Resume only completed exact
payloads; never overwrite a frozen plan or prior request.

First run all 14 interface requests. Technical gate: all received HTTP200 with
one choice, and >=12 valid terminal outputs. If it fails, stop this recipe,
retain all failures/costs, and report; no prompt v2 inside the pilot.

Report all24 heldout questions, selected-page sets, wins/losses J-R/J-C/J-I/J-U,
paired PDF bootstrap95% intervals (20k resamples, seed20261108), failures, and
all physical costs. Supervised training examples are 40 PDFs, not120 independent
documents. Distinguish strict observed joint gains (pair correct, both singles
wrong, all three valid terminals) from format-transition gains. One seed and
single/triple outcomes do not certify causal evidence synergy. No causal repair
count without source audit and repeatability checks; no automatic SOTA claim or
full1091 expansion. A positive pilot justifies independent confirmation only.
