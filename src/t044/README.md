T044 tests whether native source structure can select useful additional pages
for document-wide enumeration/counting/aggregation questions. It does not test
a novel arithmetic engine or claim complete evidence certification.

The question-only rule in `data.py` is applied to all 1,091 original questions.
It uses explicit enumeration/count/sum wording and global document cues, excludes
explicit Arabic-numbered local page/figure/table questions, and excludes two
previously documented PDF identity anomalies. It never uses historical answers,
correctness, evidence pages, source structure availability or prior error lists.
Lexical false positives and visual-count questions stay in the denominator.
Rank eligible questions by SHA256 of `T044-question-only-v1:sample_id`, take the
first question for each physical PDF, then the first two PDFs for interface and
next 24 for formal pilot. The full unique-PDF cohort is the same ordering's tail.

B and C share the exact entire-PDF PyMuPDF native text, geometry and PDF outline.
Historical partial MinerU caches are not used. Both add at most four pages to
the same frozen original T029 baseline pages and use the same ordinary extraction
instruction and final QA instruction. The only intervention is page identity.
B uses full-native BM25 plus a fixed adjacency preference. C adds a deterministic
bonus for traceable source edges from original pages: adjacent same caption ID,
short explicit continuation marker on tablelike text, rare repeated tablelike
header, consecutive numbered records, or common source-defined section. There
is no invented whole-document section. Source edges preserve native line IDs
and source text, or PDF outline anchors. Absent any applicable edge, C selects
exactly B's pages and all messages are identical for equal notes.

The section signal is intentionally weaker than explicit continuation signals.
These heuristics can create false links; trigger counts and selection changes
must be reported before generation and are not task inclusion criteria. The
selector uses full native text but the B/C models see only original and added
page images plus the same reading-notes mechanism. The image whitelist is the
union of original, B-selected and C-selected pages. Actual image dimensions,
native parsing, selector work and physical requests belong in cost accounting.

A retains the complete original baseline payload in a hashed artifact. The shared
runner should submit this exact payload. `baseline_messages` provides matching
image_ref messages for inspection only. B/C each use one 3,072-token note call
and one final QA call; the shared runner controls the final 16,384-token ceiling.
No local selector/model call is hidden in data preparation.

Optional D reads every native text page in one initial extraction call without
truncation, then uses the same original baseline QA with these notes. Preparation
counts exact local-tokenizer text tokens with 512 framing tokens reserved. Above
49,152 input tokens, D is frozen as an exact neutral B fallback and disclosed;
no truncation or runtime failure drives this decision. It is a text-source reference, not an upper
bound on questions requiring image-only information, and is not the matched
B/C causal comparison. It does not add page images or claim SQL evaluation.

Run CPU checks and prepare the frozen 26-question pilot:

```sh
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m unittest src.t044.test_method -v
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t044.data prepare
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m unittest src.t044.test_opportunity -v
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t044.opportunity
```

The pre-generation opportunity audit recomputes selectors and hashes hydrated
requests through the actual shared runner. It verifies equal reader wording,
seed, added-page and token budgets, and A's original payload equivalence. It
stops before QA when fewer than three formal cases can have different B/C
requests: this strategy cannot then achieve the protocol's three attributable
repairs, even in its best case. This bound concerns the frozen selector with
coupled identical-request outcomes; model execution noise is not a structural
method improvement. It says nothing about all instance-completeness methods.
Its repository JSON contains anonymous case keys, no PDF names or questions.

Source datasets and raw artifacts go outside the repository under artifacts/T044;
only the anonymous opportunity audit is stored in research/results/T044. Selection
is frozen before source inspection/labels. Generation cases and method_context
contain no reference answer/evidence. Only `labels.jsonl` contains grader input.
Preparation never imports a model client, launches a service, calls a judge, or
uses a GPU. Existing immutable artifacts cannot be silently replaced.
