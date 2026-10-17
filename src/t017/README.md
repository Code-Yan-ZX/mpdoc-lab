# T017: grounded evidence completion on the actual legacy first round

The original `pipeline/run_simpledoc_chat.py` and historical predictions are unchanged.
`study.py prepare` restores the first actual T002-R2 page set: first retrieval,
first nine requested IDs, renderer deduplication/sorting and PDF bounds. A keeps
the original answer, including historical list-valued query updates. Six empty
first-round page sets remain in the fixed 240-row cohort.

`engine.py` runs two fixed supplementary readings. Each grounding call sees the
current original-page images, the original question, the legacy answer and the
previous state. Generic B uses ordinary reading notes; constraint C explicitly
tracks entity, year, metric, units, statistical basis, operation and operand
sources. Both query the same full cached page summaries through BM25, combine
the top20 with legacy top30 and neighboring pages, and select at most two new
pages. The following grounding/final call really reads those pages. This is
summary retrieval, not a refreshed ColQwen embedding search.

Both arms use the same final vision prompt and revision gate. A proposed change
needs a fact and support citation on a newly read page. Otherwise the exact
legacy answer is retained. Facts need an attached-page ID and a nonempty quote;
these are structural checks, not independent verification of the quote or its
relevance. A shared optional arithmetic checker accepts finite numeric basic
arithmetic expressions through an AST whitelist; it checks the model's reported
result, never substitutes a new answer. Missing calculation means no arithmetic
check occurred. Only the controller prompt differs between B and C.

Budget: at most four new pages, thirteen cumulative pages, two grounding calls
(2400 output tokens each), two selection calls (1000 each), one common final
call (2000). Candidate/document exhaustion ends empty cycles but still produces
a final answer. `sufficient`/`would_stop` are diagnostics; no online early stop or
acceleration is claimed. Newly read facts can correct an answer, but the common
gate can also block an initial-page-only correction; that is a scope limitation.

The two initial smokes are preserved in `smoke_v1` and `smoke_v2`, with source
snapshots and raw formatting failures. The final v3 applies the same output
contract to both arms through `model_io.py`: candidate-limited selection and
the existing JSON field types/read-page IDs for grounding and final. All three
stages use an isolated cache namespace. Semantic prompts and every budget cap
are unchanged. Legal citations under this contract do not prove factual truth.

From the repository root:

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
"$TASK_PY" src/t017/study.py prepare
python3 -m unittest src.t017.test_engine -v
# Checks GPU0 occupancy and creates an isolated, ownership-checked service:
python3 src/t017/runtime.py start
"$TASK_PY" src/t017/smoke.py
# After inspecting the smoke audit, capacity/boundary, formal240, release, judge:
"$TASK_PY" src/t017/complete_study.py
# Local rerender/identity/query/cost analysis after outputs exist:
"$TASK_PY" src/t017/audit.py --rerender
"$TASK_PY" src/t017/analyze.py
```

`study.py run` appends complete traces and skips successful sample/policy IDs.
Every successful model call also has a durable artifact journal and a cache
bound to exact prompt/pages/image SHA/decoder. Configuration/source changes and
preserved errors require a separate attempt directory. Physical request retries
are disabled. Cache replay usage is nominal cost, not a new physical request.
Each trace retains prompts, raw outputs, page/image mapping, query/candidates,
parser decisions, usage, finish reason and configuration/source hashes.

The standing judge is `gpt-6-luna`, via the unchanged evaluator prompt and
`judge_resumable.py`'s explicit `process_item(..., add_notanswerable=True)`.
Reuse requires identical document/question/evidence-pages identity and answer.
The preparation and generation stages never receive annotated evidence as model
input. Current MMLongBench samples are development data, not held-out evaluation.

The exact original R2 raw responses/usage are unavailable for these 240 rows:
the surviving cache candidates fail historical prompt/answer matching. See the
cache-recovery index; absent measurements are null, not zero. All new calls
save their actual raw output and metadata.

Raw trajectories are committed as deterministic gzip shards with a byte-level
and identity manifest. On a new checkout, restore them before auditing:

```bash
python3 src/t017/archive.py --restore
python3 src/t017/archive.py --verify
```

The local `traces.jsonl` links point into artifact storage and are ignored by git;
the compressed shard files retain every raw byte needed for audit and analysis.
