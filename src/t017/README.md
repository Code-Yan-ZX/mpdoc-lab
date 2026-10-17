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
result, never substitutes a new answer. It first uses the original exact float
tolerance. On mismatch, `reported_precision_rounding_v1` permits `ROUND_HALF_UP`
at the precision of `Decimal(str(reported_result))`, for decimal exponents from
−12 through 0. It records the validation mode, quantum and rounded result. This
does not verify question-required precision, answer text, operand provenance,
statistical basis or units. Missing calculation means no arithmetic check
occurred. B and C share this checker and final-answer treatment.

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

The recorded v3 generation loaded the original exact arithmetic checker. A
source-case check exposed that it rejected a correctly reported two-decimal
`3.46` because the unrounded quotient was `3.456297…`. Before any formal B/C
judging, only `check_calculation` was corrected. The launched model run uses its
already loaded source; this repair does not restart it or resample outputs.
`arithmetic_reprojection_proof.json` records the old/new source fingerprints;
the independent audit also compares the actual AST outside that function.

Generation observations and current answer parsing are kept separately:

| Immutable generation | CPU-only projection used for current endpoints |
|---|---|
| `smoke_v3` | `smoke` |
| `boundary_v3` | `boundary` |
| `study_generated` | `study` |

`reproject.py` reparses the same saved final raw responses for both arms. It adds
zero model calls and changes only final results, final parser metadata and
declared lineage/configuration fields. Every original prompt, raw response,
state, query, page/image mapping, token usage, finish reason, seed, cache record
and measured time is retained. Each output binds the original config/trace
bytes and canonical per-question trace hashes, plus separate generation and
postprocessing source hashes. Existing complete projections are verified byte
for byte; a differing output is refused. A local correction can change an
admitted answer even though no model observation changed.

`finish_existing.py` supervises the exact process in
`formal_generation_process.json`, checks its start identity and command, waits
for termination, and then releases the owned server before auditing, projecting,
judging and analyzing. It never starts or restarts generation. Check the actual
recorded process before resuming a live study; do not launch another generation
because a polling request timed out or a state file looks old. The original
launch/configuration records and frozen `smoke_v3_source` snapshot describe the
model run; the current tree describes the uniformly applied postprocessor.

The following commands reproduce completed artifacts without generation. Run
them after all original trajectories and judgments are complete and archived,
from the repository root with the original local PDFs/summaries available:

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
python3 -m unittest src.t017.test_engine -v
python3 src/t017/archive.py --restore
python3 src/t017/archive.py --verify
# Restore the successful-call journal evidence used for complete cost accounting:
python3 src/t017/journal_archive.py --restore
python3 src/t017/journal_archive.py --verify
# End-to-end reconstruction of all nine traces and 480 journals in fresh temp storage:
python3 src/t017/verify_recovery.py
# Verify original generation with the source it actually loaded:
"$TASK_PY" src/t017/audit.py --directory research/results/T017/study_generated \
  --frozen-source-dir research/results/T017/smoke_v3_source --rerender
# On complete existing outputs these verify identical CPU projections:
"$TASK_PY" src/t017/reproject.py --source research/results/T017/smoke_v3 \
  --output research/results/T017/smoke
"$TASK_PY" src/t017/reproject.py --source research/results/T017/boundary_v3 \
  --output research/results/T017/boundary
"$TASK_PY" src/t017/reproject.py --source research/results/T017/study_generated \
  --output research/results/T017/study
"$TASK_PY" src/t017/audit.py --rerender
"$TASK_PY" src/t017/analyze.py
# Requires complete judgments/archives and an actually stopped owned server:
"$TASK_PY" src/t017/independent_audit.py
```

`study.py prepare` reconstructs the frozen cohort, and `study.py run` is the
generation entrypoint for an independent new experiment with an already
verified endpoint and an independent output directory. The historical run
must be audited with its saved generation source, not regenerated from the
current postprocessing tree and presented as the same observation.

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

Archives retain all nine directories: `smoke_v1`, `smoke_v2`, `smoke_v3`,
`smoke`, `boundary_v2`, `boundary_v3`, `boundary`, `study_generated`, `study`.
Each deterministic gzip shard/index binds the original bytes, row identities
and cohort. The default `archive.py --restore` and `--verify` commands above
cover all nine; archival requires terminal writers.

Whole-experiment physical generation cost is counted only at six immutable
origins: `smoke_v1`, `smoke_v2`, `smoke_v3`, `boundary_v2`, `boundary_v3`, and
`study_generated`, plus the capacity probe and both format-probe artifacts.
Projected `smoke`/`boundary`/`study` copy the original physical/cache flags;
adding their costs again would count the same observations twice. Per-arm
nominal usage includes cache replay, while new physical requests/tokens and
repeated image presentations are reported separately. Unknown legacy costs
and remote judge costs remain separate. No online early-stop or acceleration
claim follows from cached replay, a shorter offline prefix, or CPU reprojection.
Successful-response journals under `artifacts/t017/call_journals` are archived
separately in `research/results/T017/journal_archive`. Their exact hashes and
physical-call multiplicities are reconciled with the six generation origins;
journal-only successful calls are reported separately. These journals do not
measure usage of an HTTP failure that returned no response. Restore this archive
before reproducing journal-coverage and whole-experiment cost diagnostics.

`runtime.py` checks GPU occupancy and creates an isolated service process group;
it manages only a matching PID/start-ticks/command/PGID record. Cleanup uses
that ownership check. Final completion also checks the current original PID,
remaining group members and port, rather than trusting a saved stopped flag.

The local `traces.jsonl` links point into artifact storage and are ignored by git;
the compressed shard files retain every raw byte needed for audit and analysis.
