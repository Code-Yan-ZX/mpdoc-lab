# T020: frozen 60-question evidence-completion diagnostic

Uses real T002-R2 first retrieval with T017 renderer semantics, current Qwen3.5-9B, and unchanged `evaluation/evaluate_responses.py` / gpt-6-luna / add_notanswerable. Historical predictions are a labelled side column only. No historical-answer inheritance gate.

`prepare.py` is metadata-only selection and restoration. `reader.py` accepts four public fields, supplies only original question/original physical-page images, with empty document-summary/text slots, and extracts explicit complete terminal blocks outside analysis. `io.py` fsyncs physical starts/ends before advancing, saves wire payload gzip under artifacts, and caps 900/500 requests without hidden retries. `runtime.py` checks an empty GPU and owns only its recorded process group, cumulative 4h watchdog, port8043.

`run.py smoke` uses excluded examples and thirteen-image capacity; formal refuses source/hash drift. Failed preflights and the cancelled unscored pilot are retained; see `T020_interface_repair.md`. Only current `reader_freeze.json` and stage1/automatic outputs enter final statistics. `oracle.jsonl` is agent original-PDF review, not human annotation, and is never read by automatic methods. Oracle selection max4 new/max13 cumulative, no oracle explanation/GT/annotation is passed to reader.

`automatic.py` uses a separate public-only cohort. One common query rewrite sees current A output, then Q selects from the top40 BM25 unread candidates from all-page summaries; G/C get one identical relation candidate pool. All three have equal1600-token schema selection calls. Verified adjacency is the main relation; explicit *physical* page references/continuation headings are optional navigation. C deterministically filters missing compatibility, incompatible fields, no gap, model reject and page budget, retaining pass/reject reasons. Every selected new original page is included in the final common reader. G/C use identical candidates; all three have one common1200-token query plus one1600-token selection call. Actual costs remain separate. At most one supplement reading is used, max4 new/max13 total. Full-PDF text fallback is navigation only, never reader evidence.

`judge.py` invokes the original evaluator's `process_item`, explicit gpt-6-luna/512/temperature0/add_notanswerable. Every normal final is judged, and failed empty finals can be judged for raw audit; `execution_zero_v1` overrides only execution failures to0, preserving original judge values. Invalid judge responses remain unresolved and block accuracy reporting. `analyze.py` computes paired document-cluster bootstrap10000/seed20261021, oracle gate and known physical token lower bounds with unknown-request IDs.

Commands actually used (all from repository root; paths resolve to retained artifacts):

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
"$TASK_PY" -m src.t020.prepare
"$TASK_PY" -m src.t020.runtime serve --gpu 1
"$TASK_PY" -m src.t020.judge probes --model gpt-6-luna --add_notanswerable
"$TASK_PY" -m src.t020.run smoke
"$TASK_PY" -m src.t020.run stage1 --arms A R O --workers 4
"$TASK_PY" -m src.t020.judge score --model gpt-6-luna --add_notanswerable
"$TASK_PY" -m src.t020.analyze
# Only if stage1_gate.continue_automatic, with public-only authorization + frozen source:
"$TASK_PY" -m src.t020.automatic --smoke
"$TASK_PY" -m src.t020.automatic --workers 4
"$TASK_PY" -m src.t020.judge score --source automatic.jsonl --model gpt-6-luna --add_notanswerable
"$TASK_PY" -m src.t020.runtime stop
"$TASK_PY" -m src.t020.analyze
```

The conditional commands are an interface reference, not evidence that they ran; `executed_commands.jsonl` / report record actual completion. Do not rerun `prepare` into a frozen output. Successful physical labels resume exact payload/hash-bound observations. A start without end is refused, requiring explicit investigation and new retry label. Wire gzips, original PNGs, full-PDF review text and crops stay `/home/yzx/doct/artifacts/T020`; repo artifact manifest binds paths/sizes/SHA. Large data/weights/keys are never committed.
