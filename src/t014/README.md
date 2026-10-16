# T014 local preparation and statistics

Both commands can run from any current directory; defaults resolve from these files.
They make no model calls and require only Python plus NumPy for analysis.

```bash
python3 /home/yzx/doct/mpdoc-lab/src/t014/prepare_inputs.py
python3 /home/yzx/doct/mpdoc-lab/src/t014/analyze.py
python3 /home/yzx/doct/mpdoc-lab/src/t014/test_local.py
```

`prepare_inputs.py --output-dir PATH` produces `t006_full_results.json`,
`t006_no_consolidation_results.json`, `r2_t006_subset_results.json`,
`pilot_metadata.jsonl`, and `input_manifest.json`. The manifest records source hashes,
identity checks, treatment counts and limitations. Benchmark answer text is used to
check historical identity, never to construct predictions. GT evidence pages are row
identity metadata, not supplied page selections. Source files are never changed.

Judge the first two files using the standing evaluator and unchanged prompt, explicitly
passing `--model gpt-6-luna --add_notanswerable`. Output names expected by analysis are
`t006_full_eval_gpt6luna.jsonl` and `t006_no_consolidation_eval_gpt6luna.jsonl`, inside
`research/results/T014/`. The existing full R2 gpt-6-luna judgment is selected by exact
pilot keys, with no model call. The prepared R2 prediction subset is an optional audit
artifact; it does not need to be judged again.

`analyze.py --eval-dir PATH --output-file PATH` sets the evaluation directory and metric
output. Individual paths can be overridden with `--metadata-file`, `--full-eval`,
`--no-consolidation-eval`, and `--baseline-eval`. Additional exact-pilot arms can be
included with `--additional-eval NAME=PATH`. Extra rows outside the pilot are counted
and excluded from the pilot comparison. Missing eval files are reported as unjudged;
partial cohorts retain null headline accuracy and explicitly report the observed rows.

Accuracy means `score == 1` without an error; all present rows, including score -1,
remain in the denominator. The key is `(doc_id, question, sorted GT evidence_pages)`;
missing page identity and duplicate full keys fail explicitly. An evaluator error row
that loses page identity must be repaired from an exact sample id before analysis,
rather than guessed using a duplicate document/question. A/NA groups come from the
benchmark. All response-type comparisons use the original T006 final type for the same
cohort across arms. Statistical intervals resample aligned per-sample differences;
McNemar uses the two-sided exact discordant-pair binomial test. Stratified p-values are
exploratory and have no multiplicity adjustment.

The no-consolidation arm is a replay of the same generated trajectory. Successfully
parsed QA raw text was not stored; this arm uses its stored parsed answer. For type
`original`, the stored answer is the complete raw QA output. Independent original
postprocessing, including the 55 `not_answerable_confirmed` rows, is preserved. Only
the 199 successful consolidation predictions change. This establishes consolidation's
effect on these fixed trajectories; it does not isolate a controller effect, remove
additional QA compute, or constitute a freshly generated controller-off run.
