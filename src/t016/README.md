# Quick validation and explicit complete cycles

Results and limitations: [T016 report](../../research/reports/T016_report.md).
The legacy pipeline and frozen T015 code are unchanged.

`diagnose.py prepare` audits old logs, creates the fixed stratified 80-row cohort,
and writes saved 1/2/3-round QA endpoints. `judge_prefixes.py` evaluates these
through the unchanged standing judge, reusing exact matching predictions.
`diagnose.py analyze` produces paired statistics, a failure inventory and CSV.
`plot.py` uses the existing mineru environment's matplotlib to export SVG/PNG.

`run_cycles.py` is an exploratory runner that uses the existing SimpleDoc prompts,
page summaries, PDFs and local Qwen model. Unlike `GroupChat.max_round`, its
`--max-cycles` counts complete selection/QA/feedback cycles. Each cycle adds up to
5 pages initially, then up to 2 pages. All budgets use one finalization call.
It preserves the original QA question while forwarding query updates and missing
requirements to selection. Budget exhaustion means uncertainty. Reported support
is not independently verified evidence.

No real generation experiment with the new runner has been performed. Regression
tests use stubs, so their successful counts are not accuracy or speedup evidence.
The top-30 scope never refreshes embedding search. The optional `all-summaries`
scope can search outside that pool but cannot inspect missing summaries. It must
be evaluated as a separate condition. Large cumulative image inputs need serving
capacity checks before 5/8-cycle runs.

With a verified local server already running, an explicit small sample is run as:

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
"$TASK_PY" src/t016/run_cycles.py --max-cycles 3 --page-budget 9 \
  --policy generic --force-cycles --candidate-scope top30 \
  --sample-ids mmlb-0023 --output-dir /home/yzx/doct/artifacts/t016_example
```

The runner saves a configuration/source manifest and appends complete per-sample
traces, skips successful IDs on resume, and preserves errors for a separate retry
directory. It does not manage servers or reserve GPUs.
