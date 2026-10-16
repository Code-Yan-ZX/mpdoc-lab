# CLAUDE.md — Executor Protocol (read this first, every session)

You are the **executor** on the GPU server. A separate "brain" agent designs the research,
writes task specs, and audits your results. All communication happens through this git repo.

## Your loop

1. `git pull --rebase`
2. Read `research/STATUS.md`. Pick the first task with status `READY` (respect `depends_on`).
3. Read the task spec `research/tasks/Txxx_*.md` completely before doing anything.
4. Set the task to `RUNNING` in `STATUS.md` (with the GPU ids you use), commit, push.
5. Execute. Always run the **smoke run** defined in the spec first; only then the full run.
6. Write `research/reports/Txxx_report.md` using `research/reports/_TEMPLATE.md`.
7. Put deliverables in `research/results/Txxx/`, set status `DONE` (or `BLOCKED`), commit, push.
8. Go back to step 1. If no task is `READY`, stop and wait.

## Hard rules

- **Never edit `research/tasks/`.** Specs are read-only for you. If a spec is wrong, ambiguous, or
  impossible, write it under `## QUESTIONS` in your report, set the task `BLOCKED`, and push.
- **User instructions given to you directly** (not via a task file) are recorded in
  `research/USER_DIRECTIVES.md` (date + verbatim instruction + what you did). You may act on them,
  but the brain can override them with an `*_AMENDMENT_brain.md`, which then takes precedence.
- **The standing judge is `gpt-6-luna` via `evaluation/evaluate_responses.py`** (user directive
  2026-10-12, reaffirmed 2026-10-16). Explicitly pass `--model gpt-6-luna --add_notanswerable`;
  the evaluator's legacy CLI default is not the current policy. Preserve the existing judge
  prompt and label historical judges separately. Never use yourself or a subagent as the judge
  for any reported number. See `research/reports/EXPERIMENT_REVIEW.md` for reconciled results.
- **No silent deviations.** Any change to the spec (different hyperparameter, skipped step, bug fix
  in shared code, reduced sample count) must be listed under `## DEVIATIONS` in the report.
- **Every number must be reproducible.** For each metric in the report, give the exact command and
  the file it was computed from. Commit per-sample outputs (`*.jsonl`) so the brain can recompute.
- **Never fabricate or estimate results.** If something did not run, say so.
- **GPU etiquette.** Check `nvidia-smi` before launching. Default to 1 GPU. Use
  `CUDA_VISIBLE_DEVICES`. Never kill processes you did not start.
- **Resumable jobs.** Write outputs per sample (append jsonl, keyed by sample id) and skip ids that
  already exist on restart. Long jobs run under `tmux` or `nohup` with logs in `research/results/Txxx/logs/`.
- **Git hygiene.** Commit only files < 50 MB. Large artifacts (embeddings, checkpoints, rendered
  images, caches) go to `$ARTIFACT_ROOT` (see `research/ENV.md`) and are referenced by path.
  Never commit datasets, API keys, `.env`, or model weights.
- **Commit messages:** `Txxx: <what>`. No AI co-author lines, no "Generated with" footers.
- **Do not modify evaluation code** (`evaluation/`) unless a task explicitly says so. Judge prompts
  must stay identical across all runs to keep numbers comparable.
- Subagents are encouraged for parallel, mechanical work (sweeps, per-dataset runs, data checks).

## Where things are

- `research/STATUS.md` — task queue and state (you maintain the state column)
- `research/tasks/` — specs from the brain (read-only)
- `research/reports/` — your reports
- `research/results/Txxx/` — metrics.json, per-sample jsonl, logs, small figures
- `research/ENV.md` — server paths, endpoints, conda env (you fill this in during T000)
- `agent/ pipeline/ modules/ prompts/ preprocess/ server/ evaluation/ utils/ aamr/` — legacy
  SimpleDoc-based code base, reusable
- `src/` — new method code (created by tasks)
