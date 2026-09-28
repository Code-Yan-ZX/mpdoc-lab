# T001 AMENDMENT (brain, overrides T001_baseline_rebuild.md where they conflict)

Research direction changed: we now reproduce and then improve **DocMemo** (see T002), which uses
Qwen3.5-9B for summaries, page selection and QA. The old SimpleDoc+ baseline with Qwen3-VL-8B +
Qwen2.5-VL-32B summaries is no longer needed.

## Keep (finish these, then mark T001 DONE)
- Step 1 env (already done).
- Step 2 data: MMLongBench-Doc `samples.json` + PDFs. Report the exact sample count and the
  answerable / not-answerable split. Also download **MMLongBench-Doc-V2**
  (https://github.com/VectifyAI/MMLongBench-Doc-V2, arXiv 2608.03397) next to it; do not use yet.
- Step 3 models: keep `colqwen2.5-v0.2` and `Qwen3-VL-8B-Instruct`. **Add `Qwen/Qwen3.5-9B`**
  (ModelScope id `Qwen/Qwen3.5-9B`, arch `Qwen3_5ForConditionalGeneration`).
- Step 5 ColQwen page embeddings for all MMLongBench docs at 150 DPI (DocMemo needs them as
  `{pdf_stem}.pt` multi-vector tensors — check T002 §Setup-3 for the format before generating).
- Verify vLLM can serve Qwen3.5-9B on ONE 4090D (`--max-model-len 32768`), including a
  multi-image request with 5 page images. Record the exact command in ENV.md.

## Drop
- Qwen2.5-VL-32B serving and 32B page summaries (you may delete the 32B download if disk matters; it
  does not).
- Steps 6–7 (SimpleDoc+ smoke/full run with Qwen3-VL-8B). SimpleDoc will instead be run with
  Qwen3.5-9B inside T002.

## Judge (overrides step 8)
The judge is **DeepSeek-Chat via API**, using `evaluation/evaluate_responses.py` unchanged
(`--model deepseek-chat --base_url https://api.deepseek.com --add_notanswerable`, temperature 0).
The user will put the key at `/home/yzx/doct/mpdoc-lab/.deepseek_api_key` (git-ignored) — do not
commit it, do not print it. **Do not use a subagent as the judge** for any reported number: it is not
reproducible and would be the executor grading its own outputs. Until the key exists, any task that
needs judging stops at "predictions produced" and reports BLOCKED-on-key.

## Deliverable
Short `research/reports/T001_report.md` covering what was kept, paths (update ENV.md), counts,
and the Qwen3.5-9B serving check. Then pick up T002.
