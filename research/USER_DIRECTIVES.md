# User Directives (given directly to executor, not via task files)

| date | instruction (verbatim/paraphrase) | what was done |
|---|---|---|
| 2026-09-28 | Provided git identity `Code-Yan-ZX` and GitHub HTTPS token ("the one already recorded"); email `2425784791@qq.com` | configured git identity + `~/.git-credentials` (chmod 600, never committed) |
| 2026-09-28 | "下载 MMLongBench-Doc 和相关模型,从头重建基线" | started T001 baseline rebuild per then-current spec |
| 2026-09-28 | "评测直接用子agent就行了。删除这个说法" (judge via subagent, no DeepSeek key) | recorded in T001 spec; **later OVERRIDDEN by brain amendment + CLAUDE.md: judge is ALWAYS DeepSeek API, never a subagent** |
| 2026-09-28 | "模型权重去modelscope 下载会快一点,不用代理。然后我们肯定是要使用conda呢" | switched model downloads to ModelScope (aria2c multi-conn), recreated env as conda |
| 2026-09-29 | "我们路线换了 不用跑simpledoc的基线了。现在就需要你把模型下载好就行了" | stopped baseline preparation (chain script killed); superseded by `research/tasks/T001_AMENDMENT_brain.md` which keeps env/data/ColQwen/Qwen3-VL-8B, adds Qwen3.5-9B, drops SimpleDoc+32B steps |
| 2026-09-29 | "优先国内。国外网站就用代理呢" (domestic sources first; use the proxy for foreign sites) | ModelScope = direct (no proxy); foreign sites (HF, github, pypi) = go through `http://127.0.0.1:7890` from `/etc/environment`. Standing rule for all future downloads/clones. |
| 2026-10-05 | Supplied GPT-4.1 judge endpoint (llm-api.net relay + key) and asked to evaluate R1 with it, "我倒要看看他论文里面的数据能不能复现" | key stored at `$ARTIFACT_ROOT/secrets/gpt41_key` (never committed); `full_R1` re-evaluated with gpt-4.1 as a **secondary, paper-comparable number** (official judge remains DeepSeek per CLAUDE.md) |
| 2026-10-05 | "删除吧 省的污染了。然后评测协议得和官方一样" (delete the max-rounds-5 side experiment; evaluation protocol must match the official/paper one) | deleted `R1_rounds5_results.json` + related files (primary full_R1 results were never touched). **Standing directive: all reported numbers use the official protocol = `evaluation/evaluate_responses.py` with GPT-4.1 via the supplied relay** — matching the DocMemo paper's judge. ⚠️ conflicts with CLAUDE.md/"T001_AMENDMENT_brain.md" (judge = DeepSeek); user directive wins unless the brain amends. DeepSeek R1 eval (61.3%) retained in-repo as a labelled secondary. |
