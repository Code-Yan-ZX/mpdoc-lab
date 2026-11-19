# T064 Report — 官方 InSight-doc 全量受控复现

- Status: RUNNING（17:39快照：两组接口门已通过，后续全量等待空闲GPU；尚未判分）
- Commit of code used: `6d2b6898299afa772ffa45356bfff71d15a03a87`；plan SHA `e877cd62aa2235d631118f6aaceec57cce1b32742300f2980a05968bd96ca050`
- GPUs used / wall time: 两个接口 owner 均使用GPU0，exit0且完整释放，合计1270.449秒；后续正式阶段自17:14起排队。实时状态以controller_state.json为准。

## SUMMARY

用户已授权直接下发全量。目标是同一作者 Agent 核心中的原 Qwen3-VL-8B 与作者 InSight-doc-8B，完整 1,091 题各跑一遍。T063 的 4/12→6/12 是局部 checkpoint 复现结果，不包含我们的互补探索或等变约束，不能作为创新验证。

全部题保留，200 DPI 全物理页；接口检查含最长 468 页 PDF，三题/组计入正式分母且不重跑。真实 GPU 任务只在源文件校正、CPU 输入检查及配置冻结后启动；没有空闲 GPU 则有限排队。自动控制器在接口门通过后继续正式、释放自有进程、调用 standing 裁判并更新本报告。

## RESULTS

进度快照（2026-11-19 17:39，Asia/Shanghai）：两组各3题技术接口通过，含468页长文档，合计6/2182终态。21/21 native均received，原始请求/响应哈希、expanded IDs、usage、终态投影和15个crop来源边界均经独立核验，无pending/unknown。原8B长题因max_assistant_turns=11后仍tool_call而为已知终答失败；最后仍余6166上下文tokens，非OOM/传输/上下文耗尽。作者8B同题2轮1crop正常终答，尚未评正确性。两组其余题尚未执行；17:14起base/full等待GPU，三卡均有他人任务，后台控制器正常并将自动续跑。裁判尚未开始，不报告完整或局部准确率。证据：[进度快照](/home/yzx/doct/mpdoc-lab/research/results/T064/progress_20261119T173947.json)。

尚无本轮全量准确率。完整输入为 1,091 题、135 文档名、133 个独立 PDF、6,289 页，零渲染失败；6,566 项公共/私有输入清单 SHA 已验证。两模型的三题 CPU 编码均通过且 token ID 摘要相同，468 页文档初始输入 122,987 tokens、上下文余 8,085；实际生成仍按作者代码限制至剩余上下文，尚未证明真实 GPU 长文档接口通过。来源及 CPU 准备收据位于 `/home/yzx/doct/artifacts/T064`，机械恢复检查保存在 `research/results/T064`。

查看 `research/results/T064/controller_state.json`、`results.jsonl`、`owner_receipts.jsonl` 和 `/home/yzx/doct/artifacts/T064/logs` 了解实际状态。最终由 `PYTHONPATH=/home/yzx/doct/artifacts/T063/deps:/home/yzx/doct/artifacts/T057/extractor_deps:. /home/yzx/doct/artifacts/T057/venv/bin/python -m src.t064.analyze` 从固定记录重算。

## DEVIATIONS

相对 T063：image cap 128→512 以容纳最长文档；vLLM 显存比例 0.85→0.80 给长文档激活留空间，两组一致。其余作者 runtime、采样、工具、上下文/响应预算及原样终答协议保持。相对作者原运行：单卡原生 vLLM 替 Ray、128K 替 256K、本地依赖和 standing 裁判差异继续披露。完整协议见 `research/protocols/T064_full_author_reproduction.md`。

## ANOMALIES

本地 `mi_phone.pdf` 与 NYU 住宿手册相同，字节数和 SHA 与官方 HF 文件元数据不符，涉及 9 题。已获取作者固定 GitHub 版本的正确 37 页手册，并同时验证官方 LFS SHA256 和 Git blob SHA1，只在 T064 独立路径保存；两组共同纠正，历史数据与得分不改。其他 134 个文档名的本地字节均与固定作者 GitHub 完全一致。来源审计见 `research/results/T064/source_asset_audit.json`，决定见 `source_decision.json`。12 PDF / 98 页的原生渲染 warning 保留，实际渲染失败为零。初始三张 GPU 均忙；队列已在 GPU0 持续满足资源条件后取得它并启动真实接口。GPU1/2 的他人任务不受影响。

## OWN ANALYSIS

这一轮为后续创新提供完整的官方 Agent 对照。即使作者权重全量领先，也不能归因给我们的互补探索、对称破缺或等变约束。全体题有历史曝光，训练重合未知，不称独立泛化或官方 SOTA；PDF 同源题按 SHA 簇统计。未结清的生成或裁判保留 null，仅给全分母上下界。

## QUESTIONS

无；全量执行已由用户授权。

派发记录：持久会话 `tmux:t064_full`，controller PID303741。计划、启动凭证与实时状态见 [plan](/home/yzx/doct/mpdoc-lab/research/results/T064/plan.json)、[dispatch](/home/yzx/doct/mpdoc-lab/research/results/T064/dispatch_receipt.json)、[controller](/home/yzx/doct/mpdoc-lab/research/results/T064/controller_state.json)。三题/组技术接口通过后自动继续全部正式、standing评估和结果提交，不需要再次确认。
