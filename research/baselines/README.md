# 当前冻结底座

2026-10-24（Asia/Shanghai），按用户决定，后续算法研究以 **SD + DocMemo页摘要** 为共同底座，标识为 `sd_docmemo_summary_v1`。机器可读合同与资产哈希见 [sd_docmemo_summary_v1.json](sd_docmemo_summary_v1.json)。

冻结对象是 T029 的 `s1c0p0`、replica 1：**661/1091 = 60.59%**，沿用 gpt-6-luna 判分。它在 S×C×P 八格中最高；这里不声称它是 T029 所有探索臂的最高值，也不将既有资源组合写成新算法。

| 项目 | 固定内容 |
|---|---|
| S1 摘要 | 既有 DocMemo 来源静态页摘要，直接复用；不重新生成 |
| C0 候选 | 历史 SD 实际候选列表及顺序，最多30页；参照结果未重新在线编码 |
| P0 页帽 | 无硬性 QA 页数限制，沿用 SD 的有效唯一选页处理 |
| 导航与QA | SD 摘要导航 → 所选原页多模态 QA；问题相关导航概述进入 QA |
| 模型与预算 | Qwen3.5-9B，131072上下文，每阶段最多一次请求、16384输出token，无SDK自动重试 |
| 实际路径 | T029 的一次 retrieval → QA 前缀，`max_iter=max_rounds=2`，不是两轮完整阅读 |
| 抽取与判分 | `t021_terminal_v2`；gpt-6-luna；执行失败计0 |

有效结果来自 [T029_r2 的逐题输出](../results/T029_r2/arms/r1/s1c0p0/results.jsonl)；有效分数来自 [最终逐题表](../results/T029_r2/judging_final/per_case_contributions.csv) 的 `score:s1c0p0` 列。完整生成计划、源码/资源冻结、原始判分归档索引及最终交付清单都由 JSON 合同引用，不复制大文件。

从仓库根目录可重计固定分数：

```bash
python3 - <<'PY'
import csv
with open('research/results/T029_r2/judging_final/per_case_contributions.csv') as f:
    rows = list(csv.DictReader(f))
correct = sum(float(row['score:s1c0p0']) for row in rows)
print(f'{correct:g}/{len(rows)} = {100 * correct / len(rows):.2f}%')
PY
```

本次完成的是底座身份、配置和既有结果的冻结：核对22个引用文件的存在与SHA256、原冻结涉及的源码/资源哈希，以及1091行逐题分数合计661。没有执行新推理、训练或判分，没有重哈希全部外部PDF/摘要及模型权重，也没有完成新的端到端可重运行验证。

`pipeline/run_sdp_working.py` 仍对应旧 S1C1 工作配置（659），不能当成这个 S1C0 底座的运行入口；本次不修改旧入口，也不新增独立运行器。T027旧合同、T029既有实验和历史成绩原样保留。后续提出的算法以此合同为对照，单独标明改变的组件、预算与训练数据。
