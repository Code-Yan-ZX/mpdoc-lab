这两例 base 失败均由重复裁剪达到作者固定的 11 轮 assistant 上限触发。它们不是累计 16,384 token 预算耗尽，也没有程序异常、未知生成或工具执行异常。最后的 `<tool_call>...</tool_call>` 标记均闭合，native 每次正常 stop；但第 11 轮在解析/执行新工具前因轮次上限终止，最终没有可用自然语言答案，因此冻结 wrapper 记为已知执行失败。

| case | author response tokens（generated + tool） | 已执行 crop | 末轮原因 | trained standing |
|---|---:|---:|---|---:|
| mmlb-0688 | 1741（831 + 910） | 10 | max_assistant_turns | 0 |
| mmlb-0022 | 3774（2054 + 1720） | 10 | max_assistant_turns | 0 |

0688 的 10 次 crop 完全相同，均来自物理第 34 页的同一矩形；实际图像主要为空白和极小调查来源文字，未取得标签声称的图表。训练后模型查看不同区域并正常输出“2”，仍为 standing 0，不能将正常结束等同于计数与题目范围修复。

0022 前两次查看物理第 5/6 页，随后漂移到第 15 页的 NRSC/IIRS 区域；最后反复裁到 IIRS 的教育介绍及楼房。原文第 6 页直接列出 constellation 的应用。训练后模型能结束，但输出主要是第 15 页 NRSC 的机构/数据服务职责，仍为 standing 0。这两例的结束改善均没有产生分数增量。

本审阅仅追溯既有 author artifacts、native wire 与原 PDF/PNG，0 新 QA、模型、API 或 GPU 调用；不修改 standing 标签、冻结源码或既有收据。逐请求 SHA、实际 token 用量、原页映射和诊断限制见同名 JSON。
