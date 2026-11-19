既有 28 个 standing 标签已齐。机械抽取分数不同的 4 对：训练后模型胜 0458、1035、0638，负 0606；smoke 无分歧。这里仅解释既有输出与原页的关系，不重新判分。两例 base 执行失败 0688/0022 的训练后模型虽能结束，standing 仍均为 0，因此不贡献分数增量。

| case | base → trained | 原页与轨迹支持的变化 | 限制 |
|---|---:|---|---|
| 0458 | 0 → 1 | 原 PDF 物理 5/6 页的 79.9/63.2 属于 GPT-4。base 直接当作 GPT-4o 计算 16.7；trained 裁表后指出模型名不匹配并拒答。 | 是实体绑定/拒答变化；全文可提取文本的 GPT-4o 零命中不构成严格视觉不存在证明。 |
| 1035 | 0 → 1 | 原 PDF 物理 40 页（印刷 38）明确列 2015 Technology and development = 650,788，单位 thousands。base 的七个实际 crop 均是页底空白条带；trained 先裁整表，再递归裁该行，实际 crop 像素包含 650,788，随后正确绑定数值。 | 这是三胜中源证据最明确的一例；R&D 与原文 Technology and development 的对应沿用 standing 题目口径。没有裁剪消融，不能因果归因于 zoom。 |
| 0638 | 0 → 1 | printed 6985 实为物理 5：上方 Figure 2 为 prompt 模板（一个显式 claim/program 与更多示例省略号），Figure 3 为三种 QA 设置。base 实裁物理 4，却把同一 James Cameron 例子列两次并报 2.0；trained 查 5/18/20 后拒答。 | standing 的 NA 接受该拒答，但轨迹没有证实已解决“底部/完整examples”的指代范围，也没有成功计数证据。保留题目范围或标签约定异常的可能性，不另给计数。 |
| 0606 | 1 → 0 | 直接查看原图：物理 42 为 EarthLink/AirTight 双 logo，43 联系页只有 IHL/Greg Buzek 给 phone，另外两项是 email。trained 把自己排除集中的 IHL 又列作 another，仅给一个号码。 | 是实质排除范围及公司—电话关系错误。它正常结束、无截断、无最终 tool 标记；不属于未输出最终答案。base 中间也有页码/范围混淆，只是最终拒答被 standing 接受。 |

1035 的判断基于实际留存 crop 像素：base 是空白细条，trained 的递归 crop 可读出行名与 650,788；不是用矩形覆盖代替语义验证。其他新增 crop 也不能自动算作新增语义事实。所有原始页从初始轮已提供，较清晰局部观察、题目约束检查与最终拒答是不同环节。

该小试只比较相同作者核心中的两个 checkpoint。不能由此证明互补多 Agent 探索有效、不能把拒答分增益当作一般事实整合增益，也不能把模型的“依赖外部研究”措辞当作真实外部检索（没有对应工具）。本审阅 0 新 QA/模型/API/GPU 调用；冻结源码、既有收据和 standing 标签均未改动。逐例 final、crop provenance、原页文本/PNG SHA 与输入快照在同名 JSON。
