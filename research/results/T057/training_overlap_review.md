# T057：AgenticOCR-4B 训练重合披露核查

核查日期：2026-11-08。只读取作者官方论文、仓库说明、模型卡、数据卡和少量文件元数据；未下载训练 JSON/图像大数据，未读取 T057 private truth、预测或旧成绩，未调用模型。不改变已冻结队列、模型或协议。

**结论：未找到作者明确使用 MMLongBench 题目/答案训练该4B的证据；也没有足够公开证据证明 T057 的24个开发 PDF 与训练语料不重合。应记为“训练重合未完成核验”，不能写成“无泄漏”，更不能反向断言已经发生泄漏。**

## 已证实的公开说明

| 事项 | 官方说明支持的事实 | 来源 |
|---|---|---|
| 论文所述 SFT | §3.2 使用 ViDoRe-v3，约5k正轨迹、1.5k负例 | [作者论文 §3.2](https://arxiv.org/html/2602.24134v1#S3.SS2) |
| 论文所述 RL | §3.3 使用 ViDoRe-v3 的2.5k正例、1k负例，以及 CodeVision 的1k正例 | [作者论文 §3.3](https://arxiv.org/html/2602.24134v1#S3.SS3) |
| MMLongBench 的明确角色 | §4.1与附录8.1将其列为评测；附录说明排除8个 PDF-question 不匹配条目后为1,074个测试对。这是评测清理说明，不是训练集排除证明 | [作者论文 §4.1](https://arxiv.org/html/2602.24134v1#S4.SS1)、[附录8.1](https://arxiv.org/html/2602.24134v1) |
| 当前4B模型身份 | 固定revision的模型卡注明基座为 Qwen3-VL-4B-Instruct、用途为 AgenticOCR 提取；没有列明训练记录ID、数据revision或逐文档划分 | [固定模型卡](https://huggingface.co/zr-wang/AgenticOCR-4B/resolve/0f747ab80ac39fb0caed02247ee609877cf949a8/README.md) |
| 当前公开 SFT 数据卡 | 说明 `sft_combined_0422.json` 有7,631条训练记录，图像位于 `sft_images/` | [SFT数据卡](https://huggingface.co/datasets/zr-wang/AgenticOCR-SFT) |
| 当前公开 RL 数据卡 | 说明 `rl_combined_v2.json` 有20,269条训练记录，图像位于 `rl_images/` | [RL数据卡](https://huggingface.co/datasets/zr-wang/AgenticOCR-RL) |
| 合成代码的披露范围 | README提供一般PDF→证据→QA→验证流程及用户指定输入路径；该说明没有给出与本4B训练run绑定的原始PDF集合或MMLongBench排除清单 | [官方合成流程说明](https://github.com/opendatalab/AgenticOCR/blob/15703444c9eadfd24ca268d57a04af7d179ec7e9/Data_Synthesis/README.md) |

论文将4B与8B列为同一两阶段训练方法的两个规模。以上是作者对训练来源的描述，不是本次逐条验证过的实际训练清单。[作者论文 §4.1](https://arxiv.org/html/2602.24134v1#S4.SS1)

## 未披露或本次未知的部分

- **MMLongBench监督是否确实进入该checkpoint：未知。** 已查说明没有明确宣称使用它的问答训练，也没有给出覆盖所有训练阶段的排除证明。仓库支持加载 MMLongBench 做评测，不等于它被用来训练。[官方仓库README](https://github.com/opendatalab/AgenticOCR/blob/15703444c9eadfd24ca268d57a04af7d179ec7e9/README.md)
- **24个开发PDF是否跨语料重复：未知。** 本次没有训练PDF/页图身份清单与T057 SHA逐项匹配。训练语料名称不同，不能排除同一公开PDF、重渲染页面或转载内容的重合；这是未核验的可能性，不是已观察到的重复。
- **公开训练数据与固定4B权重的精确映射：未在已查卡片中披露。** SFT/RL数据卡记录数与论文所述规模不同，现有卡片没有解释是筛选前/后、扩增版本、训练轮次展开还是另外一次run；不能自行选一个解释，更不能由数量不同推出污染。[SFT数据卡](https://huggingface.co/datasets/zr-wang/AgenticOCR-SFT)、[RL数据卡](https://huggingface.co/datasets/zr-wang/AgenticOCR-RL)、[固定4B模型卡](https://huggingface.co/zr-wang/AgenticOCR-4B/resolve/0f747ab80ac39fb0caed02247ee609877cf949a8/README.md)
- **train/validation/test的PDF隔离：未在已查说明中给出可复核名单。** HF页面显示的 `train` 分区只是该上传数据的组织方式，不能证明与MMLongBench测试PDF隔离。自动imagefolder预览的行数也不应替代训练JSON的记录数。[SFT页面](https://huggingface.co/datasets/zr-wang/AgenticOCR-SFT)、[RL页面](https://huggingface.co/datasets/zr-wang/AgenticOCR-RL)
- **上游基座及OCR模型的预训练暴露：本次未核验。** 即使将来排除AgenticOCR微调数据的重复，也不能据此证明全部模型从未见过这些公开文档。

这里的“未披露”仅指本次读到的官方论文与说明材料，不声称作者没有保留相关内部记录，也不把“未检查训练大文件”冒充“训练文件内没有该内容”。

## 可复核的来源版本与范围

- 官方代码：`15703444c9eadfd24ca268d57a04af7d179ec7e9`，只读本地clone与对应GitHub说明。
- 4B：`0f747ab80ac39fb0caed02247ee609877cf949a8`；直接读取该revision的模型卡。
- SFT当前revision：`ac3713295b045c8dddd220af1e8136bce0fade6d`；通过[HF官方元数据接口](https://huggingface.co/api/datasets/zr-wang/AgenticOCR-SFT/revision/main)确认，读取数据卡和顶层文件名，未下载训练JSON或图片。
- RL当前revision：`8c30e66e35d16ccac41eac9baffcbb68bfb9afda`；通过[HF官方元数据接口](https://huggingface.co/api/datasets/zr-wang/AgenticOCR-RL/revision/main)确认，同样未下载训练JSON或图片。
- 论文：arXiv `2602.24134v1`，读取训练、实验设置和数据统计/评测附录。对 `split`、`leakage` 的全文检索未命中；这只是辅助查找，不能独自证明作者没有其他去重处理。

## T057应采用的解释

建议随结果保留：

> 本轮是历史曝光开发集上的本地方法比较。作者论文描述的AgenticOCR训练来源为ViDoRe-v3和CodeVision；未发现公开说明明确使用MMLongBench问答训练，但固定权重对应的训练清单和PDF级重合尚未完成核验。因此结果不能作为训练未见文档上的独立泛化证据。

继续按冻结协议完成并报告原24题，不据本核查删题、换模型或改分。若以后需要“训练未见PDF”的主张，应另行获得与checkpoint绑定的数据revision、原文档/页图身份及划分，做机械的文档级和问答级去重审计；改写问句或重渲染页图不能只靠字节SHA排除。该工作不在本次执行范围内。
