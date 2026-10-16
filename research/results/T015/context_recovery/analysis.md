# T015 上下文容量预检

建议统一使用 **`--max-model-len 65536`**。本地模型原生配置为 262144；全 1091 题的 top-30 候选中，任意 9 页的最坏输入为 **39986 tokens**，加原定 2048 输出预算共 **42034**，低于 65536，余量 23502。固定首 5 页后任选 4 页的最坏总量为 42030。无需改图像、页数、提示词或回答预算。

当前数据在 32768 容量下有 6 题存在潜在超限，均来自 `2024.ug.eprospectus.pdf`；65536 下全部通过容量界限检查。实际报错的 `mmlb-0099`、`mmlb-0102` 属于其中。该判断只检查容量，不评判答案准确率。

可复算结果见 [context_preflight.json](context_preflight.json)，脚本为 [t015_context_preflight.py](../../../../scripts/t015_context_preflight.py)。运行：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
  /home/yzx/doct/artifacts/envs/mpdoc/bin/python \
  scripts/t015_context_preflight.py
```

预检覆盖 135 个文档、5297 个不同候选页。已有的 4644 张 PNG 使用实际 IHDR 尺寸，并与 PDF 的 150 dpi 变换矩形核对，尺寸差异为 0；未缓存页面按 MuPDF 实际渲染所用的整数包围盒计算。没有渲染新图片、调用模型或访问 GPU。

处理器的 patch 为 16、merge 为 2。对实际整数尺寸运行本机安装版本的 `smart_resize` 后，静态图片视觉 token 数为 `H' × W' / 1024`；时间补齐不会使静态图翻倍。默认面积上限 16777216 对应单图理论上限 16384，九图理论上限 147456，因此仅凭“最多九页”无法保证 64K 或 128K；本次 64K 的保证来自完整候选尺寸扫描。

QA 文字使用真实 chat template、本地 tokenizer、页码标签及 thinking=false 计数，替换每个图片占位符为对应视觉 token。tokenizer 将每个数字单独分词，每个页码在请求文字中出现两次，因此按 `视觉tokens + 2 × 页码位数` 选取最贵九页，可得到任意九页的最大完整输入，而非仅检查当前已选择页面。最坏样本为 `mmlb-0100`：38610 视觉 tokens + 1376 非图像 tokens；全样本非图像文字最大值为 1431。

另对停止后保存的 **68 个不同真实 QA 请求**做了交叉核对，重算输入长度与 vLLM 记录的 `usage.prompt_tokens` 全部完全相等。JSON 记录模型配置、处理器、tokenizer、模板、预检脚本和相关实现源码的 SHA256，以及逐题界限与候选页几何信息。

本地实现依据：模型 `config.json:58`；`preprocessor_config.json:2`；Transformers `qwen2_vl/image_processing_qwen2_vl.py:62` 的 resize；vLLM `qwen3_vl.py:935` 的尺寸/token 预测和 `:1551` 的实际占位符展开。`detail=high` 在本机 vLLM 被忽略，不采用远端 OpenAI 图片分块计费规则。

该预检证明当前冻结输入集合的长度能容纳于 64K；GPU KV cache 能否分配、并发吞吐是否合适仍由新服务器实际启动及长输入探针验证。恢复时保留原成功结果和共同 QA 缓存，原 32K 错误行完整归档，四政策统一使用新容量。
