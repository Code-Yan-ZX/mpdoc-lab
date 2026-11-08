# T057 公开训练元数据补查

核查完成：2026-11-08T23:41:50+08:00。这是原[训练重合说明](/home/yzx/doct/mpdoc-lab/research/results/T057/training_overlap_review.md)的只读补充；未改冻结文件、队列、模型或判分。没有读取 T057 私有真值、reader 回答或准确率，没有调用模型/裁判、启动 GPU 或重新扫描模型/全量实验文件。

**结论仍为“训练重合未完成核验”。本次确实找到完整的“发布图像 → 作者原文件系统路径”映射，不能再笼统说没有映射。但仍缺少“原路径中的 UUID/文档名 → 可验证原 PDF 身份”，以及“固定 4B checkpoint → 实际消费的数据 revision/记录”的证明。** 本次有限的精确匹配没有命中，既不证明无泄漏，也不证明发生了重合。

| 数据集 | 本次固定 revision | 真实训练 JSON / 数据卡记录数 | 发布图像与映射行数 |
|---|---|---|---|
| SFT | `ac3713295b045c8dddd220af1e8136bce0fade6d` | `sft_combined_0422.json`，59,209,558 bytes；卡片称 7,631 条 | 10,742 张图像；10,742 条映射 |
| RL | `8c30e66e35d16ccac41eac9baffcbb68bfb9afda` | `rl_combined_v2.json`，18,701,400 bytes；卡片称 20,269 条 | 12,227 张图像；12,227 条映射 |

上述 revision 与此前核查一致。大小及文件身份来自固定 revision 的官方 [SFT 根目录 API](https://huggingface.co/api/datasets/zr-wang/AgenticOCR-SFT/tree/ac3713295b045c8dddd220af1e8136bce0fade6d?recursive=false&expand=false)、[RL 根目录 API](https://huggingface.co/api/datasets/zr-wang/AgenticOCR-RL/tree/8c30e66e35d16ccac41eac9baffcbb68bfb9afda?recursive=false&expand=false)；记录数沿用对应[官方 SFT 数据卡](https://huggingface.co/datasets/zr-wang/AgenticOCR-SFT/blob/ac3713295b045c8dddd220af1e8136bce0fade6d/README.md)及[RL 数据卡](https://huggingface.co/datasets/zr-wang/AgenticOCR-RL/blob/8c30e66e35d16ccac41eac9baffcbb68bfb9afda/README.md)，没有下载完整训练 JSON 核数。

实际检查范围：

- 官方 viewer 的完整 feature 元数据及每库开头 2 行：SFT 仅 `image`；RL 为 `image` 和 `label`，后者仅为 `part-00/part-01` 目录类标。viewer 是 `imagefolder`，不是训练记录表，不能从其 10,742/12,227 行推断训练条数或直接筛选 `doc_id`。[SFT schema](https://datasets-server.huggingface.co/info?dataset=zr-wang%2FAgenticOCR-SFT)、[RL schema](https://datasets-server.huggingface.co/info?dataset=zr-wang%2FAgenticOCR-RL)
- 每库训练 JSON 仅 HTTP `206` 读取 `bytes=0-65535`，各检查前 8 个完整记录的字段与身份候选，不分析公开训练答案。SFT 样本字段是 `id/images/messages`，RL 是 `id/conversations/images/solution`。可见记录 ID 如 `train_005478`，图名有 `png__<UUID>__page_0017.png`、纯 UUID、旋转/翻转增强名及少量文档名。这个样本检查不能代表所有训练记录的字段或来源分布。[固定 SFT JSON](https://huggingface.co/datasets/zr-wang/AgenticOCR-SFT/resolve/ac3713295b045c8dddd220af1e8136bce0fade6d/sft_combined_0422.json)、[固定 RL JSON](https://huggingface.co/datasets/zr-wang/AgenticOCR-RL/resolve/8c30e66e35d16ccac41eac9baffcbb68bfb9afda/rl_combined_v2.json)
- 完整遍历两个图片目录的文件元数据，分别 11/13 个分页，未下载任何图像。随后完整读取两份 CSV，共 4,346,974 bytes，列均为 `original_path,new_filename`。两库 `new_filename` 各自全部唯一，且每行恰好匹配一个发布图像 basename；CSV Git blob SHA 与固定 revision 的元数据一致。[SFT 映射](https://huggingface.co/datasets/zr-wang/AgenticOCR-SFT/resolve/ac3713295b045c8dddd220af1e8136bce0fade6d/sft_images/image_mapping.csv)、[RL 映射](https://huggingface.co/datasets/zr-wang/AgenticOCR-RL/resolve/8c30e66e35d16ccac41eac9baffcbb68bfb9afda/rl_images/part-00/image_mapping.csv)
- 读取本地公开 26 题身份及 26 个 source packet 已封存的页图 SHA；未重新读取/哈希图片。对全部映射字符串筛查 26 个 PDF 文件名、去扩展名名称和 PDF SHA，没有候选命中。另对全部 22,969 个发布图像 LFS SHA 比较本地固定 top5 的 130 个物理页、两种编码共 260 个不同图像 SHA，精确字节命中为 0。文件名筛查只是词面筛查；这些阴性结果不能外推到本地 PDF 的其余页面、重命名、不同 DPI/压缩、裁剪、增强或内容转载。

剩余缺口应精确描述为：CSV 能回溯到作者原始**图像路径**，部分路径带文档 UUID 或可读文档名以及页面编号，但没有原 PDF 内容哈希、可验证来源 URL、统一文档身份表或与本地 MMLongBench PDF 的身份映射。图像文件的 LFS SHA 是图像字节身份，不能代替原 PDF SHA。源路径可以支持以后取得来源后继续审计，本次没有凭 UUID、页码或未命中的文件名宣布 PDF 不重合。

公开数据与固定权重的关系也仍未知。本次 SFT 前 8 条中确有记录 ID `codevision_rl_597`；这仅是该公开数据版本中的字符串，不能据命名断言其真实来源、训练阶段，更不能推断固定 4B 实际使用了这条数据。公开数据重合与 checkpoint 训练成员关系必须分开证明；即使将来前者命中，也仍需训练消费清单确认后者。

本次直接 HTTP 获取约 12,360,259 bytes，均为元数据、映射 CSV 和两个 64 KiB 前缀；没有下载完整 59.2/18.7 MB 训练 JSON 或 GB 级图片集。未继续追索上游大语料或运行图像相似性检索。原 24 个正式题及 2 个接口题保持不变，不能凭这些阴性筛查将结果称为“训练未见 PDF 的独立泛化”。

可复核的小型检查结果：

- [HTTP 元数据请求与 SHA](/home/yzx/doct/artifacts/T057/overlap_metadata_followup/requests.json)
- [两个 JSON 前缀范围、SHA 与字段样本](/home/yzx/doct/artifacts/T057/overlap_metadata_followup/json_prefix_schema.json)
- [完整文件元数据与本地身份的机械比较](/home/yzx/doct/artifacts/T057/overlap_metadata_followup/file_identity_comparison.json)
- [CSV 字段、内容 SHA 与候选筛查](/home/yzx/doct/artifacts/T057/overlap_metadata_followup/mapping_schema_comparison.json)
- [全部 CSV 行与发布图像的一对一连接核验](/home/yzx/doct/artifacts/T057/overlap_metadata_followup/mapping_join_check.json)

以上五份小型回执已逐字节复制到仓库结果目录，见[便携回执目录及 SHA 索引](/home/yzx/doct/mpdoc-lab/research/results/T057/preparation/overlap_metadata/sha256_index.json)。索引记录原 ART 路径、文件大小及 SHA；原 ART 链接保留，CSV 和完整文件列表未复制。
