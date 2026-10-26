# T041 — 修复序列化接口后实际检验来源绑定的可执行回答

用户2026-10-26在T040已停止后明确授权：“跑了看下这个创新点是不是可行呢”。
本轮是独立的新实验，不回写T040，不将旧失败改成成功。原4次模型调用、384.592220秒
GPU及全部开发暴露保留，T041成本单列。该授权允许修复接口后继续真实QA，不要求用户
为可逆的实现修复再次确认。研究假设未变：精确来源数字引用约束能否提供普通PoT之外
的自然QA增益。PoT、GBFR等直接前作和T034既有抽取的边界沿T040报告，不另称新算法。

## 固定数据和输入

完整采用T040已封存的38道/38物理PDF：2interface、4dev、32formal。不是重新选样，
不根据GT、原预测、失败或源数字可用性补删题。所有样本都曾参与历史开发，不是独立
确认；T040仅暴露第一interface题A/B内容，无C、dev或formal生成。本轮不打开T037
封存正式答案。同原问题、完整native GT、148张150dpi RGB原页、原顺序和数字库存。
复制cases/labels/native_label_adapters保持原字节和SHA，PDF/原生解析/图像从原不可变
T040 artifact路径只读复用，selection元数据保留原T040身份并写新的adoption收据。

三臂A直答、B普通受限PoT、C严格来源引用PoT，公共原文/图像完全一致。沿用T040的
原生数字为空时C=B完整payload/响应/裁判中性别名规则：formal10、dev2；其余严格C，
不设置结果驱动回退。主分母32，来源机制适用22；全部保留。只允许未显示/不存在的
ref失败，不伪造OCR。C源引用只证明数字出处，不证明实体、年份、行列或计算口径。

公共文字上限49152 tokens、visual65536、8图、context131072、max output8192。
与T040相同固定轻量tokenizer/Jinja和processor尺寸逻辑；本轮再计数，不悄悄截断
源信息。Qwen3.5-9B本地同权重，temperature=.1、top_p=.001、seed40001、thinking=false。
一次调用/physical payload、并发1、timeout300秒或更短的剩余资源预算。实际tokens、
延迟和服务占用单列，不声称实际FLOPs相等。三臂本轮全部重新生成，不拿旧A当新对照。

## 首次调用前的窄接口修复

T040拒绝JSON numeric literal，虽然它与Decimal字符串表达同一个数。本轮B叶接受
字符串、JSON整数及有限JSON十进制数；parse_float用Decimal精确解析，不经binaryfloat。
仅literal叶规范化，ref仍非空字符串；bool/非有限值/过大指数和资源上限仍拒绝。C仍
禁止任何literal叶，无论它是字符串还是数值。B/C同解释器、算术、单位与格式化规则。
提示明确表示兼容，其余实体/条件/范围要求及示例不按QA结果调整。

源码、实际payload、输入/原GT、模型库存与本协议在首次T041调用前冻结。仅允许提前
发现的技术实现缺陷修正，所有尝试留痕；进入实际推断后不调提示、算子、样本、阈值。

## 必须实际完成的固定QA与判分

interface6logical各一次，取消技术重采样，physical cap6。检查HTTP200、预期model、
唯一choice、stop和content字符串的wire envelope；全部结清才继续。合法wire内模型
终答/JSON/AST/schema/执行失败均保留显式0 overlay、单列失败原因，不因它们停止固定
formal或改版本。未知HTTP/服务问题、异常finish或不匹配model属于技术基础设施故障，
停止并保留未完成，不把它们包装成已评估错误。无自动重发或补采样。

所有正常执行的interface结果经未修改evaluation/evaluate_responses.py获得有效
gpt-6-luna判分；至少1个正常结果验证真实裁判接口，valid_judge_outputs=normal数，
其余known失败为0 overlay，不假装裁判标签。只观察接口、不用正确率调参，然后完整
运行dev12logical和formal96logical。formal一题失败也保留在32分母；不按格式筛题。
全研究生成上限114（实际无retry102physical），裁判上限114；dev/formal各payload
只一次。所有发请求前写durable reservation，原始wire先保存，未知请求禁止重发。

判分显式--model gpt-6-luna --add_notanswerable、512 tokens、temperature0、SDK
max_retries0，原提示/完整GT不变，数字0和支持的完整列表不丢失。原wire、finish及
usage保留，无效裁判不能记错误0。API key只从既有私有文件读取，不写日志/仓库。
任何代理不能替代QA裁判，只能机械复算和源认证。最终先grade dev后formal，保持
shared journal最终身份一致。模型服务完成生成即释放，不为CPU分析/最终判分占卡。

## 继续条件、机制认证与解释

主统计全32题A/B/C正确数、完成/格式/执行失败率，C−B和C−A胜负净差。
继续必须两比较均净增至少3、损失各对照原正确至多1；并至少3题三臂均正常、B错C对
的自然题经两位独立原页源审确认操作数复制/可证明单位转换/确定执行真实修复。
仅格式失败差异、引用存在、别名中性题不计机制修复。GT/实体/行列/口径不明为unknown。
数值门不过直接停止，不为了机制凑例或事后改输出。未做认证时修复数为null未评估。
门过只支持开发集小试可行，随后仍须独立文档确认及强同源PoT/SQL等对照，不能当SOTA。

## 资源、保护与结果交付

新study_start记录首次CPU准备附近的时钟，绝对8小时含准备、资源等待、运行、判分
和复核；T040不重置不隐去。最多一张GPU占用14400秒含加载/空闲/推断，退出预留60秒。
当前三卡均繁忙，CPU准备同时按显存检查等待，不占卡；首次任一卡满足32GiB free时
按最低index选择并冻结plan.config.gpu_id。选定后只用该卡，端口8042；不停止他人进程。
如果8h仍无资源，必须报告资源未就绪、正式未评估，不能假称正在推理。
除选卡外参数沿T040：utilization.55、seq1、batched2048、image8、cache.25、eager。
启动前再次查显存，保留4096MiB；进程身份和私有组、全模型SHA库存验证后只管理自有服务。

保护原148项资产及全部已跟踪T040源码、协议、结果、报告，SHA前后核对。原文、题目、
GT、图像、完整请求响应只留artifacts/T041或原只读T040；仓库只代码/哈希/匿名结果与
统计。报告区分模型格式0、有效裁判0、未决和未运行，记录本轮和此前成本。结案独立
重放分母、主比较、别名、资源与保护SHA，完成后更新STATUS、报告并commit/push。
