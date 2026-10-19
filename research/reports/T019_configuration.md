# T019 QA执行配置对照（阶段一交付，后续追加实测）

证据分级：H=历史请求，L=历史服务/运行日志，S=源码/留存脚本配置，P=当前服务实测，U=不可恢复。未显式设置不能解释为开启/关闭；同路径不能证明历史文件相同。当前探针不倒推历史。

| 项目 | legacy T002-R2 | 官方SimpleDoc T003 | T018 P1/P2 | T019当前诊断 |
|---|---|---|---|---|
| 模型/tokenizer | S:Qwen3.5-9B本地路径；L:vLLM .30.0；逐请求revision/hash U | 同路径，官方代码d31a960；逐请求hash U | 冻结本地权重/模板hash，L:vLLM .30.0 | P:17份模型/词表/模板hash已记录，Qwen2Tokenizer / tokenizers0.23.2 / transformers5.17.0 |
| chat template | 未记录实际渲染；历史文件版本U | 同左 | 冻结chat_template.jinja默认追加`<think>`，未覆盖；渲染未逐请求保存 | 直接服务tokenize确认true/false/省略后三种前缀 |
| thinking请求/生效 | S:未覆盖；历史HTTP与最终生效U | S:未覆盖；历史HTTP与最终生效U | H:QA未覆盖；S+冻结模板支持默认thinking前缀，实际content含思考/</think>可核查 | 显式chat_template_kwargs.enable_thinking=true/false；不得prompt模拟 |
| 服务启动 | 留存serve_qwen35.sh:65536/.90/GPU0；早期L另有32768；缺逐请求绑定 | L与报告65536/.90；缺全部进程与题绑定 | 已存runtime/sessions：65536/.80/GPU1，max-seqs4/batched8192/13图；早期共享卸载4取消分开保存 | 新owned进程8042，65536/.80/单空闲GPU1，4并发/8192批/13图，无reasoning parser |
| QA输出 | S:2048（检索4096，二者不同） | S:2048（检索32768） | H:2048 | H:A/C2048；B/D16384，正式判分前冻结 |
| 输入/剩余 | 历史QA payload、usage U，不能算剩余 | 同左；部分text缓存历史状态U | H:每次usage；65536−prompt；当前text缺失统一原回退 | P:两模式实际2644–28438，剩余37098–62892，均可容16384 |
| 思考/最终字段、预算 | S:只读取message.content；原QA响应未存，字段行为U | 同左 | H:完整原JSON/usage；不拆reasoning parser，content混合 | 无parser；服务实测字段，thinking和最终共用max_tokens，usage原样保留 |
| 进裁判链 | message.content→postprocess_answer→final_answer→process_item优先final/processed，否则ori_response备用抽取 | 同链，官方源码hash/差异单列 | 同链；原raw保留 | 原逻辑主列；同raw修正另列，原评测代码不改 |
| 边界处理 | first answer→NA→visual→query/notes→首个Answer:→原文；不排思考；无闭标签end=-1丢末字符；无返回no_response | 同代码行为，历史每题是否触发U | 可从raw复算，主分不重写 | 预定义协议完整/思考未完/误取span，验证边界病例 |

来源与哈希将存 results/T019/history_audit.json / evidence/；原始历史预测与评分不变。

## 当前实测（正式判分前）

- Qwen3.5-9B；vLLM **0.30.0** / transformers **5.17.0** / torch **2.13.0** / openai **3.19.2**；官方当前客户端环境transformers4.50.3/openai2.33.0，仅为当前环境观察，历史版本未锁定。17份模型/词表/模板文件SHA256见history_audit.json。
- `/tokenize`三题逐项确认false前缀为`<|im_start|>assistant\n<think>\n\n</think>\n\n`，true及省略为`<|im_start|>assistant\n<think>\n`。6次实际生成通过：true均返回思考结束标记，false无生成think标签。不是用prompt模拟。
- 无reasoning parser。返回message有`content`、`reasoning`等字段；当前reasoning=null，思考与最终内容都在content。usage.completion_tokens为整个生成，completion_tokens_details=null，不能虚构分开的收费量。容量预检的tokenize.count和生成usage.prompt_tokens逐一相等。
- 当前vLLM源码get_max_tokens取`min(上下文剩余,请求上限,模型覆盖上限,平台上限)`；确有隐性压低风险，因此正式160种输入逐一验证上下文足够。源码/实际参数与请求共同核对，不以请求上限冒充实际生成余量。
- T018完整320次QA raw离线审计（不新增调用）：148 length，121未见思考结束，168有最终闭合终答；原抽取起点在思考区240，50未闭合标签截段。该计数按预定义边界，不等于240条事实错误，病例另查。
- T002/T003留存final_answer中分别417/354含`</think>`，说明确有思考片段进入部分历史留存预测；没有历史raw不能重建每条thinking开关、完整性或finish。不能将T019开关探针倒推为历史全部开启。

接口与边界定义见extraction_contract_cases.json、toggle_gate.json；历史服务证据见historical_service_evidence.json，原QA/评价函数未修改。

参考官方接口说明：[vLLM reasoning outputs](https://docs.vllm.ai/en/stable/features/reasoning_outputs/)、[Qwen3.5 vLLM recipe](https://github.com/vllm-project/recipes/blob/main/Qwen/Qwen3.5.md)。这些说明用于定位接口；本轮结论依据本地已安装0.30.0源码、实际tokenize与HTTP返回，不以在线新版本说明替代本地证据。

## 进一步执行链证据

T018 `ablation/native_model_inventory.json`与本轮17份文件hash全部一致，含四片权重、词表/tokenizer及模板；见t018_model_compatibility.json。结合T018实际未覆盖kwargs的QA请求、无模板覆盖的服务参数和raw，支持T018默认thinking路径，而不是从T019探针倒推。T002/T003仍无对应逐请求历史模板pin。

两pipeline均从chat_history逆序取最后一个ReasoningAgent消息，JSON解析取final_answer（JSON失败时保留整条reasoning_reply）；所以query_update返回的tuple先成为JSON list，裁判将list按Python字符串格式嵌入提示。原postprocess优先首个answer标签，其后才NA/visual/query；非闭合标签end=-1、无标签则Answer:或整段原文。evaluator取非空final_answer或processed_response；均空且有ori_response才用备用抽取，之后将空值归一为''。T019没有添加ori_response，以保证原主抽取空值不会被第二次备用抽取替换。源函数/evaluator未变。

历史服务日志时间窗补核：32768记录仅10月3日18:47–18:50，属于短检查，不能绑定10月4–5日R2；65536记录覆盖10月7日14:25至10月9日11:09，与官方部分运行窗相符，仍无完整逐题进程绑定。留存脚本当前内容不能补作历史HTTP证据。见historical_service_windows.json。

## 最终容量与错标签核查

T018留存320次QA的实际prompt为1073–39142，65536下剩余26394–64463，全部可容2048；不能据此恢复T002/T003的历史输入或finish。当前全部320正式请求usage与160种tokenize相等，实际输出上限未被剩余上下文压低。

160种正式模板前缀逐一通过，false160条均先输出提示要求的scratchpad、无生成think开标签；14条误用think关闭scratchpad，导致strict_v0误丢真终答。原/strict_v0不改；同raw最小修正repair_v1另列，0生成、1新裁判，其余319精确复用。关闭模式不等于删除可见分析，也不能只搜索think关闭标签判定模式。原字段与完整边界记录见delimiter_audit.json及T019_delimiter_repair.md。
