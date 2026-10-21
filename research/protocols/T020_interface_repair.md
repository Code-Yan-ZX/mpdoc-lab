# T020 正式判分前的共同接口修复记录

不改样本/证据预算/采样/16384候选，不看正式准确率（至修复结束没有任何正式答案判分）。保留每版原始HTTP及失败。

1. smoke_v1在服务未就绪发4请求，均ConnectError。增加health前置；成本含4次。
2. smoke_v2三个普通输入能终答，但13图缺证据输入仍返回query_update。检查容量终答前误启动A/R；发现后取消自建client进程，保留6条已完成preformal_v1_AR，不进入正式统计、无判分。4个在途请求取消，usage/finish未知；总token只能报已知响应下界，不能记0。服务未终止/重启，原进程所有权核验后仅取消自建client。
3. smoke_v3宽regex允许scratchpad含任意标签，13图时可能继续旧query输出/长生成。该版本保留，不作方法结果。另单独format_probe_v4用相同13页/问题证实窄regex能生成完整not_answerable。
4. 最终reader-v3、smoke_v4：统一窄结构 `<scratchpad>[^<]*</scratchpad>\s*(?:<answer>[^<]+</answer>|<not_answerable>[^<]+</not_answerable>)`。保留SDP语义模板，形式约束关闭旧query终点，禁止分析段内嵌标签及小于号；这会改变生成分布，所有正式臂共同适用，不能声称历史QA的精确复现或更优配置。
5. parser终答边界扩展为大小写一致处理分析标签，排除query_update/notes/visual_query内部伪answer，保留T019错结束标签最小修复；只有最后一个分析外完整非空answer/NA可送判。length有完整终答正常判；无终答独立execution_zero_v1计0，裁判原值保存。裁判无效不自动冒充执行失败，标unresolved并阻止报告。

正式前重新冻结reader源码、配置、模型文件hash及协议。旧pilot调用、未返回usage、health-only失败和修复成本全部列入本轮，禁止从旧pilot得分挑参数。正式A/R/O及后续Q/G/C一律新label/同一reader-v3。导航C/G调用相同schema预算，Q无selection调用的差异如实单列。
