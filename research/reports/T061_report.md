# T061：十个继承式创新原型的受控开发小试

已实现十项候选，每项保留匹配对照。五条基线是本地预算适配；DocAtlas官方harness未执行，DocPilot未使用课程训练策略，不能把本表称为完整官方复现或SOTA。

固定正式集 24 个不同PDF；生成 0/600；标签 0/600。
未结算的裁判项不填0、不报告部分准确率。已知执行失败按原合同记0。

| 条件 | 已生成 | 已结算 | 正确 | 准确率 | 已知失败 | 逻辑调用 |
|---|---:|---:|---:|---:|---:|---:|
| b_simpledoc | 0 | 0 | — | 未结算 | 0 | 0 |
| b_docmemo | 0 | 0 | — | 未结算 | 0 | 0 |
| b_doclens | 0 | 0 | — | 未结算 | 0 | 0 |
| b_docatlas_protocol | 0 | 0 | — | 未结算 | 0 | 0 |
| b_docpilot_prompt | 0 | 0 | — | 未结算 | 0 | 0 |
| r1_sum | 0 | 0 | — | 未结算 | 0 | 0 |
| r1_minimax | 0 | 0 | — | 未结算 | 0 | 0 |
| r2_rrf | 0 | 0 | — | 未结算 | 0 | 0 |
| r2_quota | 0 | 0 | — | 未结算 | 0 | 0 |
| r3_open | 0 | 0 | — | 未结算 | 0 | 0 |
| r3_scope | 0 | 0 | — | 未结算 | 0 | 0 |
| r4_neighbor | 0 | 0 | — | 未结算 | 0 | 0 |
| r4_closure | 0 | 0 | — | 未结算 | 0 | 0 |
| r5_zoom | 0 | 0 | — | 未结算 | 0 | 0 |
| r5_context | 0 | 0 | — | 未结算 | 0 | 0 |
| r6_fixed | 0 | 0 | — | 未结算 | 0 | 0 |
| r6_adaptive | 0 | 0 | — | 未结算 | 0 | 0 |
| r7_vote | 0 | 0 | — | 未结算 | 0 | 0 |
| r7_witness | 0 | 0 | — | 未结算 | 0 | 0 |
| r8_language | 0 | 0 | — | 未结算 | 0 | 0 |
| r8_union | 0 | 0 | — | 未结算 | 0 | 0 |
| r9_language | 0 | 0 | — | 未结算 | 0 | 0 |
| r9_typed | 0 | 0 | — | 未结算 | 0 | 0 |
| r10_append | 0 | 0 | — | 未结算 | 0 | 0 |
| r10_transaction | 0 | 0 | — | 未结算 | 0 | 0 |

| 创新对照 | 救回 | 损失 | 净差 | 95%配对区间(pp) |
|---|---:|---:|---:|---|
| r1_minimax − r1_sum | — | — | — | 未结算 |
| r2_quota − r2_rrf | — | — | — | 未结算 |
| r3_scope − r3_open | — | — | — | 未结算 |
| r4_closure − r4_neighbor | — | — | — | 未结算 |
| r5_context − r5_zoom | — | — | — | 未结算 |
| r6_adaptive − r6_fixed | — | — | — | 未结算 |
| r7_witness − r7_vote | — | — | — | 未结算 |
| r8_union − r8_language | — | — | — | 未结算 |
| r9_typed − r9_language | — | — | — | 未结算 |
| r10_transaction − r10_append | — | — | — | 未结算 |

## 复现与局限

统一入口：`bash scripts/t061_launch.sh`；分析：`python -m src.t061.analyze`。协议见 `research/protocols/T061_ten_ideas.md`，冻结输入和代码见 `research/results/T061/plan.json`，完整逐题结果与请求账本保留。

所有样本均为已历史曝光的MMLongBench开发数据。没有以旧正确性选题；十项探索同时报告，未进行外部确认。
机器迁移使原Python环境与评测凭据缺失；本批使用新建隔离环境与Transformers SDPA，和旧vLLM性能/格式有差异。
原T060因按48GB卡等待实际24GB资源而到期，无GPU QA/训练；本轮不覆盖或重命名其结果。
T061首版本9次HTTP400、0正式结果，两个服务均释放；R2仅修复多模态消息格式/HTTP错误分类及启动代理，算法/提示/成员不变。首版本成本和原wire保留，见results/T061/diagnostic_closeout.json；本表R2结果位于results/T061_r2。
程序引用匹配只证明字面出现，不能证明语义、完整枚举或条件适用。计数和计算的错误会按原裁判保留。
