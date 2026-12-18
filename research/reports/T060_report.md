# T060：八方向实现与批量执行（资源等待超时）

八个候选已实现为23个独立方法/对照条件，统一入口为scripts/t060_launch.sh。66项CPU测试通过；两个关系压缩选择头已实际训练；等变训练的128训练对/32测试对、图像和全量编码已准备并封存。

90不同PDF分2接口/32训练/16校准/40开发留出；选择不使用历史正确性。自然题保留Qwen3.5-9B和原gpt-6-luna/add_notanswerable。当前只完成代码、CPU训练与数据检查，尚无新GPU问答或LoRA训练成绩。

2026-11-11 23:51左右（Asia/Shanghai）已在tmux会话t060_batch实际执行启动脚本。本轮controller分别等待GPU1/2空闲33580/36864MiB且稳定60秒；等待包括在18小时总截止内，截止为2026-11-12T17:51:40.030950+08:00。

2026-11-18离线复核发现：controller已于2026-11-12 17:51:44.910（Asia/Shanghai）结束，状态为`needs_attention`。训练和推理分支均记录`GPU resource queue deadline reached`，结算与分析分支记录`Batch deadline reached`。准备清单明确`gpu_training_started=false`、`model_inference_started=false`，未找到自然QA输出、standing标签或LoRA训练成绩。原报告“运行中”落后于实际状态，本次据控制记录修正；没有重启任务。

实时状态见results/T060/controller_state.json；启动检查见launcher.log；冻结代码/数据/配置见plan.json；准备验证见preparation_manifest.json。原始大wire、图片、训练adapter保存在/home/yzx/doct/artifacts/T060。

本次离线审计保存在results/returned_eval_20261118。两个CPU选择头只验证合成候选判别，不等于自然QA成绩。八方向的GPU实验尚未执行，不能作有效或无效的结论；若后续重启，需单独记录新运行的资源安排和截止，保留本次超时记录。
