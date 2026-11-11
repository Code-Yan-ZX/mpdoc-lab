# T060：八方向实现与批量执行（运行中）

八个候选已实现为23个独立方法/对照条件，统一入口为scripts/t060_launch.sh。66项CPU测试通过；两个关系压缩选择头已实际训练；等变训练的128训练对/32测试对、图像和全量编码已准备并封存。

90不同PDF分2接口/32训练/16校准/40开发留出；选择不使用历史正确性。自然题保留Qwen3.5-9B和原gpt-6-luna/add_notanswerable。当前只完成代码、CPU训练与数据检查，尚无新GPU问答或LoRA训练成绩。

2026-11-11 23:51左右（Asia/Shanghai）已在tmux会话t060_batch实际执行启动脚本。其他用户任务占用GPU1/2各28196MiB，本轮controller分别等待33580/36864MiB空闲且稳定60秒，之后自动完成接口、64步双条件训练、自然留出推理、standing评估和配对报告。等待包括在18小时总截止内；截止为2026-11-12T17:51:40.030950+08:00。

实时状态见results/T060/controller_state.json；启动检查见launcher.log；冻结代码/数据/配置见plan.json；准备验证见preparation_manifest.json。原始大wire、图片、训练adapter保存在/home/yzx/doct/artifacts/T060。

实验结算程序会更新本报告。当前不能把尚未运行的实验写成正结果或负结果。
