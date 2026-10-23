# T029：pending中一条空白截断裁判的人工恢复与续接

2026-10-23 04:35 UTC，pending原评分器按未决规则停止。双卡生成继续；没有读取总体效果或选择新方法。root核实5231个物理裁判请求全部结算，唯一新增未决为mmlb-1045、replica1、c1n0o0q1，对应5226。HTTP调用成功，但finish_reason=length、公开content为空，512个completion tokens全部记作reasoning，不能解析评分。其prompt573、completion512、total1085均已报告；这与六条原HTTP/超时失败及其未知usage分别保留，不混称同一原因，不设分数0。

## 封存和原样一次恢复

原judging_pending原位封存：canonical11890行(11878有效/12条0095 null)，working16228行(16227有效/1条1045 null)，完整5231次账本、停止状态、未决sidecar和所有regular自有证据文件（排除仅作运行互斥的.pending.lock、judgments.lock、resolved_working_scores.lock）。root事件见`research/results/T029_r2/judge_pending_resume_incident.json`。旧pending进程已退出，不能重启其run或覆盖其日志。45份原科学source及pending所继承20份绑定不变。

新同层judging_pending_resume仅派生已有记录，不重生成。初始canonical为旧11890字节前缀加旧working第11879行起，合计16240行(16227有效/13null)。永久保存完整原working字节副本，初始工作流也逐字复制全部16228行(包含唯一1045 null)，并保留显式未决sidecar。prepare/check仅容许这一登记null；run必须等恢复完成、工作流全有效。不能在筛valid时丢失未决证据。原0095的17有效/12null/4待首评分区及其原payload均不动。

新增API前冻结新source/本协议/事件/旧pending全部封存字节、原生成与评分合同和资源绑定，并由独立代理检查实际prepared-view。root明确启动恢复时，只允许对原5226的同问题、GT、预测及完整payload做一次调用，新ID5232；原gpt-6-luna、原评价提示、max_tokens512、temperature0、add_notanswerable、SDK重试0、等待600秒均不变。接受任何原规则下有效0/1；禁止加输出预算、改题、换裁判、按正确性选标签或自动重试。

任何HTTP错误、无响应、再次截断、无效评分立即停止并保留原始响应/成本，不自动续发其他请求或继续普通评分。HTTP错误原正文只存私有ART，0600/目录0700，公开记录仅元数据/hash/路径；成功HTTP的真实响应仍留完整原账本。

若本次响应有效，只在派生视图替换1045这一条null，保存原行hash/行号/key/GT/终答/生成指纹/原payload及新请求绑定。其他16227有效行和12条0095 null逐字不变。有效working达到16228行；原父working、canonical与账本不修改。

## 普通1090题继续与停止边界

恢复独立核查通过后，root另行启动普通续接。沿用原grade的ready、execute、分组复用、判分/抽取及同payload600秒执行逻辑，只初始化新目录和新的有效working；选择范围仍是原1090题/31798个非0095 key，preallocation guard仍禁止0095。新普通请求从5233顺延，不重评已有有效标签，不复用被排除的首段928标签，不重跑任何固定基线。

如再出现其他新增未决，原批次结清后停止，完整保留有效/未决working和sidecar。不能因working筛选而遗失null。正常1090完成时，canonical应为31827行(31815有效/12条0095 null)，working31815有效，仍有0095四个r3待首评。只标awaiting_manual_0095_recovery，不分析、不冒称完整评分或DONE。

## 后续合同与成本

未真正prepare/API的final和bounds备用工具可公开修订为继承旧pending及resume双祖先；旧source-only receipts原位保留并由新版本明确替代。原已运行的生成/grade/pending科学代码不能改。新的最终实际prepared-view仍须独立检查和freeze推送先于其API；0095原允许恢复次数不因本事件增加。

终审中5226单列为“HTTP成功但评分不可用”。成功响应验证投影可明确排除其两条start/end事件，连同原六失败共七个不可用请求，但完整真实账本必须全部保留计成本；5226已知1085 tokens必须按实际usage计入，未知usage仍仅原六条，不能全部当未知或漏记token。各层复制前缀只计一次。

5226本身已在原任务调用上界内；新增这一次人工恢复使保守R2上界30770+既有额外3+0095未来最多3+1045本次1=30777，含父段280为31057。硬限制R2裁判31720/全段32000、生成40000、每卡累计48小时均不变。若本次恢复失败，暂停并单独核查，不能擅用仅适用于0095的三未知变量附录处理1045。
