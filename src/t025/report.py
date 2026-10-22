"""Render the evidence-path report from completed, audited fixed-label counts."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T025'
def read(name):return json.loads((OUT/name).read_text())
def counts(v):return f"{v['local_wins']} | {v['local_losses']} | {v['net_local']:+d}"

def main():
    s=read('summary.json');a=read('audit.json');d=read('derived_views.json');sr=read('summary_resource_audit.json')
    assert a['passed'] and a['complete'] and s['reviewed_cases']==224
    names={'execution':'未形成有效终答／执行','source_integrity':'资源身份妨碍核查','answerability':'不可答前提、实体及范围','find':'必要事实未进候选','select':'必要事实在候选、未提供给QA','read':'事实已提供、读取分歧','use':'事实已读出、使用分歧','unknown':'事实或评分解释边界，无法确定'}
    table='\n'.join(f"| {names[k]} | {counts(s['primary_stage'].get(k,dict(local_wins=0,local_losses=0,net_local=0)))} |" for k in names)
    branches=s['earliest_input_branch_groups'];executions=s['execution_failure_groups_independent_of_review']
    ex_table='\n'.join(f"| {title} | {counts(executions[key])} |" for key,title in [('navigation_only','请求继续检索，未再QA'),('length','输出length，无有效终答'),('stop_format_rejection','stop但结构／标签不合法')])
    in_table='\n'.join(f"| {title} | {counts(branches[key])} |" for key,title in [('same_candidates_summary_text','同候选、同呈现页，页摘要文本不同'),('same_candidates_summary_availability','同候选，空摘要导致呈现页也不同'),('candidate_set_and_summary','候选集合与摘要均不同')])
    secondary='\n'.join(f"| {name} | {counts(v)} |" for name,v in d['execution_secondary_single_stage_nonadditive'].items() if v['n'])
    unknown=s['primary_stage'].get('unknown',dict(n=0,net_local=0))
    selection=s['primary_stage'].get('select',dict(n=0,net_local=0))
    report=f'''# T025：224题逐题复核，净赢36题的收益与损失路径

- Status: DONE
- 初始224证据包／机械比较代码提交：`75bfda9`；最终复核与汇总代码以 `research/results/T025/publication.json` 的发布提交为准，逐文件hash见 `artifact_manifest.json`。
- 本轮新增生成0、裁判0、embedding检索0、GPU调用0；只读保留轨迹、原PDF与CPU渲染。固定T021-v2未重跑、未重抽、未改分。

## SUMMARY

**已完成130题本地赢、94题本地输的全部224题核查。最明确的总分来源是：有效终答完成路径净+17题；双方都完成作答后净+19题。** 进一步按原文与真实QA输入分解如下表。选页类共{selection['n']}题、净{selection['net_local']:+d}题；不是把候选rank变化直接当作找页收益。

**本地系统的实际方法身份已确定：普通legacy SimpleDoc流程，复用DocMemo预处理页摘要和top30缓存，并有真正9页cap；另一plus/verifier入口未运行。** 本轮确认官方SD复现沿用的那批摘要存在271页字面模板残留和12页空摘要，并核实具体的“摘要／页锚→选错页→继续检索耗尽”链。它是历史实现与输入产物质量差异的证据，不能命名为新提出的DocMemo记忆模块或其他创新模块收益。

本轮回答的是**固定36题净差沿哪些轨迹产生**，没有用新生成去估计“更换某一个组件，准确率必然改变多少”。T023摘要交换、T024候选交换均未确认稳定独立收益；本次逐题路径证据不替代这些控制实验，也不意味着已证明组件效应为零。

## RESULTS

### 固定成绩与逐题账本

T021-v2全1091题：SD628、SDP664，净差36题／3.30pp；双方正确534、双方错误333、分歧224。分歧集合由原分数唯一决定，保留原dataset_index顺序，含22赢／23输的真实NA题；没有删除异常、输题或解释困难的病例。正确性只用原gpt-6-luna判分及既有执行失败0，人工与子代理只添加路径注释。

真实NA净−1题；可答题108赢／71输、净+37。因此本轮全量净优势来自可答题路径，不能归给更多NA获分。

下表互斥，按冻结规则先记执行失败，再定位可答性／找／选／读／用；**净差合计严格为36**。执行项是确定的终态记分路径，不冒充所有题的最早语义根因。NA缺少标注页本身不算找页失败。

它只覆盖结果相反的224题，未诊断共同错333题或共同对534题，不能外推为全1091题各阶段的失败率或召回率。

| 原胜负对应的首个可证事实／执行瓶颈 | 本地赢 | 本地输 | 净差 |
|---|---:|---:|---:|
{table}
| 合计 | 130 | 94 | +36 |

逐题可读表：[case_paths.csv](../results/T025/case_paths.csv)；完整证据注释：[reviewed224.jsonl](../results/T025/reviewed224.jsonl)。每条均有双方原始输出逐字引用、真实候选／QA物理页、原文事实与位置、first_behavior_difference、限制和hash。`unknown`的{unknown['n']}题保留原分但不强塞归因。

### 第一次输入分叉，与胜负瓶颈分别统计

全部224题在首轮检索请求的页摘要区域已经不同；区域之外的提示、实际采样和请求参数224/224相同。候选集合144题相同、80题不同。候选rank虽224题均不同，但模型按数字页码接收摘要，不能把rank差等同输入页顺序差。

| 最早实际输入分叉 | 本地赢 | 本地输 | 净差 |
|---|---:|---:|---:|
{in_table}

同候选144题中11题因官方空页摘要被跳过而呈现页不同，其余133题呈现顺序相同、文本不同。实际QA图像页集合相同{d['same_qa_image_page_set']['n']}题，但完整QA请求相同0题，不能称这些题为完全相同输入下的随机波动对照。两边同一物理页的实际PNG内容hash均相同。全部1344个旧请求实际没有发送seed；配置文件中有seed不能当作已控制了生成随机性。所选224题的旧请求均发往同一8044服务，未混入后来GPU2服务差异。

严格`find`归因本轮为0：没有确认“必要事实在败方候选外、赢家实际依靠独有检索事实获分”的病例。候选集合差异仍可能通过干扰页影响后续选页；因此不能从该0推出缓存候选的因果效应为0。

### 有效终答路径：+17的具体含义

42题是官方失败而本地有效终答并获分；25题是本地失败而官方有效终答并获分。另157题双方有效终答，其中88赢／69输、净+19。前者进一步拆分：

| 原失败终态 | 本地赢 | 本地输 | 净差 |
|---|---:|---:|---:|
{ex_table}
| 合计 | 42 | 25 | +17 |

全部224题每侧都是原检索→一次QA→末次检索，共672个旧调用／侧。末次检索之后没有第二次QA，不能把其后来选到的页算作已阅读、补事实或得分来源。本轮没有重新抽取终答、放宽parser或把字面answer／NA标签升级为合法输出。执行相关主项里的已核实次级线索如下，**同一病例可重叠，不能再加到+17或上表净差上**：

| 执行失败中的次级语义线索 | 本地赢 | 本地输 | 净差 |
|---|---:|---:|---:|
{secondary}

本地9页上限在20题实际删掉了已选页：5赢／15输，净−10仅是共现账本，不是cap消融效应。0010的必要第22页、0025的续页19/20、0713的10/14等确有被截掉的事实；0304虽然也删了附录页，真实QA概述／正文仍提供所需图号范围，不能凭页号缺失断言没见事实。

### 已确认的摘要资源差异

两批都覆盖135文档／6522页。精确搜索三类字面模板，官方SD复现资源检出271页、涉及81文档，空页12；本地DocMemo资源相同模板0页、空页0。**相同模板0不代表本地所有摘要都正确**，该扫描也不覆盖所有质量缺陷。224题中117题的官方首轮实际wire有这些模板，69赢／48输；逐页在原请求中再次确认字面标记，不能把它们的净21说成模板造成的获分，更不能算36题的解释比例。

保留预处理代码显示：DocMemo路径会追加非空PDF文字、显式关闭原生thinking并保存完整返回；SimpleDoc路径默认不追加PDF文字，并截取首对summary标签。模板提示本身相同。这是输入组织与输出保留规则差异；历史摘要生成的每页完整raw未保存，故不能确定每个模板由生成失败、回显还是截取造成，也不能断言当时存在一段正确摘要被丢弃。详见 [summary_resource_audit.json](../results/T025/summary_resource_audit.json) 与 [T022来源报告](T022_SDP_provenance.md)。

### 能核回原文的具体链

| 病例 | 原文与真实请求证据 | 分叉与结果 |
|---|---|---|
| 0029，本地赢 | 目标物理98页在双方候选；官方该页摘要是字面模板，本地摘要描述文件大小表。原图两个最小文件555和8704。 | 官方选105/106，QA请求继续找98后耗尽；本地QA98算9259。主execution、次select，已确认具体输入产物缺陷与导航路径关联。 |
| 0946，本地赢 | 必要物理9页在双方候选首位；官方摘要为字面模板，本地摘要定位Top Ten Shareholders表。原表前三项26.39%、12.70%、11.93%。 | 官方漏选9，转股东服务页后请求继续检索且无终答；本地QA9求和51.02%。这是另一份PDF上的摘要／选页／停止路径证据。 |
| 0648，本地赢 | 物理10页确为3.4 Multi-Agent Debate，双方候选都有。 | 官方导航误称3.4为训练阶段修正，漏选10；QA察觉节号冲突仍信摘要答6。本地QA10交叉核对答2。主select、次use。 |
| 1015，本地赢 | 双方QA均已见36页营业利润6708和40页折旧摊销1781。 | 官方仍按摘要提示寻找假设的额外reconciliation，未形成终答；本地完成6708+1781=8489。主execution、次use，不能写成补到新事实。 |
| 0010，本地输 | 本地导航已选择必要22页，但它排在9页cap之后；官方实际QA包含22。 | 本地缺关键人口交叉表而丢分，定位为实际选页截断。 |
| 1057，本地输 | 双方QA40已给现金及等价物20522、负债103601；本地又见含有价证券30986的宽口径。 | 本地raw先读出20522，后依摘要提示改用30986，答.299；官方用20522答.198。主use。 |
| 1089，本地输 | 双方QA104均给衍生资产146、负债53，本地raw也已算出净93。 | 本地受摘要netting提示影响，最终改为仅负债抵销后15；官方答93。主use，不能因本地未看105就归select。 |

未知类也有具体证据：1006双方同图、同认Feature4未标出，却都先说缺1项，旧标签一对一错；0677双方都读到3 compulsory courses和4 compulsory modules，差在是否含必修轮转。0719／0768等双方核心事实也相近。保留这些边界，**既不改成新的人工正确率，也不把旧分差自动称为阅读能力提升**。

## 可复算、成本与审计

```bash
# 只读CPU核查；没有生成／裁判客户端
python3 -m src.t025.audit
python3 -m src.t025.summary_resource_audit
python3 -m src.t025.export
python3 -m src.t025.report
```

| 核查 | 结果 | 输入／输出 |
|---|---|---|
| 固定分数身份 | 全1091题、2182条SD/SDP旧评分绑定通过 | `source_and_score_audit.json` |
| 请求／响应 | 448份原trace、1344旧请求＋1344旧响应hash核验，0新增调用 | `packet_index.jsonl`、`packet_setup_completion.json` |
| 原PDF身份 | 分歧集112份原PDF均可核；两份已知资源异常不在224题中，没有按此删题 | `source_and_score_audit.json` |
| 逐题独立审计 | {a['assertions']}断言通过、224唯一review、{a['counts']['original_quotes_checked']}条原输出逐字引用、{a['counts']['visual_evidence_references']}个原图引用 | `audit.json` |
| 保护旧资产 | 2613文件hash全不变；没有修源码、改旧分或重跑固定基线 | `baseline_snapshot.json`、`audit.json` |
| 独立长轨迹补阅 | 3179断言通过；另核尾30题60次末导航未续QA、26长QA可无损还原并匹配原hash | `root_tail_unused_navigation_audit.json` |

大请求包、原PDF全文及原图留在 `/home/yzx/doct/artifacts/T025/`，小证据与逐题表提交仓库；原请求路径和hash均保留。阶段统计是可追溯注释后的计数，不是新增裁判。临时CPU渲染环境路径尝试失败后使用原有mpdoc环境／已存QA图，未改变任何实验输入。原有T010/T014未提交文件保持原状。

## DEVIATIONS

无样本、评分、预算或方法偏离。为并行完成，root协助复核B/C各15题，A复核者再协助B末4题，仍按原75/75/74数据分片合并、保留reviewer与hash；不改变三份数据任务或排序。`qa_text_fact_exposure`补充记录必要事实通过真实QA文字而非图像提供的情况，避免页号交集误判；不改变既定分类规则。未知与执行失败均保留，没有排除或新评。

## ANOMALIES

271页模板、12页空摘要；67题执行0的终态差异；部分有相同事实但旧标签分歧，均按上文分层保留。已知原PDF异常未落在这224题。没有本轮API失败、未决判分或新GPU会话。

0705另有文件内容范围限制：保留PDF实际20页，目录却列到21–23；当前20页可核Figure1–12，不能证明完整出版物尾页没有其他图。官方看完当前20页后仍要求不存在于该文件的尾页，本地只看1–9、依概述完成12；它归execution／次use，不能据此声称本地完整读图更强。

## OWN ANALYSIS

论文目前可以明确写：**本地实现是legacy SimpleDoc加DocMemo来源离线页摘要／缓存等工程差异；固定净差的主要正向路径为有效终答完成+17、选页+13、读取事实+7，使用事实净−2，另unknown净+1。** 已证实某些官方侧摘要产物缺陷会出现在具体漏选链中，本地也存在cap漏页、图例误读、被摘要引导错误使用事实的反向损失。不能将全部差值归给候选缓存、摘要密度、记忆模块或某个未运行的plus模块。

若“优势来源”指这36分从哪一步记出来，本轮已给出完整逐题账本；若指一个可作为创新点的独立组件及其可重复因果增益，现有实验尚不支持该主张。没有因此自动启动下一轮实验、新方法或固定基线重跑。

## QUESTIONS

无需要用户补充才能完成本任务的信息；本次到逐题核查、归档和推送为止。
'''
    (ROOT/'research/reports/T025_report.md').write_text(report)
    print('Wrote research/reports/T025_report.md')

if __name__=='__main__':main()
