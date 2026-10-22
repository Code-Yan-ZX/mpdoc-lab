"""Render the complete T029 statistics as a reviewable draft (no API calls).

This formatter does not select an arm, change a score, or compute inferential
statistics. It refuses to format incomplete or unresolved experiment results.
The causal interpretation and evidence paragraphs still require human review.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T029'


def interval(values):
    return '[' + ', '.join(f'{x:+.3f}' for x in values) + ']'


def number(value):
    return str(int(value)) if float(value).is_integer() else f'{value:.3f}'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join('---' for _ in headers) + '|',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def render(metrics):
    if not (metrics['generated_jobs'] == metrics['scored_jobs'] ==
            metrics['resolved_scores'] == metrics['expected_jobs']):
        raise ValueError('The report requires every frozen job and score')
    effects = metrics['views']['full1091']['effects']
    for cost in metrics['costs'].values():
        if cost['unknown_request_ids'] or cost['orphan_end_ids']:
            raise ValueError('Unsettled physical requests cannot be reported as complete')
    if not all(e['complete'] for e in effects.values()):
        raise ValueError('An incomplete contrast cannot be reported as complete')
    n = metrics['cases']
    key_arms = [('同期SD', 's0c0p0'), ('仅换摘要资源', 's1c0p0'),
                ('SDP工作配置，无9页帽', 's1c1p0'),
                ('SDP历史形态，共同单次执行', 's1c1p1'),
                ('原生DocMemo，共同单次执行', 'docmemo_native')]
    key_rows = []
    for label, arm in key_arms:
        effect = effects['accuracy:' + arm]
        key_rows.append([label, arm, f"{number(effect['raw_net'])}/{n}",
                         f"{effect['effect_pp']:.3f}%",
                         metrics['execution'][arm]['failure_n']])
    pair_rows = []
    for name in ('work_minus_SD', 'work_minus_DocMemo',
                 'historical_like_minus_SD', 'historical_like_minus_DocMemo',
                 'cap_given_local', 'DocMemo_native_minus_commonC0'):
        e = effects['pair:' + name]
        pair_rows.append([name, f"{e['positive_cases']}/{e['negative_cases']}",
                          number(e['raw_net']), f"{e['effect_pp']:+.3f}",
                          interval(e['document_cluster_bootstrap95_pp']),
                          interval(e['document_cluster_bootstrap97_5_pp'])
                          if 'document_cluster_bootstrap97_5_pp' in e else '—',
                          f"{e['exact_two_sided_mcnemar_p']:.6g}",
                          f"{e['holm_adjusted_mcnemar_p']:.6g}"
                          if 'holm_adjusted_mcnemar_p' in e else '—'])
    old = metrics['historical_fixed']['correct_counts']
    work_sd = effects['pair:work_minus_SD']
    work_dm = effects['pair:work_minus_DocMemo']
    lines = [
        '# T029 Report — 全1091题双卡受控归因：SDP相对SD与DocMemo', '',
        '- Status: PARTIAL（数值已齐；因果解释、固定事实病例和独立终审完成后才改DONE）',
        '- 生成源码发布点：083b8ce；完整生成冻结见freeze.json；评分修订与冻结见grading_freeze.json。',
        '- GPUs used / wall time: GPU1、GPU2；两卡会话精确占用见runtime_completion_gpu1.json及runtime_completion_gpu2.json。', '',
        '## SUMMARY', '',
        f"原完整{n}题、29个唯一臂及192个端点重复均完成，共{metrics['expected_jobs']}逻辑结果与已决评分。",
        f"SDP工作配置相对同期SD净{work_sd['raw_net']:+.0f}题（{work_sd['effect_pp']:+.3f}pp），相对同期DocMemo净{work_dm['raw_net']:+.0f}题（{work_dm['effect_pp']:+.3f}pp）。",
        f"旧固定SD/SDP/DocMemo={old['sd']}/{old['sdp']}/{old['docmemo']}保留；新差值不作为旧净36/20的逐题反事实分摊。",
        '本轮测试既有实现与资源差异，没有开发新方法；摘要生产包内部的多个设置仍不由资源交换单独识别。', '',
        '## RESULTS', '',
        '所有主结果分母均为完整1091题、replica1。失败计零单列，未知判分未强制归零；本报告要求全部已决。', '',
        table(['端点', '实际臂', '正确数', '准确率', '执行失败'], key_rows), '',
        table(['对比（前者−后者）', '救/损', '净题数', '差pp', '95%文档聚类CI',
               '97.5%家族CI', '精确McNemar p', 'Holm p'], pair_rows), '',
        '两项主比较使用97.5% Bonferroni区间与两项Holm校正；其他对比和全部模块项为探索性逐项95%区间。文档聚类bootstrap为20000次，seed=20261029；同一视图的所有臂使用相同抽样。McNemar是未做文档聚类校正的传统配对检验，文档相关由聚类bootstrap区间处理；区间条件于本次已实现输出，不包含新seed或裁判随机性的全部变化。', '',
        '数值来源：[metrics.json](../results/T029/metrics.json)、[逐题分数和展开项](../results/T029/per_case_contributions.csv)。复算命令：`python -m src.t029.analyze`；独立核验：`python -m src.t029.independent_statistics`。', '',
        '### 相对SD：摘要S、候选C、9页上限P', '',
        'S1替换为DocMemo预处理的既有页摘要；C1替换为旧本地候选缓存；P1增加9页硬帽。其余原SD选页和QA代码、生成预算保持共同配置。S是生产资源包，不等于摘要长度，也不能拆称PDF文字或关闭thinking的独立贡献。', '',
    ]
    for cube_name in ('SCP', 'CNOQ', 'TIA'):
        cube = metrics['cubes'][cube_name]
        if cube_name == 'CNOQ':
            lines += ['### 相对DocMemo：候选C、导航上下文N、选页处理O、QA输入Q', '',
                      '此处1表示换为声明的DocMemo设置（C单独沿用旧候选定义）。N包含静态doc_summary覆盖；O包含首轮先验重排、9页和物理页排序；Q是文本、图像几何与QA提示的输入包。表内正效应表示打开该因素后增加正确题数，不能直接读作SDP收益。', '']
        if cube_name == 'TIA':
            lines += ['### 固定DocMemo上游背景：QA文本T、图像几何I、提示A', '',
                      '仅在C0N1O1、同一实际导航与所选页上识别：T1为PDF提取文字；I1为1800长边重渲染；A1为页评估标签提示。不能把此条件效应推广到所有N/O背景。', '']
        cell_rows = []
        for bits, arm in cube['cells'].items():
            e = effects['accuracy:' + arm]
            cell_rows.append([bits, arm, number(e['raw_net']),
                              f"{e['effect_pp']:.3f}", metrics['execution'][arm]['failure_n']])
        lines += [table(['因子取值', '实际臂（别名明确复用）', '正确题数', '准确率%', '失败'], cell_rows), '']
        terms = cube['anchor_terms']
        lines += [table(['锚展开项', '净题数', '效应pp', '95%文档聚类CI'],
                        [[name, number(effects[name]['raw_net']),
                          f"{effects[name]['effect_pp']:+.3f}",
                          interval(effects[name]['document_cluster_bootstrap95_pp'])]
                         for name in terms]), '',
                  '锚展开严格相加等于全0→全1端点差；交互项保留，不任意分摊给单个模块。', '']
        simple = [name for name in cube['contrasts'] if ':simple:' in name or ':marginal:' in name]
        lines += ['<details><summary>所有条件简单效应及边际效应</summary>', '',
                  table(['明确背景的对比', '净题数', '效应pp', '95%文档聚类CI'],
                        [[name, number(effects[name]['raw_net']),
                          f"{effects[name]['effect_pp']:+.3f}",
                          interval(effects[name]['document_cluster_bootstrap95_pp'])]
                         for name in simple]), '', '</details>', '']
    lines += [
        '### 两个主差值的精确展开', '',
        '`work − SD = S + C + SC`（SCP锚展开，P0）。', '',
        '`work − DocMemo_native = −cap_given_local + C|N0O0Q0 − (N+O+Q+NO+NQ+OQ+NOQ)|C0 − native_candidate_bridge`。', '',
        '所有系数、逐题贡献与恒等式均写入metrics.json/decomposition_identities；不能把锚单项解释成与背景无关的固定收益。', '',
        '### 重复、旧成绩对照及敏感性', '',
    ]
    agreement_rows = []
    for arm, item in metrics['old_new_agreement'].items():
        agreement_rows.append([arm, item['historical_correct'], item['new_correct'],
                               len(item['correctness_changed_ids'])])
    lines += [table(['新同期端点', '旧正确', '新正确', '正确性翻转题数'], agreement_rows), '']
    for label, group in metrics['repeat_diagnostics'].items():
        lines += [f"- {label}：{group['n']}题；四端点的终答变化、正确性翻转及主比较净差详见metrics.json/repeat_diagnostics。"]
    lines += ['', '32题跨卡和16题同卡样本不相同，其翻转率差不是纯GPU因果效应。旧资源身份不确定的19题保留在主分母，另报告预先固定排除视图，不以排除提高主成绩。', '',
              table(['预先声明视图', '题数', 'work−SD pp /95%CI', 'work−DocMemo pp /95%CI'],
                    [[view, value['expected_n'],
                      f"{value['effects']['pair:work_minus_SD']['effect_pp']:+.3f} / {interval(value['effects']['pair:work_minus_SD']['document_cluster_bootstrap95_pp'])}",
                      f"{value['effects']['pair:work_minus_DocMemo']['effect_pp']:+.3f} / {interval(value['effects']['pair:work_minus_DocMemo']['document_cluster_bootstrap95_pp'])}"]
                     for view, value in metrics['views'].items() if view != 'full1091']), '',
              '### 实际成本', '',
              table(['账本', '物理请求', '已结算', 'prompt tokens', 'completion tokens', 'total tokens'],
                    [[stage, value['physical_requests'], value['settled_requests'], value['prompt_tokens'],
                      value['completion_tokens'], value['total_tokens']]
                     for stage, value in metrics['costs'].items()]), '',
              '完整实际请求相同时共用本轮fresh响应，逻辑对照全部保留；生成不跨replica/GPU复用。图像页数、实际GPU占用和各阶段分解见物理账本及runtime completion；共同预算不意味着实际算力相等。表中不包含历史摘要/文档记忆/embedding预处理成本；不能据此声称端到端预处理成本相同。', '',
              '## DEVIATIONS', '',
              '- 首次真实生成前，将误随I切换的有效/重复页处理移回O；旧源及freeze保留，0-call修订见pre_generation_code_corrections.json。',
              '- 所有PNG共同无损canonical RGB编码，保持像素与几何，避免压缩字节差被误称图像几何效应。旧wire复现区分原PNG字节与解码像素。',
              '- 新同期DocMemo每阶段一次尝试；旧实现超时后最多三次，其实际额外请求及旧评分逐例核查见docmemo_retry_audit.json。',
              '- 缺失原候选记录的样本按冻结来源重建并核对旧wire；12题仅CPU补原查询编码，没有新增在线GPU检索。',
              '- 首次裁判前曾检查证据页顺序校验，确认原evaluator保留顺序及重复，原validator无需修改；拟变更已在0-judge时撤销，原冻结代码、GT、evaluator和旧分保持。', '',
              '- 首个评分守候会话意外消失；核对100/100物理裁判均完整结算、377评分保留、冻结源码未变后，由根进程以nohup续接，未重试任何请求。证据见grading_watch_resume_1.json；消失的具体原因未证实。', '',
              '## ANOMALIES', '',
              '每臂执行失败数见上表及metrics.json/execution，完整case ids及原raw保留在每臂results/traces；未补跑失败题，未按结果删题。所有未知HTTP/裁判必须单列处理，不能自动重试或计零。', '',
              '旧DocMemo重试是超时恢复，不是对已收到答案择优；超时服务器侧是否完成及内容不可观测。旧SDP−DocMemo净20的精确McNemar p=.2081848942，旧排序尚未建立稳定优势，不能预设新的模块解释必须为正。', '',
              '## OWN ANALYSIS', '',
              '<待全量独立终审后补充：明确哪些实际改动带来收益、哪些未获支持，以及相对DocMemo是否复现优势；分别给效应、背景与区间。>', '',
              '<待独立事实链完成后补充：按冻结顺序的前12个可答主对比分歧病例，关联PDF、实际导航/QA输入、原始终答与gpt-6-luna原评分；人工不改分。>', '',
              '共享的ColQwen候选检索、SimpleDoc摘要导航与多模态页图QA属于继承底座；DocMemo生产的静态摘要属于复用资源。当前证据不把这些既有模块包装为新增创新。CI跨0表示本轮未确认该背景下的正贡献，不能推导其所有情境均无效。', '',
              '## QUESTIONS', '',
              '无须追加运行新方法。摘要资源包内部各生产开关的独立贡献不在本轮交换实验的可识别范围内；如写论文，应按实际复用资源与受控效果准确表述。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, default=OUT / 'metrics.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/reports/T029_report.md')
    args = parser.parse_args()
    content = render(json.loads(args.metrics.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content)
    print(args.output)


if __name__ == '__main__':
    main()
