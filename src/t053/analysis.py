"""Full-denominator statistics; refuses partial-cohort accuracy claims."""
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
import time

from src.t053.common import ART, OUT, ROOT, rows, save, sha


def analyze():
    import numpy as np
    from src.t053.judge import Journal, load_inputs, validate_label
    plan, ph, cases, generated = load_inputs(OUT)
    from src.t053.runner import physical_events
    physical_events(ph)
    labels = rows(OUT / 'judgments.jsonl')
    journal = Journal(plan, ph, min_interval=2)
    index = {(row['sample_id'], row['arm']): row for row in generated}
    judged = {(row['sample_id'], row['arm']): row for row in labels}
    expected = {(sid, arm) for sid in cases for arm in plan['arms']}
    if len(cases) != 1091 or set(index) != expected or set(judged) != expected or len(labels) != len(expected):
        raise RuntimeError('Full 1091x2 generations and valid labels required before accuracy reporting')
    for key in expected:
        validate_label(judged[key], index[key], cases[key[0]], ph, journal)
    summary = dict(experiment='T053', status='complete', plan_sha256=ph, n=1091,
                   physical_pdfs=len({case['pdf_sha256'] for case in cases.values()}),
                   judge='gpt-6-luna', model='Qwen3.5-9B', independent_confirmation=False,
                   external_sota_claim=False, innovation_claim=False, arms={}, unix=time.time())
    for arm in plan['arms']:
        results = [index[(sid, arm)] for sid in cases]
        correct = sum(judged[(sid, arm)]['score'] for sid in cases)
        usage = [result['usage'] for result in results if isinstance(result.get('usage'), dict)]
        groups = {}
        for group in sorted({case['group'] for case in cases.values()}):
            ids = [sid for sid, case in cases.items() if case['group'] == group]
            groups[group] = dict(n=len(ids), correct=sum(judged[(sid, arm)]['score'] for sid in ids))
        summary['arms'][arm] = dict(correct=correct, accuracy=correct/1091,
            execution_failures=sum(result['execution_status'] != 'success' for result in results),
            failure_finish_reasons=dict(Counter(str(result['final_finish_reason']) for result in results
                                                if result['execution_status'] != 'success')),
            groups=groups, cost=dict(logical_calls=1091,
                new_physical_calls=sum(result['new_physical_calls'] for result in results),
                image_exposures=sum(result['image_exposures'] for result in results),
                mean_pages=sum(len(result['pages_for_qa']) for result in results)/1091,
                prompt_tokens_recorded_subtotal=sum(u.get('prompt_tokens', 0) for u in usage),
                completion_tokens_recorded_subtotal=sum(u.get('completion_tokens', 0) for u in usage),
                unknown_usage_calls=sum(result['unknown_usage'] for result in results)))
    wins, losses, clusters = [], [], defaultdict(lambda: [0, 0])
    paired = []
    for sid, case in cases.items():
        a, b = judged[(sid, 'fixed10')]['score'], judged[(sid, 'visar10')]['score']
        if b > a: wins.append(sid)
        if b < a: losses.append(sid)
        clusters[case['pdf_sha256']][0] += b-a
        clusters[case['pdf_sha256']][1] += 1
        paired.append(dict(sample_id=sid, pdf_sha256=case['pdf_sha256'], group=case['group'], fixed10=a, visar10=b))
    matrix = np.asarray(list(clusters.values()), dtype=float)
    rng = np.random.default_rng(20261105)
    indexes = rng.integers(0, len(matrix), size=(20000, len(matrix)))
    sampled = matrix[indexes].sum(axis=1)
    interval = np.quantile(100*sampled[:, 0]/sampled[:, 1], [.025, .975]).tolist()
    discordant = len(wins)+len(losses)
    mcnemar = min(1., float(Fraction(2*sum(math.comb(discordant, k) for k in range(min(len(wins),len(losses))+1)), 1 << discordant)))
    summary['paired'] = dict(direction='visar10-fixed10', wins=len(wins), losses=len(losses),
        win_ids=wins, loss_ids=losses, net_correct=len(wins)-len(losses),
        net_percentage_points=100*(len(wins)-len(losses))/1091,
        pdf_cluster_bootstrap_ci95_pp=interval, bootstrap_replicates=20000, bootstrap_seed=20261105,
        mcnemar_exact_two_sided_p=mcnemar, mcnemar_question_independence_limitation=True)
    summary['reader_comparison'] = dict(
        different_physical_page_sets=sum(set(index[(sid, 'fixed10')]['pages_for_qa']) !=
                                         set(index[(sid, 'visar10')]['pages_for_qa']) for sid in cases),
        identical_payload_reuses=sum(index[(sid, 'visar10')]['same_payload_reuse_from'] is not None for sid in cases),
        note='Rank-order differences alone do not change this reader: both arms use ascending physical page order.')
    save(OUT / 'summary.json', summary)
    save(OUT / 'paired.json', paired)
    a, b, comparison = summary['arms']['fixed10'], summary['arms']['visar10'], summary['paired']
    report = f'''# T053：全1091题ViSAR移植比较

完整1091题/{summary['physical_pdfs']}PDF、Qwen3.5-9B、gpt-6-luna已结清。固定top10为{a['correct']}/1091（{100*a['accuracy']:.2f}%），ViSAR最多10页为{b['correct']}/1091（{100*b['accuracy']:.2f}%）。

ViSAR相对固定top10：{comparison['wins']}胜{comparison['losses']}负，净{comparison['net_correct']:+}题（{comparison['net_percentage_points']:+.3f}pp）；PDF聚类95%区间{interval}pp；精确McNemar p={mcnemar:.6g}，后者假定题目独立，存在同PDF依赖限制。已知执行失败分别{a['execution_failures']}/{b['execution_failures']}，完整分母保留。

平均读页{a['cost']['mean_pages']:.3f}→{b['cost']['mean_pages']:.3f}。完整逻辑成本、实际新增物理调用、token小计、未知usage、单/多页及不可答分层见[summary.json]({OUT / 'summary.json'})；逐题配对见[paired.json]({OUT / 'paired.json'})。离线查询编码与原缓存复用成本见检索收据。相同完整payload共享真实生成与同答案判分，逻辑方法成本各计一次。

这是开源ViSAR原算法在本地ColQwen2.5-v0.2/9B阅读器上的移植比较；全部MMLongBench题目此前曝光，是开发集。服务本轮统一64k/32图、eager、关闭MM缓存、显存0.47与旧131k配置不同，历史分数不能当同期等预算对照。方法、输入、seed和评估在本轮首请求前冻结；评估目录未改。本报告不主张原创或外部SOTA。复杂源级修复归因尚未完成，不能把净分数全部归为纯检索修复。

复算：`/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t053.analysis`。原始请求/响应位于`{ART / 'wire'}`，裁判位于`{ART / 'judge_wire'}`，均在账本中有SHA索引；协议见[实验协议]({ROOT / 'research/protocols/T053_visar_full.md'})。计划SHA：`{ph}`。
'''
    (ROOT / 'research/reports/T053_report.md').write_text(report)
    save(OUT / 'analysis_complete.json', dict(plan_sha256=ph, unix=time.time(), n=1091, logical_results=2182,
                                             summary_sha256=sha(OUT / 'summary.json')))
    return summary


if __name__ == '__main__':
    result = analyze()
    print(json.dumps(dict(status=result['status'], n=result['n'], paired=result['paired'])))
