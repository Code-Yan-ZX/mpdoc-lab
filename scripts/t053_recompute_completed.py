"""Offline replay and descriptive diagnosis of the completed T053 comparison."""
import argparse
import collections
import json
from pathlib import Path
import socket
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t053.common import OUT,rows,save,sha
from src.t053.runner import load_plan
from src.t053_resume.state import load_recovery,require

MARKER='<!-- T053_POSTHOC_DIAGNOSTICS -->'


def diagnose():
    summary=json.loads((OUT/'summary.json').read_text())
    marker=json.loads((OUT/'analysis_complete.json').read_text())
    require(marker['summary_sha256']==sha(OUT/'summary.json'),'Final summary hash changed')
    generated={arm:{r['sample_id']:r for r in rows(OUT/'arms'/arm/'results.jsonl')}
               for arm in ('fixed10','visar10')}
    labels=rows(OUT/'judgments.jsonl')
    judged={arm:{r['sample_id']:r for r in labels if r['arm']==arm} for arm in generated}
    require(len(labels)==2182 and all(len(generated[a])==len(judged[a])==1091 for a in generated),
            'Full cohort must be complete before diagnosis')
    ids=set(generated['fixed10'])
    require(all(set(generated[a])==set(judged[a])==ids for a in generated),'Paired identities differ')
    counts=collections.Counter()
    for sid in ids:
        a,b=judged['fixed10'][sid]['score'],judged['visar10'][sid]['score']
        af=generated['fixed10'][sid]['execution_status']=='failed'
        bf=generated['visar10'][sid]['execution_status']=='failed'
        if b>a:
            counts['wins']+=1
            counts['wins_when_fixed_failed']+=af
        if b<a:
            counts['losses']+=1
            counts['losses_when_visar_failed']+=bf
        if not af and not bf:
            counts['both_valid_n']+=1
            counts['both_valid_fixed_correct']+=a
            counts['both_valid_visar_correct']+=b
    require((counts['wins'],counts['losses'])==(summary['paired']['wins'],summary['paired']['losses']),
            'Raw paired score totals differ from final summary')
    counts['net_on_different_terminal_status']=counts['wins_when_fixed_failed']-counts['losses_when_visar_failed']
    counts['net_on_both_valid']=counts['both_valid_visar_correct']-counts['both_valid_fixed_correct']
    require(counts['net_on_different_terminal_status']+counts['net_on_both_valid']==summary['paired']['net_correct'],
            'Descriptive decomposition does not sum to the complete-cohort net difference')
    failures={a:dict(collections.Counter(r['final_extraction'].get('reason')
                for r in generated[a].values() if r['execution_status']=='failed')) for a in generated}
    receipt=dict(summary_sha256=sha(OUT/'summary.json'),analysis_complete_sha256=sha(OUT/'analysis_complete.json'),
        source_sha256=sha(__file__),generated_sha256={a:sha(OUT/'arms'/a/'results.jsonl') for a in generated},
        judgments_sha256=sha(OUT/'judgments.jsonl'),paired_counts=dict(counts),failure_reasons=failures,
        diagnostic_is_posthoc=True,causal_attribution=False,
        limitation='Terminal-status strata are selected after observing both outputs. These counts do not estimate what a format repair or evidence repair would recover.',
        new_model_calls=0,new_judge_calls=0)
    save(OUT/'posthoc_diagnostics.json',receipt)
    report=ROOT/'research/reports/T053_report.md'
    text=report.read_text().split(MARKER)[0].rstrip()
    old='/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t053.analysis'
    command='/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t053_recompute_completed.py --execute'
    text=text.replace(old,command)
    text+='\n\n'+MARKER+'\n\n## 全量后描述性诊断\n\n'
    text+=('最终判分均已结清，本轮服务已按generation_complete正常释放。固定top10/ViSAR的navigation_only失败为49/161题。'
           '配对77胜157负中，固定臂失败而ViSAR答对20题；ViSAR失败而固定臂答对72题，对应净差−52。'
           '两臂均有有效终答的862题中，固定599对、ViSAR571对，对应净差−28；两项合计全量−80。'
           '这是按输出状态事后分层的描述性恒等分解，不证明格式修复能追回52题，也不能据此删掉失败题重报准确率。'
           '跨页群净少49题；证据漏选与终答行为的源级因果审计仍未完成。\n\n'
           '上述诊断来自`posthoc_diagnostics.json`；只复算诊断使用同一脚本的`--diagnostics-only`，不调用模型或裁判。'
           '完整复算使用`--execute`，在阻断网络的上下文中重放已有响应；原统计函数只替换物理来源校验器的导入。\n')
    report.write_text(text)
    print(json.dumps(dict(paired_counts=dict(counts),failure_reasons=failures),ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--execute',action='store_true')
    group.add_argument('--diagnostics-only',action='store_true')
    args=parser.parse_args()
    plan,ph=load_plan();context=load_recovery(plan,ph)
    with patch.object(socket.socket,'connect',side_effect=RuntimeError('Offline replay: network disabled')):
        if args.execute:
            from src.t053_resume.finish import analyze_recovered
            analyze_recovered(ph,context)
        diagnose()


if __name__=='__main__':main()
