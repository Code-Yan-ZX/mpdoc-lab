"""Unchanged standing scorer and full-cohort statistics, with recovery provenance."""
import argparse
import ast
import fcntl
import inspect
import time

from src.t053 import runner as original
from src.t053.common import OUT, ROOT, rows, save, sha
from src.t053.judge import grade_available
from .state import CONTROL, load_recovery, physical_events, read, require


def verify_private_prefixes(receipt):
    import hashlib
    for name,spec in receipt['private_protected_prefixes'].items():
        with open(name,'rb') as handle:
            data=handle.read(spec['bytes'])
        require(len(data)==spec['bytes'] and hashlib.sha256(data).hexdigest()==spec['sha256'],
                'Original standing records changed')


def analyze_recovered(ph,context):
    from src.t053 import analysis
    physical_events(ph,require_replacements=True)
    # Keep every statistic and its implementation verbatim. Only substitute
    # the journal integrity validator, which knows the two preserved unknowns.
    tree=ast.parse(inspect.getsource(analysis.analyze))
    changes=0
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom) and node.module=='src.t053.runner':
            require([n.name for n in node.names]==['physical_events'],'Unexpected analysis import')
            node.module='src.t053_resume.state'; changes+=1
    require(changes==1,'Expected exactly one analysis provenance-import substitution')
    namespace=dict(analysis.__dict__)
    exec(compile(ast.fix_missing_locations(tree),str(ROOT/'src/t053/analysis.py'),'exec'),namespace)
    summary=namespace['analyze']()
    starts,ends=physical_events(ph,require_replacements=True)
    summary['user_restart']=dict(recovery_sha256=context['recovery_sha256'],
        original_starts=110,original_results_reused=108,total_physical_generation_starts=len(starts),
        total_received_generation_responses=len(ends),original_unknown_requests=sorted(context['receipt']['old_unknown_starts']),
        original_unknown_usage_calls=2,exact_technical_replacements=2,original_deadline_preserved=True,
        source_changes='Only the original analyze function journal-validator import was substituted; statistics are unchanged.')
    save(OUT/'summary.json',summary)
    with (ROOT/'research/reports/T053_report.md').open('a') as handle:
        handle.write('\n\n## User-requested stop and restart\n\n'
            '2026-11-06恢复用户此前叫停的实验。原108结果和标签原样复用；两条停机未结请求及未知usage永久保留，'
            '各一次相同完整payload技术replacement，全部110旧调用计入累计预算。原方法、原failed smoke门和绝对截止不变。'
            '新增服务由GPU1同型单卡承载，绑定独立ready/权重/PID-start/socket；本轮是开发集技术恢复，不是独立确认。'
            '全部统计前使用恢复感知校验器逐条核验物理来源；原统计函数仅替换该校验器的导入，计算不变。'
            '实际累计物理调用和两个旧unknown见summary.user_restart及resume_20261106/recovery.json。\n')
    save(OUT/'analysis_complete.json',dict(plan_sha256=ph,unix=time.time(),n=1091,logical_results=2182,
        summary_sha256=sha(OUT/'summary.json'),recovery_sha256=context['recovery_sha256']))
    return summary


def watch():
    plan,ph=original.load_plan();context=load_recovery(plan,ph)
    verify_private_prefixes(context['receipt'])
    try:
        while True:
            require(time.time()<plan['deadline_unix'],'Original deadline reached before all standing labels')
            try:
                grade_available('formal',min_interval=2)
            except ValueError as exc:
                if str(exc).startswith('Incomplete JSONL:'):
                    time.sleep(1);continue
                raise
            terminal=CONTROL/'generation_terminal.json'
            if terminal.exists() and read(terminal).get('status')=='complete':
                analyze_recovered(ph,context)
                save(CONTROL/'standing_finished.json',dict(parent_plan_sha256=ph,
                    recovery_sha256=context['recovery_sha256'],unix=time.time(),n=1091))
                return
            if (CONTROL/'stopped.json').exists():
                raise RuntimeError('Restart controller stopped; no full-cohort claim')
            time.sleep(30)
    except BaseException as exc:
        save(CONTROL/'finish_unresolved.json',dict(parent_plan_sha256=ph,unix=time.time(),
             error_type=type(exc).__name__,error=str(exc)))
        raise


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    with (CONTROL/'.finish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()


if __name__=='__main__':
    main()
