"""Standing scorer watcher for the explicitly registered T053 continuation.

The old failed-smoke marker stays intact. Only the new controller's terminal
marker stops this watcher; original scientific judgement and final analysis
functions remain unchanged. Importing does not contact a service.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import time

from src.t053 import runner as original
from src.t053.common import OUT, ROOT, rows, save, sha
from src.t053.judge import grade_available
from .runner import COUT, _events, load_continuation

REPORT_MARKER = '<!-- T053_POST_SMOKE_CONTINUATION_V1 -->'


def stopped_for_current_continuation(ph, registered_unix):
    path = COUT/'stopped.json'
    if not path.exists():
        return False
    value = json.loads(path.read_text())
    return value.get('parent_plan_sha256') == ph and value.get('unix', 0) >= registered_unix


def append_protocol_note(ph, context):
    path = ROOT/'research/reports/T053_report.md'
    if REPORT_MARKER in path.read_text():
        return
    note = (f'\n\n{REPORT_MARKER}\n\n'
        '本轮采用在真实smoke后、全量前显式登记的开发续跑，不能视为独立确认或原门通过。'
        '原smoke门仍为false；两臂各4/6有效终答，四条navigation_only已知失败保留原始输出并计0，'
        '未免费重试。全量沿用原1091身份、两臂、payload、seed、2400/3000累计物理预算及原绝对截止。'
        '新服务保留独立ready/PID-start/模型与socket绑定，通过预先独立CPU源码审查和启动后的机械绑定核验。'
        f'原plan SHA为`{ph}`，续跑receipt SHA为`{context["continuation_sha256"]}`；'
        '证据链见`research/results/T053/continuation/`。最终统计前重新静态核查完整新旧ledger来源，'
        '未要求已正常释放的GPU服务继续存活。\n')
    with path.open('a') as handle:
        handle.write(note)
        handle.flush()
        os.fsync(handle.fileno())


def watch(*, continuous=True):
    plan, ph = original.load_plan()
    context = load_continuation(plan,ph)
    registered_unix = context['receipt']['created_unix']
    try:
        while True:
            if time.time() >= plan['deadline_unix']:
                raise RuntimeError('Original deadline passed before all labels settled')
            # Static provenance remains valid after model service release.
            context = load_continuation(plan,ph)
            try:
                totals = sum(len(rows(OUT/'arms'/arm/'results.jsonl')) for arm in plan['arms'])
                if totals:
                    grade_available('formal',min_interval=2)
            except ValueError as exc:
                if str(exc).startswith('Incomplete JSONL:'):
                    time.sleep(1)
                    continue
                raise
            terminal = OUT/'generation_finished.json'
            if terminal.exists():
                value = json.loads(terminal.read_text())
                if (value.get('plan_sha256') != ph or
                        value.get('continuation_sha256') != context['continuation_sha256'] or
                        value.get('logical_results') != plan['n']*len(plan['arms'])):
                    raise RuntimeError('Foreign or incomplete generation-completion marker')
                # Original analysis verifies parent fields; this additional
                # replay covers every continuation/new-service event too.
                context = load_continuation(plan,ph)
                _events(context,ph)
                from src.t053.analysis import analyze
                analyze()
                append_protocol_note(ph,context)
                save(COUT/'standing_finished.json',dict(parent_plan_sha256=ph,
                    continuation_sha256=context['continuation_sha256'],unix=time.time(),
                    n=plan['n'],complete_labels=True))
                print(json.dumps(dict(status='complete',n=plan['n'])),flush=True)
                return
            if stopped_for_current_continuation(ph,registered_unix):
                raise RuntimeError('Continuation supervisor stopped; full cohort remains incomplete')
            if not continuous:
                return
            time.sleep(30)
    except BaseException as exc:
        save(COUT/'finish_unresolved.json',dict(parent_plan_sha256=ph,
            continuation_sha256=context['continuation_sha256'],reason=type(exc).__name__,
            error=str(exc),settled_labels=len(rows(OUT/'judgments.jsonl')),unix=time.time()))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    COUT.mkdir(parents=True,exist_ok=True)
    with (COUT/'.finish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch(continuous=args.watch)


if __name__=='__main__':main()
