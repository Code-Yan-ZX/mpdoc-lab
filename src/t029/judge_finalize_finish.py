"""Pure-CPU completion after the explicitly frozen final held-case stage.

Runs only after all generation and effective standing scores are complete.
Original frozen helpers receive explicit effective paths. Lossless packaging
scans real R2 regular files, including real generation and private judging-view
journals; it does not rely on rglob descending through a linked arms directory.
The original root grading progress is neither changed nor declared complete.
No model calls, automatic retries, research DONE claim, or git publication.
This pre-activation effective-stage revision supersedes earlier source-only
receipts; the independently frozen1045 recovery proof remains unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.t029 import archive
from src.t029 import judge_finalize_audit as audit

ROOT, ARCHIVE_ROOT, OUT = audit.ROOT, audit.GENERATION_ROOT, audit.OUT
HELPERS = ('independent_statistics.py', 'recovery_final_audit.py', 'arm_usage.py',
           'historical_reconciliation.py', 'report.py', 'archive.py',
           'judge_recovery_audit.py', 'judge_recovery_finish.py',
           'judge_recovery_v2_audit.py', 'judge_recovery_v2_finish.py',
           'judge_pending_resume_audit.py', 'judge_stage.py', 'judge_stage_audit.py',
           'judge_finalize_audit.py', 'judge_finalize_finish.py')


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def readiness(view):
    """Completion metadata only; never interprets partial correctness results."""
    view = Path(view).resolve()
    plan = read(view / 'plan.json')
    if not plan:
        return dict(ready=False,reason='prepared effective plan absent')
    generation = read(view / 'generation_complete.json')
    grading = read(view / 'grading_progress.json')
    driver = read(view / 'grading_driver_state.json')
    metrics = read(view / 'metrics.json')
    expected = plan['expected_jobs']
    conditions = {
        'generation_complete': generation.get('completed') is True and generation.get('expected_jobs') == expected,
        'effective_grading_complete': grading.get('state') == 'complete' and grading.get('scored') == expected and grading.get('unresolved') == 0,
        'effective_driver_complete': driver.get('stage') == 'complete',
        'effective_metrics_complete': all(metrics.get(key) == expected for key in ('generated_jobs','scored_jobs','resolved_scores')),
        'wire_cache_complete': read(view / 'cache_watch_state.json').get('stage') == 'complete',
        'both_owned_GPU_services_released': all(read(view / f'runtime_completion_gpu{gpu}.json').get('live') is False for gpu in (1,2)),
        'explicit_transport_recovery_complete': read(view / 'transport_recovery_complete.json').get('completed') is True,
    }
    return dict(ready=all(conditions.values()),conditions=conditions,expected_jobs=expected)


def final_gate(view):
    status = readiness(view)
    audit.need(status['ready'], 'Effective completion gate failed: ' + json.dumps(status))
    proof = read(view / 'final_audit.json')
    audit.need(proof.get('passed') is True
        and proof.get('version') == 'T029_terminal_audit_with_explicit_final_held_case_completion_effective_stage_v3'
        and proof.get('plan_sha256') == audit.sha(view / 'plan.json')
        and proof.get('supplemental_auditor_sha256') == audit.sha(audit.__file__)
        and proof['bindings']['judgments_sha256'] == audit.sha(view / 'judgments.jsonl')
        and proof['bindings']['judge_requests_sha256'] == audit.sha(view / 'judge_requests.jsonl')
        and proof['bindings']['metrics_sha256'] == audit.sha(view / 'metrics.json'),
        'Explicit supplemented final audit must bind effective scores and full ledger')
    summary=proof['final_held_case_completion']
    audit.need(summary['frozen_stage_auditor_sha256']==audit.sha(audit.stage_audit.__file__)
        and 5226 in summary['known_unusable_HTTP_success_request_ids']
        and summary['effective_view_pointer']['sha256']==audit.sha(audit.POINTER)
        and summary['known_truncated_response_usage']['total_tokens']==1085,
        'Final gate must bind independent1045 recovery and its reported cost')
    return proof


def package(view):
    """Original lossless split/restore format, with an explicit effective gate."""
    view = Path(view).resolve()
    final_gate(view)
    base = ARCHIVE_ROOT.resolve()
    audit.need(view == base / 'judging_final', 'Package only the declared real R2 root/view')
    large = sorted(path for path in base.rglob('*.jsonl')
        if path.is_file() and not path.is_symlink()
        and 'large_jsonl' not in path.relative_to(base).parts
        and path.stat().st_size >= archive.MAX_GIT_BYTES)
    index_path = base / 'large_jsonl/index.json'
    index_path.parent.mkdir(exist_ok=True)
    index = read(index_path) or dict(version='T029_lossless_line_aligned_archive_v1',
        part_limit_bytes=archive.PART_BYTES,archive_source_path='src/t029/archive.py',
        archive_source_sha256=audit.sha(archive.__file__),files=[])
    audit.need(index['archive_source_sha256'] == audit.sha(archive.__file__), 'Original archive helper changed')
    existing = {entry['path']: entry for entry in index['files']}
    audit.need(len(existing) == len(index['files']), 'Duplicate package index paths')
    for path in large:
        relative = str(path.relative_to(base))
        if relative in existing:
            archive.reconstruct(base, existing[relative])
            continue
        location = base / 'large_jsonl' / relative
        entry = archive.split_jsonl(path, location)
        for part in entry['parts']:
            part['path'] = str((location / part.pop('name')).relative_to(base))
        entry['path'] = relative
        index['files'].append(entry)
        existing[relative] = entry
        archive.save(index_path, index)
    for entry in index['files']:
        archive.reconstruct(base, entry)
        audit.need(all(part['bytes'] < archive.MAX_GIT_BYTES for part in entry['parts']),
                   'Archive part exceeds repository file limit')
    index['effective_completion_gate'] = dict(path=str(view / 'final_audit.json'),
        sha256=audit.sha(view / 'final_audit.json'),
        original_root_grading_progress_modified=False,
        packaging_coordinator_path=str(Path(__file__).resolve()),packaging_coordinator_sha256=audit.sha(__file__),
        scope='Real R2 regular JSONL files: actual original-generation files plus all private judging views, pending working scores, and final scoring files. Symlink files and archive parts are excluded from enumeration.')
    archive.save(index_path, index)
    if index['files']:
        ignore_path = base / '.gitignore'
        ignored = ignore_path.read_text() if ignore_path.exists() else ''
        for entry in index['files']:
            rule = '/' + entry['path']
            if rule not in ignored.splitlines():
                ignored += ('\n' if ignored and not ignored.endswith('\n') else '') + rule + '\n'
        ignore_path.write_text(ignored)
    audit.need({str(path.relative_to(base)) for path in large} <= existing.keys(),
               'All real large generation and judging files must be packaged')
    result = dict(passed=True,created_utc=datetime.now(timezone.utc).isoformat(),
        root_directory=str(base),effective_view=str(view),index_path=str(index_path),index_sha256=audit.sha(index_path),
        regular_large_files=len(large),indexed_files=len(index['files']),
        files=[dict(path=entry['path'],bytes=entry['bytes'],sha256=entry['sha256'],parts=len(entry['parts'])) for entry in index['files']],
        restore_command='python -m src.t029.archive restore --output research/results/T029_r2',
        original_root_grading_progress_modified=False,no_API_calls=True,
        final_audit_sha256=audit.sha(view / 'final_audit.json'),source_sha256=audit.sha(__file__))
    archive.save(view / 'archive_packaging_audit.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--run',action='store_true',help='Wait, then execute CPU-only completion stages once')
    parser.add_argument('--poll-seconds',type=float,default=60)
    parser.add_argument('--package-only',action='store_true',help='Package only after supplemented final audit passes')
    args = parser.parse_args()
    view = args.output.resolve()
    audit.need(view == OUT.resolve(), 'Only the separately declared final held-case view is supported')
    audit.need(0 < args.poll_seconds <= 60, 'Poll interval must be in (0,60] seconds')
    if args.package_only:
        audit.metadata(view)
        print(json.dumps(package(view),ensure_ascii=False))
        return
    if not args.run:
        print(json.dumps(dict(**readiness(view),run_enabled=False,no_API_calls=True),ensure_ascii=False))
        return
    contract = audit.metadata(view)
    frozen_sources = contract['supplement']['sources']
    for name in HELPERS:
        path = str((ROOT / 'src/t029' / name).resolve())
        audit.need(path in frozen_sources and audit.sha(path) == frozen_sources[path],
                   'Supplement must bind final CPU helper: ' + name)
    with (view / '.judge_finalize_finish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(pid=os.getpid(),started_unix=time.time(),plan_sha256=contract['incident']['plan_sha256'],
            supplement_freeze_sha256=audit.sha(view / 'supplement_freeze.json'),
            no_API_calls=True,automatic_retry=False,research_completion_claim=False)
        def status(stage, **fields):
            state.update(stage=stage,updated_unix=time.time(),**fields)
            archive.save(view / 'finish_watch_state.json', state)
        def run(stage, command):
            for name in HELPERS:
                path = str((ROOT / 'src/t029' / name).resolve())
                audit.need(audit.sha(path) == frozen_sources[path], 'CPU helper changed: ' + name)
            status(stage,command=command)
            with (view / 'logs' / (stage + '.log')).open('ab',buffering=0) as log:
                child = subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                status(stage,child_pid=child.pid)
                code = child.wait()
            audit.need(code == 0, stage + ' failed; explicit inspection required, no automatic retry')
        try:
            while not readiness(view)['ready']:
                audit.need(not (view / 'generation_abort.json').exists(), 'Original generation aborted')
                for filename in ('grading_driver_state.json','cache_watch_state.json'):
                    audit.need(read(view / filename).get('stage') != 'stopped_requires_inspection',
                               'Upstream requires inspection: ' + filename)
                status('waiting_for_complete_effective_inputs')
                time.sleep(args.poll_seconds)
            run('independent_statistics',[sys.executable,'-m','src.t029.independent_statistics',
                '--plan',str(view / 'plan.json'),'--metrics',str(view / 'metrics.json'),
                '--scores',str(view / 'judgments.jsonl'),'--output',str(view / 'independent_statistics.json')])
            run('supplemented_independent_final_audit',[sys.executable,'-m','src.t029.judge_finalize_audit',
                '--output',str(view)])
            final_gate(view)
            run('descriptive_arm_usage',[sys.executable,'-m','src.t029.arm_usage','--directory',str(view)])
            run('descriptive_historical_reconciliation',[sys.executable,'-m','src.t029.historical_reconciliation',
                '--output-dir',str(view)])
            plan = read(view / 'plan.json')
            draft = Path(plan['config']['artifact_dir']) / 'report_draft_judging_final.md'
            run('report_draft',[sys.executable,'-m','src.t029.report','--metrics',str(view / 'metrics.json'),
                '--output',str(draft)])
            status('archive_all_real_R2_large_journals')
            packaging = package(view)
            status('CPU_audits_and_packaging_complete',completed_unix=time.time(),
                archive_packaging_audit_sha256=audit.sha(view / 'archive_packaging_audit.json'),
                draft_path=str(draft),draft_sha256=audit.sha(draft),
                required_primary_work='Review outcomes and source paths, add original transport failures and costs, finish the final report and publication; no research DONE claim by this watcher.',
                archived_files=packaging['indexed_files'])
        except BaseException as error:
            status('stopped_requires_inspection',error_type=type(error).__name__,error=str(error))
            raise


if __name__ == '__main__':
    main()
