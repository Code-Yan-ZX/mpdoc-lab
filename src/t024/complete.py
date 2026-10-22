"""Verify settled T024 artifacts and record completion without model/API calls.

This independent post-freeze utility never imports generation or judge workers,
changes frozen inputs, stops processes, or publishes commits. Run only after the
full paired judgments, audits, original-PDF review, report and GPU release exist.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T024'
ARMS = ('cached', 'online')
MAX_FILE_BYTES = 50_000_000
EXCLUDED_NAMES = {'artifact_manifest.json', 'completion.json', 'publication.json'}
ORIGINAL_UNTRACKED = [
    'research/results/T010/logs/vllm_server.log',
    'research/results/T010/logs/vllm_server_gpu1.log',
    'research/results/T010/logs/vllm_server_gpu2.log',
    'research/results/T014/judge_full_process.json',
    'research/results/T014/judge_no_consolidation_process.json',
    'research/results/T014/logs/',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def identity(path):
    path = resolve(path)
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def proc(pid):
    try:
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if state[0] == 'Z':
            return None
        return {'start_ticks': int(state[19]), 'pgid': os.getpgid(pid),
                'command': Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def settled(path, start_event, end_event, *, expected_samples=None):
    events = rows(path)
    starts = {r['request_id']: r for r in events if r['event'] == start_event}
    ends = {r['request_id']: r for r in events if r['event'] == end_event}
    require(len(starts) == sum(r['event'] == start_event for r in events), f'Duplicate request start: {path}')
    require(len(ends) == sum(r['event'] == end_event for r in events), f'Duplicate request end: {path}')
    require(starts.keys() == ends.keys(), f'Unsettled physical request: {path}')
    require(all(r.get('outcome') != 'unknown' for r in ends.values()), f'Unknown request outcome: {path}')
    if expected_samples is not None:
        require(all(r['sample_id'] in expected_samples for r in events), f'Unplanned physical request: {path}')
    return starts, ends


def current_input_bindings(mapping):
    for name, binding in mapping.items():
        expected = binding.get('sha256') if isinstance(binding, dict) else binding
        require(expected is not None and sha(resolve(name)) == expected, f'Bound input changed: {name}')


def artifacts(output, report):
    paths = set()
    for directory in [output, ROOT / 'src/t024']:
        paths.update(path for path in directory.rglob('*') if path.is_file())
    paths.update(ROOT.glob('research/protocols/T024*.md'))
    paths.update(ROOT.glob('research/reports/T024*.md'))
    paths.add(report)
    files = {}
    for path in sorted(paths):
        if path.name in EXCLUDED_NAMES or path.name.endswith('.lock') or '__pycache__' in path.parts:
            continue
        require(not path.is_symlink(), f'Artifact symlink requires explicit review: {path}')
        require(path.stat().st_size < MAX_FILE_BYTES, f'Artifact is at least 50 MB: {path}')
        require(path.is_relative_to(ROOT), f'Artifact is outside repository: {path}')
        files[str(path.relative_to(ROOT))] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    return {'version': 'T024_artifact_manifest_v1', 'files': files,
            'exclusions': ['self', 'completion.json', 'publication.json', 'OS locks', 'Python bytecode'],
            'large_wire_and_original_page_packets': '/home/yzx/doct/artifacts/T024',
            'original_untracked_work_outside_T024_not_read_or_modified': ORIGINAL_UNTRACKED}


def verify(output, report, review_paths):
    plan_path, freeze_path = output / 'plan.json', output / 'freeze.json'
    plan, frozen = load(plan_path), load(freeze_path)
    plan_hash = sha(plan_path)
    require(frozen['plan_sha256'] == plan_hash and frozen['cohort_sha256'] == sha(output / 'cohort.jsonl'),
            'Generation plan/cohort differs from frozen identity')
    require(str(Path(__file__).resolve()) not in frozen['sources'], 'Completion utility must remain outside frozen generation code')
    current_input_bindings(frozen['sources'])
    current_input_bindings(frozen['resources'])
    cases = rows(output / 'cohort.jsonl')
    require(cases == plan['cases'] and len(cases) == len({r['sample_id'] for r in cases}) == 80, 'Frozen 80-case cohort is incomplete')
    expected = {(r['sample_id'], arm) for r in cases for arm in ARMS}
    by_id, results = {r['sample_id']: r for r in cases}, {}
    generation_starts, generation_ends = {}, {}
    for arm in ARMS:
        directory = output / 'arms' / arm
        generated = rows(directory / 'results.jsonl')
        require(len(generated) == 80 and len({r['sample_id'] for r in generated}) == 80, f'Incomplete {arm} generations')
        sample_events = rows(directory / 'samples.jsonl')
        sample_starts = [r['sample_id'] for r in sample_events if r['event'] == 'start']
        sample_ends = [r['sample_id'] for r in sample_events if r['event'] == 'end']
        require(len(sample_starts) == len(set(sample_starts)) == len(sample_ends) == len(set(sample_ends)) == 80
                and set(sample_starts) == set(sample_ends) == set(by_id), 'Sample journal is not fully settled')
        starts, ends = settled(directory / 'requests.jsonl', 'start', 'end', expected_samples=set(by_id))
        generation_starts[arm], generation_ends[arm] = starts, ends
        physical_ids = []
        for row in generated:
            sid, key = row['sample_id'], (row['sample_id'], row['arm'])
            require(row['arm'] == arm and key in expected and key not in results and row['plan_sha256'] == plan_hash,
                    'Duplicate, unknown or misbound terminal generation')
            require(row['input'] == by_id[sid]['input'] and row['candidate_pages'] == by_id[sid]['candidate_pages_by_arm'][arm],
                    'Terminal input/candidate arm differs')
            require(row['calls'] == len(row['request_ids']) <= 6, 'Per-job original attempt cap exceeded')
            physical_ids.extend(row['request_ids'])
            results[key] = row
        require(len(physical_ids) == len(set(physical_ids)) and set(physical_ids) == set(starts), 'Physical requests lack exactly one terminal owner')
    require(set(results) == expected, 'Full 160 fresh generations are required')
    judgments = rows(output / 'judgments.jsonl')
    require(len(judgments) == len({(r['sample_id'], r['arm']) for r in judgments}) == 160, 'Full 160 unique judgments are required')
    for score in judgments:
        key = score['sample_id'], score['arm']
        require(key in expected and score.get('plan_sha256') == plan_hash and score.get('score') in (0, 1)
                and not score.get('unresolved_judge'), 'Unresolved or unplanned terminal judgment')
        result, case = results[key], by_id[key[0]]
        expected_fingerprint = digest({k: v for k, v in dict(sample_id=result['sample_id'], arm=result['arm'], input=case['input'],
            predicted_answer=result['predicted_answer'], execution_status=result['execution_status'], plan_sha256=result['plan_sha256'],
            trace_sha256=result.get('trace_sha256'), request_ids=result.get('request_ids')).items()})
        require(score['generation_fingerprint'] == expected_fingerprint and score['predicted_answer'] == result['predicted_answer'],
                'Terminal judgment does not bind the fresh generated final answer')
        require(score.get('judge_model') == 'gpt-6-luna' and score.get('judge_temperature') == 0
                and score.get('judge_max_tokens') == 512 and score.get('add_notanswerable') is True,
                'Standing judge configuration differs')
        if score.get('execution_failure'):
            require(result['execution_status'] == 'failed' and score['score'] == 0 and score.get('raw_result') is None,
                    'Execution-zero overlay is invalid')
        else:
            require(result['execution_status'] == 'success' and isinstance(score.get('raw_result'), dict)
                    and not score.get('judge_truncated'), 'Successful terminal lacks a settled raw judgment')
    judge_starts, judge_ends = settled(output / 'judge_requests.jsonl', 'request_start', 'request_end')
    require(len(judge_starts) <= 160 and all(r.get('success') for r in judge_ends.values()), 'Judge physical budget or outcome is unresolved')
    require(sum(map(len, generation_starts.values())) <= 960, 'Generation physical budget exceeded')
    audit_path, stats_path, supplement_path = [output / name for name in ['audit.json', 'independent_statistics.json', 'supplement.json']]
    audit, stats, supplement = load(audit_path), load(stats_path), load(supplement_path)
    require(audit.get('passed') is True and audit.get('complete') is True and not audit.get('errors') and not audit.get('pending'),
            'Main full audit is not completely passed')
    require(stats.get('passed') is True and not stats.get('errors') and supplement.get('passed') is True,
            'Independent statistics or supplement did not pass')
    require(all(value.get('plan_sha256') == plan_hash for value in [audit, stats, supplement]), 'Audit plan binding differs')
    current_input_bindings(stats['inputs'])
    require(supplement.get('source_sha256') == sha(ROOT / 'src/t024/supplement.py'), 'Supplement source binding is stale')
    require(audit['counts']['terminal_results'] == 160 and audit['counts']['judgment_rows'] == 160,
            'Main audit does not cover every generation and score')
    protected = load(output / 'baseline_snapshot.json')
    require(len(protected) == 380 and len({r['path'] for r in protected}) == 380, 'Protected historical 380-file snapshot differs')
    for entry in protected:
        require(sha(resolve(entry['path'])) == entry['sha256'], f'Protected historical artifact changed: {entry["path"]}')
    mechanism_path = output / 'mechanism_manifest.json'
    mechanism = load(mechanism_path)
    require(mechanism.get('plan_sha256') == plan_hash and mechanism.get('all_paired_judgments_complete') is True,
            'Mechanism packet export is not complete or bound to this plan')
    require(mechanism['extraction_utility_source']['sha256'] == sha(ROOT / 'src/t024/mechanism.py'), 'Mechanism source binding is stale')
    current_input_bindings(mechanism['input_sources'])
    review_cases = []
    for path in review_paths:
        reviewed = load(path)
        require(isinstance(reviewed.get('cases'), list), f'Mechanism review has no case records: {path}')
        review_cases.extend(row['sample_id'] for row in reviewed['cases'])
    require(set(review_cases) == set(mechanism['selected_ids']), 'Original-PDF descriptive reviews do not cover exactly the selected packets')
    for row in rows(output / 'mechanism_cases.jsonl'):
        require(sha(resolve(row['packet']['path'])) == row['packet']['sha256'], 'Mechanism packet hash differs')
    require(report.exists() and report.stat().st_size > 0, 'Final T024 report is missing or empty')
    server, runtime = load(output / 'server.json'), load(output / 'runtime_completion.json')
    sessions = rows(output / 'server_sessions.jsonl')
    require(sessions and server.get('state') == 'released' and runtime.get('live') is False,
            'Owned GPU runtime has not released its service')
    child_live = proc(server['pid']) == {key: server[key] for key in ('start_ticks', 'pgid', 'command')}
    wrapper_live = proc(server['wrapper_pid']) == server['wrapper_identity']
    with socket.socket() as sock:
        sock.settimeout(.5)
        port_open = sock.connect_ex(('127.0.0.1', 8049)) == 0
    require(not child_live and not wrapper_live and not port_open, 'Owned server/wrapper identity or port 8049 is still live')
    occupied = sum(row['occupied_seconds'] for row in sessions)
    require(occupied <= 10800 and math.isclose(occupied, runtime['cumulative_seconds'], abs_tol=1e-6), 'Cumulative GPU runtime budget/accounting differs')
    metrics = load(output / 'metrics.json')
    require(metrics['plan_sha256'] == plan_hash and metrics['costs']['judge']['physical_requests'] == len(judge_starts), 'Metrics request or plan binding differs')
    for arm in ARMS:
        require(metrics['costs']['generation'][arm]['physical_requests'] == len(generation_starts[arm]), 'Metrics generation ledger count differs')
    cpu_sessions, discarded_sessions = rows(output / 'online_sessions.jsonl'), rows(output / 'preflight_mpdoc/online_sessions.jsonl')
    formal_cpu_wall = sum(row['process_wall_seconds'] for row in cpu_sessions)
    discarded_cpu_wall = sum(row['process_wall_seconds'] for row in discarded_sessions)
    require(formal_cpu_wall + discarded_cpu_wall <= 7200, 'All actual candidate CPU preparation exceeds frozen wall budget')
    source_counts = dict(Counter(row['judgment_source']['kind'] for row in judgments))
    gpu_after = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader'], text=True)
    correction_files = [output / name for name in ['preflight_archive.json', 'preflight_generation_freeze_v1.json',
        'guard_correction_independent_audit.json', 'offline_analysis_guard_correction.json']]
    require(all(path.exists() for path in correction_files), 'Preflight or offline correction provenance is missing')
    correction = frozen.get('pre_generation_source_guard_correction', {})
    require(correction.get('physical_generation_requests_before_correction') == 0
            and sha(resolve(correction['previous_freeze_path'])) == correction['previous_freeze_sha256'],
            'Prior generation source-guard correction binding differs')
    return {'task': 'T024', 'state': 'DONE', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'plan_sha256': plan_hash, 'freeze_sha256': sha(freeze_path), 'audit_passed': True, 'audit_complete': True,
        'case_pairs': 80, 'fresh_generated_terminal_rows': 160, 'resolved_score_rows': 160,
        'physical_generation_requests': sum(map(len, generation_starts.values())), 'physical_new_judge_requests': len(judge_starts),
        'score_sources': source_counts, 'execution_failure_zero_rows': sum(bool(r.get('execution_failure')) for r in judgments),
        'unresolved_requests_or_scores': 0, 'protected_historical_files_verified_unchanged': len(protected),
        'fixed_summary_code_budget': True, 'only_candidate_source_intervention_verified': True,
        'fixed_baseline_rerun': False, 'new_methods_attempted': False, 'expanded_beyond_frozen80': False,
        'primary_cached_minus_online': metrics['primary_cached_minus_online']['all'],
        'runtime_released': True, 'owned_server_identity_alive': child_live, 'owned_wrapper_identity_alive': wrapper_live,
        'owned_port8049_open': port_open, 'runtime_seconds': occupied, 'gpu_after': gpu_after,
        'candidate_preparation': {'formal_process_wall_seconds': formal_cpu_wall, 'discarded_preflight_process_wall_seconds': discarded_cpu_wall,
            'all_process_wall_seconds': formal_cpu_wall + discarded_cpu_wall,
            'formal_measured_cost': supplement['candidate_source_cost'],
            'discarded_preflight_measured_cost': metrics['costs']['discarded_preflight_candidate_preparation']},
        'generation_measured_cost': metrics['costs']['generation'], 'judge_measured_cost': metrics['costs']['judge'],
        'evidence_sources': {str(path.relative_to(ROOT)): identity(path) for path in [audit_path, stats_path, supplement_path,
            output / 'metrics.json', mechanism_path, report] + review_paths + correction_files},
        'post_freeze_independent_analysis_sources': {str(path.relative_to(ROOT)): sha(path) for path in
            [ROOT / 'src/t024/complete.py', ROOT / 'src/t024/independent_statistics.py', ROOT / 'src/t024/mechanism.py', ROOT / 'src/t024/supplement.py']},
        'corrections_preserved': {'frontend_environment': frozen.get('frontend_environment_correction'),
                                 'pre_generation_source_guard': correction,
                                 'offline_analysis_guard': identity(output / 'offline_analysis_guard_correction.json')},
        'original_untracked_work_outside_T024_not_read_or_modified': ORIGINAL_UNTRACKED,
        'model_or_api_calls_in_completion_check': 0}


def immutable(path, value):
    body = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()
    require(not path.exists(), f'Completion artifact already exists; inspect before replacing: {path}')
    with path.open('xb') as handle:
        handle.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--report', type=Path, default=ROOT / 'research/reports/T024_report.md')
    parser.add_argument('--mechanism-reviews', type=Path, nargs='+')
    parser.add_argument('--check-only', action='store_true', help='Perform complete read-only verification without writing manifest or completion')
    args = parser.parse_args()
    output, report = args.output_dir.resolve(), args.report.resolve()
    review_paths = ([resolve(path) for path in args.mechanism_reviews] if args.mechanism_reviews
                    else sorted(output.glob('mechanism_review*.json')))
    if not args.check_only:
        require(not (output / 'completion.json').exists() and not (output / 'artifact_manifest.json').exists(),
                'Completion/manifest already exists; use --check-only or inspect explicitly')
    result = verify(output, report, review_paths)
    manifest = artifacts(output, report)
    if args.check_only:
        print(json.dumps({'verified': True, 'would_write_files': len(manifest['files']), 'case_pairs': 80,
                          'model_or_api_calls': 0, 'outputs_written': False}))
        return
    manifest_path = output / 'artifact_manifest.json'
    immutable(manifest_path, manifest)
    result['artifact_manifest_sha256'] = sha(manifest_path)
    result['artifact_file_count'] = len(manifest['files'])
    immutable(output / 'completion.json', result)
    print(json.dumps({key: result[key] for key in ['state', 'case_pairs', 'fresh_generated_terminal_rows',
        'resolved_score_rows', 'physical_generation_requests', 'physical_new_judge_requests', 'runtime_released', 'artifact_file_count']}))


if __name__ == '__main__':
    main()
