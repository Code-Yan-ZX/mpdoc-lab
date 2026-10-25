"""Index settled T035 deliverables without running models or altering scores."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import time
import socket

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'research/results/T035'
ARTIFACTS = Path('/home/yzx/doct/artifacts/T035')

def sha(p):
    digest = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def spec(p):
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)}

def save(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def excluded(p):
    return '__pycache__' in p.parts or p.suffix == '.lock' or p.name == 'artifact_manifest.json'

def main():
    analysis = json.loads((OUT / 'analysis.json').read_text())
    review = json.loads((OUT / 'independent_review.json').read_text())
    driver = json.loads((OUT / 'driver_state.json').read_text())
    server = json.loads((OUT / 'server.json').read_text())
    assert review['status'] == 'PASS', review.get('status')
    assert review['analysis_sha256'] == sha(OUT / 'analysis.json')
    assert driver['phase'] == 'completed' and server['state'] == 'released'
    with socket.socket() as owned_socket:
        owned_socket.settimeout(1)
        assert owned_socket.connect_ex(('127.0.0.1', 8035)) != 0
    assert not any(Path(f'/proc/{pid}').exists() for pid in [303175, 303176, 303188, 304908])
    assert analysis['complete_valid_scores'] == analysis['complete_logical_generations'] == 128
    assert analysis['decision'] == 'stop_this_direction_change_direction'
    assert not analysis['any_oracle_training_eligible']
    finished = time.time()
    started = 1792923149.0  # 2026-10-25 10:12:29 UTC; fixed protocol start.
    assert finished <= driver['deadline_unix'] == started + 86400
    cost = analysis['generation_and_judging_cost']
    completion = dict(experiment='T035', status='DONE', decision=analysis['decision'],
        plan_sha256=analysis['plan_sha256'], code_execution_commit='c9aa2115',
        analysis=spec(OUT / 'analysis.json'), independent_review=spec(OUT / 'independent_review.json'),
        source_review=spec(OUT / 'source_review.json'),
        correct={arm: row['correct'] for arm, row in analysis['aggregate']['arms'].items()},
        historical_correct_retained={arm: row['historical_correct_retained'] for arm,row in analysis['intervention_diagnosis'].items()},
        oracle_gates=analysis['oracle_gate_results'],
        source_mechanism_oracle_gates=analysis['source_mechanism_review']['oracle_arms'],
        complete_logical_generations=128, complete_valid_scores=128, unresolved_judgments=0,
        source_review_targets=16, source_review_physical_cases=11,
        physical_generation_requests=cost['study_physical_generation_requests'],
        physical_judge_requests=cost['judging']['physical_judge_requests'],
        cost=cost, gpu_state='released', owned_port_8035_released=True,
        owned_runtime_processes_released=True,
        task_started_unix=started, finalized_unix=finished,
        elapsed_seconds_to_finalize=finished-started, deadline_unix=driver['deadline_unix'],
        within_one_day=True, scientific_assets_unchanged=159,
        standing_baseline=dict(name='SD + DocMemo summaries', task='T029', condition='s1c0p0/r1', correct=661, n=1091, changed=False),
        training_runs=0, expansion_runs=0, post_result_tuning_or_reruns=0,
        next_direction_experiments_started=0,
        limitations=['B0071 detail truncates Algorithm 2 although the full page remains in overview; this is an acknowledged pre-generation semantic completeness review miss.',
            'C/D0628 gain includes A output-ceiling execution failure and is not certified as a clean reading repair.',
            'Historical-score-enriched, source-privileged diagnostic; not population accuracy, fresh generalization or an ideal universal reading bound.',
            'Equal model, call, output, visual and auxiliary caps do not imply equal actual token usage, compute or preprocessing cost.'])
    save(OUT / 'completion.json', completion)
    listed = [ROOT / '.gitignore', ROOT / 'README.md', ROOT / 'research/STATUS.md',
        ROOT / 'research/USER_DIRECTIVES.md', ROOT / 'research/reports/EXPERIMENT_REVIEW.md',
        ROOT / 'research/reports/T035_report.md', ROOT / 'research/protocols/T035_reading_upper_bound.md']
    listed += [p for folder in [ROOT / 'src/t035', OUT] for p in folder.rglob('*') if p.is_file() and not excluded(p)]
    listed = sorted(set(listed))
    assert all(p.stat().st_size < 50_000_000 for p in listed)
    external = sorted(p for p in ARTIFACTS.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.lock')
    manifest = dict(experiment='T035', status='complete', created_unix=time.time(),
        code_execution_commit='c9aa2115', plan_sha256=analysis['plan_sha256'],
        repository_files=[spec(p) for p in listed], external_files=[spec(p) for p in external],
        repository_file_count=len(listed), external_file_count=len(external),
        external_total_bytes=sum(p.stat().st_size for p in external),
        exclusions=['artifact_manifest.json itself (no self-hash)', '__pycache__', 'advisory locks'],
        note='Local PNGs, compressed HTTP wires, full traces and service logs are retained externally. Repository per-sample outputs and analysis are sufficient for score/paired recomputation when these bound external inputs are present; no model call is needed.')
    save(OUT / 'artifact_manifest.json', manifest)
    print(json.dumps(dict(completion='DONE', decision=analysis['decision'], repository_files=len(listed), external_files=len(external), external_total_bytes=manifest['external_total_bytes'], elapsed_seconds=finished-started)))

if __name__ == '__main__':
    main()
