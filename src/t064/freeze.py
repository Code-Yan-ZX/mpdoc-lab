"""Freeze the complete public cohort, verified author inputs, code and budgets."""
from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import platform
import subprocess
import sys
import time

from .common import ART, OUT, PLAN, ROOT, SEED, rows, save, sha
from src.t063.common import PLAN as PRIOR_PLAN, load_plan as load_prior
from src.t063.official_runtime import RuntimeSettings, source_inventory
from src.t053.judge import CONTRACT


def interface_ids(cases):
    """A fixed public selection, never a score/answer-dependent gate."""
    old = rows('/home/yzx/doct/artifacts/T063/public_cases.jsonl')
    smoke = [c['sample_id'] for c in old if c['split'] == 'smoke']
    maximum = max(c['n_pages'] for c in cases)
    longest = min(c['sample_id'] for c in cases if c['n_pages'] == maximum)
    chosen = sorted(set(smoke+[longest]))
    if len(smoke) != 2 or len(chosen) != 3 or maximum != 468:
        raise ValueError('Expected two prior public smoke IDs plus one longest-document ID')
    return chosen


def freeze():
    if PLAN.exists():
        raise FileExistsError('T064 is already frozen')
    if any((OUT / n).exists() for n in ('owner_starts.jsonl', 'generation_events.jsonl', 'case_attempts.jsonl')):
        raise RuntimeError('Cannot freeze after inference/owner starts')
    selected = json.loads((OUT / 'selection.json').read_text())
    if (selected['questions'] != 1091 or selected['counts'] != {'formal': 1091}
            or selected['preparation_status'] != 'complete' or selected['rendering_exceptions']):
        raise RuntimeError('Every original case and all physical pages must be prepared')
    decision = json.loads((OUT / 'source_decision.json').read_text())
    audit = json.loads((OUT / 'source_asset_audit.json').read_text())
    if decision.get('approved') is not True or 'mi_phone.pdf' not in decision.get('overrides', {}):
        raise RuntimeError('Require an authenticated, independently saved mi_phone source correction')
    source_check = audit['all_135_author_github_asset_audit']
    if (source_check['official_pdf_names'] != 135 or source_check['matched'] != 134
            or source_check['corrected_asset_matches'] is not True
            or source_check['remaining_known_author_asset_mismatches_after_override']):
        raise RuntimeError('Official full PDF source inventory is not fully reconciled')
    validation = json.loads((ART / 'preparation_validation.json').read_text())
    comparison = json.loads((ART / 'cpu_interface_comparison.json').read_text())
    if validation.get('status') != 'PASS' or comparison.get('status') != 'PASS':
        raise RuntimeError('Preparation and matched processor checks must both pass')
    public = rows(selected['public_cases_path'])
    if (len(public) != 1091 or len({c['sample_id'] for c in public}) != 1091
            or any(c['split'] != 'formal' or c['preparation_status'] != 'complete' for c in public)):
        raise ValueError('Full public identity/preparation changed')
    ids = interface_ids(public)
    checks = []
    for arm in ('base', 'insight'):
        check = json.loads((ART / f'cpu_interface_{arm}.json').read_text())
        if (check.get('status') != 'PASS' or check.get('model_requests') != 0
                or {c['sample_id'] for c in check['cases']} != set(ids)
                or any(c['images'] != c['n_pages'] or not c['full_document_order_preserved']
                       or not c['fit'].get('fits_prompt_length') for c in check['cases'])):
            raise ValueError('Full-page long-document CPU author encoding did not pass')
        checks.append(check)
    a = {c['sample_id']: c for c in checks[0]['cases']}
    b = {c['sample_id']: c for c in checks[1]['cases']}
    for sid in ids:
        for key in ('source_prompt_tokens', 'backend_prompt_tokens_before_mm_expansion', 'prompt_sha256', 'n_pages', 'images'):
            if a[sid][key] != b[sid][key]:
                raise RuntimeError('Public interface processors differ: '+sid+'/'+key)
    # This verifies the complete prior frozen author source/model/dependency
    # domain, rather than silently trusting copied metadata or old filenames.
    prior, prior_sha = load_prior()
    manifest = dict(prior['manifest'])
    manifest[str(PRIOR_PLAN)] = prior_sha
    manifest.update(selected['public_manifest'])
    paths = list((ROOT / 'src/t064').glob('*.py')) + [
        ROOT / 'scripts/t064_launch.sh', ROOT / 'research/protocols/T064_full_author_reproduction.md',
        OUT / 'selection.json', OUT / 'source_decision.json', OUT / 'source_asset_audit.json',
        OUT / 'worker_cpu_audit.py', OUT / 'worker_cpu_audit.json',
        OUT / 'controller_cpu_checks.py', OUT / 'controller_cpu_checks.json',
        OUT / 'judge_analyze_cpu_check.py', OUT / 'judge_analyze_cpu_check.json',
        OUT / 'statistics_consistency_review.json',
        OUT / 'closeout_cpu_check.py', OUT / 'closeout_cpu_check.json',
        ART / 'interface_cases.jsonl', ART / 'cpu_interface_base.json', ART / 'cpu_interface_insight.json']
    paths += [ART / 'cpu_interface_check.py']
    paths += [ART / 'preparation_validation.json', ART / 'cpu_interface_comparison.json']
    # Raw HTTP metadata and the official original PDF provenance are immutable
    # inputs too. Do not freeze runtime logs, results or controller state.
    paths += [p for p in (ART / 'source_audit').rglob('*') if p.is_file()]
    for path in paths:
        manifest[str(path)] = sha(path)
    environment = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
        packages={name: importlib.metadata.version(name) for name in (
            'torch', 'vllm', 'transformers', 'qwen-vl-utils', 'Pillow', 'numpy', 'openai')},
        cuda_toolkit='/usr/local/cuda-12.9')
    save(OUT / 'runtime_environment.json', environment)
    manifest[str(OUT / 'runtime_environment.json')] = sha(OUT / 'runtime_environment.json')
    now = time.time()
    engine = dict(prior['engine'])
    engine.pop('gpu')
    engine.update(gpu_memory_utilization=.80, limit_mm_per_prompt={'image': 512})
    plan = dict(experiment='T064', schema=1, seed=SEED, arms=['base', 'insight'],
        code_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        created_unix=now, deadline_unix=now+72*3600, judge_deadline_unix=now+84*3600,
        gpu_owner_seconds=48*3600, phase_seconds=12*3600, startup_seconds=1200,
        case_seconds=1800, max_owner_epochs=24, max_judge_requests=2182,
        resource_policy=dict(eligible_gpus=[0, 1, 2], reserve_mib=3072,
            max_utilization_percent=5, stable_idle_seconds=60, poll_seconds=15,
            initial_queue_seconds=24*3600, max_no_progress_owners=3),
        public_cases_path=selected['public_cases_path'], truth_path=selected['truth_path'],
        manifest=manifest, private_manifest=selected['private_manifest'],
        interface_ids=ids, interface_counted_in_full_denominator=True, questions=1091,
        physical_pdfs=selected['physical_pdfs'], unique_physical_pages=selected['unique_physical_pages'],
        models=prior['models'], runtime=dataclasses.asdict(RuntimeSettings()), engine=engine,
        limits=dict(generation_physical=24002, workers=8), judge_contract=CONTRACT,
        standing_input=prior['standing_input'], full_paper_reproduction=False,
        historical_exposure=True, independent_confirmation=False, source=source_inventory(),
        inherited_plan_sha256=prior_sha, source_correction=decision['overrides'],
        closeout=dict(auto_checkpoint=True, auto_push=True, only_task_scope=True),
        innovation_evaluated=False)
    # Fail before producing a runnable plan if any inherited or newly prepared
    # file differs from its stated identity, including every rendered page.
    for name, expected in manifest.items():
        if sha(name) != expected:
            raise ValueError('Freeze input differs: '+name)
    for name, expected in selected['private_manifest'].items():
        if sha(name) != expected:
            raise ValueError('Private source differs: '+name)
    save(PLAN, plan)
    print(json.dumps(dict(status='FROZEN', plan_sha256=sha(PLAN), public_files=len(manifest),
        questions=1091, interface_ids=ids, native_request_cap=24002)), flush=True)


if __name__ == '__main__':
    freeze()
