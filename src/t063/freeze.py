"""Freeze verified sources, models, image inputs and shared comparison policy."""
from __future__ import annotations

import dataclasses
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from .common import ART, OUT, PLAN, ROOT, SEED, BASE_MODEL, TRAINED_MODEL, rows, save, sha
from .official_runtime import OFFICIAL_ROOT, RuntimeSettings, source_inventory
from src.t053.judge import CONTRACT


def freeze():
    if PLAN.exists():
        raise FileExistsError('T063 is already frozen')
    if (OUT / 'phase_starts.jsonl').exists() or (OUT / 'generation_requests.jsonl').exists():
        raise RuntimeError('Cannot freeze after an owner/model request has started')
    selected = json.loads((OUT / 'selection.json').read_text())
    if selected['total_rendered_pages'] != 494 or selected['render_errors']:
        raise RuntimeError('Expected all 494 selected physical pages')
    acquisition = json.loads((ART / 'model_acquisition.json').read_text())
    if (acquisition['status'] != 'PASS' or acquisition['errors']
            or acquisition['revision'] != '8821a721652050a1e85116939fea6f3a6215a0ea'):
        raise RuntimeError('Author checkpoint acquisition is not fully verified')
    for record in acquisition['files']:
        if Path(record['path']).stat().st_size != record['bytes'] or sha(record['path']) != record['sha256']:
            raise ValueError('Acquired checkpoint changed: ' + record['path'])
        if record.get('expected_lfs_sha256') and record['sha256'] != record['expected_lfs_sha256']:
            raise ValueError('Author LFS SHA differs')
    inventory = source_inventory()
    public = {c['sample_id']: c for c in rows(selected['public_cases_path'])}
    encoding_checks = []
    for arm in ('base', 'insight'):
        check = json.loads((ART / f'author_encoding_check_{arm}.json').read_text())
        if check['status'] != 'PASS' or len(check['cases']) != 14 or check['model_requests'] != 0:
            raise RuntimeError('Full public CPU author encoding must pass before inference')
        if (check['settings'] != dataclasses.asdict(RuntimeSettings()) or check['source'] != inventory
                or {c['sample_id'] for c in check['cases']} != set(public)
                or any(c['n_pages'] != public[c['sample_id']]['n_pages'] or c['images'] != c['n_pages']
                       or c['full_document_order_preserved'] is not True for c in check['cases'])):
            raise RuntimeError('CPU encoding receipt source/settings/full-page identity differs')
        encoding_checks.append(check)
    identity = json.loads((ART / 'model_processor_identity.json').read_text())
    if (identity.get('status') != 'PASS' or identity.get('all_14_case_encodings_pass') is not True
            or len(identity.get('cases', [])) != 14 or identity.get('total_pages') != 494
            or identity.get('tokenizer', {}).get('full_vocab_identical') is not True
            or identity.get('tokenizer', {}).get('chat_template_identical') is not True):
        raise RuntimeError('Author/base processor identity is not fully verified')
    tensor_identity = json.loads((ART / 'processor_tensor_equivalence.json').read_text())
    if (tensor_identity.get('status') != 'PASS' or tensor_identity.get('total_pages') != 494
            or tensor_identity.get('public_cases_sha256') != sha(selected['public_cases_path'])):
        raise RuntimeError('Actual full-cohort processor tensors are not verified equivalent')
    manifest = dict(selected['public_manifest'])
    model_records = {}
    for arm, model_path in [('base', BASE_MODEL), ('insight', TRAINED_MODEL)]:
        files = [p for p in Path(model_path).iterdir() if p.is_file() and not p.name.endswith('.partial')]
        if len([p for p in files if p.suffix == '.safetensors']) != 4:
            raise RuntimeError('Expected four original model shards per arm')
        checks = [dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(files)]
        model_records[arm] = checks
        manifest.update({r['path']: r['sha256'] for r in checks})
    for checkout in (OFFICIAL_ROOT, OFFICIAL_ROOT / 'verl'):
        changed = subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain', '--untracked-files=no'], text=True)
        if changed:
            raise RuntimeError('Author tracked source was modified: ' + changed)
        names = subprocess.check_output(['git', '-C', str(checkout), 'ls-files', '-z']).split(b'\0')
        for name in names:
            if name:
                p = checkout / name.decode()
                if p.is_file():
                    manifest[str(p)] = sha(p)
    packages = {}
    for name in ('torch', 'vllm', 'transformers', 'qwen-vl-utils', 'omegaconf', 'Pillow', 'numpy', 'openai'):
        packages[name] = importlib.metadata.version(name)
    environment = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                       packages=packages, cuda_toolkit='/usr/local/cuda-12.9',
                       installed_packages=sorted((d.metadata['Name'], d.version)
                                                 for d in importlib.metadata.distributions()
                                                 if d.metadata.get('Name')))
    save(OUT / 'runtime_environment.json', environment)
    save(OUT / 'model_verification.json', dict(status='PASS', models=model_records,
         acquisition_receipt=dict(path=str(ART / 'model_acquisition.json'), sha256=sha(ART / 'model_acquisition.json'))))
    save(OUT / 'official_source_manifest.json', inventory)
    paths = list((ROOT / 'src/t063').glob('*.py')) + [
        ROOT / 'scripts/t063_launch.sh', ROOT / 'research/protocols/T063_open_source_reproduction.md',
        ROOT / 'src/t060/common.py', ROOT / 'src/t053/runtime.py', ROOT / 'src/t053/judge.py',
        ROOT / 'src/t059/judge.py', ROOT / 'evaluation/evaluate_responses.py',
        ROOT / 'research/baselines/sd_docmemo_summary_v1.json',
        ART / 'model_metadata.json', ART / 'model_acquisition.json',
        ART / 'author_encoding_check_base.json', ART / 'author_encoding_check_insight.json',
        ART / 'author_cpu_transport_check.json', ART / 'model_processor_identity.json',
        ART / 'processor_tensor_equivalence.json',
        ART / 'model_acquisition_events.jsonl', ART / 'model_metadata_prefetch.json']
    paths += list((ART / 'logs').glob('*.log'))  # CPU/acquisition logs only, before GPU phases exist.
    paths += [p for p in (ART / 'deps').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    paths += [p for p in OUT.iterdir() if p.suffix in ('.py', '.json')]
    for p in paths:
        manifest[str(p)] = sha(p)
    now = time.time()
    plan = dict(experiment='T063', schema=1, seed=SEED, arms=['base', 'insight'],
        code_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        created_unix=now, deadline_unix=now+4*3600, judge_deadline_unix=now+5*3600,
        gpu_owner_seconds=3*3600, phase_seconds=5400, max_judge_requests=100,
        public_cases_path=selected['public_cases_path'], truth_path=selected['truth_path'],
        manifest=manifest, private_manifest=selected['private_manifest'],
        models=dict(base=BASE_MODEL, insight=TRAINED_MODEL),
        runtime=dataclasses.asdict(RuntimeSettings()),
        engine=dict(gpu=0, dtype='bfloat16', tensor_parallel_size=1, max_model_len=131072,
                    gpu_memory_utilization=.85, max_num_seqs=1, max_num_batched_tokens=4096,
                    enable_prefix_caching=True, enable_chunked_prefill=True, enforce_eager=True,
                    limit_mm_per_prompt={'image': 128}, mm_processor_cache_gb=0,
                    skip_mm_profiling=True, trust_remote_code=False, seed=63019),
        limits=dict(generation_physical=500, workers=4), judge_contract=CONTRACT,
        standing_input='verbatim final assistant message; full author response trajectory retained separately',
        full_paper_reproduction=False, historical_exposure=True, source=inventory)
    save(PLAN, plan)
    print(json.dumps(dict(plan_sha256=sha(PLAN), files=len(manifest), status='FROZEN')), flush=True)


if __name__ == '__main__':
    freeze()
