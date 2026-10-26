"""Freeze exact T041 service inputs; never launches GPU/API work."""
from __future__ import annotations

import json
from pathlib import Path

from src.t041 import runtime
from src.t041 import runner
from src.t041.prepare import encoded, sha, save_once

ROOT,OUT,ART = runtime.ROOT,runtime.RUNTIME_DIR,runtime.ARTIFACT_DIR


def freeze(gpu_id):
    if type(gpu_id) is not int or gpu_id not in (0, 1, 2):
        raise ValueError('Select one available GPU before freezing')
    study_path = OUT/'study_start.json';study = json.loads(study_path.read_text())
    if sha(study['protocol_path']) != study['protocol_sha256']:
        raise ValueError('Original protocol changed after stage start')
    mp = ART/'reader/prepared_manifest.json';manifest = json.loads(mp.read_text())
    runner.validate_manifest(manifest,verify_payloads=True)
    inventory_path = runtime.MODEL_INVENTORY
    inventory = json.loads(inventory_path.read_text())
    plan_path = OUT/'reader_plan.json'
    plan = dict(schema_version=1,experiment='T041',config=dict(runtime.FIXED,gpu_id=gpu_id,
        runtime_dir=str(OUT),artifact_dir=str(ART),started_unix=study['started_unix'],
        deadline_unix=study['deadline_unix'],completion_marker='generation_complete.json'),
        protocol=dict(path=study['protocol_path'],sha256=study['protocol_sha256']),
        amendments=[dict(path=str(p),sha256=sha(p)) for p in runtime.AMENDMENTS],
        model_inventory=dict(path=str(inventory_path),sha256=sha(inventory_path)),
        reader=dict(output_dir=str(ART/'reader'),prepared_manifest_path=str(mp),prepared_manifest_sha256=sha(mp)))
    sources = dict(manifest['source_sha256'])
    for p in [Path(__file__).resolve(), Path(study['protocol_path']), *runtime.AMENDMENTS]:
        sources[str(p)] = sha(p)
    resources = {r['resolved']:r['sha256'] for r in inventory['files']}
    resources.update(manifest['input_sha256'])
    protection = json.loads((OUT/'protected_before.json').read_text())
    for asset in protection['assets']:
        resources[asset['path']] = asset['sha256']
    for p in [inventory_path, Path(inventory['prior_inventory']['path']), study_path, mp,
              OUT/'selection.json', OUT/'selection_receipt.json', OUT/'request_preparation_receipt.json',
              OUT/'protected_before.json']:
        resources[str(p)] = sha(p)
    frozen = dict(schema_version=1,experiment='T041',sources=sources,resources=resources)
    runtime._verify_model_inventory(plan,frozen)
    save_once(plan_path,plan)
    frozen['plan_sha256'] = sha(plan_path)
    save_once(runtime.freeze_path(plan_path),frozen)
    runner.load_plan(plan_path,verify_payloads=True)
    report = dict(experiment='T041',status='FROZEN_ZERO_GENERATIONS',plan_path=str(plan_path),
        plan_sha256=sha(plan_path),freeze_path=str(runtime.freeze_path(plan_path)),
        freeze_sha256=sha(runtime.freeze_path(plan_path)),source_files=len(sources),resource_files=len(resources),
        logical_requests=len(manifest['jobs']),physical_requests=manifest['physical_request_count'],
        qa_calls=0,judge_calls=0)
    save_once(OUT/'freeze_receipt.json',report)
    print(json.dumps(report))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-id',type=int,choices=(0,1,2),required=True)
    freeze(parser.parse_args().gpu_id)
