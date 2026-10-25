"""Create exact headroom runtime plans after source mapping has been locked.

No process/model/API launch. A later reader plan shares the same clock and GPU
ledger; changing a phase never resets the original ceilings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from src.t039 import headroom_runtime as rt
from src.t039 import headroom_retrieve as retrieval

ROOT, OUT, ART = rt.ROOT, rt.RUNTIME_DIR, rt.ARTIFACT_DIR


def read(path):
    return json.loads(Path(path).read_text())


def save_new(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def create(kind):
    if kind not in ('encoder', 'reader'):
        raise ValueError('Unknown headroom phase')
    study_path = OUT / 'study_start.json'
    study = read(study_path)
    if time.time() >= study['deadline_unix']:
        raise RuntimeError('Headroom absolute deadline reached')
    selection_path = OUT / 'selection_receipt.json'
    selection = read(selection_path)
    cases_path = ART / 'retrieval_cases.jsonl'
    cases_sha = selection['artifacts'][str(cases_path)]
    cases = retrieval.load_cases(cases_path, cases_sha)
    source_path = OUT / 'oracle_mapping_receipt.json'
    source = read(source_path)
    mapping_path = Path(source['mapping_path'])
    if (source['formal_cases'] != 48 or rt.sha(mapping_path) != source['mapping_sha256'] or
            source['kind'] != 'dual_source_positive_mapping_with_ROOT_original_replay'):
        raise ValueError('Missing complete fixed48 source mapping/replay')
    mapping = [json.loads(x) for x in mapping_path.read_text().splitlines() if x]
    formal = [x for x in cases if x['split'] == 'formal']
    if [x['sample_id'] for x in mapping] != [x['sample_id'] for x in formal]:
        raise ValueError('Source mapping differs from fixed48 identities/order')
    c = sum(x['status'] == 'SOURCE_CERTIFIED' for x in mapping)
    if c != source['source_certified_cases'] or c < 4:
        raise ValueError('Source coverage gate C>=4 is not established')
    for name, expected in source['input_sha256'].items():
        if rt.sha(name) != expected:
            raise ValueError('Locked source mapping input changed')
    if (rt.sha(study['protocol_path']) != study['protocol_sha256'] or
            rt.sha(study['data_gate_path']) != study['data_gate_sha256']):
        raise ValueError('Pre-registered protocol/data gate changed')
    inventory_path = OUT / 'model_inventory.json'
    inventory = read(inventory_path)
    config = dict(rt.FIXED, runtime_dir=str(OUT), artifact_dir=str(ART),
        started_unix=study['started_unix'], deadline_unix=study['deadline_unix'],
        completion_marker='generation_complete.json')
    plan_path = OUT / (kind + '_plan.json')
    plan = dict(schema_version=1, experiment='T039_HEADROOM', config=config,
        protocol=dict(path=study['protocol_path'], sha256=study['protocol_sha256']),
        data_gate=dict(path=study['data_gate_path'], sha256=study['data_gate_sha256']),
        model_inventory=dict(path=str(inventory_path), sha256=rt.sha(inventory_path)),
        source_mapping_receipt=dict(path=str(source_path), sha256=rt.sha(source_path)),
        retrieval=dict(cases_path=str(cases_path), cases_sha256=cases_sha,
            output_dir=str(ART / 'retrieval'), encoder_path=str(retrieval.ENCODER),
            encoder_base_path=str(retrieval.ENCODER_BASE), rules_sha256=retrieval.RULES_SHA256,
            source_certified_cases=c),
        encoder=dict(argv=[rt.PYTHON, '-m', 'src.t039.headroom_retrieve', '--plan', str(plan_path)]))
    sources = [Path(__file__).resolve(), Path(rt.__file__).resolve(), Path(retrieval.__file__).resolve(),
        ROOT / 'src/t039/mine.py', ROOT / 'src/t039/headroom_prepare.py',
        ROOT / 'src/t039/headroom_setup.py', ROOT / 'src/t039/headroom_oracle.py',
        ROOT / 'src/t035/runner.py', Path(study['protocol_path'])]
    resources = {r['resolved']: r['sha256'] for r in inventory['files']}
    for p in [inventory_path, Path(inventory['prior_inventory']['path']),
              OUT / 'environment_versions.json', study_path, selection_path, source_path,
              mapping_path, cases_path, Path(study['data_gate_path'])]:
        resources[str(p.resolve())] = rt.sha(p)
    for case in cases:
        for key, hash_key in [('pdf_path','pdf_sha256'), ('native_index_path','native_index_sha256')]:
            resources[str(Path(case[key]).resolve())] = case[hash_key]
    if kind == 'reader':
        manifest_path = ART / 'reader/prepared_manifest.json'
        manifest = read(manifest_path)
        # Reader schema-specific completeness and P gate are verified by its
        # check entry point too; a preparation receipt must expose these counts.
        if manifest.get('formal_logical_requests') != 144 or manifest.get('interface_logical_requests') != 4:
            raise ValueError('Prepared request counts differ from fixed48+2 protocol')
        if type(manifest.get('source_swap_opportunities')) is not int or manifest['source_swap_opportunities'] < 4:
            raise ValueError('Source-swap opportunity gate P>=4 is not established')
        plan['reader'] = dict(prepared_manifest_path=str(manifest_path),
                              prepared_manifest_sha256=rt.sha(manifest_path), output_dir=str(ART/'reader'))
        sources.append(ROOT / 'src/t039/headroom_reader.py')
        resources[str(manifest_path)] = rt.sha(manifest_path)
    # Check inventory completeness cheaply; launch performs full resource SHA
    # verification exactly once under the shared ownership lock.
    frozen = dict(schema_version=1, experiment='T039_HEADROOM',
                  sources={str(p.resolve()):rt.sha(p) for p in sources}, resources=resources)
    rt._verify_model_inventory(plan, frozen)
    save_new(plan_path, plan)
    frozen['plan_sha256'] = rt.sha(plan_path)
    save_new(rt.freeze_path(plan_path), frozen)
    save_new(OUT / (kind + '_freeze_receipt.json'), dict(experiment='T039_HEADROOM',
        frozen_unix=time.time(), phase=kind, source_certified_cases=c,
        plan_path=str(plan_path), plan_sha256=rt.sha(plan_path),
        freeze_path=str(rt.freeze_path(plan_path)), freeze_sha256=rt.sha(rt.freeze_path(plan_path)),
        source_files=len(frozen['sources']), resource_files=len(resources), actual_model_calls=0))
    print(json.dumps(dict(phase=kind, plan_path=str(plan_path), plan_sha256=rt.sha(plan_path))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['encoder','reader'])
    create(parser.parse_args().kind)
