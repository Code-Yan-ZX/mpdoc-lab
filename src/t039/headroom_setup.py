"""One-time CPU materialization of the preregistered development diagnostic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time

from src.t039.headroom_prepare import select_cases, adapt_native_label

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T039')
OUT = ROOT / 'research/results/T039/headroom'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def write(path, value, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = ('\n'.join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in value)
            if lines else json.dumps(value, ensure_ascii=False, indent=2)) + '\n'
    with path.open('x') as f:
        f.write(body)


def main():
    gate_path = ROOT / 'research/results/T039/data_gate_closeout.json'
    gate = json.loads(gate_path.read_text())
    assert gate['passed'] is True and all(v is True for v in gate['gates'].values())
    protocol = ROOT / 'research/protocols/T039_reader_headroom.md'
    committed = subprocess.check_output(['git', 'show', 'HEAD:research/protocols/T039_reader_headroom.md'], cwd=ROOT)
    assert committed == protocol.read_bytes(), 'Protocol must be committed before activation'
    original = ART / 'cohort.jsonl'
    expected = '26f61a3056a11d592319244b256eb5c09da4bb2e2580ade5645156077d06e509'
    assert sha(original) == expected
    if (OUT / 'study_start.json').exists():
        raise RuntimeError('Stage already started; never reset its deadline')
    began = time.time()
    write(OUT / 'study_start.json', dict(experiment='T039_HEADROOM', started_unix=began,
        deadline_unix=began + 86400, source_mapping_deadline_unix=began + 8 * 3600,
        gpu_limit_seconds=14400, protocol_path=str(protocol), protocol_sha256=sha(protocol),
        data_gate_path=str(gate_path), data_gate_sha256=sha(gate_path),
        protocol_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()))
    cohort = rows(original)
    selected = select_cases(cohort)
    formal = selected['cases']
    used = {r['pdf_sha256'] for r in formal}
    interface = []
    for row in sorted(cohort, key=lambda c: (c['selection_rank'], c['sample_id'])):
        if row['pdf_sha256'] not in used:
            used.add(row['pdf_sha256'])
            interface.append(row)
            if len(interface) == 2:
                break
    assert len(interface) == 2
    write(ART / 'headroom/cohort.jsonl', formal, lines=True)
    write(ART / 'headroom/interface_cohort.jsonl', interface, lines=True)
    source_index = json.loads((ART / 'mining/mining_index.json').read_text())
    mined = {r['sample_id']: r for r in source_index['cases']}
    labels = {r['sample_id']: r for r in rows(ART / 'labels.jsonl')}
    retrieval, packets, native = [], [], []
    keys = ('sample_id', 'doc_id', 'pdf_path', 'pdf_sha256', 'total_pages', 'question',
            'question_sha256', 'selection_rank', 'question_id')
    for split, values in [('formal', formal), ('interface', interface)]:
        for case in values:
            ref = mined[case['sample_id']]
            assert sha(ref['path']) == ref['sha256']
            mining = json.loads(Path(ref['path']).read_text())
            source_path = mining['source_index_path']
            assert sha(source_path) == mining['source_index_sha256']
            item = {k: case[k] for k in keys}
            item.update(split=split, native_index_path=source_path,
                        native_index_sha256=mining['source_index_sha256'])
            retrieval.append(item)
            label = labels[case['sample_id']]
            native.append(dict(sample_id=case['sample_id'], split=split,
                               **adapt_native_label(case, label)))
            if split == 'formal':
                packet = dict(schema_version=1, case=item, native_label=label,
                    native_label_sha256=hashlib.sha256(json.dumps(label, ensure_ascii=False,
                        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
                    official_reference_pages=label['evidence_pages_1based'],
                    existing_original_render_directory=str(ART / 'review_packets/renders' / case['pdf_sha256']),
                    source_protocol_path=str(protocol), source_protocol_sha256=sha(protocol),
                    stage_started_unix=began, source_mapping_deadline_unix=began + 8 * 3600,
                    note='Native official GT is a disclosed offline seed, never a source certificate. No retrieval ranking or prediction supplied.')
                pp = ART / 'headroom/source_packets' / (case['sample_id'] + '.json')
                write(pp, packet)
                packets.append(dict(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'],
                    question_sha256=case['question_sha256'], packet_path=str(pp), packet_sha256=sha(pp)))
    write(ART / 'headroom/retrieval_cases.jsonl', retrieval, lines=True)
    write(ART / 'headroom/native_label_adapters.jsonl', native, lines=True)
    write(ART / 'headroom/source_packet_manifest.jsonl', packets, lines=True)
    selected['audit'].update(interface_sample_ids=[r['sample_id'] for r in interface],
        interface_physical_pdfs=2, split_role='development_diagnostic_not_independent_confirmation',
        artifacts={str(p): sha(p) for p in [ART / 'headroom/cohort.jsonl',
            ART / 'headroom/interface_cohort.jsonl', ART / 'headroom/retrieval_cases.jsonl',
            ART / 'headroom/native_label_adapters.jsonl', ART / 'headroom/source_packet_manifest.jsonl']},
        setup_source_sha256=sha(__file__), protocol_sha256=sha(protocol),
        data_gate_sha256=sha(gate_path), finished_unix=time.time())
    write(OUT / 'selection_receipt.json', selected['audit'])
    print(json.dumps(dict(formal=48, formal_pdfs=48, interface=2, actual_model_calls=0)))


if __name__ == '__main__':
    main()
