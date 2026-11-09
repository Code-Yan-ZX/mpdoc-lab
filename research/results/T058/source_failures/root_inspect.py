"""Collect the root review's nine existing traces and native PDF text (CPU only)."""
import hashlib
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
ART = Path('/home/yzx/doct/artifacts/T058/source_root')
IDS = {'mmlb-' + x for x in ('0069', '0073', '0282', '0297', '0304', '0892', '0923', '0978', '0852')}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ART.mkdir(parents=True, exist_ok=True)
    joint = ROOT / 'research/results/T058/complementarity/joint160.jsonl'
    label_path = ROOT / 'research/results/T049/judgments.jsonl'
    cases = [json.loads(l) for l in joint.read_text().splitlines()]
    labels = {r['sample_id']: r for l in label_path.read_text().splitlines()
              if (r := json.loads(l))['arm'] == 'B_doclens'}
    result = []
    for case in cases:
        sid = case['sample_id']
        if sid not in IDS:
            continue
        b = case['methods']['B_doclens']
        tp = Path(b.get('trace_path') or f'/home/yzx/doct/artifacts/T045/traces/B_doclens/{sid}.json')
        if not tp.exists():
            tp = Path(f'/home/yzx/doct/artifacts/T048/traces/B_doclens/{sid}.json')
        trace = json.loads(tp.read_text()) if tp.exists() else {}
        official = trace.get('official_result') or {}
        pdf = Path('/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents') / case['doc_id']
        doc = pymupdf.open(pdf)
        native = ART / f'{sid}.native.txt'
        native.write_text('\n'.join(f'\n=== Physical page {i} ===\n{p.get_text()}' for i, p in enumerate(doc, 1)))
        result.append({
            'sample_id': sid, 'question': case['question'], 'doc_id': case['doc_id'],
            'pdf_path': str(pdf), 'pdf_sha256_inherited': case['pdf_sha256'],
            'page_count': len(doc), 'selected_pages': b['pages_for_qa'],
            'prediction': b['prediction'], 'execution_status': b['execution_status'],
            'trace_path': str(tp) if tp.exists() else None,
            'trace_sha256': sha(tp) if tp.exists() else None,
            'candidates': [{'index': i, 'prediction': official.get(f'cand{i}_prediction'),
                            'analysis': official.get(f'cand{i}_analysis')} for i in range(1, 9)],
            'adjudicator_analysis': official.get('adjudicator_analysis'),
            'stage_calls': trace.get('stage_calls'),
            'standing_score': b['score'],
            'standing_reference_as_recorded': (labels[sid].get('raw_judgment') or {}).get('ground_truth'),
            'native_text_path': str(native), 'native_text_sha256': sha(native),
            'error_traceback': trace.get('error_traceback'),
        })
        print(sid, 'candidates', [str(x['prediction'])[:80] for x in result[-1]['candidates']],
              'reference', result[-1]['standing_reference_as_recorded'])
    assert {r['sample_id'] for r in result} == IDS
    output = {
        'scope': 'Source/trace diagnostics, not grading; PDF SHA inherited from previous completed audit.',
        'script_sha256': sha(Path(__file__)),
        'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (joint, label_path)},
        'cases': result,
    }
    (OUT / 'root_trace_snapshot.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    for name, pages in [('2401.18059v1.pdf', [2, 7]), ('2310.07609v1.pdf', [1]),
                        ('2305.13186v3.pdf', [2, 14]), ('PP_2021.04.22_voting-access_REPORT.pdf', [10]),
                        ('2312.04350v3.pdf', [3])]:
        doc = pymupdf.open(Path('/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents') / name)
        for page in pages:
            target = ART / f'{name}.p{page}.png'
            doc[page-1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(target)
            print(target)


if __name__ == '__main__':
    main()
