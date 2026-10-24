"""Build a frozen, source-auditable T030 repair pilot without model calls.

Only ``method_input`` may enter a repair prompt. Selection strata, original
answers, factual reviews and old judge results are evaluation-only metadata.
All pages are the complete first historical QA input, in its original order.
These are purposefully selected mechanism cases, not a representative sample.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = Path('/home/yzx/doct/artifacts')
OUT = ROOT / 'research/results/T030/case_candidates.jsonl'

# The error cohort includes metric and counting-scope substitutions. It is not
# claimed that every case is a pure numeric-cell permutation.
ERRORS = {
    '0017': ('owner', [14]),
    '0214': ('metric', [10]),
    '0363': ('metric', [16, 17, 18]),
    '0379': ('owner_and_table_continuation', [10, 11]),
    '0547': ('configuration_row', [13]),
    '0798': ('section_scope', [7, 8, 15]),
    '0921': ('category_scope', [17]),
    '0994': ('printed_page_and_section_scope', [62, 63, 64, 65, 66, 67]),
    '1057': ('metric_definition', [40, 51]),
    '1075': ('metric_definition', [39]),
    '1078': ('gross_versus_net_metric', [53]),
    '1089': ('portfolio_versus_liability_scope', [104]),
}
CONTROLS = ['0007', '0029', '0064', '0096', '0104', '0116', '0179',
            '0210', '0221', '0240', '0295', '0303', '0399', '0423',
            '0449', '0457', '0461', '0501', '0515', '0576', '0600',
            '0621', '0637', '0648']
NA_CASES = ['0008', '0098', '0133', '0162', '0165', '0205', '0273',
            '0392', '0596', '0624', '0638', '0877']
DEV = [('0243', 'sdp'), ('0253', 'sd'), ('0281', 'sdp'),
       ('0317', 'sdp'), ('0487', 'sd'), ('0929', 'sdp'), ('0951', 'sd')]


@lru_cache(maxsize=None)
def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=None)
def source_lines(path: str) -> tuple:
    return tuple(Path(path).read_bytes().splitlines())


def source_ref(path: str | Path, line: int | None = None) -> dict:
    p = Path(path)
    out = {'path': str(p.resolve()), 'sha256': sha(p)}
    if line is not None:
        out['line'] = line
        out['line_sha256'] = hashlib.sha256(
            source_lines(str(p))[line - 1]).hexdigest()
    return out


@lru_cache(maxsize=None)
def indexed(relative_path: str) -> dict:
    p = ROOT / relative_path
    return {r['sample_id']: (r, source_ref(p, i))
            for i, line in enumerate(p.read_text().splitlines(), 1)
            if (r := json.loads(line))}


def original_images(doc_id: str, pages: list, hashes: list) -> list:
    assert len(pages) == len(hashes)
    images = []
    for page, digest in zip(pages, hashes):
        choices = [ART / 'T025/qa_images' / f'{digest}.png',
                   ART / 'pagecache/dpi150' / Path(doc_id).stem / f'page_{page:04d}.png']
        path = next((p for p in choices if p.is_file() and sha(p) == digest), None)
        if path is None:
            raise ValueError(f'No exact historical QA image: {doc_id}, {page}, {digest}')
        images.append({'physical_page': page, 'path': str(path), 'sha256': digest})
    return images


def first_qa(events: list, doc_id: str) -> dict:
    inputs = [e for e in events if e.get('event') == 'qa_input']
    images = [e for e in events if e.get('event') == 'qa_images']
    raws = [e for e in events if e.get('event') == 'qa_raw']
    # Do not quietly select a later successful QA or merge different inputs.
    assert len(inputs) == len(images) == len(raws) == 1
    pages = inputs[0]['image_physical_pages']
    assert pages == images[0]['image_physical_pages']
    assert pages == inputs[0]['pages_for_qa']
    assert 1 <= len(pages) <= 6
    return {'actual_qa_pages': pages,
            'actual_qa_images': original_images(doc_id, pages, images[0]['image_sha256']),
            'qa_raw': raws[0]['raw_content'],
            'qa_question_used': inputs[0]['question_used']}


def make_t021(short_id: str, method: str, split: str, stratum: str,
              review_source: str = 'T025') -> dict:
    sid = f'mmlb-{short_id}'
    result, rr = indexed(f'research/results/T021/revision_v2/formal/{method}/results.jsonl')[sid]
    score, sr = indexed(f'research/results/T021/revision_v2/formal/{method}/scores.jsonl')[sid]
    if review_source == 'T025':
        review, vr = indexed('research/results/T025/reviewed224.jsonl')[sid]
        cohort, cr = indexed('research/results/T025/cohort.jsonl')[sid]
        packet, pr = indexed('research/results/T025/packet_index.jsonl')[sid]
        assert not cohort['known_pdf_identity_anomaly']
        facts = review['original_evidence']
        reason = review['primary_reason']
        expected_pdf_sha = packet['pdf_sha256']
        refs = [rr, sr, vr, cr, pr]
    else:
        review, vr = indexed('research/results/T022/diagnostic/reviewed72.jsonl')[sid]
        facts = review['original_evidence']
        reason = review['stages']['use_evidence']['reason']
        expected_pdf_sha = review['pdf_sha256']
        refs = [rr, sr, vr]
    assert result['execution_status'] == 'success'
    assert score['score'] in [0, 1] and not score.get('unresolved_judge')
    assert score['judge_model'] == 'gpt-6-luna'
    assert score['judge_max_tokens'] == 512 and score['judge_temperature'] == 0
    assert score['add_notanswerable'] is True
    assert score['evaluator_sha256'] == 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
    assert score['predicted_answer'] == result['predicted_answer']
    trace_path = Path(result['trace_path'])
    assert sha(trace_path) == result['trace_sha256']
    trace = json.loads(trace_path.read_text())
    inp = result['input']
    doc = inp['doc_id']
    pdf = ROOT / 'data/MMLongBench/documents' / doc
    assert sha(pdf) == expected_pdf_sha
    qa = first_qa(trace['trace'], doc)
    assert qa['actual_qa_pages'] == result['pages_for_qa']
    required = ERRORS[short_id][1] if stratum == 'natural_binding_error' else []
    assert set(required).issubset(qa['actual_qa_pages'])
    if stratum == 'natural_binding_error':
        assert score['score'] == 0
    if stratum == 'correct_numeric_control':
        assert score['score'] == 1 and inp['answer_format'] in ['Int', 'Float']
    normalized_facts = []
    for fact in facts:
        page = fact.get('physical_page', fact.get('page'))
        normalized_facts.append({**fact, 'physical_page': page,
                                 'in_original_qa': page in qa['actual_qa_pages']})
    model_input = {'question': inp['question'], 'doc_id': doc,
                   'predicted_answer': result['predicted_answer'], **qa}
    return {
        'schema_version': 'T030_cases_v1',
        'case_id': f'{sid}:{method}', 'sample_id': sid, 'split': split,
        'stratum': stratum, 'source_run': 'T021_revision_v2', 'source_method': method,
        'doc_id': doc, 'pdf_sha256': expected_pdf_sha,
        'method_input': model_input,
        'method_input_sha256': canonical_sha(model_input),
        'evaluation_only': {
            'original_input': inp, 'baseline_score': score['score'],
            'baseline_score_record': score, 'historical_fact_review': review,
            'original_evidence': normalized_facts,
            'natural_error_reason': reason if stratum == 'natural_binding_error' else None,
            'binding_type': ERRORS[short_id][0] if stratum == 'natural_binding_error' else None,
            'required_reviewed_pages_already_in_original_qa': required,
            'score_policy': 'Reused frozen original judge score; no new accuracy judgment.',
            'review_policy': 'Historical source review reused; not a new blind annotation.',
        },
        'provenance': {'source_files': refs, 'trace': source_ref(trace_path),
                       'pdf': source_ref(pdf), 'page_selection': 'complete_first_actual_qa',
                       'page_truncation': False, 'original_image_dpi': 150,
                       'new_model_calls': 0, 'new_judge_calls': 0},
    }


def known_dev_0120() -> dict:
    path = ART / 'T029_r2/mechanism_packets/mmlb-0120/packet.json'
    review_path = path.parent / 'reader_review.json'
    packet = json.loads(path.read_text())
    review = json.loads(review_path.read_text())
    arm = packet['arms']['s1c1p0']
    result, score = arm['result'], arm['existing_judgment']
    doc = packet['input']['doc_id']
    model_input = {**packet['input'], 'predicted_answer': result['predicted_answer'],
                   **first_qa(arm['actual_events'], doc)}
    assert score['score'] == 0 and result['execution_status'] == 'success'
    assert sha(packet['PDF']['path']) == packet['PDF']['sha256']
    return {
        'schema_version': 'T030_cases_v1',
        'case_id': 'mmlb-0120:s1c1p0', 'sample_id': 'mmlb-0120', 'split': 'dev',
        'stratum': 'known_binding_error', 'source_run': 'T029_r2',
        'source_method': 's1c1p0', 'doc_id': doc, 'pdf_sha256': packet['PDF']['sha256'],
        'method_input': model_input, 'method_input_sha256': canonical_sha(model_input),
        'evaluation_only': {
            'original_input': packet['analysis_ground_truth_metadata'],
            'baseline_score': score['score'], 'baseline_score_record': score,
            'historical_fact_review': review,
            'original_evidence': [{'physical_page': 5, 'in_original_qa': True,
                                  'fact': 'Age 30–49: U.S. 72, Germany 35; 71 belongs to U.S. 50–64.',
                                  'verified_by': 'historical_rendered_image_review'}],
            'binding_type': 'owner_and_age',
            'score_policy': 'Reused frozen original judge score; dev only.',
        },
        'provenance': {'source_files': [source_ref(path), source_ref(review_path)],
                       'trace': source_ref(result['trace_path']),
                       'pdf': source_ref(packet['PDF']['path']),
                       'page_selection': 'complete_first_actual_qa',
                       'page_truncation': False, 'original_image_dpi': 150,
                       'new_model_calls': 0, 'new_judge_calls': 0},
    }


def build_records() -> list:
    historical_config = json.loads((ROOT / 'research/results/T021/run_freeze.json').read_text())['config']
    assert historical_config['model'] == 'Qwen3.5-9B'
    assert historical_config['served_model'] == 'docmemo-model'
    rows = [known_dev_0120()]
    for sid, method in DEV:
        rows.append(make_t021(sid, method, 'dev', 'development_mixed'))
    reviews = indexed('research/results/T025/reviewed224.jsonl')
    for sid in ERRORS:
        rows.append(make_t021(sid, reviews[f'mmlb-{sid}'][0]['losing_method'],
                               'confirm', 'natural_binding_error'))
    for sid in CONTROLS:
        losing = reviews[f'mmlb-{sid}'][0]['losing_method']
        rows.append(make_t021(sid, 'sdp' if losing == 'sd' else 'sd',
                               'confirm', 'correct_numeric_control'))
    for sid in NA_CASES:
        rows.append(make_t021(sid, 'sdp', 'confirm', 'not_answerable_control', 'T022'))
    assert len(rows) == len({r['case_id'] for r in rows}) == 56
    assert len({r['sample_id'] for r in rows}) == 56
    dev_docs = {r['pdf_sha256'] for r in rows if r['split'] == 'dev'}
    confirm_docs = {r['pdf_sha256'] for r in rows if r['split'] == 'confirm'}
    assert not dev_docs & confirm_docs
    assert Counter(r['stratum'] for r in rows if r['split'] == 'confirm') == {
        'natural_binding_error': 12, 'correct_numeric_control': 24,
        'not_answerable_control': 12}
    for r in rows:
        # This whitelist is the leakage boundary for downstream prompt builders.
        assert set(r['method_input']) == {'question', 'doc_id', 'predicted_answer',
                'actual_qa_pages', 'actual_qa_images', 'qa_raw', 'qa_question_used'}
    return rows


def summary(rows: list) -> dict:
    confirm = [r for r in rows if r['split'] == 'confirm']
    return {'records': len(rows), 'split_counts': dict(Counter(r['split'] for r in rows)),
            'confirm_strata': dict(Counter(r['stratum'] for r in confirm)),
            'confirm_unique_pdfs': len({r['pdf_sha256'] for r in confirm}),
            'dev_unique_pdfs': len({r['pdf_sha256'] for r in rows if r['split'] == 'dev'}),
            'max_cases_per_confirm_pdf': max(Counter(r['pdf_sha256'] for r in confirm).values()),
            'max_actual_qa_pages': max(len(r['method_input']['actual_qa_pages']) for r in rows),
            'confirm_old_score_counts': dict(Counter(r['evaluation_only']['baseline_score'] for r in confirm)),
            'new_model_calls': 0, 'new_judge_calls': 0,
            'training_policy': 'Pure synthetic training: exclude every PDF SHA/doc_id in these records.',
            'scope': 'Mechanism-selected pilot; broad metric/scope errors are not all pure scalar swaps.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify the existing frozen output without rewriting it')
    args = parser.parse_args()
    rows = build_records()
    payload = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rows)
    if args.check:
        assert OUT.read_text() == payload, 'Frozen case output differs from source rebuild'
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(payload)
    print(json.dumps({**summary(rows), 'output': str(OUT), 'output_sha256': sha(OUT)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
