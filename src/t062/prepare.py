"""Score-blind T062 cohort selection and native PDF-text preparation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .common import ART, OUT, PLAN, SEED, append, digest, rows, save, sha

SOURCE_PUBLIC = Path('/home/yzx/doct/artifacts/T060/public_cases.jsonl')
SOURCE_TRUTH = Path('/home/yzx/doct/artifacts/T060/private/truth.jsonl')
RELATION_PATTERN = r'\b(and|between|difference|more|another|each|both|which|total|all)\b'


def relation_question(question):
    return bool(re.search(RELATION_PATTERN, question, re.I))


def selected_cases(cases):
    """Choose solely from public PDF identities and question text."""
    def order(case):
        return digest([SEED, case['pdf_sha256'], case['sample_id'], case['question']])
    smoke = sorted((c for c in cases if c['split'] == 'smoke'), key=order)[:2]
    formal = [c for c in cases if c['split'] == 'formal']
    relational = sorted((c for c in formal if relation_question(c['question'])), key=order)[:8]
    other = sorted((c for c in formal if not relation_question(c['question'])), key=order)[:8]
    if (len(smoke), len(relational), len(other)) != (2, 8, 8):
        raise ValueError('Insufficient public cases for the frozen 2+8+8 selection')
    selected = smoke + relational + other
    if len({c['pdf_sha256'] for c in selected}) != len(selected):
        raise ValueError('T062 requires one question per physical PDF')
    return selected


def prepare():
    import fitz
    selection_path = OUT / 'selection.json'
    public_path, truth_path = ART / 'public_cases.jsonl', ART / 'private/truth.jsonl'
    if selection_path.exists():
        previous = json.loads(selection_path.read_text())
        for mapping in (previous['public_manifest'], previous['private_manifest']):
            if any(sha(name) != expected for name, expected in mapping.items()):
                raise ValueError('Prepared T062 input changed')
        return previous
    if PLAN.exists() or public_path.exists() or truth_path.exists():
        raise FileExistsError('Partial/frozen T062 assets exist; inspect before preparing')
    source_cases = rows(SOURCE_PUBLIC)
    selected = selected_cases(source_cases)
    public_manifest = {str(SOURCE_PUBLIC): sha(SOURCE_PUBLIC)}
    public_records = []
    for original in selected:
        case = dict(original)
        pdf_path = Path(case['pdf_path']).resolve(strict=True)
        if sha(pdf_path) != case['pdf_sha256']:
            raise ValueError('Frozen public PDF identity differs')
        with fitz.open(pdf_path) as pdf:
            if len(pdf) != case['n_pages']:
                raise ValueError('Frozen public page count differs')
            case['native_text'] = {str(i + 1): page.get_text('text') for i, page in enumerate(pdf)}
        case['relation_stratum'] = 'relation' if relation_question(case['question']) else 'other'
        case['native_text_source'] = 'PyMuPDF text extraction from the supplied physical PDF; no OCR or truth labels'
        public_records.append(case)
        public_manifest[str(pdf_path)] = case['pdf_sha256']
    # Selection is complete before the private source is opened. No private field
    # participates in selection, navigation, or generation.
    truth = {r['sample_id']: r for r in rows(SOURCE_TRUTH)}
    private_records = []
    for case in public_records:
        private = truth[case['sample_id']]
        if (private['pdf_sha256'] != case['pdf_sha256'] or private['split'] != case['split']
                or private['input']['question'] != case['question']
                or private['input']['doc_id'] != case['doc_id']):
            raise ValueError('Selected public/private case identity differs')
        private_records.append(private)
    for case in public_records:
        append(public_path, case)
    for private in private_records:
        append(truth_path, private)
    public_manifest[str(public_path)] = sha(public_path)
    receipt = dict(experiment='T062', seed=SEED, public_cases_path=str(public_path), truth_path=str(truth_path),
                   source_public_path=str(SOURCE_PUBLIC), counts=dict(Counter(c['split'] for c in public_records)),
                   formal_strata=dict(Counter(c['relation_stratum'] for c in public_records if c['split'] == 'formal')),
                   relation_pattern=RELATION_PATTERN,
                   selection='T060 public smoke 2; hash-ordered formal 8 relation-question + 8 other; no score or truth filtering',
                   historical_exposure=True, public_manifest=public_manifest,
                   private_manifest={str(SOURCE_TRUTH): sha(SOURCE_TRUTH), str(truth_path): sha(truth_path)},
                   cases=[{k: c[k] for k in ('sample_id', 'split', 'pdf_sha256', 'relation_stratum')} for c in public_records])
    save(selection_path, receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare'])
    p.parse_args()
    receipt = prepare()
    print(json.dumps({'experiment': 'T062', 'counts': receipt['counts'], 'formal_strata': receipt['formal_strata']}))


if __name__ == '__main__':
    main()
