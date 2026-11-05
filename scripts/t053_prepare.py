"""Prepare every original cohort identity; never select by historical outcome."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.t053.common import ART, ROOT, OUT, encoded, rows, save, sha, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', required=True)
    args = parser.parse_args()
    source = ROOT / 'research/results/T029/cohort.jsonl'
    originals = rows(source)
    if len(originals) != 1091 or len({r['sample_id'] for r in originals}) != 1091:
        raise ValueError('Expected all 1091 original identities')
    ART.mkdir(parents=True, exist_ok=True)
    private, public, resources = [], [], {}
    pdf_data = {}
    import fitz
    for old in sorted(originals, key=lambda r: r['sample_id']):
        inp = old['analysis_input']
        doc_id = inp['doc_id']
        if doc_id not in pdf_data:
            pdf = (ROOT / 'data/MMLongBench/documents' / doc_id).resolve(strict=True)
            with fitz.open(pdf) as document:
                page_count = len(document)
            text = ROOT / 'data/MMLongBench/text_doc' / doc_id.replace('.pdf', '.txt')
            pdf_data[doc_id] = (str(pdf), sha(pdf), page_count, str(text), sha(text) if text.exists() else None)
        pdf, pdf_sha, pages, text, text_sha = pdf_data[doc_id]
        seed = 20261105 + old['dataset_index']
        row = dict(sample_id=old['sample_id'], dataset_index=old['dataset_index'], split='formal',
                   pdf_path=pdf, pdf_sha256=pdf_sha, total_pages=pages, seed=seed,
                   text_path=text, text_sha256=text_sha)
        public.append(dict(row, input={key: inp[key] for key in ('doc_id', 'question')}))
        private.append(dict(row, input=inp, group=old['group']))
        resources[pdf] = pdf_sha
        if text_sha is not None:
            resources[text] = text_sha
    for name, records in [('cases.jsonl', private), ('public_cases.jsonl', public)]:
        path = ART / name
        body = b''.join(encoded(r) + b'\n' for r in records)
        if path.exists() and path.read_bytes() != body:
            raise ValueError('Existing cohort differs')
        path.write_bytes(body)
    smoke = []
    for group in ('single', 'multi', 'NA'):
        candidates = [row for row in private if row['group'] == group]
        candidates.sort(key=lambda row: digest([20261105, row['sample_id']]))
        smoke.extend(row['sample_id'] for row in candidates[:2])
    save(OUT / 'selection.json', dict(experiment='T053', n=len(private), pdfs=len(pdf_data),
         group_counts=dict(Counter(row['group'] for row in private)), source_path=str(source),
         source_sha256=sha(source), cases_path=str(ART / 'cases.jsonl'),
         cases_sha256=sha(ART / 'cases.jsonl'), public_cases_path=str(ART / 'public_cases.jsonl'),
         public_cases_sha256=sha(ART / 'public_cases.jsonl'), smoke_ids=smoke,
         smoke_selection='two_per_existing_group_by_fixed_identity_hash_without_prediction_or_answer_values',
         scientific_sample='all1091_exposed_development_examples', resources=resources))
    print(json.dumps(dict(n=len(private), pdfs=len(pdf_data), smoke_ids=smoke)))


if __name__ == '__main__':
    main()
