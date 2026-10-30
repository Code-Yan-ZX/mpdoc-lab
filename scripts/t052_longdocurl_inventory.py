"""Count LongDocURL candidates after two known cohort doc-ID exclusions.

This is a feasibility count, not a frozen test selection or a full exposure audit.
"""
import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t048.common import save

META = Path('/home/yzx/doct/artifacts/T037/official/LongDocURL_public_with_subtask_category.jsonl')
COHORTS = [Path('/home/yzx/doct/artifacts/T037/data_manifest.jsonl'), Path('/home/yzx/doct/artifacts/T039/cohort.jsonl')]
PDFS = Path('/home/yzx/doct/artifacts/T037/documents')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576), b''): h.update(chunk)
    return h.hexdigest()


def main():
    rows = [json.loads(line) for line in META.open()]
    old = {Path(json.loads(line)['doc_id']).stem for path in COHORTS for line in path.open()}
    docids = {row['doc_no'] for row in rows}
    remain = docids - old
    fingerprint_roots = [Path('/home/yzx/doct/artifacts/T037/fingerprints'), Path('/home/yzx/doct/artifacts/T039/fingerprints')]
    fingerprint_paths = [path for root in fingerprint_roots for path in root.glob('*.json')]
    fingerprint_docs = set()
    for path in fingerprint_paths:
        source = json.loads(path.read_text()).get('path', '')
        if source.startswith(str(PDFS) + '/'):
            fingerprint_docs.add(Path(source).stem)
    stricter = remain - fingerprint_docs
    files = {p.stem for p in PDFS.glob('*.pdf')}
    remaining_rows = [row for row in rows if row['doc_no'] in remain]
    result = dict(source_metadata_sha256=sha(META), exclusion_files={str(p):sha(p) for p in COHORTS},
        total_docs=len(docids), excluded_known_docids=len(docids & old), remaining_docids=len(remain),
        remaining_docids_with_local_pdf=len(remain & files), remaining_questions=len(remaining_rows),
        previously_fingerprinted_docids=len(fingerprint_docs),
        additional_fingerprinted_exclusions=len(fingerprint_docs - old),
        remaining_after_fingerprint_exclusion=len(stricter),
        remaining_questions_after_fingerprint_exclusion=sum(row['doc_no'] in stricter for row in rows),
        fingerprint_files={str(p):sha(p) for p in sorted(fingerprint_paths)},
        remaining_task_tags=dict(collections.Counter(row.get('task_tag') for row in remaining_rows)),
        selection_or_model_api_calls=0, judge_api_calls=0,
        limitations=['This only excludes named doc IDs in T037 and T039 cohort manifests and their fingerprinted LongDocURL sources; other project history is not covered.',
            'No PDF byte hashes, content-near-duplicate checks, OCR availability or question quality were audited.',
            'Metadata is inspected for this feasibility count; do not call the remaining cohort independently confirmed or unexposed.',
            'No candidate questions were selected or evaluated.'])
    save(ROOT/'research/results/T052/longdocurl_candidate_inventory.json', result)
    print(json.dumps(result))


if __name__ == '__main__': main()
