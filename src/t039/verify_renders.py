"""ROOT physical-page replay for every image supporting a counted source pair."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import pymupdf


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def run(cohort, reviews, audit_path, output):
    started = time.time()
    audit = json.loads(Path(audit_path).read_text())
    counted = {row['candidate_id'] for row in audit['decisions'] if row['status'] == 'certified'}
    by_pdf = {row['pdf_sha256']: row for row in rows(cohort)}
    required = {}
    expected_reviewers = set(audit['expected_reviewers'])
    if len(expected_reviewers) != 2:
        raise ValueError('Audit must bind two independent reviewers')
    bound_inputs = audit['input_sha256']
    if bound_inputs.get(str(Path(cohort).resolve())) != sha(cohort):
        raise ValueError('Cohort differs from the source audit input')
    seen_candidates = {}
    for path in reviews:
        if bound_inputs.get(str(Path(path).resolve())) != sha(path):
            raise ValueError('Review file differs from the source audit input')
        for row in rows(path):
            if row['candidate_id'] not in counted:
                continue
            reviewers = seen_candidates.setdefault(row['candidate_id'], set())
            reviewer = row['reviewer_id']
            if reviewer not in expected_reviewers or reviewer in reviewers:
                raise ValueError('Missing independent or duplicated review')
            reviewers.add(reviewer)
            if not row['viewed_pages']:
                raise ValueError('Counted source review has no viewed pages')
            for view in row['viewed_pages']:
                key = (view['pdf_sha256'], view['page_id'])
                binding = (view['render_path'], view['render_sha256'])
                required.setdefault(key, set()).add(binding)
    if set(seen_candidates) != counted or any(
            reviewers != expected_reviewers for reviewers in seen_candidates.values()):
        raise ValueError('Missing either independent review for a counted pair')
    records = []
    for pdf_sha in sorted({key[0] for key in required}):
        case = by_pdf[pdf_sha]
        if sha(case['pdf_path']) != pdf_sha:
            raise ValueError('Frozen PDF changed')
        with pymupdf.open(case['pdf_path']) as pdf:
            if len(pdf) != case['total_pages']:
                raise ValueError('Physical PDF page count changed')
            for key in sorted(k for k in required if k[0] == pdf_sha):
                page = key[1]
                if type(page) is not int or not 1 <= page <= len(pdf):
                    raise ValueError('Invalid physical page')
                body = pdf[page - 1].get_pixmap(dpi=150, colorspace=pymupdf.csRGB,
                                             alpha=False).tobytes('png')
                actual = hashlib.sha256(body).hexdigest()
                for path, expected in sorted(required[key]):
                    if actual != expected or sha(path) != expected:
                        raise ValueError('Independent physical-page rendering differs')
                records.append(dict(pdf_sha256=pdf_sha, page_id=page,
                                    replay_sha256=actual, passed=True))
        if sha(case['pdf_path']) != pdf_sha:
            raise ValueError('Frozen PDF changed during replay')
    result = dict(status='PASS_INDEPENDENT_PHYSICAL_PAGE_REPLAY',
                  counted_candidate_ids=sorted(counted), counted_pairs=len(counted),
                  physical_pages=len(records), pages=records, dpi=150,
                  bindings={str(p): sha(p) for p in [cohort, audit_path, *reviews]},
                  verifier_sha256=sha(__file__), started_unix=started,
                  ended_unix=time.time(), model_calls=0, semantic_judgments=0)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return {key: result[key] for key in ('status', 'counted_pairs', 'physical_pages')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--review', type=Path, action='append', required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.cohort, args.review, args.audit, args.output)))


if __name__ == '__main__':
    main()
