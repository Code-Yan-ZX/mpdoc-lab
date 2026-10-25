"""Recompute T037 candidate identity/page-base/order checks without labels or models."""
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path('/home/yzx/doct/mpdoc-lab')
ART = Path('/home/yzx/doct/artifacts/T037')


def main():
    cases = [json.loads(line) for line in (ART / 'data_manifest.jsonl').read_text().splitlines()]
    checked = []
    for case in cases:
        path = ART / 'candidates' / (case['sample_id'] + '.json')
        result = json.loads(path.read_text())
        scores = result['scores']
        expected = [page for page, score in sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:30]]
        checks = dict(identity=result['pdf_sha256'] == case['pdf_sha256'],
            all_physical_pages_once=[page for page, score in scores] == list(range(1, case['total_pages'] + 1)),
            finite_scores=all(type(score) in (int, float) and math.isfinite(score) for page, score in scores),
            nonconstant_scores=max(score for page, score in scores) > min(score for page, score in scores),
            deterministic_top30=result['top_pages'] == expected,
            page_number_base_one=min(result['top_pages']) >= 1 and max(result['top_pages']) <= case['total_pages'])
        checked.append(dict(sample_id=case['sample_id'], checks=checks, page_count=len(scores),
            score_min=min(score for page, score in scores), score_max=max(score for page, score in scores),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    report = dict(passed=all(all(row['checks'].values()) for row in checked), questions=len(checked),
        page_scores=sum(row['page_count'] for row in checked), oracle_labels_read=False,
        cases=checked, created_unix=time.time())
    (ROOT / 'research/results/T037/candidate_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print({key: report[key] for key in ('passed', 'questions', 'page_scores', 'oracle_labels_read')})
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
