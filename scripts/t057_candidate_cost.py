"""Recompute candidate finish and long-tail HTTP costs from saved T057 wire, without model calls."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research/results/T057'
sha = lambda data: hashlib.sha256(data).hexdigest()
rows = [json.loads(line) for line in (OUT / 'generation_requests.jsonl').read_text().splitlines() if line]
starts = {row['request_id']: row for row in rows if row['event'] == 'start'}
ends = {row['request_id']: row for row in rows if row['event'] == 'end'}
assert len(starts) == len(ends) and starts.keys() == ends.keys()
plan_sha = sha((OUT / 'plan.json').read_bytes())
assert all(row['plan_sha256'] == plan_sha for row in rows)
report = {}
for split in ('interface', 'formal'):
    records = [row for row in ends.values() if row['arm'] == 'L' and row['split'] == split]
    finishes, truncated, affected = collections.Counter(), [], set()
    total_seconds = 0.0
    for record in records:
        assert record['outcome'] == 'received' and record['status_code'] == 200
        raw = Path(record['response']['path']).read_bytes()
        assert sha(raw) == record['response']['sha256']
        choices = json.loads(raw)['choices']
        assert len(choices) == starts[record['request_id']]['n']
        reasons = [choice['finish_reason'] for choice in choices]
        finishes.update(reasons)
        total_seconds += record['seconds']
        count = reasons.count('length')
        if count:
            affected.add(record['sample_id'])
            truncated.append(dict(request_id=record['request_id'], sample_id=record['sample_id'],
                                  stage=record['stage'], length_candidates=count,
                                  http_seconds=record['seconds'], response_sha256=sha(raw)))
    long_seconds = sum(row['http_seconds'] for row in truncated)
    report[split] = dict(http_requests=len(records), returned_candidates=sum(finishes.values()),
                         finish_reasons=dict(finishes), samples_with_length=len(affected),
                         requests_with_length=len(truncated), http_seconds=total_seconds,
                         requests_with_length_http_seconds=long_seconds,
                         fraction_of_http_seconds=long_seconds / total_seconds if total_seconds else None,
                         truncated_request_details=truncated)
result = dict(experiment='T057', plan_sha256=plan_sha, analysis_script_sha256=sha(Path(__file__).read_bytes()),
              generation_journal_sha256=sha((OUT / 'generation_requests.jsonl').read_bytes()),
              method='Existing raw HTTP responses; no model or judge calls; candidate truncation is not a sample-level failure.',
              scopes=report)
(OUT / 'candidate_cost_diagnostic.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({s: {k: v for k, v in d.items() if k != 'truncated_request_details'} for s, d in report.items()}, ensure_ascii=False))
