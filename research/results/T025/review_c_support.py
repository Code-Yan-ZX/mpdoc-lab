"""Append manually authored C reviews after checking immutable quote bindings."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'research/results/T025'
ART = Path('/home/yzx/doct/artifacts/T025')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def append_review(sid, *, stage, subtype, reason, secondary, evidence,
                  observations, facts, first, confidence='high', limitations=None):
    assignment = next(row for row in json.loads((OUT / 'review_assignments.json').read_text())['c']
                      if row['sample_id'] == sid)
    packet = ART / 'packets' / (sid + '.json')
    assert packet.is_file(), 'Wait for immutable packet: ' + sid
    traces, hashes, scores = {}, {}, {}
    for method in ['sd', 'sdp']:
        result = next(row for row in read(ROOT / f'research/results/T021/revision_v2/formal/{method}/results.jsonl')
                      if row['sample_id'] == sid)
        hashes[method] = sha(result['trace_path'])
        assert hashes[method] == result['trace_sha256']
        traces[method] = json.loads(Path(result['trace_path']).read_text())
        scores[method] = result
    for item in observations:
        method = item['method']
        if item['event'] == 'v2_terminal':
            corpus = scores[method]['predicted_answer']
        else:
            corpus = '\n'.join(row.get('raw_content') or '' for row in traces[method]['trace']
                               if row['event'] == item['event'])
        assert item['quote'] and item['quote'] in corpus, (sid, method, item['event'], item['quote'])
    assert {item['method'] for item in observations} == {'sd', 'sdp'}
    assert stage in ['execution', 'source_integrity', 'answerability', 'find', 'select', 'read', 'use', 'unknown']
    row = {**assignment, 'losing_method': 'sd' if assignment['direction'] == 'sdp_win' else 'sdp',
           'primary_stage': stage, 'subtype': subtype, 'primary_reason': reason,
           'secondary_stages': secondary, 'packet_sha256': sha(packet), 'trace_sha256': hashes,
           'original_evidence': evidence, 'raw_observations': observations,
           'necessary_fact_comparison': facts, 'first_behavior_difference': first,
           'confidence': confidence, 'limitations': limitations or [], 'review_status': 'completed'}
    path = OUT / 'reviews_c.jsonl'
    existing = {value['sample_id']: value for value in read(path)} if path.exists() else {}
    if sid in existing:
        assert existing[sid] == row, 'A different review already exists; no overwrite: ' + sid
        return
    with path.open('a') as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({'sample_id': sid, 'primary_stage': stage, 'completed_c': len(existing) + 1}))
