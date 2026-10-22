"""Append explicitly authored B-shard evidence annotations; never infer labels."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T025'
ART = Path('/home/yzx/doct/artifacts/T025/packets')


def append_review(sample_id, *, primary_stage, subtype, primary_reason, secondary_stages,
                  original_evidence, raw_observations, necessary_fact_comparison,
                  first_behavior_difference, confidence='high', limitations=None):
    """Fields describing facts/stages/quotes are supplied by the human-readable review."""
    assignment = next(r for r in json.loads((OUT/'review_assignments.json').read_text())['b'] if r['sample_id']==sample_id)
    target = OUT/'reviews_b.jsonl'
    existing = [json.loads(v) for v in target.read_text().splitlines() if v.strip()] if target.exists() else []
    if sample_id in {r['sample_id'] for r in existing}:raise ValueError('Duplicate reviewed identity')
    path = ART/(sample_id+'.json');body=path.read_bytes();packet=json.loads(body)
    for observation in raw_observations:
        method,event,quote = observation['method'],observation['event'],observation['quote']
        source = packet['methods'][method]
        texts=([source['result_v2']['predicted_answer']] if event=='v2_terminal' else
               [str(r.get('raw_content') or '') for r in source['trace'].get('trace',[]) if r['event']==event])
        if not quote or not any(quote in text for text in texts):raise ValueError('Nonverbatim observation: '+repr(observation))
    if {r['method'] for r in raw_observations}!={'sd','sdp'}:raise ValueError('Both original methods must be quoted')
    losing = 'sd' if assignment['direction']=='sdp_win' else 'sdp'
    if primary_stage=='execution' and not packet['methods'][losing]['score_v2'].get('execution_failure'):raise ValueError('Execution stage requires original zero overlay')
    record={**assignment,'losing_method':losing,'primary_stage':primary_stage,'subtype':subtype,
        'primary_reason':primary_reason,'secondary_stages':secondary_stages,
        'packet_sha256':hashlib.sha256(body).hexdigest(),
        'trace_sha256':{m:packet['methods'][m]['trace_sha256'] for m in ['sd','sdp']},
        'original_evidence':original_evidence,'raw_observations':raw_observations,
        'necessary_fact_comparison':necessary_fact_comparison,
        'first_behavior_difference':first_behavior_difference,'confidence':confidence,
        'limitations':limitations or ['Descriptive fixed-trace path; no causal component attribution or correctness reassignment.'],
        'review_status':'completed'}
    with target.open('a') as f:
        f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
    print(json.dumps({'sample_id':sample_id,'primary_stage':primary_stage,'reviewed_B_count':len(existing)+1},ensure_ascii=False))
