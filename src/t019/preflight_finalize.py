"""Finalize pre-formal response classification from exact same capacity raws."""
from src.t019.common import *
from src.t019.response import analyze,contract_checks

def main():
    assert not (OUT/'generated.jsonl').exists() and not (OUT/'experiment_freeze.json').exists()
    path=OUT/'capacity_results.jsonl';initial=read(path)
    saved=OUT/'capacity_results_initial.jsonl'
    if not saved.exists():write(saved,initial)
    events=read(OUT/'generation_requests.jsonl');ends={r['request_id']:r for r in events if r['event']=='request_end'}
    normalized=[]
    for r in initial:
        end=ends[r['request_id']];c=end['response']['choices'][0]
        obs=analyze(c['message']['content'],r['thinking'],c['finish_reason'])
        normalized.append(dict(r,**obs))
    write(path,normalized)
    gate=read(OUT/'capacity_gate.json');large=gate['large_budget']
    latest=[r for r in normalized if r['budget']==large]
    gate.update(results_sha256=sha(path),preflight_sufficient=all(r['response_complete'] and not r['thinking_unfinished'] for r in latest),classification_finalized_before_formal=True,classification_note='Source-defined visible scratchpad exclusion and historical tuple-to-list JSON normalization; original raw and generation count unchanged.',initial_classification_sha256=sha(saved),generation_requests=count('generation'))
    write(OUT/'capacity_gate.json',gate)
    write(OUT/'extraction_contract_cases.json',contract_checks())
    print(__import__('json').dumps(gate,ensure_ascii=False))
if __name__=='__main__':main()
