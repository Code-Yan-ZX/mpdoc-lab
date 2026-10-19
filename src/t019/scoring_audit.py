"""Keep original judge policy; expose empty/nonfinal score credits separately."""
from collections import Counter
from src.t019.common import *
from src.t018.study import valid

def summarize(rows):
    counts=Counter()
    for r in rows:
        empty=not str(r.get('predicted_answer') or '').strip()
        if empty:
            na=r['ground_truth']=='Not answerable';label='NA' if na else 'answerable'
            counts[label+'_empty']+=1;counts[label+'_empty_scored_correct']+=int(r.get('score')==1 and not r.get('error'))
    return dict(counts)

def main():
    probes=read(OUT/'judge_na_probes.json');ev=read(OUT/'judge_requests.jsonl')
    starts={r['label']:r for r in ev if r['event']=='request_start'}
    for i,p in enumerate(probes['results']):
        label=f'probe-na:{i}:0';payload=starts[label]['payload'];prompt=payload['messages'][0]['content']
        assert payload['model']=='gpt-6-luna' and payload['max_tokens']==512 and payload['temperature']==0
        assert f"Predicted Answer: {p['predicted_answer']}\nGround Truth Answer: Not answerable\n" in prompt
        assert valid(p)
    result=dict(interface_recording_verified=True,na_probe_expectations_passed=probes['passed'],na_probe_total=3,na_empty_observed_score=probes['results'][1]['score'],policy='Original judge prompt and NA treatment unchanged. Probe expectation failure is preserved. Do not call empty-credit an answer-completion or factual-quality gain.',original_nine_probe_gate_passed=read(OUT/'judge_probes.json')['passed']==9,historical_T018={})
    for name in ['legacy','official','docmemo']:
        result['historical_T018'][name]=summarize(read(ROOT/f'research/results/T018/scores/{name}.jsonl'))
    if (OUT/'scores/original.jsonl').exists():
        result['current']={}
        for mode in ['original','corrected']:
            path=OUT/f'scores/{mode}.jsonl'
            if path.exists():
                rows=read(path);result['current'][mode]={a:summarize([r for r in rows if r['arm']==a]) for a in 'ABCD'}
    write(OUT/'scoring_behavior_audit.json',result)
    print(__import__('json').dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
