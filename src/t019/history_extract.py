"""Offline audit: raw-backed T018 vs only saved extracted historical predictions."""
from collections import Counter
from src.t019.common import *
from src.t019.response import analyze

def main():
    events=read(ROOT/'research/results/T018/generation_requests.jsonl')
    starts={r['request_id']:r for r in events if r['event']=='request_start'}
    traces=[]
    for end in events:
        if end['event']!='request_end' or not end.get('success') or starts[end['request_id']]['label'].startswith('capacity'):continue
        start=starts[end['request_id']];c=end['response']['choices'][0]
        obs=analyze(c['message'].get('content') or '',True,c['finish_reason'])
        traces.append(dict(request_id=end['request_id'],label=start['label'],finish_reason=c['finish_reason'],usage=end['response'].get('usage'),**obs))
    write(OUT/'t018_extraction_audit.jsonl',traces)
    saved=[];systems={}
    for system in ['legacy','official']:
        source=ROOT/f'research/results/T018/inputs/{system}.jsonl';rows=read(source)
        counts=Counter()
        for r in rows:
            a=r.get('final_answer');text=str(a or '')
            flags=dict(extracted_contains_think_close='</think>' in text,extracted_contains_scratchpad='<scratchpad>' in text or '</scratchpad>' in text,extracted_empty=not text.strip())
            for k,v in flags.items():counts[k]+=v
            if any(flags.values()):saved.append(dict(system=system,sample_id=r['sample_id'],source=str(source.relative_to(ROOT)),source_sha256=sha(source),**flags,predicted_answer=a,evidence_level='saved postprocessed prediction only; raw extraction span and finish unknown'))
        systems[system]=dict(n=len(rows),**counts)
    write(OUT/'historical_saved_answer_flags.jsonl',saved)
    summary={k:sum(bool(r[k]) for r in traces) for k in ['final_complete','empty_answer','thinking_unfinished','no_final_answer','extraction_from_thinking','extraction_from_scratchpad','extraction_from_analysis','extraction_unclosed_tag','extraction_has_analysis_markup']}
    summary.update(n=len(traces),length=sum(r['finish_reason']=='length' for r in traces),current_template_evidence_only='T018 actual stored QA requests did not override; frozen same template prepends think. Not inferred from T019 probes.')
    write(OUT/'history_extraction_summary.json',dict(T018_raw=summary,T002_T003_saved_only=systems))
    print(__import__('json').dumps(dict(T018=summary,saved=systems),ensure_ascii=False))
if __name__=='__main__':main()
