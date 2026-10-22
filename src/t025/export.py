"""Export audited fixed-224 case paths and descriptive, noncausal counts."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parents[2]/'research/results/T025'
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tally(rs):
    wins=sum(r['direction']=='sdp_win' for r in rs); losses=sum(r['direction']=='sdp_loss' for r in rs)
    return dict(n=len(rs),local_wins=wins,local_losses=losses,net_local=wins-losses,sample_ids=[r['sample_id'] for r in rs])

def main():
    audit=json.loads((OUT/'audit.json').read_text())
    assert audit['passed'] and audit['complete']
    reviews=rows(OUT/'reviewed224.jsonl'); cases=rows(OUT/'cohort.jsonl')
    mechanical={r['sample_id']:r for r in rows(OUT/'mechanical_comparison.jsonl')}
    packets={r['sample_id']:r for r in rows(OUT/'packet_index.jsonl')}
    assert len(reviews)==len(cases)==224
    execution=[r for r in reviews if r['primary_stage']=='execution']
    semantic=defaultdict(list)
    for r in execution:semantic['+'.join(sorted(set(r['secondary_stages']))) or 'unresolved'].append(r)
    cap=[]; same_qa=[]; same_navigation=[]; output=[]
    for r,c in zip(reviews,cases):
        assert r['sample_id']==c['sample_id']
        m=mechanical[r['sample_id']]
        nav={side:m['methods'][side]['first_accepted_navigation'] for side in ['sd','sdp']}
        if nav['sdp']['cap_removed_pages']:cap.append(r)
        if set(nav['sd']['actual_first_qa_pages'])==set(nav['sdp']['actual_first_qa_pages']):same_qa.append(r)
        if nav['sd']['selected_pages_before_cap']==nav['sdp']['selected_pages_before_cap']:same_navigation.append(r)
        row=dict(review_index=r['review_index'],sample_id=r['sample_id'],direction=r['direction'],doc_id=c['input']['doc_id'],question=c['input']['question'],fixed_sd_score=c['baseline_scores']['sd'],fixed_sdp_score=c['baseline_scores']['sdp'],same_candidate_set=m['candidate_comparison']['same_set'],earliest_input_stage=m['earliest_observable_input_divergence']['stage'],earliest_input_components=m['earliest_observable_input_divergence']['components'],first_behavior_difference=r['first_behavior_difference'],primary_stage=r['primary_stage'],subtype=r['subtype'],reason=r['primary_reason'],secondary_stages=r['secondary_stages'],verified_physical_pages=[e['physical_page'] for e in r['original_evidence']],confidence=r['confidence'],limitations=r['limitations'],packet_path=packets[r['sample_id']]['path'],packet_sha256=r['packet_sha256'])
        for side in ['sd','sdp']:
            row.update({side+'_candidate_rank':m['methods'][side]['first_candidate_rank'],side+'_presented_summary_pages':m['methods'][side]['first_retrieval']['presented_pages'],side+'_selected_pages':nav[side]['selected_pages_before_cap'],side+'_qa_pages':nav[side]['actual_first_qa_pages'],side+'_cap_removed_pages':nav[side]['cap_removed_pages'],side+'_execution_status':m['methods'][side]['terminal']['execution_status'],side+'_original_trace_sha256':r['trace_sha256'][side]})
        output.append(row)
    with (OUT/'case_paths.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n');w.writeheader()
        for r in output:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    data=dict(task='T025',scope='Every fixed T021-v2 SD-vs-SDP discordance; labels unchanged.',execution_secondary_joint_groups={k:tally(v) for k,v in sorted(semantic.items())},execution_secondary_single_stage_nonadditive={s:tally([r for r in execution if s in r['secondary_stages']]) for s in ['find','select','read','use','answerability']},local_nine_page_cap_actually_removed_pages=tally(cap),same_first_selected_page_sequence=tally(same_navigation),same_qa_image_page_set=tally(same_qa),unknown_stage=tally([r for r in reviews if r['primary_stage']=='unknown']),new_generation_requests=0,new_judge_requests=0,gpu_calls=0,limitations=['Cap co-occurrence and stage-path counts are descriptive, not controlled cap effects.','Execution secondary stages overlap the execution primary row and must never be added to it.','Unknown preserves standing score differences without assigning a new correctness judgment.'],inputs={str(p):sha(p) for p in [OUT/'audit.json',OUT/'reviewed224.jsonl',OUT/'cohort.jsonl',OUT/'mechanical_comparison.jsonl',Path(__file__)]},case_paths_sha256=sha(OUT/'case_paths.csv'))
    (OUT/'derived_views.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in data.items() if k not in ['inputs','limitations','execution_secondary_joint_groups']},ensure_ascii=False))

if __name__=='__main__':main()
