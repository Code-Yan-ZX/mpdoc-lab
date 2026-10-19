"""Extra scoring-behavior cases fixed before any formal labels were observed."""
import hashlib
from src.t019.common import *
def main():
    gen={(r['sample_id'],r['arm']):r for r in read(OUT/'generated.jsonl')};scores=read(OUT/'scores/corrected.jsonl');cases=[]
    for arm in 'ABCD':
        pool=[r for r in scores if r['arm']==arm and r['ground_truth']=='Not answerable' and not str(r['predicted_answer'] or '').strip() and r['score']==1 and not r.get('error')]
        if not pool:continue
        r=min(pool,key=lambda r:hashlib.sha256(('T019:NA-empty:'+arm+':'+r['sample_id']).encode()).hexdigest());g=gen[r['sample_id'],arm]
        assert g['corrected_answer']=='' and r['judge_text']==''
        cases.append(dict(sample_id=r['sample_id'],arm=arm,generation_request_id=g['request_id'],raw_content=g['raw_content'],final_complete=g['final_complete'],thinking_unfinished=g['thinking_unfinished'],original_judge_text=g['judge_text'],corrected_judge_text='',score=r['score'],ground_truth=r['ground_truth'],judge_explanation=r['explanation'],reused_from=r.get('reused_from'),finding='An empty string received original-protocol credit for an NA target. This does not establish a completed answer or a factual improvement.'))
    write(OUT/'empty_credit_cases.json',dict(rule=read(OUT/'analysis_scope.json')['supplemental_case_rule'],new_calls=0,cases=cases))
if __name__=='__main__':main()
