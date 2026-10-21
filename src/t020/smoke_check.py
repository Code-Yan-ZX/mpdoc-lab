"""Verify real excluded-question navigation/reading, freeze automatic code before scores."""
from src.t020.common import *
from src.t020.reader import assets,public_row,extract

def main():
 nav=read(OUT/'auto_smoke_v2.jsonl');answers=read(OUT/'auto_smoke_v2_answers.jsonl');cohort={r['sample_id']:r for r in read(OUT/'public_auto_smoke_cohort.jsonl')}
 assert len(nav)==3 and len(answers)==9
 query_changed=sum(r['query_changed'] for r in nav)
 ranking_changed=sum([v['page'] for v in r['original_query_ranking']]!=[v['page'] for v in r['rewritten_ranking'][:8]] for r in nav)
 relation_new=sum(any(c['relations'] for c in r['shared_candidate_pool']) for r in nav)
 relation_selected=sum(any(s['page']==c['page'] and c['relations'] for s in r['selections']['G']['raw_decision']['selections'] for c in r['shared_candidate_pool']) for r in nav)
 c_decisions=[s for r in nav for s in r['selections']['C']['decisions']]
 assert query_changed and ranking_changed and relation_new and relation_selected and c_decisions
 for r in nav:
  assert set(r['query_state'])=={'query','gaps','requirements'}
  assert all(r['selections'][a]['selector_call']['success'] for a in ['Q','G','C'])
  for a in ['Q','G','C']:assert r['selections'][a]['selector_call']['finish_reason']!='length'
 for r in answers:
  row=cohort[r['sample_id']];selected=next(n for n in nav if n['sample_id']==r['sample_id'])['selections'][r['arm']]['pages']
  assert r['pages']==sorted(set(row['initial_pages']+selected)) and not r['execution_failure'] and len(r['pages'])<=13
  for im in r['image_mapping']:assert sha(im['path'])==im['sha256']
 checks=dict(passed=True,real_excluded_ids=list(cohort),query_changed=query_changed,ranking_changed=ranking_changed,relation_new_candidates=relation_new,relation_selected_for_G=relation_selected,C_actual_decisions=len(c_decisions),C_pass=sum(d['accepted'] for d in c_decisions),C_reject=sum(not d['accepted'] for d in c_decisions),C_rule_reasons=[d['rule_reasons'] for d in c_decisions],final_answers=9,execution_failures=0,formal_scores_used=False)
 write(OUT/'auto_smoke_gate.json',checks)
 files=[ROOT/'src/t020/automatic.py',ROOT/'src/t020/reader.py',ROOT/'src/t020/io.py',OUT/'public_cohort.jsonl',OUT/'reader_freeze.json',ROOT/'research/protocols/T020_automatic_fairness.md']
 write(OUT/'auto_freeze.json',dict(files={str(p.relative_to(ROOT)):sha(p) for p in files},smoke_sha256=sha(OUT/'auto_smoke_v2.jsonl'),answer_sha256=sha(OUT/'auto_smoke_v2_answers.jsonl'),unix=__import__('time').time(),no_formal_score_selection=True))
 print(checks)
if __name__=='__main__':main()
