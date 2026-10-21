"""Score only repaired outputs through original evaluator; preserve immutable v1 scores."""
from src.t020.common import *
from src.t020.judge import wrapper
from src.t018.study import valid
from evaluation.evaluate_responses import process_item,load_ground_truth

def main():
 target=OUT/'repaired_v2';old=read(OUT/'scores.jsonl');assert len(old)==320
 source_hash=sha(OUT/'scores.jsonl');scores={(r['sample_id'],r['arm']):r for r in old};cohort={r['sample_id']:r for r in read(OUT/'cohort.jsonl')};generated={(r['sample_id'],r['arm']):r for r in read(target/'automatic.jsonl')};repairs=read(OUT/'controller_repair_delta.json')
 exact,dq=load_ground_truth(str(ROOT/'data/MMLongBench/samples.json'))
 donepath=target/'repair_scores.jsonl';done={(r['sample_id'],r['arm']):r for r in read(donepath)} if donepath.exists() else {}
 for delta in repairs:
  sid,arm=delta['sample_id'],delta['arm'];row=generated[sid,arm]
  if (sid,arm) in done:s=done[sid,arm]
  elif row['final_answer']==scores[sid,arm]['raw_result']['predicted_answer']:
   s=dict(scores[sid,arm],generation_request_id=row['request_id'],format_repair_v2=True,reused_identical_judge_text_from=dict(path='research/results/T020/scores.jsonl',sha256=source_hash));append(donepath,s)
  else:
   inp=cohort[sid]['input'];raw=process_item(dict(input=inp,final_answer=row['final_answer']),wrapper(f'controller_repair_score_v2:{sid}:{arm}'),'gpt-6-luna',exact,dq,512,0.,True)
   assert raw and valid(raw) and raw['ground_truth']==inp['answer'] and raw['predicted_answer']==row['final_answer']
   s=dict(sample_id=sid,arm=arm,judge_model='gpt-6-luna',judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,generation_request_id=row['request_id'],execution_failure=row['execution_failure'],answer_type=row['answer_type'],raw_judge_score=raw['score'],score=0 if row['execution_failure'] else raw['score'],overlay_version='execution_zero_v1',raw_result=raw,unresolved_judge=False,format_repair_v2=True,replaces_score_from=dict(path='research/results/T020/scores.jsonl',sha256=source_hash),attempt=0)
   append(donepath,s)
  scores[sid,arm]=s
 write(target/'scores.jsonl',list(scores.values()))
 assert sha(OUT/'scores.jsonl')==source_hash
 import src.t020.analyze as analyze
 analyze.OUT=target;analyze.main()
 print('v2 scores complete; v1 bytes unchanged')
if __name__=='__main__':main()
