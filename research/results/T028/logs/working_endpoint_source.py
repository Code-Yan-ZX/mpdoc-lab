import argparse,json
from pathlib import Path
from datetime import datetime,timezone
import sys
ROOT=Path('/home/yzx/doct/mpdoc-lab');sys.path.insert(0,str(ROOT))
from src.t028.grade import load_plan,indexed_results,indexed_scores,planned_keys,ARMS,sha,save
from src.t028.analyze import bootstrap_group,contrasts
OUT=ROOT/'research/results/T028'
a=argparse.Namespace(plan=OUT/'plan.json',freeze=None,cohort=None,results=None,scores=OUT/'judgments.jsonl')
p,ph,c=load_plan(a);g=indexed_results(a,c,ph);s=indexed_scores(a,c,g,ph)
assert planned_keys(c)<=s.keys()
v={k:float(r['score']) for k,r in s.items() if not r.get('unresolved_judge') and r.get('score') in (0,1)}
assert planned_keys(c)<=v.keys()
co=contrasts();working=[float(arm=='s1c1p0')-float(arm=='s0c0p0') for arm in ARMS]
selected={'SxC_given_P0':co['anchor_SxC'],'SxC_given_P1':[a+b for a,b in zip(co['anchor_SxC'],co['anchor_SxCxP'])],'working_S_C_minus_SD':working,'anchor_S':co['anchor_S'],'anchor_C':co['anchor_C'],'anchor_SxC':co['anchor_SxC'],'historical_like_111_minus_000':co['endpoint_local_minus_SD'],'cap_given_local_S_C':co['simple_P_given_S1_C1']}
assert all(sum(selected[k][i] for k in ('anchor_S','anchor_C','anchor_SxC'))==working[i] for i in range(8))
ids=list(c);old_discord=[sid for sid in ids if c[sid]['historical_stratum'] in ('local_win','local_loss')]
groups={'primary_fixed36':(ids,False),'original_discordant_subset':(old_discord,False),'exploratory_stratum_weighted':(ids,True)}
full=dict(co);full.update(selected)
views={name:bootstrap_group(ss,c,v,full,p['analysis']['bootstrap_repetitions'],p['analysis']['bootstrap_seed'],weighted) for name,(ss,weighted) in groups.items()}
for view in views.values(): view['effects']={k:view['effects'][k] for k in selected}
result={'version':'T028_existing_cube_working_endpoint_derived_v1','created_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':ph,'grade_freeze_sha256':sha(OUT/'grading_freeze.json'),'source_sha256':sha(Path(__file__)),'new_API_calls':0,'meaning':{'historical_like_endpoint':'s1c1p1 - s0c0p0: all three existing changes','working_endpoint':'s1c1p0 - s0c0p0: existing summary+candidate changes with cap removed, one attempt both sides','working_decomposition':'anchor_S + anchor_C + anchor_SxC exactly','cap_difference':'historical-like endpoint minus working endpoint = P effect given S1,C1'},'scope':'fixed diagnostic cases, not a population confirmation or reassignment of old36 causal contributions','predeclaration_path':str(OUT/'logs/working_endpoint_predeclaration.json'),'views':views}
for name,r in views.items():
 e=r['effects']; assert abs(sum(e[k]['estimate'] for k in ('anchor_S','anchor_C','anchor_SxC'))-e['working_S_C_minus_SD']['estimate'])<1e-10
 assert abs(e['historical_like_111_minus_000']['estimate']-e['working_S_C_minus_SD']['estimate']-e['cap_given_local_S_C']['estimate'])<1e-10
save(OUT/'derived.json',result)
print(json.dumps({'output':str(OUT/'derived.json'),'primary_working_effect':views['primary_fixed36']['effects']['working_S_C_minus_SD']['estimate']},ensure_ascii=False))
