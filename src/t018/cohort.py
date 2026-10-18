"""Optional resource-only prefix restriction; full frozen cohorts are never changed."""
from src.t018.study import OUT,read


def cohort_for(factor,rep=False):
    rows=read(OUT/f'ablation/{factor}_cohort.jsonl')
    plan=OUT/f'ablation/{factor}_resource_plan.json'
    if plan.exists():
        p=read(plan)
        assert p['sample_ids']==[r['sample_id'] for r in rows[:p['n']]]
        assert p['determined_before_any_ablation_scores']
        rows=rows[:p['n']]
    if rep:
        ids=set(read(OUT/'ablation/manifest.json')[factor]['replication_ids'])
        rows=[r for r in rows if r['sample_id'] in ids]
    return rows
