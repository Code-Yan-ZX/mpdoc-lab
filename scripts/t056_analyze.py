"""CPU-only paired analysis and cost closeout; never calls a model."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.t053.common import rows,save,sha
from src.t056.runtime import account,check
ART=Path('/home/yzx/doct/artifacts/T056');OUT=ROOT/'research/results/T056'

def analyze():
    import numpy as np
    path=OUT/'plan.json';plan=json.loads(path.read_text());ph=sha(path)
    audit=check(path)
    cases=rows(plan['public_cases_path']);labels=rows(OUT/'judgments.jsonl')
    index={(r['sample_id'],r['arm']):r for r in labels}
    if len(index)!=len(labels) or len(index)!=len(cases)*len(plan['arms']):raise RuntimeError('Incomplete/duplicate labels')
    inventory={r['sample_id']:r for r in json.loads((OUT/'input_inventory.json').read_text())['cases']}
    paired=[]
    results={a:{r['sample_id']:r for r in rows(OUT/'arms'/a/'results.jsonl')} for a in plan['arms']}
    for case in cases:
        sid=case['sample_id'];scores={a:index[sid,a]['score'] for a in plan['arms']}
        if any(type(s) is not int or s not in (0,1) for s in scores.values()):raise RuntimeError('Unknown labels')
        paired.append(dict(sample_id=sid,split=case['split'],pdf_sha256=case['pdf_sha256'],scores=scores,
            source_status=inventory[sid]['source']['status'],predictions={a:results[a][sid]['predicted_answer'] for a in plan['arms']},
            terminal_status={a:results[a][sid]['execution_status'] for a in plan['arms']},
            payloads=inventory[sid]['payload_sha256']))
    formal=[r for r in paired if r['split']=='formal']
    if len(formal)!=24 or len({r['pdf_sha256'] for r in formal})!=24:raise RuntimeError('Formal denominator changed')
    comparisons={}
    for a,b in [('C','B'),('C','G'),('G','B'),('G','A'),('B','A'),('C','A')]:
        delta=np.array([r['scores'][a]-r['scores'][b] for r in formal],int)
        rng=np.random.default_rng(plan['bootstrap_seed']);boot=delta[rng.integers(0,len(delta),(20000,len(delta)))].mean(1)*100
        wins=[r['sample_id'] for r,d in zip(formal,delta) if d==1];losses=[r['sample_id'] for r,d in zip(formal,delta) if d==-1]
        comparisons[a+'-'+b]=dict(wins=wins,losses=losses,n=len(formal),net_correct=int(delta.sum()),
            delta_percentage_points=float(delta.mean()*100),pdf_bootstrap_95ci_pp=np.quantile(boot,[.025,.975]).tolist(),
            actual_payload_differences=sum(r['payloads'][a]!=r['payloads'][b] for r in formal))
    summary=dict(experiment='T056',plan_sha256=ph,n=24,smoke=2,formal_correct={a:sum(r['scores'][a] for r in formal) for a in plan['arms']},
        source_status=dict(Counter(r['source_status'] for r in formal)),
        certified_correct={a:sum(r['scores'][a] for r in formal if r['source_status']=='certified') for a in plan['arms']},
        comparisons=comparisons,terminal_failures={a:sum(r['terminal_status'][a]!='success' for r in formal) for a in plan['arms']},
        historical_benchmark_exposure=True,not_trained_or_end_to_end_method=True)
    cost=account(path,art=ART)
    save(OUT/'paired.json',dict(cases=paired));save(OUT/'summary.json',summary);save(OUT/'cost_closeout.json',cost)
    save(OUT/'completed_cpu_audit.json',dict(audit,unix=time.time(),logical_labels=len(labels),
        source='exact frozen payload/image/response replay; standing judge replay performed separately'))
    print(json.dumps(summary,ensure_ascii=False));print(json.dumps(cost,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['analyze']);a=p.parse_args();analyze()
