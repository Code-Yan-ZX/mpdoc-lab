"""Frozen-hash outcome illustrations; source inspection only, never a judge."""
import hashlib
import json
from pathlib import Path
import fitz
from src.t018.study import ROOT,OUT,read,write,sha


def main():
    selected=[]
    for factor in ['P1','P2']:
        transition=OUT/f'ablation/{factor}_transitions.jsonl'
        if not transition.exists():continue
        cohort={r['sample_id']:r for r in read(OUT/f'ablation/{factor}_cohort.jsonl')}
        generated={(r['sample_id'],r['arm']):r for r in read(OUT/f'ablation/{factor}_generated.jsonl')}
        for direction,delta in [('new_win',1),('new_loss',-1)]:
            pool=[r for r in read(transition) if r['delta']==delta]
            if factor=='P1':
                changed=[r for r in pool if cohort[r['sample_id']]['subgroup']=='parser_changed']
                if changed:pool=changed
            if not pool:
                selected.append(dict(factor=factor,direction=direction,case=None));continue
            chosen=min(pool,key=lambda r:hashlib.sha256(
                f'T018:controlled-case:{factor}:{r["sample_id"]}'.encode()).hexdigest())
            sid=chosen['sample_id'];row=cohort[sid]
            pdf=ROOT/'data/MMLongBench/documents'/row['input']['doc_id'];assert sha(pdf)==row['pdf_sha256']
            doc=fitz.open(pdf)
            text=[dict(physical_page=i+1,text=page.get_text()) for i,page in enumerate(doc)]
            write(OUT/f'ablation/cases/{factor}_{sid}_pdf_text.json',text)
            selected.append(dict(factor=factor,direction=direction,case=sid,cohort=row,transition=chosen,
                pdf_path=str(pdf),pdf_sha256=sha(pdf),pdf_pages=len(doc),
                pdf_text=f'ablation/cases/{factor}_{sid}_pdf_text.json',
                old=generated[sid,'old'],new=generated[sid,'new']))
    assert selected
    write(OUT/'ablation/control_cases.json',dict(protocol='research/protocols/T018_control_case_checks.md',
        selection_uses_frozen_hash=True,not_for_cause_prevalence=True,cases=selected))
    print(json.dumps([dict(factor=r['factor'],direction=r['direction'],case=r['case']) for r in selected]))


if __name__=='__main__':main()
