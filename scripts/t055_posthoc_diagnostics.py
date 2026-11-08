"""Descriptive T055 coverage and single/pair outcome diagnostics; no new calls."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.t055.study import ART,OUT,SUBSETS
from src.t053.common import rows,save,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.parse_args()
    features={r['sample_id']:r for r in rows(OUT/'features.jsonl')}
    labels={(r['sample_id'],r['arm']):r['score'] for r in rows(OUT/'judgments.jsonl')}
    generated={(r['sample_id'],arm):r for arm in SUBSETS for r in rows(OUT/'arms'/arm/'results.jsonl')}
    cases={r['sample_id']:r for r in rows(ART/'cases.jsonl')}
    paired=json.loads((OUT/'paired.json').read_text());differences=[]
    for r in paired:
        if r['J']==r['R']:continue
        sid=r['sample_id'];j=set(SUBSETS[r['selected']['J']]);base=set(SUBSETS[r['selected']['R']])
        added,removed,shared=[next(iter(v)) for v in [j-base,base-j,j&base]]
        single={name:labels[sid,'s'+str(i)] for name,i in [('added',added),('removed',removed),('shared',shared)]}
        if r['J']:
            category='observed_joint_gain' if single['added']==single['shared']==0 else (
                     'added_page_alone_correct' if single['added'] else 'shared_page_alone_correct_context_variation')
        else:
            category='dropped_observed_joint_pair' if single['removed']==single['shared']==0 else (
                     'removed_page_alone_correct' if single['removed'] else 'shared_page_alone_correct_context_variation')
        f=features[sid]
        differences.append(dict(sample_id=sid,J=r['J'],R=r['R'],category=category,singleton_scores=single,
             terminal_status={name:generated[sid,r['selected'][name]]['execution_status'] for name in ['J','R']},
             pages={name:f['candidates'][i] for name,i in [('added',added),('removed',removed),('shared',shared)]},
             source_audited=False,causal_mechanism_certified=False))
    coverage={}
    for split in ['train','heldout']:
        ff=[r for r in features.values() if r['split']==split];valid=[]
        for f in ff:
            evidence=cases[f['sample_id']]['input'].get('evidence_pages',[])
            if evidence and all(type(p)==int and p>0 for p in evidence):valid.append((f,set(evidence)))
        coverage[split]=dict(n=len(ff),valid_annotation_n=len(valid),
             top3_all_annotated_pages=sum(e<=set(f['candidates']) for f,e in valid),
             top2_all_annotated_pages=sum(e<=set(f['candidates'][:2]) for f,e in valid),
             annotations_are_not_certified_sufficient_evidence=True)
    save(OUT/'posthoc_diagnostics.json',dict(posthoc_descriptive_only=True,new_model_calls=0,
         summary_sha256=sha(OUT/'summary.json'),candidate_annotation_coverage=coverage,
         J_minus_R_differences=differences,source_audit_completed=False,
         limitation='Outcome combinations and annotation coverage do not establish causal evidence synergy.'))


if __name__=='__main__':main()
