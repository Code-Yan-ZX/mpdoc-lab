import json,hashlib
from pathlib import Path
ROOT=Path('/home/yzx/doct/mpdoc-lab'); R=ROOT/'research/results'
ID=Path('/home/yzx/doct/artifacts/T033/inventory_v1/identity_selected_pages.jsonl')
ident=[json.loads(l) for l in ID.read_text().splitlines()];by={x['sample_id']:x for x in ident};universe={x['pdf_sha256'] for x in ident}
files={};groups={}
def read(rel):
 p=R/rel;files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 return [json.loads(l) for l in p.read_text().splitlines()] if p.suffix=='.jsonl' else json.loads(p.read_text())
def ids(x):
 z=set()
 if isinstance(x,dict):
  for k,v in x.items():
   if k in ('sample_id','case_id','source_sample_id') and isinstance(v,str) and v.split(':')[0] in by:z.add(v.split(':')[0])
   elif k in by:z.add(k);z.update(ids(v))
   elif k in ('cases','sample_ids') and isinstance(v,list):z.update(a for a in v if isinstance(a,str) and a in by);z.update(ids(v))
   elif isinstance(v,(dict,list)):z.update(ids(v))
 elif isinstance(x,list):
  for v in x:z.update(ids(v))
 return z
def shaids(z):return {by[s]['pdf_sha256'] for s in z}
t30=read('T030/case_candidates.jsonl');groups['T030_all']=ids(t30);groups['T030_dev']={x['sample_id'] for x in t30 if x['split']=='dev'}
t31=read('T031/plan.json');groups['T031_all']=set(t31['cases'])
t32=read('T032/selection.json');groups['T032_all']=ids(t32['cases']);groups['T032_dev']={x['sample_id'] for x in t32['cases'] if x['split']=='dev'}
groups['T033_source_review']=set()
for n in ['candidate_authenticity.json','candidate_authenticity_stage1.json','preview_receipt.json','preview_0296_anchors.json']:
 groups['T033_source_review'].update(ids(read('T033/'+n)))
groups['T034_all']=ids(read('T034/selection.json')['cases']);groups['T035_all']=ids(read('T035/selection.json')['cases'])
# Add original-source review manifests to conservative full exposure union.
for task,names in {'T030':['mechanism_source_review.jsonl','mechanism_reviews.jsonl'],'T031':['case_diagnosis.json','bridge_candidates.jsonl'],'T032':['qualitative_cases.json','regions_smoke_candidates.json','calibration/targets.json','calibration_v2/targets.json'],'T034':['source_review.json','dev_extra_source_review.json']}.items():
 groups[task+'_extra_review']=set()
 for name in names:groups[task+'_extra_review'].update(ids(read(task+'/'+name)))
known={x['pdf_sha256'] for x in ident if x.get('known_pdf_identity_anomaly') or x.get('known_anomaly_pdf_sha')}
broad=set().union(*(shaids(v) for k,v in groups.items()))|known
narrow=set().union(*(shaids(groups[k]) for k in ['T030_dev','T031_all','T032_dev','T034_all','T035_all']))|known
# Original T035's prior_T030_pdf excludes its entire indexed T030 development universe; show separately if differs.
t35_original=narrow|{x['pdf_sha256'] for x in ident if x.get('prior_T030_pdf')}
def pop(ex):
 remain=[x for x in ident if x['pdf_sha256'] not in ex]
 return {'excluded_physical_PDFs':len(ex&universe),'remaining_physical_PDFs':len({x['pdf_sha256'] for x in remain}),'remaining_questions':len(remain),'remaining_doc_names':len({x['input']['doc_id'] if 'input' in x else x.get('doc_id') for x in remain})}
out={'universe':{'questions':len(ident),'physical_PDFs':len(universe)},'source_hashes':{str(ID):hashlib.sha256(ID.read_bytes()).hexdigest(),**files},'group_counts':{k:{'questions':len(v),'physical_PDFs':len(shaids(v))} for k,v in groups.items()},'known_anomaly_PDFs':len(known),'broad_all_actual_exposure_plus_anomalies':pop(broad),'narrow_explicit_dev_plus_T034_T035_plus_anomalies':pop(narrow),'narrow_matching_T035_prior_T030_flag':pop(t35_original),'scope':'Metadata-only physical PDF hash union. No newly remaining case inspected or chosen. Broad includes source-review and smoke candidate manifests conservatively; no inference performed.'}
print(json.dumps(out,indent=2,ensure_ascii=False))
