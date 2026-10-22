#!/usr/bin/env python3
"""Read-only PDF identity audit; no model, network or GPU calls."""
import collections,hashlib,json,pathlib
import fitz
ROOT=pathlib.Path(__file__).resolve().parents[4];OUT=pathlib.Path(__file__).resolve().parent
BASE=ROOT/'data/MMLongBench/documents'
TREE=pathlib.Path('/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/.cache/huggingface/trees/2ff6aa9237fc777b6627dc57a486e9225ac5fb86.json')
manifest=json.loads(TREE.read_text());groups=collections.defaultdict(list);files=[]
for p in sorted(BASE.glob('*.pdf')):
 b=p.read_bytes();h=hashlib.sha256(b).hexdigest();expected=manifest['files'].get('documents/'+p.name,{})
 with fitz.open(p) as doc:pages=len(doc)
 groups[h].append(p.name)
 files.append({'file':p.name,'real_path':str(p.resolve()),'bytes':len(b),'sha256':h,'pages':pages,
  'hf_cached_metadata':expected,'hash_kind':'lfs_sha256' if expected.get('lfs_sha256') else 'git_blob_sha1',
  'hash_matches_cached_hf_lfs':(h==expected['lfs_sha256'] if expected.get('lfs_sha256') else hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==expected.get('blob_id')),
  'bytes_match_cached_hf_size':len(b)==expected.get('lfs_size',expected.get('size'))})
dups={k:v for k,v in groups.items() if len(v)>1}
samples=json.loads((ROOT/'data/MMLongBench/samples.json').read_text());cohort=[json.loads(v) for v in (ROOT/'research/results/T021/diagnostic/cohort.jsonl').read_text().splitlines()]
problem_names={v['file'] for v in files if not v['hash_matches_cached_hf_lfs'] or not v['bytes_match_cached_hf_size']}
impacted=[{'sample_id':f'mmlb-{i:04d}','doc_id':r['doc_id'],'question':r['question'],'evidence_pages':r['evidence_pages']} for i,r in enumerate(samples) if r['doc_id'] in problem_names]
# Bind actual physical images used by the reported anomalous diagnostic case.
rows=[json.loads(v) for v in (ROOT/'research/results/T021/formal/sdp/results.jsonl').read_text().splitlines()]
r=next(v for v in rows if v['sample_id']=='mmlb-0846');t=json.loads(pathlib.Path(r['trace_path']).read_text());events=[v for v in t['trace'] if v['event']=='qa_images'];images=[]
for e in events:
 for page,expected in zip(e['image_physical_pages'],e['image_sha256']):
  with fitz.open(BASE/t['input']['doc_id']) as doc:
   b=doc[page-1].get_pixmap(dpi=e['image_dpi']).tobytes('png')
  images.append({'page':page,'dpi':e['image_dpi'],'rendered_png_sha256':hashlib.sha256(b).hexdigest(),
    'trace_png_sha256':expected,'match':hashlib.sha256(b).hexdigest()==expected})
audit={'schema':'T022_PDF_identity_audit_v1','model_calls':0,'judge_calls':0,
 'source_tree_path':str(TREE),'source_tree_sha256':hashlib.sha256(TREE.read_bytes()).hexdigest(),
 'source_revision':'2ff6aa9237fc777b6627dc57a486e9225ac5fb86',
 'documents':len(files),'unique_pdf_content_hashes':len(groups),'duplicate_groups':dups,'files':files,
 'hash_mismatch_files':[v['file'] for v in files if not v['hash_matches_cached_hf_lfs']],
 'size_mismatch_files':[v['file'] for v in files if not v['bytes_match_cached_hf_size']],
 'affected_samples':impacted,
 'affected_diagnostic72_ids':[v['sample_id'] for v in cohort if v['sample_id'] in {r['sample_id'] for r in impacted}],
 'mmlb_0846_trace_path':r['trace_path'],'mmlb_0846_trace_sha256':hashlib.sha256(pathlib.Path(r['trace_path']).read_bytes()).hexdigest(),
 'mmlb_0846_physical_images':images,
 'interpretation':'Identical PDF bytes under distinct names are proven; duplicated names alone do not establish an error. dr-vorappt has inconsistent cached LFS size vs hash; mi_phone differs from cached LFS hash. Frozen baselines are retained. Treat affected question/evidence identities as data-resource uncertainty, not reader/retriever failure.',
 'limitations':'Cached manifest is preserved download metadata, not independently verified original content. New remote pointer snapshots, if present, provide separate evidence. No PDF was downloaded, repaired or replaced.'}
(OUT/'pdf_resource_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in audit.items() if k not in ['files','affected_samples']},ensure_ascii=False,indent=2))
