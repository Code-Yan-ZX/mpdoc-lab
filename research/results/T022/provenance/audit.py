#!/usr/bin/env python3
"""Read-only, model-free recomputation of T022 SDP provenance evidence.

Public GitHub snapshots are stored beside this script. This script makes no
network/model/GPU calls and writes only this new provenance directory.
"""
from __future__ import annotations
import collections
import difflib
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
ART = Path('/home/yzx/doct/artifacts')
ROOT_COMMIT = '2468ba8f92fa10aa2881cf8c366fd1452260030f'
SOURCE_FILES = ['agent/retriever_agent.py', 'agent/reasoning_agent.py',
                'pipeline/groupchat_controller.py', 'pipeline/run_simpledoc_chat.py',
                'modules/step02_page_retrieval.py', 'modules/step03_target_page_qa.py',
                'prompts/page_retrieval_prompt.txt', 'prompts/doc_qa_prompt.txt',
                'utils/openai_helper.py', 'preprocess/generate_summaries.py',
                'prompts/general_summary_prompt.txt']

def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p): return sha(Path(p).read_bytes())
def canonical(v): return sha(json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode())
def git(*args, root=ROOT):
    return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.DEVNULL)
def git_blob_sha(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def dump(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
def tracked_bytes(commit, path):
    try: return git('show', commit+':'+path)
    except subprocess.CalledProcessError: return None

freeze_path = ROOT/'research/results/T021/run_freeze.json'
freeze = json.loads(freeze_path.read_text())
deps = freeze['config']['dependencies']
verification = {'freeze_sha256': file_sha(freeze_path), 'sources': {}, 'static_assets': {}, 'adapter_source': []}
for group in ('sources', 'static_assets'):
    for label, spec in deps[group].items():
        if spec['verification'] != 'sha256_full_file':
            verification[group][label] = {'verification': spec['verification'], 'checked': False,
                                          'reason': 'metadata inventory is not tensor-content provenance'}
            continue
        root = Path(spec['root']); entries = {}
        for rel, expected in spec['files'].items():
            path = root/rel
            actual = {'sha256': file_sha(path), 'bytes': path.stat().st_size}
            entries[rel] = {**actual, 'matches_freeze': actual == expected}
        inventory = {rel: {k: v[k] for k in ('sha256', 'bytes')} for rel,v in entries.items()}
        verification[group][label] = {'file_count': len(entries), 'matched_count': sum(v['matches_freeze'] for v in entries.values()),
            'expected_inventory_sha256': spec['inventory_sha256'], 'actual_inventory_sha256': canonical(inventory),
            'inventory_match': canonical(inventory)==spec['inventory_sha256'], 'files': entries}
for rel, expected in freeze['config']['source_sha256'].items():
    verification['adapter_source'].append({'file': rel, 'sha256': file_sha(ROOT/rel), 'matches_freeze': file_sha(ROOT/rel)==expected})
dump('freeze_verification.json', verification)

user_commit = json.loads((OUT/'user_commit.json').read_text())
user_tree = json.loads((OUT/'user_tree.json').read_text())
remote = {v['path']:v['sha'] for v in user_tree['tree'] if v['type']=='blob'}
comparisons = []
for rel in SOURCE_FILES:
    local=(ROOT/rel).read_bytes(); initial=tracked_bytes(ROOT_COMMIT, rel)
    official_path = ART/'SimpleDoc'/rel
    official=official_path.read_bytes() if official_path.is_file() else None
    comparisons.append({'file':rel,'current_sha256':sha(local),'root_sha256':sha(initial) if initial is not None else None,
        'official_sha256':sha(official) if official is not None else None,
        'current_equals_official':local==official, 'root_equals_current':initial==local,
        'public_git_blob_sha1':remote.get(rel), 'root_git_blob_sha1':git_blob_sha(initial) if initial is not None else None,
        'root_equals_public_git_blob':git_blob_sha(initial)==remote.get(rel) if initial is not None else False,
        'current_equals_public_git_blob':git_blob_sha(local)==remote.get(rel)})
    if official is not None:
        (OUT/('official_vs_legacy__'+rel.replace('/','__')+'.diff')).write_text(''.join(difflib.unified_diff(
            official.decode().splitlines(keepends=True), local.decode().splitlines(keepends=True),
            fromfile='ag2ai_SimpleDoc_d31a960/'+rel,tofile='mpdoc_lab_T021/'+rel)))
    if initial != local:
        (OUT/('import_vs_T021__'+rel.replace('/','__')+'.diff')).write_text(''.join(difflib.unified_diff(
            initial.decode().splitlines(keepends=True),local.decode().splitlines(keepends=True),
            fromfile='mpdoc_lab_root/'+rel,tofile='mpdoc_lab_T021/'+rel)))
all_frozen_public=[]
for rel in deps['sources']['sdp']['files']:
    initial=tracked_bytes(ROOT_COMMIT, rel)
    all_frozen_public.append({'file':rel,'in_root_commit':initial is not None,'in_public_tree':rel in remote,
       'root_equals_public_git_blob':git_blob_sha(initial)==remote.get(rel) if initial is not None else False})
dump('source_comparison.json',{'public_repository':'https://github.com/Code-Yan-ZX/multipage-docvqa-diagnosis',
      'public_commit':user_commit['sha'],'public_commit_time':user_commit['commit']['committer']['date'],
      'comparison_proof':'Git blob object ID hashes exact bytes with Git object prefix; equality proves file identity, not how/when the import was performed.',
      'local_root_commit':ROOT_COMMIT,'files':comparisons,'all_55_frozen_sdp_files_vs_public':all_frozen_public,
      'public_tree_truncated':user_tree.get('truncated')})

trace_checks={}
for method in ('sd','sdp'):
    result_path=ROOT/f'research/results/T021/formal/{method}/results.jsonl'
    cases=[];commits=collections.Counter();settings=collections.defaultdict(collections.Counter);events=collections.Counter()
    for line in result_path.read_text().splitlines():
        row=json.loads(line);p=Path(row['trace_path']);b=p.read_bytes();t=json.loads(b);c=t.get('config',{})
        commit=c.get('source_commit');commits[commit]+=1
        for field in ('source','max_iter','max_pages','max_page_retrieval','image_dpi','native_thinking',
                      'max_tokens_qa','max_tokens_retrieval','max_call_retries','retrieval_temperature',
                      'use_maxsim_scores','force_top5_maxsim','maxsim_budget_replace','summaries_dir',
                      'retrieval_prompt_file','qa_prompt_file','generated_response_cache'):
            settings[field][str(c.get(field))]+=1
        all_events=t.get('trace',[])
        for e in all_events:events[e['event']]+=1
        cs=[e for e in all_events if e['event']=='candidates']
        qs=[e for e in all_events if e['event']=='qa_input']
        cases.append({'sample_id':row['sample_id'],'trace_path':str(p),'trace_sha256':sha(b),
            'trace_hash_matches_result':sha(b)==row['trace_sha256'],'source_commit':commit,
            'candidate_calls':len(cs),'qa_calls':len(qs),
            'candidate_question_equals_original':[e.get('question_used')==t['input']['question'] for e in cs],
            'qa_question_equals_original':[e.get('question_used')==t['input']['question'] for e in qs],
            'candidate_source':[e.get('candidate_source') for e in cs],
            'qa_pages': [e.get('pages_for_qa') for e in qs]})
    root=Path(deps['sources'][method]['root']);commit_checks={}
    for commit in commits:
        if commit is None:
            commit_checks['unknown_error_trace']={'count':commits[commit], 'reason':'error trace has no successful return config'}
            continue
        mismatch=[]; missing=[]
        for rel,spec in deps['sources'][method]['files'].items():
            content=tracked_bytes(commit,rel) if method=='sdp' else git('show',commit+':'+rel,root=root)
            if content is None: missing.append(rel)
            elif sha(content)!=spec['sha256']:mismatch.append(rel)
        commit_checks[commit]={'frozen_files_checked':len(deps['sources'][method]['files']),
                               'mismatch_files':mismatch,'missing_files':missing}
    trace_checks[method]={'result_path':str(result_path),'result_sha256':file_sha(result_path),
       'n':len(cases),'source_commit_counts':dict(commits),'source_commit_frozen_file_checks':commit_checks,
       'actual_settings_counts':{k:dict(v) for k,v in settings.items()},'event_counts':dict(events),
       'candidate_calls_by_case':dict(collections.Counter(v['candidate_calls'] for v in cases)),
       'qa_calls_by_case':dict(collections.Counter(v['qa_calls'] for v in cases)),
       'candidate_questions_all_original':all(all(v['candidate_question_equals_original']) for v in cases),
       'qa_questions_all_original':all(all(v['qa_question_equals_original']) for v in cases),
       'trace_hashes_all_match':all(v['trace_hash_matches_result'] for v in cases)}
    dump(f'{method}_trace_cases.json',cases)
dump('trace_summary.json',trace_checks)

static={}
for label in ('sd_summaries','sdp_docmemo_page_summaries'):
    spec=deps['static_assets'][label];docs=[]
    for rel in spec['files']:
        p=Path(spec['root'])/rel;d=json.loads(p.read_text());pages=d.get('pages',{});summaries=[v.get('summary','') if isinstance(v,dict) else str(v) for v in pages.values()]
        docs.append({'doc_id':rel,'pages':len(pages),'summary_characters':sum(map(len,summaries)),
           'empty_summaries':sum(not str(v).strip() for v in summaries), 'sha256':file_sha(p)})
    static[label]={'root':spec['root'],'inventory_sha256':spec['inventory_sha256'],'documents':len(docs),
       'pages':sum(v['pages'] for v in docs),'summary_characters':sum(v['summary_characters'] for v in docs),
       'empty_summaries':sum(v['empty_summaries'] for v in docs),'docs':docs}
cache_path=ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json';cache=json.loads(cache_path.read_text())
samples=json.loads((ROOT/'data/MMLongBench/samples.json').read_text())
if isinstance(samples,dict):samples=samples.get('samples',samples.get('data',[]))
keys=[hashlib.sha1((r['doc_id']+'\n'+r['question']).encode()).hexdigest() for r in samples]
static['top30']={'path':str(cache_path),'sha256':file_sha(cache_path),'entries':len(cache['entries']),
       'sample_rows':len(keys),'unique_identity_keys':len(set(keys)),'missing_sample_keys':sorted(set(keys)-set(cache['entries'])),
       'metadata':{k:v for k,v in cache.items() if k!='entries'},'max_pages_in_entry':max(len(v.get('top_pages',[])) if isinstance(v,dict) else len(v) for v in cache['entries'].values())}
evidence_paths=[ART/'gen_summaries.sh', ART/'gen_summaries.log', ART/'run_sd_summaries.sh', ART/'sd_summaries.log',
     ART/'gen_top30.sh', ART/'gen_top30.log', ART/'DocMemo/preprocess/generate_summaries.py',
     ART/'DocMemo/prompts/general_summary_prompt.txt', ART/'SimpleDoc/preprocess/generate_summaries.py',
     ART/'SimpleDoc/prompts/general_summary_prompt.txt', ROOT/'preprocess/generate_query_top_pages.py']
static['historical_generation_evidence']=[{'path':str(p),'bytes':p.stat().st_size,'sha256':file_sha(p)} for p in evidence_paths]
static['historical_limitations']=['Scripts, logs, resource contents and current source establish a supported resource lineage; no historical per-request ledger binds every summary to its producer model weights.',
 'Served alias docmemo-model alone is not an immutable model identity; report model attribution as supported by historical server/report context.',
 'Historical preprocessing tokens, request-level costs and exact upstream import action remain unknown.',
 'The public predecessor README describes 32B summaries from its original experiments; T021 uses newly generated local Qwen3.5-9B-era DocMemo summaries instead.']
dump('resource_lineage.json',static)

protected=[]
for rel in ['research/results/T021/run_freeze.json','research/results/T021/revision_v2/freeze.json']:
    p=ROOT/rel;protected.append({'path':rel,'sha256':file_sha(p),'bytes':p.stat().st_size})
for phase in ['formal','revision_v2/formal']:
    for m in ['sd','sdp','docmemo','doclens']:
        for f in ['results.jsonl','scores.jsonl']:
            p=ROOT/'research/results/T021'/phase/m/f
            protected.append({'path':str(p.relative_to(ROOT)),'sha256':file_sha(p),'bytes':p.stat().st_size})
dump('baseline_snapshot.json',protected)

history={
 'root_commit':git('show','--no-patch','--format=%H%n%aI%n%s',ROOT_COMMIT).decode().splitlines(),
 'legacy_core_history':git('log','--format=%H %aI %s','--',*SOURCE_FILES).decode().splitlines(),
 'relevant_remotes':{'local_origin':git('remote','get-url','origin').decode().strip(),
                      'official_origin':git('remote','get-url','origin',root=ART/'SimpleDoc').decode().strip()},
 'official_head':git('rev-parse','HEAD',root=ART/'SimpleDoc').decode().strip(),
 'official_tracked_scope_dirty':git('status','--porcelain','--','agent','modules','pipeline','utils','prompts','preprocess',root=ART/'SimpleDoc').decode(),
 'root_readme':git('show',ROOT_COMMIT+':README.md').decode(),
 'local_history_limitation':'Research repository starts with an already-populated legacy tree; no parent commits record its import or ultimate ag2ai base commit.',
 'public_content_match_implication':'Identical public predecessor bytes establish content correspondence, not Git ancestry or exact import mechanism.'}
dump('git_history.json',history)
summary={'schema':'T022_provenance_audit_v1','model_calls':0,'judge_calls':0,'gpu_calls':0,
 'freeze_sha256':verification['freeze_sha256'],
 'source_hash_match':all(v.get('inventory_match',True) for v in verification['sources'].values()),
 'static_hash_match':all(v.get('inventory_match',True) for v in verification['static_assets'].values()),
 'adapter_hash_match':all(v['matches_freeze'] for v in verification['adapter_source']),
 'trace_hash_match':all(v['trace_hashes_all_match'] for v in trace_checks.values()),
 'public_predecessor_commit':user_commit['sha'],
 'core_files_root_match_public':sum(v['root_equals_public_git_blob'] for v in comparisons),
 'core_files_compared':len(comparisons),
 'frozen_55_root_match_public':sum(v['root_equals_public_git_blob'] for v in all_frozen_public),
 'upstream_official_base_commit_known':False,
 'caution':'Do not identify SDP with an official SimpleDoc+ implementation, the separate plus entry, or the public predecessor max_iter=4 protocol.'}
if (OUT/'pdf_resource_audit.json').is_file():
    pdf=json.loads((OUT/'pdf_resource_audit.json').read_text())
    summary['pdf_resource_audit_sha256']=file_sha(OUT/'pdf_resource_audit.json')
    summary['pdf_resource_anomalies']=['mi_phone.pdf hash/size mismatch vs cached original tree','dr-vorappt source cached hash/size contradiction']
    summary['pdf_anomaly_diagnostic72_ids']=pdf['affected_diagnostic72_ids']
dump('summary.json',summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))
