"""Two-stage preregistration for the existing-candidate-source comparison."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'research/results/T024'
ART = Path('/home/yzx/doct/artifacts')
OFFICIAL = ART/'SimpleDoc'
SUMMARY = ART/'mmlb/qwen35_9b/summaries'
CACHE = ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json'

def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()

def rows(path):
    return [json.loads(v) for v in Path(path).read_text().splitlines() if v.strip()]

def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def initialize():
    if (OUT/'input.jsonl').exists():raise RuntimeError('Input is immutable')
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'research/results/T023/cohort.jsonl'
    cases=rows(source)
    assert len(cases)==len({c['input']['doc_id'] for c in cases})==80
    (OUT/'input.jsonl').write_bytes(source.read_bytes())
    resources={str(CACHE):sha(CACHE),str(source):sha(source)}
    for c in cases:
        doc=c['input']['doc_id']
        for path in [SUMMARY/(doc+'.json'),ROOT/'data/MMLongBench/documents'/doc,
                     ROOT/'data/MMLongBench/embeddings'/doc.replace('.pdf','.pt')]:
            resources[str(path)]=sha(path)
        text=ROOT/'data/MMLongBench/text_doc'/doc.replace('.pdf','.txt')
        if text.exists():resources[str(text)]=sha(text)
    model_stats={}
    for directory in [ART/'models/colqwen2.5-v0.2',ART/'models/colqwen2.5-base']:
        for path in sorted(directory.rglob('*')):
            if not path.is_file():continue
            if path.suffix in ['.safetensors','.bin','.pt']:
                st=path.stat();model_stats[str(path)]={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
            else:resources[str(path)]=sha(path)
    for relative in ['research/results/T021/run_freeze.json','research/results/T021/server.json',
                     'research/results/T021/judge_probes.json','research/results/T023/prefix_check.json']:
        path=ROOT/relative;resources[str(path)]=sha(path)
    save(OUT/'retrieval_resources.json',resources)
    save(OUT/'retrieval_model_stat_inventory.json',model_stats)
    old=json.loads((ROOT/'research/results/T023/baseline_snapshot.json').read_text())
    for item in old:assert sha(ROOT/item['path'])==item['sha256']
    # Preserve all prior T023 task artifacts, not just its aggregate score.
    for path in sorted((ROOT/'research/results/T023').rglob('*')):
        if path.is_file() and not path.name.endswith('.lock'):
            old.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path),'bytes':path.stat().st_size})
    save(OUT/'baseline_snapshot.json',old)
    save(OUT/'registration.json',{
        'created_utc':datetime.now(timezone.utc).isoformat(),'task':'T024',
        'estimand':'cached minus fresh official-online candidate-source effect in one fixed local-summary legacy selection-to-QA pipeline',
        'cohort_source':str(source),'cohort_sha256':sha(source),'cases':80,'documents':80,
        'strata':dict(Counter(c['group'] for c in cases)),
        'selection':'exact membership/order of metadata-frozen T023 cohort, no new score/candidate-based selection',
        'summary_dir':str(SUMMARY),'paired_seed_base':20261022,'bootstrap_seed':20261024,
        'candidate_source':'historical cached GPU/bfloat16 vs fresh official reply + fixed T021 CPU/float32 query encoder and scores',
        'online_preparation':'invoke original official online code, capture before LLM, append per-case rank/scores/timing, freeze result before any downstream generation',
        'freeze_stages':['input/code/resources before online retrieval','both candidate lists + full generation/grading sources before downstream LLM'],
        'fresh_both_arms':True,'same_candidate_cases_are_retained':True,
        'budget':{'case_pairs':80,'maximum_generation_requests':960,'maximum_new_judge_requests':160,
                  'single_gpu_seconds':10800,'maximum_online_cpu_seconds':7200},
        'smoke':'first2 frozen cases plus first differing-candidate-set case if not already included, maximum3 pairs; selected before generation/judgments',
        'analysis':'all80 paired accuracy, failures zero and unresolved unknown; exact two-sided McNemar, document bootstrap20000 seed20261024; same/diff candidate subsets descriptive',
        'mechanism_review':'first6 answerable correctness-discordant cases in frozen order; original PDFs/summaries/navigation/QA, no manual score changes',
        'source_cost':'measure CPU candidate preparation/encoder startup/query/scoring and cached lookup separately from LLM input/output/images/time; not equal realized cost',
        'stop':'no outcome-driven tuning/expansion/new methods; fixed baseline artifacts remain unchanged'})
    print('registered80',sha(OUT/'input.jsonl'))

def retrieval_freeze():
    if (OUT/'retrieval_freeze.json').exists():raise RuntimeError('Retrieval freeze exists')
    sources=[ROOT/'src/t024/provenance.py',ROOT/'src/t024/prepare.py',ROOT/'src/t021/baselines.py',
             ROOT/'src/t021/response.py',ROOT/'research/protocols/T024_candidate_source.md']
    for directory in ['agent','modules','pipeline','utils']:
        sources+=list((OFFICIAL/directory).rglob('*.py'))
    sources += [ROOT/'preprocess/generate_query_top_pages.py',ART/'gen_top30.sh']
    resources=json.loads((OUT/'retrieval_resources.json').read_text())
    for path in [OUT/'registration.json',OUT/'retrieval_model_stat_inventory.json',ROOT/'research/results/T021/run_freeze.json']:
        resources[str(path)]=sha(path)
    save(OUT/'retrieval_freeze.json',{'version':'T024_retrieval_freeze_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'cohort_path':str(OUT/'input.jsonl'),'cohort_sha256':sha(OUT/'input.jsonl'),
        'sources':{str(p):sha(p) for p in sorted(set(sources))},'resources':resources,
        'model_stat_inventory_path':str(OUT/'retrieval_model_stat_inventory.json'),
        'maximum_online_cpu_seconds':7200,'note':'Large weights bound by size/mtime stat inventory, not newly byte-hashed; 80 actual page embeddings are content-hashed.'})
    print('retrieval_frozen',sha(OUT/'retrieval_freeze.json'))

def plan():
    if (OUT/'plan.json').exists():raise RuntimeError('Plan exists')
    cases=rows(OUT/'input.jsonl')
    online=json.loads((OUT/'online_cache.json').read_text())['entries']
    cached=json.loads(CACHE.read_text())['entries']
    for c in cases:
        key=hashlib.sha1((c['input']['doc_id']+'\n'+c['input']['question']).encode()).hexdigest()
        c['candidate_pages_by_arm']={'cached':cached[key]['top_pages'][:30],'online':online[key]['top_pages'][:30]}
        del c['candidate_pages']
    content=''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases)
    (OUT/'cohort.jsonl').write_text(content)
    different=[c['sample_id'] for c in cases if set(c['candidate_pages_by_arm']['cached'])!=set(c['candidate_pages_by_arm']['online'])]
    smoke=[c['sample_id'] for c in cases[:2]]
    if different and different[0] not in smoke:smoke.append(different[0])
    sources=list((ROOT/'src/t024').glob('*.py'))
    sources += [ROOT/p for p in ['src/t021/baselines.py','src/t021/judge.py','src/t021/prepare.py','src/t021/response.py',
                                 'src/t021_revision/response.py','src/t023/grade.py','src/t018/runtime.py',
                                 'evaluation/evaluate_responses.py','prompts/page_retrieval_prompt.txt','prompts/doc_qa_prompt.txt',
                                 'research/protocols/T024_candidate_source.md']]
    for directory in ['agent','modules','pipeline','utils']:sources+=list((ROOT/directory).rglob('*.py'))
    resources=json.loads((OUT/'retrieval_resources.json').read_text())
    for path in [OUT/'online_cache.json',OUT/'candidate_provenance.jsonl',OUT/'retrieval_freeze.json',OUT/'registration.json',
                 OUT/'retrieval_model_stat_inventory.json',ROOT/'research/results/T023/grade_probes.json']:
        if path.exists():resources[str(path)]=sha(path)
    configuration={'endpoint':'http://127.0.0.1:8049/v1','model':'docmemo-model','summary_dir':str(SUMMARY),
        'candidate_cache_paths_by_arm':{'cached':str(CACHE),'online':str(OUT/'online_cache.json')},
        'seed_base':20261022,'max_iter':2,'max_rounds':2,'max_tokens':16384,'max_call_retries':3,'max_pages':9,
        'max_page_retrieval':30,'dpi':150,'native_thinking':False,'retrieval_temperature':0.6,'qa_temperature':0.1,
        'judge':{'model':'gpt-6-luna','max_tokens':512,'temperature':0,'add_notanswerable':True},
        'evaluator_sha256':sha(ROOT/'evaluation/evaluate_responses.py'),
        'limits':{'case_pairs':80,'physical_generation_requests':960,'new_judge_requests':160,'single_gpu_seconds':10800}}
    save(OUT/'plan.json',{'version':'T024_candidate_source_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'estimand':'cached minus fresh official-online candidates, same local summaries and legacy downstream code/budgets',
        'cases':cases,'cohort_sha256':sha(OUT/'cohort.jsonl'),'config':configuration,
        'candidate_provenance_path':str(OUT/'candidate_provenance.jsonl'),
        'selection':json.loads((OUT/'registration.json').read_text()),
        'smoke_ids':smoke,'different_candidate_set_ids':different,
        'analysis':{'primary':'all80 paired cached-online accuracy incl failures; exactMcNemar/docbootstrap20000 seed20261024',
                    'mechanism_review':'first6 answerable correctness-discordant cases in frozen order',
                    'no_expansion':True,'no_new_methods':True,'no_frozen_baseline_rerun':True}})
    save(OUT/'freeze.json',{'version':'T024_generation_freeze_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'plan_sha256':sha(OUT/'plan.json'),'cohort_sha256':sha(OUT/'cohort.jsonl'),
        'sources':{str(p):sha(p) for p in sorted(set(sources))},'resources':resources,
        'baseline_snapshot_sha256':sha(OUT/'baseline_snapshot.json'),
        'retrieval_freeze_sha256':sha(OUT/'retrieval_freeze.json')})
    print(json.dumps({'pairs':80,'different_candidate_sets':len(different),'smoke_ids':smoke,'plan_sha256':sha(OUT/'plan.json')}))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['initialize','retrieval-freeze','plan']);a=p.parse_args()
    {'initialize':initialize,'retrieval-freeze':retrieval_freeze,'plan':plan}[a.command]()
