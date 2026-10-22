"""Freeze a metadata-only, one-case-per-document summary-source pilot."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T023'
ART = Path('/home/yzx/doct/artifacts')
SUMMARY_DIRS = {'local': ART/'mmlb/qwen35_9b/summaries',
                'official': ART/'SimpleDoc/outputs/qwen35_9b/summaries'}
CACHE = ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json'
EXCLUDED = ['mi_phone.pdf', 'dr-vorapptchapter1emissionsources-121120210508-phpapp02_95.pdf']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rows(path):
    return [json.loads(v) for v in Path(path).read_text().splitlines() if v.strip()]

def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')

def prepare():
    if (OUT/'plan.json').exists():
        raise RuntimeError('Existing plan is immutable; inspect before replacing')
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = rows(ROOT/'research/results/T021/cohort.jsonl')
    eligible = [r for r in cohort if r['input']['doc_id'] not in EXCLUDED]
    # Scores/traces are deliberately not read until AFTER selection completes.
    priority = lambda r: hashlib.sha256(('T023-summary-source-20261022|'+r['sample_id']).encode()).hexdigest()
    selected, docs = [], set()
    for group, count in [('multi',25),('NA',20),('single',35)]:
        pool = sorted((r for r in eligible if r['group']==group),key=priority)
        taken = 0
        for row in pool:
            doc = row['input']['doc_id']
            if doc in docs:
                continue
            selected.append(dict(row)); docs.add(doc); taken += 1
            if taken==count:
                break
        if taken != count:
            raise RuntimeError(f'Insufficient distinct documents for {group}')
    selected.sort(key=priority)
    assert len(selected)==len(docs)==80
    cache = json.loads(CACHE.read_text())
    candidates = {(r['doc_id'],r['question']):r['top_pages'] for r in cache['entries'].values()}
    fixed_scores = {m:{r['sample_id']:r['score'] for r in rows(ROOT/f'research/results/T021/revision_v2/formal/{m}/scores.jsonl')}
                    for m in ['sd','sdp','docmemo']}
    resources = {str(CACHE):sha(CACHE)}
    for relative in ['research/results/T021/judge_probes.json', 'research/results/T021/server.json',
                     'research/results/T021/cohort.jsonl']:
        path = ROOT/relative
        resources[str(path)] = sha(path)
    for row in selected:
        row['candidate_pages'] = candidates[(row['input']['doc_id'],row['input']['question'])][:30]
        row['baseline_scores'] = {m:v[row['sample_id']] for m,v in fixed_scores.items()}
        row['split'] = 'pilot'
        doc = row['input']['doc_id']
        for arm, directory in SUMMARY_DIRS.items():
            path = directory/(doc+'.json')
            resources[str(path)] = sha(path)
            summaries = json.loads(path.read_text())['pages']
            assert all(str(p) in summaries for p in row['candidate_pages'])
        path = ROOT/'data/MMLongBench/documents'/doc
        resources[str(path)] = sha(path)
        text_path = ROOT/'data/MMLongBench/text_doc'/doc.replace('.pdf','.txt')
        if text_path.exists():
            resources[str(text_path)] = sha(text_path)
    content = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected)
    (OUT/'cohort.jsonl').write_text(content)
    save(OUT/'resource_manifest.json',resources)
    snapshot = json.loads((ROOT/'research/results/T022/provenance/baseline_snapshot.json').read_text())
    for item in snapshot:
        assert sha(ROOT/item['path']) == item['sha256'], item['path']
    save(OUT/'baseline_snapshot.json', snapshot)
    plan = {'version':'T023_summary_source_v1','created_utc':datetime.now(timezone.utc).isoformat(),
            'estimand':'local minus official existing page-summary resource effect, conditional on one fixed legacy navigation-to-QA pipeline',
            'cases':selected, 'cohort_sha256':sha(OUT/'cohort.jsonl'),
            'selection':{'seed_label':'T023-summary-source-20261022','algorithm':'sha256 rank sample_id; greedy unique docs multi25 then NA20 then single35; final hash order; scores not read before selection',
                         'strata':dict(Counter(r['group'] for r in selected)),'documents':len(docs),'excluded_pdf_identity_anomalies':EXCLUDED,
                         'score_selection_used':False,'not_a_fresh_unseen_benchmark':True},
            'config':{'endpoint':'http://127.0.0.1:8048/v1','model':'docmemo-model','seed_base':20261022,
                      'candidate_cache_path':str(CACHE),'summary_dirs':{k:str(v) for k,v in SUMMARY_DIRS.items()},
                      'max_iter':2,'max_rounds':2,'max_tokens':16384,'max_call_retries':3,
                      'native_thinking':False,'max_pages':9,'max_page_retrieval':30,'dpi':150,
                      'retrieval_temperature':0.6,'qa_temperature':0.1,
                      'judge':{'model':'gpt-6-luna','max_tokens':512,'temperature':0,'add_notanswerable':True},
                      'evaluator_sha256':sha(ROOT/'evaluation/evaluate_responses.py'),
                      'limits':{'case_pairs':80,'physical_generation_requests':960,'new_judge_requests':160,'single_gpu_seconds':10800}},
            'analysis':{'primary':'paired accuracy local-official, all80 incl execution failures; exact two-sided McNemar; document bootstrap20000 seed20261022 95%CI',
                        'secondary':['single/multi/NA','selection/evidence overlap descriptions','execution/length failures','actual requests/tokens/images/time'],
                        'no_expansion':True,'no_prompt_or_algorithm_tuning':True,'no_frozen_baseline_rerun':True,
                        'smoke':'first2 metadata-frozen cases, botharms; continue only on execution/identity checks without using judge scores',
                        'mechanism_review':'first6 hash-ordered answerable discordant cases, if any; inspect original PDFs, frozen summaries, selection and raw QA; descriptive only, never replace judge',
                        'interpretation':'Positive paired small-pilot evidence supports a conditional resource-source effect, not a novel method, global mediation fraction, or summary density mechanism; inconclusive CI does not prove no effect.'}}
    save(OUT/'plan.json',plan)
    print(json.dumps({'pairs':80,'strata':plan['selection']['strata'],'documents':len(docs),'plan_sha256':sha(OUT/'plan.json')}))

def freeze():
    if (OUT/'freeze.json').exists():
        raise RuntimeError('Freeze exists')
    # All executable pilot modules and actual reused implementation are bound.
    sources = list((ROOT/'src/t023').glob('*.py'))
    sources += [ROOT/p for p in ['src/t021/baselines.py','src/t021/judge.py','src/t021/prepare.py','src/t021/response.py','src/t021_revision/response.py','src/t018/runtime.py','evaluation/evaluate_responses.py']]
    for directory in ['agent','modules','pipeline','utils']:
        sources += list((ROOT/directory).rglob('*.py'))
    sources += [ROOT/'prompts/page_retrieval_prompt.txt',ROOT/'prompts/doc_qa_prompt.txt',ROOT/'research/protocols/T023_summary_source.md']
    save(OUT/'freeze.json',{'version':'T023_summary_source_freeze_v1','created_utc':datetime.now(timezone.utc).isoformat(),
                          'plan_sha256':sha(OUT/'plan.json'),'cohort_sha256':sha(OUT/'cohort.jsonl'),
                          'sources':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(sources))},
                          'resources':json.loads((OUT/'resource_manifest.json').read_text()),
                          'baseline_snapshot_sha256':sha(OUT/'baseline_snapshot.json'),
                          'prefix_check_sha256':sha(OUT/'prefix_check.json')})
    print('frozen',sha(OUT/'freeze.json'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','freeze']);a=p.parse_args()
    prepare() if a.command=='prepare' else freeze()
