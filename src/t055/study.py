"""T055 explicit preparation, durable generation, train-only fitting and analysis."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import fcntl
import gzip
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from src.t053.common import ROOT, append, digest, encoded, rows, save, sha, wire

ART = Path('/home/yzx/doct/artifacts/T055')
OUT = ROOT / 'research/results/T055'
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
SEED = 20261108
SUBSETS = {'s0': (0,), 's1': (1,), 's2': (2,),
           'p01': (0, 1), 'p02': (0, 2), 'p12': (1, 2), 'triple': (0, 1, 2)}
PAIRS = ('p01', 'p02', 'p12')
PROMPT = '''Answer the question using the supplied document page images and extracted text.
Question: {question}
Physical PDF pages shown, in image order: {pages}
Extracted text (may be incomplete; also inspect the images):
{text}
This is a single reading call. Return exactly one terminal tag:
<answer>your concise answer</answer>
or, if the supplied evidence is insufficient,
<not_answerable>Not answerable</not_answerable>.
Do not request navigation or more pages. Do not output scratchpad or analysis tags.
Preserve the question's entity, year, scope and requested units.
'''


def check_manifest(plan):
    for path, value in plan['manifest'].items():
        if sha(path) != value:
            raise RuntimeError('Frozen source/resource changed: ' + path)


def prepare():
    if (OUT / 'selection.json').exists():
        raise RuntimeError('Preparation already exists; do not overwrite')
    ART.mkdir(parents=True, exist_ok=True)
    anchor = time.time()
    old_art = Path('/home/yzx/doct/artifacts/T053')
    public = {c['sample_id']: c for c in rows(old_art / 'public_cases.jsonl')}
    private = rows(old_art / 'cases.jsonl')
    rankings = {r['sample_id']: r for r in rows(ROOT / 'research/results/T053/retrieval.jsonl')}
    eligible = sorted((c for c in private if c['group'] == 'multi' and c['total_pages'] >= 3),
                      key=lambda c: digest([SEED, c['sample_id']]))
    chosen, seen = [], set()
    for c in eligible:
        if c['pdf_sha256'] in seen:
            continue
        seen.add(c['pdf_sha256']); chosen.append(c)
        if len(chosen) == 66:
            break
    if len(chosen) != 66:
        raise RuntimeError('Need 66 distinct eligible physical PDFs')
    pub, truth, selection, resources = [], [], [], {}
    for index, c in enumerate(chosen):
        split = 'smoke' if index < 2 else 'train' if index < 42 else 'heldout'
        p = dict(public[c['sample_id']], split=split, seed=SEED + c['dataset_index'])
        if set(p['input']) != {'doc_id', 'question'}:
            raise RuntimeError('Private fields in public case')
        t = dict(c, split=split, seed=p['seed'])
        pub.append(p); truth.append(t)
        r = rankings[c['sample_id']]
        candidate = r['fixed_ranked_pages'][:3]
        if len(candidate) != 3 or len(set(candidate)) != 3:
            raise RuntimeError('Three distinct candidate pages required')
        selection.append(dict(sample_id=c['sample_id'], split=split, pdf_sha256=c['pdf_sha256'],
                              candidates=candidate, query_cache_path=r['query_cache_path'],
                              intermediate_path=r['intermediate_path']))
        for path in (p['pdf_path'], p['text_path'], r['query_cache_path'], r['intermediate_path']):
            if Path(path).exists():
                resources[path] = sha(path)
    for name, values in [('public_cases.jsonl', pub), ('cases.jsonl', truth)]:
        (ART / name).write_bytes(b''.join(encoded(v) + b'\n' for v in values))
    save(OUT / 'selection.json', dict(anchor_unix=anchor, deadline_unix=anchor+6*3600,
         service_deadline_unix=anchor+4*3600, seed=SEED, n=66, split_counts=dict(Counter(c['split'] for c in pub)),
         rule='one multi-stratum question per PDF by fixed public-identity hash; never outcome based',
         cases=selection, resources=resources, historical_development_exposure=True))
    print(json.dumps(dict(prepared=66, split_counts=dict(Counter(c['split'] for c in pub)))), flush=True)


def features():
    import numpy as np
    import torch
    torch.set_num_threads(4)
    s = json.loads((OUT / 'selection.json').read_text())
    inv = json.loads((ROOT / 'research/results/T053/retrieval_inventory.json').read_text())
    docs = inv['documents_detail']
    public = {c['sample_id']: c for c in rows(ART / 'public_cases.jsonl')}
    if (OUT / 'features.jsonl').exists():
        raise RuntimeError('Do not overwrite feature snapshot')
    sources = dict(s['resources'])
    for c in s['cases']:
        p = public[c['sample_id']]
        spec = docs[p['input']['doc_id']]
        path = spec['embedding_path']
        if sha(path) != spec['embedding_sha256']:
            raise RuntimeError('Frozen page embeddings changed')
        sources[path] = spec['embedding_sha256']
        all_pages = torch.load(path, map_location='cpu', weights_only=True)
        query = torch.load(c['query_cache_path'], map_location='cpu', weights_only=True)
        if isinstance(query, dict):
            query = query['embedding']
        query = query.squeeze(0).float()
        query = query[query.norm(dim=-1) > 0]
        token = [(query @ all_pages[page-1].float().T).max(dim=-1).values.numpy()
                 for page in c['candidates']]
        matrix = torch.load(c['intermediate_path'], map_location='cpu', weights_only=True)['similarity_matrix']
        singles = []
        for page, t in zip(c['candidates'], token):
            singles.append([float(t.mean()), float(t.std()), float(t.min()),
                            float(np.median(t)), float(np.quantile(t, .9)), page/p['total_pages']])
        pair = {}
        coverage = {}
        for arm in PAIRS:
            i, j = SUBSETS[arm]
            a, b = token[i], token[j]
            union = np.maximum(a, b)
            base = np.minimum(singles[i], singles[j]).tolist() + np.maximum(singles[i], singles[j]).tolist()
            pi, pj = [page-1 for page in (c['candidates'][i], c['candidates'][j])]
            ownership = float((a > b).mean())
            pair[arm] = base + [float(union.mean()), float(union.mean()-max(a.mean(), b.mean())),
                                float(np.abs(a-b).mean()), min(ownership, 1-ownership),
                                float((matrix[pi, pj]+matrix[pj, pi])/2)]
            coverage[arm] = float(union.sum())
        row = dict(sample_id=c['sample_id'], split=c['split'], pdf_sha256=c['pdf_sha256'],
                   candidates=c['candidates'], singles=singles, pairs=pair, coverage=coverage)
        if not np.isfinite(np.array(singles)).all() or not all(np.isfinite(v).all() for v in map(np.array, pair.values())):
            raise RuntimeError('Nonfinite features')
        append(OUT / 'features.jsonl', row)
        print(json.dumps(dict(features=c['sample_id'], split=c['split'])), flush=True)
        del all_pages, matrix
    save(OUT / 'feature_sources.json', sources)


def freeze():
    if (OUT / 'plan.json').exists():
        raise RuntimeError('Frozen plan already exists')
    s = json.loads((OUT / 'selection.json').read_text())
    ready_path = ART / 'server_ready.json'
    ready = json.loads(ready_path.read_text())
    features_rows = rows(OUT / 'features.jsonl')
    if len(features_rows) != 66:
        raise RuntimeError('Incomplete feature preparation')
    paths = [Path(__file__), ROOT/'scripts/t055_study.py', ROOT/'src/t055/test_study.py',
             ROOT/'research/protocols/T055_joint_evidence_pilot.md',
             ROOT/'src/t029/bridge.py', ROOT/'src/t021_revision/response.py', ROOT/'src/t053/common.py',
             ROOT/'src/t053/runtime.py', ROOT/'src/t053/judge.py',
             ROOT/'evaluation/evaluate_responses.py', ROOT/'prompts/doc_qa_prompt.txt',
             OUT/'selection.json', OUT/'features.jsonl', OUT/'feature_sources.json',
             ART/'public_cases.jsonl']
    manifest = {str(p): sha(p) for p in paths}
    manifest.update(json.loads((OUT/'feature_sources.json').read_text()))
    plan = dict(experiment='T055', created_unix=time.time(), deadline_unix=s['deadline_unix'],
                service_deadline_unix=s['service_deadline_unix'], arms=list(SUBSETS),
                public_cases_path=str(ART/'public_cases.jsonl'), cases_path=str(ART/'cases.jsonl'),
                private_manifest={str(ART/'cases.jsonl'):sha(ART/'cases.jsonl')}, manifest=manifest,
                service_identity=dict(pid=ready['pid'], proc_start_ticks=ready['proc_start_ticks'],
                                      service_ready_sha256=sha(ready_path)),
                endpoint='http://127.0.0.1:8055/v1/chat/completions', max_generation_requests=500,
                max_judge_requests=1000, limits=dict(judge_http=1000),
                generation=dict(model='docmemo-model', max_tokens=4096, temperature=.1, top_p=.001,
                                repetition_penalty=1.05, chat_template_kwargs=dict(enable_thinking=False),
                                stream=False, n=1),
                ridge_lambda=1., bootstrap_seed=SEED, historical_exposure=True,
                comparison='development multi-page 2-of-3 selection; not full benchmark or SOTA')
    check_manifest(plan)
    save(OUT/'plan.json', plan)
    print(json.dumps(dict(plan_sha256=sha(OUT/'plan.json'), deadline_unix=plan['deadline_unix'])), flush=True)


def make_payload(case, feature, arm, plan):
    from src.t029.bridge import build_qa
    if set(case['input']) != {'doc_id', 'question'}:
        raise RuntimeError('Only public inputs allowed')
    pages = sorted(feature['candidates'][i] for i in SUBSETS[arm])
    qa = build_qa(case['input'], pages, '', 'c0n0o0q0', {})
    text = '\n\n'.join(f'Physical page {p}:\n{t}' for p,t in zip(pages,qa['texts']) if t.strip())
    qa['content'][0]['text'] = PROMPT.format(question=case['input']['question'], pages=pages, text=text)
    payload = dict(plan['generation'], seed=case['seed'], messages=[dict(role='user', content=qa['content'])])
    return payload, dict(pages=pages, image_sha256=qa['image_sha256'], pixel_signatures=qa['pixel_signatures'])


def materialize(case, arm, ph, payload_sha, info, end):
    from src.t021_revision.response import extract_final
    spec = end['response']
    if sha(spec['path']) != spec['sha256']:
        raise RuntimeError('Response wire changed')
    with gzip.open(spec['path'], 'rt') as f:
        response = json.load(f)
    if end['status_code'] != 200 or len(response.get('choices', [])) != 1:
        raise RuntimeError('Known HTTP/schema failure; stop before further generation')
    choice = response['choices'][0]
    raw = choice['message'].get('content') or ''
    final = extract_final(raw, finish_reason=choice.get('finish_reason'))
    success = final.get('status') == 'success'
    return dict(sample_id=case['sample_id'], input=case['input'], arm=arm, split=case['split'],
                pdf_sha256=case['pdf_sha256'], seed=case['seed'], plan_sha256=ph,
                execution_status='success' if success else 'failed', outcome_known=True,
                predicted_answer=final.get('answer','') if success else '', raw_final_response=raw,
                final_extraction=final, final_finish_reason=choice.get('finish_reason'),
                pages_for_qa=info['pages'], image_sha256=info['image_sha256'],
                image_exposures=len(info['pages']), payload_sha256=payload_sha,
                request_id=end['request_id'], response=spec, status_code=end['status_code'],
                usage=response.get('usage'), unknown_usage=not isinstance(response.get('usage'),dict),
                model_http_seconds=end['seconds'], unix=time.time())


async def generate(split):
    import httpx
    from src.t053.runtime import listener_owned, process_start_ticks
    plan = json.loads((OUT/'plan.json').read_text()); ph=sha(OUT/'plan.json')
    check_manifest(plan)
    identity=plan['service_identity']
    if process_start_ticks(identity['pid']) != identity['proc_start_ticks'] or not listener_owned(identity['pid'],8055):
        raise RuntimeError('Frozen owned service is not live')
    cases=[c for c in rows(plan['public_cases_path']) if c['split']==split]
    feature={r['sample_id']:r for r in rows(OUT/'features.jsonl')}
    events=rows(OUT/'generation_requests.jsonl')
    starts={e['request_id']:e for e in events if e['event']=='start'}
    ends={e['request_id']:e for e in events if e['event']=='end'}
    if set(starts)!=set(ends) or any(e['outcome']!='received' for e in ends.values()):
        raise RuntimeError('Unsettled/failed physical generation; inspect, no automatic resend')
    if len(starts)*2!=len(events):
        raise RuntimeError('Duplicate physical event')
    done={(r['sample_id'],arm):r for arm in SUBSETS for r in rows(OUT/'arms'/arm/'results.jsonl')}
    save(OUT/'workflow_started.json',dict(plan_sha256=ph,unix=time.time(),service_identity=identity,split=split))
    sem=asyncio.Semaphore(2); render=asyncio.Lock(); journal=asyncio.Lock()
    count=len(starts); stopping=asyncio.Event()
    async with httpx.AsyncClient(trust_env=False,timeout=httpx.Timeout(900,connect=20)) as client:
        async def one(case):
            nonlocal count
            async with sem:
                # Public deterministic shuffle reduces subset/order confounding.
                order=sorted(SUBSETS,key=lambda a:digest([SEED,case['sample_id'],a]))
                for arm in order:
                    if stopping.is_set(): return
                    key=(case['sample_id'],arm)
                    if key in done:
                        if done[key]['plan_sha256']!=ph: raise RuntimeError('Foreign result')
                        continue
                    async with render:
                        payload,info=await asyncio.to_thread(make_payload,case,feature[case['sample_id']],arm,plan)
                    fp=digest(payload)
                    matches=[e for rid,e in ends.items() if starts[rid]['sample_id']==case['sample_id'] and starts[rid]['payload_sha256']==fp]
                    if matches:
                        if len(matches)!=1:raise RuntimeError('Ambiguous exact-payload replay')
                        end=matches[0]
                    else:
                        if time.time()>=plan['deadline_unix']:raise RuntimeError('Study deadline reached')
                        rid=uuid.uuid4().hex; loc=ART/'wire'/case['sample_id']/arm/rid
                        request=await asyncio.to_thread(wire,loc.with_suffix('.request.json.gz'),payload)
                        async with journal:
                            if count>=plan['max_generation_requests']:raise RuntimeError('Generation budget exhausted')
                            count+=1
                            start=dict(event='start',request_id=rid,plan_sha256=ph,
                                   sample_id=case['sample_id'],arm=arm,payload_sha256=fp,request=request,
                                   pages=info['pages'],image_sha256=info['image_sha256'],unix=time.time())
                            append(OUT/'generation_requests.jsonl',start)
                            starts[rid]=start
                        begun=time.monotonic()
                        try:
                            response=await client.post(plan['endpoint'],json=payload)
                            try:
                                body=response.json()
                            except ValueError:
                                body={'received_non_json_body':response.text}
                            spec=await asyncio.to_thread(wire,loc.with_suffix('.response.json.gz'),body)
                            end=dict(event='end',request_id=rid,sample_id=case['sample_id'],arm=arm,
                                     plan_sha256=ph,payload_sha256=fp,outcome='received',status_code=response.status_code,
                                     response=spec,seconds=time.monotonic()-begun,usage=body.get('usage'),unix=time.time())
                            append(OUT/'generation_requests.jsonl',end); ends[rid]=end
                        except BaseException as exc:
                            stopping.set()
                            append(OUT/'generation_requests.jsonl',dict(event='end',request_id=rid,plan_sha256=ph,
                                   outcome='unknown',error_type=type(exc).__name__,unix=time.time(),unknown_usage=True))
                            raise
                    try:
                        result=materialize(case,arm,ph,fp,info,end)
                    except BaseException:
                        stopping.set()
                        raise
                    append(OUT/'arms'/arm/'results.jsonl',result);done[key]=result
                    print(json.dumps(dict(generated=case['sample_id'],arm=arm,split=split,
                                          execution_status=result['execution_status'],physical=count)),flush=True)
        results=await asyncio.gather(*(one(c) for c in cases),return_exceptions=True)
        errors=[r for r in results if isinstance(r,BaseException)]
        if errors:raise RuntimeError('Generation stopped: '+repr(errors[0]))
    if any((c['sample_id'],a) not in done for c in cases for a in SUBSETS):
        raise RuntimeError('Incomplete requested split')
    if split=='smoke':
        valid=sum(done[c['sample_id'],a]['execution_status']=='success' for c in cases for a in SUBSETS)
        save(OUT/'smoke_gate.json',dict(plan_sha256=ph,valid_terminal=valid,n=14,passed=valid>=12))
        if valid<12:raise RuntimeError('Technical smoke gate failed; no prompt v2')


def fit_model(x,y):
    import numpy as np
    x=np.asarray(x,float);y=np.asarray(y,float)
    mean=x.mean(0);std=x.std(0);std[std<1e-8]=1
    z=np.column_stack([np.ones(len(x)),(x-mean)/std]);reg=np.eye(z.shape[1]);reg[0,0]=0
    coef=np.linalg.solve(z.T@z+reg,z.T@y)
    return dict(mean=mean.tolist(),std=std.tolist(),coef=coef.tolist(),n=len(x),lambda_=1.)


def predict(model,x,clip=(0,1)):
    import numpy as np
    z=np.r_[1.,(np.asarray(x)-model['mean'])/model['std']]
    return float(np.clip(z@model['coef'],*clip))


def selectors(feature, models):
    single=[predict(models['single'],x) for x in feature['singles']]
    scores={name:{} for name in ('R','C','I','U','J')}
    for arm in PAIRS:
        i,j=SUBSETS[arm]
        scores['R'][arm]=float(arm=='p01')
        scores['C'][arm]=feature['coverage'][arm]
        scores['I'][arm]=single[i]+single[j]
        scores['U'][arm]=predict(models['utility'],feature['pairs'][arm])
        scores['J'][arm]=max(single[i],single[j])+predict(models['gain'],feature['pairs'][arm],(-1,1))
    chosen={name:max(PAIRS,key=lambda a:scores[name][a]) for name in scores}
    return chosen,scores


def learn():
    if (OUT/'predictions.jsonl').exists():raise RuntimeError('Selections already sealed')
    features=rows(OUT/'features.jsonl');labels=rows(OUT/'judgments.jsonl')
    train={r['sample_id']:r for r in features if r['split']=='train'}
    # Never create a test-label mapping or open heldout outputs while fitting.
    y={(r['sample_id'],r['arm']):r['score'] for r in labels if r['split']=='train'}
    if len(train)!=40 or len(y)!=280:raise RuntimeError('All train trajectories must be graded')
    xs=[];ys=[];xp=[];yp=[];yg=[]
    for sid,f in train.items():
        for i in range(3):xs.append(f['singles'][i]);ys.append(y[sid,'s'+str(i)])
        for arm in PAIRS:
            i,j=SUBSETS[arm];xp.append(f['pairs'][arm]);yp.append(y[sid,arm])
            yg.append(y[sid,arm]-max(y[sid,'s'+str(i)],y[sid,'s'+str(j)]))
    models=dict(single=fit_model(xs,ys),utility=fit_model(xp,yp),gain=fit_model(xp,yg))
    save(OUT/'models.json',models)
    for f in features:
        if f['split']!='heldout':continue
        chosen,scores=selectors(f,models)
        append(OUT/'predictions.jsonl',dict(sample_id=f['sample_id'],pdf_sha256=f['pdf_sha256'],
               selected=chosen,selection_scores=scores,selected_pages={k:sorted(f['candidates'][i] for i in SUBSETS[a]) for k,a in chosen.items()}))
    if any(r.get('split')=='heldout' for a in SUBSETS for r in rows(OUT/'arms'/a/'results.jsonl')):
        raise RuntimeError('Heldout generation occurred before prediction seal')
    save(OUT/'prediction_seal.json',dict(unix=time.time(),train_labels_sha256=sha(OUT/'judgments.jsonl'),
         predictions_sha256=sha(OUT/'predictions.jsonl'),models_sha256=sha(OUT/'models.json'),
         train_pdfs=40,heldout_pdfs=24,train_only_fit=True,heldout_generation_before_seal=0))


def analyze():
    import numpy as np
    plan=json.loads((OUT/'plan.json').read_text());ph=sha(OUT/'plan.json');check_manifest(plan)
    seal=json.loads((OUT/'prediction_seal.json').read_text())
    if sha(OUT/'predictions.jsonl')!=seal['predictions_sha256']:raise RuntimeError('Predictions changed')
    labels={(r['sample_id'],r['arm']):r for r in rows(OUT/'judgments.jsonl')}
    generated={(r['sample_id'],a):r for a in SUBSETS for r in rows(OUT/'arms'/a/'results.jsonl')}
    features=rows(OUT/'features.jsonl');predictions=rows(OUT/'predictions.jsonl')
    heldout=[f for f in features if f['split']=='heldout'];train=[f for f in features if f['split']=='train']
    if len(heldout)!=24 or len(predictions)!=24 or len(labels)!=64*7:
        raise RuntimeError('Incomplete train/heldout full denominator')
    pred={r['sample_id']:r for r in predictions};paired=[]
    for f in heldout:
        sid=f['sample_id'];p=pred[sid]
        paired.append(dict(sample_id=sid,pdf_sha256=f['pdf_sha256'],selected=p['selected'],
                           **{k:labels[sid,a]['score'] for k,a in p['selected'].items()}))
    save(OUT/'paired.json',paired)
    compare={};rng=np.random.default_rng(SEED)
    for control in ('R','C','I','U'):
        d=np.array([r['J']-r[control] for r in paired],float)
        boot=d[rng.integers(0,len(d),size=(20000,len(d)))].mean(1)*100
        compare['J-'+control]=dict(wins=int((d>0).sum()),losses=int((d<0).sum()),net=int(d.sum()),
                  delta_pp=float(d.mean()*100),pdf_bootstrap95_pp=np.quantile(boot,[.025,.975]).tolist())
    opportunities={}
    for split,ff in [('train',train),('heldout',heldout)]:
        strict=[];format_transition=[]
        for f in ff:
            sid=f['sample_id']
            for a in PAIRS:
                i,j=SUBSETS[a];keys=[(sid,a),(sid,'s'+str(i)),(sid,'s'+str(j))]
                if labels[keys[0]]['score']==1 and labels[keys[1]]['score']==labels[keys[2]]['score']==0:
                    (strict if all(generated[k]['execution_status']=='success' for k in keys) else format_transition).append(dict(sample_id=sid,arm=a))
        opportunities[split]=dict(strict_observed_joint_gains=strict,format_transition_gains=format_transition,
                                  source_audited=False,causal_synergy_certified=False)
    events=rows(OUT/'generation_requests.jsonl');judge=rows(OUT/'judge_requests.jsonl')
    starts=[e for e in events if e['event']=='start'];ends=[e for e in events if e['event']=='end']
    if len(starts)!=462 or len(ends)!=len(starts) or any(e['outcome']!='received' for e in ends):
        raise RuntimeError('Generation ledger incomplete')
    usage=Counter()
    for r in generated.values():
        for k,v in (r.get('usage') or {}).items():
            if type(v)==int:usage[k]+=v
    summary=dict(experiment='T055',plan_sha256=ph,n_heldout=24,train_pdfs=40,
                 correct={k:sum(r[k] for r in paired) for k in ('R','C','I','U','J')},
                 intervention_correct={split:{a:sum(labels[f['sample_id'],a]['score'] for f in ff)
                                              for a in SUBSETS}
                                       for split,ff in [('train',train),('heldout',heldout)]},
                 comparisons=compare,opportunities=opportunities,
                 failures=dict(Counter(r['split'] for r in generated.values() if r['execution_status']!='success')),
                 physical_generation_requests=len(starts),physical_judge_requests=sum(e['event']=='start' for e in judge),
                 generation_usage=dict(usage),unknown_generation_usage=sum(r['unknown_usage'] for r in generated.values()),
                 generation_image_exposures=sum(r['image_exposures'] for r in generated.values()),
                 source_audit_completed=False,independent_confirmation=False,sota_claim=False,
                 limitations=['historically exposed development dataset; multi-only stratum',
                              'small24-PDF heldout; one generation seed',
                              'single/pair correctness differences do not establish causal evidence synergy',
                              'all interventions paid offline; not a measured deployment speedup'])
    save(OUT/'summary.json',summary)
    lines=['# T055 — 跨页联合收益评分小试','', '- Status: DONE（开发小试完成；非独立确认/SOTA）',
           '- 固定原Qwen3.5-9B BF16、standing gpt-6-luna；40训练PDF/24留出PDF，另2接口PDF。',
           '- 统一terminal-only阅读器、4096输出上限；与历史T053分数不直接拼表。','',
           '## RESULTS','', '| selector | correct / 24 |','|---|---:|']
    lines += [f'| {k} | {v}/24 |' for k,v in summary['correct'].items()]
    lines += ['', 'R=MaxSim top2；C=普通query-token覆盖；I=独立页收益；U=同特征直接pair正确率；J=反事实联合增益。', '',
              '全部逐题见paired.json；配对区间、终答失败、真实物理成本、观察到的联合增益见summary.json。',
              '严格观察增益也未经源级/重复运行认证，不宣称因果互补修复。','', '## DEVIATIONS','',
              '无事后调参或改样。terminal-only提示、4096上限和多页题专门分层均在请求前登记。', '',
              '## ANOMALIES','', '详细执行状态与未知usage见summary.json；未知裁判不能补0。','',
              '## OWN ANALYSIS','',
              '本轮比较固定候选与两页预算下的选择器。监督和全部反事实轨迹成本完整单列，不能解释成线上免费oracle。',
              '样本小且历史曝光；必须超过同特征同监督U才支持联合增益目标的额外价值。','',
              '复算：`CUDA_VISIBLE_DEVICES= /home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t055_study.py analyze --execute`。', '',
              '## QUESTIONS','', '无。']
    (ROOT/'research/reports/T055_report.md').write_text('\n'.join(lines)+'\n')
    save(OUT/'workflow_complete.json',dict(plan_sha256=ph,unix=time.time(),summary_sha256=sha(OUT/'summary.json')))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def workflow():
    with (OUT/'.workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for split in ('smoke','train'):
                asyncio.run(generate(split))
            from src.t053.judge import grade_available
            grade_available('train',out=OUT,art=ART)
            learn()
            asyncio.run(generate('heldout'))
            ph=sha(OUT/'plan.json')
            save(OUT/'generation_complete.json',dict(plan_sha256=ph,unix=time.time()))
            grade_available('heldout',out=OUT,art=ART)
            analyze()
        except BaseException as exc:
            if (OUT/'plan.json').exists():
                save(OUT/'workflow_abort.json',dict(plan_sha256=sha(OUT/'plan.json'),unix=time.time(),
                     error_type=type(exc).__name__,error=str(exc)))
            raise
        finally:
            (ART/'STOP_SERVER').touch()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','features','serve','freeze','workflow','analyze'])
    p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args()
    if a.mode=='serve':
        from src.t053.runtime import ServiceConfig,serve
        selection=json.loads((OUT/'selection.json').read_text())
        serve(ServiceConfig(gpu=0,port=8055,memory=.47,deadline_unix=selection['service_deadline_unix']),art=ART,out=OUT)
    else:globals()[a.mode]()


if __name__=='__main__':main()
