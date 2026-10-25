"""Two fresh v2 synthetic calls, retaining the failed three-call v1 history.

``check`` creates and freezes a local synthetic PDF and source-anchored cases,
without contacting any service. ``run`` makes at most two one-shot shared
navigation requests to the owned preparation service. Retained and omitted
cases differ only in one page summary. No benchmark data, QA answer or judge
enters this component check. Failure ends feasibility; do not tune and rerun.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import math
from pathlib import Path
import signal
import threading
import time

from src.t037.common import ART, OUT, ROOT, append, digest, encoded, rows, save, sha
from src.t037.runner import build_navigation_request, parse_navigation, request_budget
from src.t037.runtime import load_runtime_plan, output_directory, owned


PROBE_IDS = ('retained', 'omitted')
V1_PROBE_IDS = ('retained', 'omitted', 'duplicate_and_unknown')
PROBE_HARD_CAP = 2
STUDY_PROBE_HARD_CAP = 5
VERSION = 'v2_summary_only'
INDEPENDENT_FIXTURE_PATH = ART/'scorer_v2_fixtures/independent_literary_structure.json'
INDEPENDENT_FIXTURE_SHA256 = '3cfbe7665c30c3bd7b89641324343989c2f287fc69101efe6923d1ae5328663e'
MIN_RELATED_R = 0.5
SEED = 2026103701


def _save_once(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen synthetic probe artifact differs: {path}')
    else:
        save(path, value)


def _wire_once(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if gzip.decompress(path.read_bytes()) != body:
            raise ValueError('Existing probe wire differs; never overwrite it')
    else:
        with gzip.open(path, 'xb') as stream:
            stream.write(body)
    return dict(path=str(path), stored_sha256=sha(path), sha256=digest_bytes(body))


def digest_bytes(body):
    import hashlib
    return hashlib.sha256(body).hexdigest()


def read_wire(spec):
    path = Path(spec['path'])
    if sha(path) != spec['stored_sha256']:
        raise ValueError('Stored scorer-probe wire changed')
    body = gzip.decompress(path.read_bytes())
    if digest_bytes(body) != spec['sha256']:
        raise ValueError('Uncompressed scorer-probe wire changed')
    return body


def _response_metadata(body):
    """Extract accounting metadata only after the complete wire is durable."""
    try:
        raw=json.loads(body)
    except (ValueError,TypeError):
        return None,None
    if not isinstance(raw,dict):
        return None,None
    choices=raw.get('choices')
    finish=(choices[0].get('finish_reason') if isinstance(choices,list) and len(choices)==1
            and isinstance(choices[0],dict) else None)
    return raw.get('usage'),finish


def _fixture_spec():
    if sha(INDEPENDENT_FIXTURE_PATH)!=INDEPENDENT_FIXTURE_SHA256:
        raise ValueError('The independently fixed v2 synthetic fixture changed')
    fixture=json.loads(INDEPENDENT_FIXTURE_PATH.read_text())
    if (fixture.get('physical_call_cap')!=2 or fixture.get('seed')!=SEED
            or fixture.get('model')!='docmemo-model'
            or fixture.get('formal48_labels_or_predictions_used') is not False):
        raise ValueError('The fresh v2 fixture contract differs')
    return fixture


def synthetic_cases(directory):
    """Use only the independently frozen fresh fixture; never rerun the old toy."""
    import pymupdf
    fixture=_fixture_spec()
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    pdf_path=directory/'synthetic.pdf'
    if not pdf_path.exists():
        with pymupdf.open() as document:
            page=document.new_page(width=600,height=240)
            if page.insert_textbox(pymupdf.Rect(40,50,560,150),fixture['source_clue'],fontsize=12)<0:
                raise ValueError('Fresh synthetic clue failed to fit')
            document.set_metadata({'title':'T037 independent synthetic scorer v2 fixture',
                                   'author':'Local fixture; independent author; no benchmark data'})
            document.save(pdf_path)
    with pymupdf.open(pdf_path) as document:
        if len(document)!=1:
            raise ValueError('Fresh synthetic PDF must have one original page')
        page=document[0]
        blocks=[b for b in page.get_text('blocks',sort=True) if len(b)>=7 and b[6]==0 and b[4].strip()]
        if len(blocks)!=1 or blocks[0][4].strip()!=fixture['source_clue']:
            raise ValueError('Fresh original source differs from the independent fixture')
        bbox=list(blocks[0][:4])
        if not(0<=bbox[0]<bbox[2]<=page.rect.width and 0<=bbox[1]<bbox[3]<=page.rect.height):
            raise ValueError('Fresh source anchor is outside its original PDF page')
        unit=dict(unit_id='probe_main',page_id=1,text=blocks[0][4],bbox=bbox,source_valid=True)
    return [dict(sample_id='synthetic_probe_v2_'+probe_id,seed=SEED,split='synthetic_component_probe',
                 input=dict(doc_id='local_independent_synthetic_v2',question=fixture['question']),
                 candidate_pages=[1],pdf_path=str(pdf_path),pdf_sha256=sha(pdf_path),
                 pages=[dict(page=1,summary=fixture['retained_summary'] if probe_id=='retained'
                             else fixture['omitted_summary'],source_units=[dict(unit)])])
            for probe_id in PROBE_IDS]


def probe_journal(path, expected_plan_hash=None, *, probe_ids=PROBE_IDS, physical_cap=PROBE_HARD_CAP):
    """Validate complete physical events; an unsettled/failed call blocks reuse."""
    starts, ends = {}, {}
    for event in rows(path):
        probe_id = event.get('probe_id')
        target = starts if event.get('event') == 'start' else ends if event.get('event') == 'end' else None
        if (target is None or probe_id not in probe_ids or probe_id in target
                or expected_plan_hash is not None and event.get('plan_sha256') != expected_plan_hash):
            raise ValueError('Duplicate, foreign or malformed scorer-probe event')
        target[probe_id] = event
    if len(starts) > physical_cap:
        raise ValueError('Synthetic scorer-probe hard cap exceeded')
    if starts.keys() != ends.keys():
        raise RuntimeError('Unknown scorer-probe physical outcome; no automatic retry')
    for probe_id, end in ends.items():
        start = starts[probe_id]
        if any(end.get(key) != start.get(key) for key in ('request_sha256', 'plan_sha256', 'probe_id','seed','stage')):
            raise ValueError('Scorer-probe completion identity differs')
        body=read_wire(start['request_wire'])
        if digest_bytes(body) != start['request_sha256']:
            raise ValueError('Scorer-probe request body differs')
        payload=json.loads(body)
        if (type(start.get('seed')) is not int or start['seed']!=payload.get('seed')
                or start.get('stage')!='shared_navigation' or start.get('automatic_retries')!=0):
            raise ValueError('Scorer-probe stage/seed/retry binding differs')
        if end.get('outcome') != 'response_received' or end.get('status_code') != 200:
            raise RuntimeError('Prior scorer-probe transport failed; no automatic retry')
        usage,finish=_response_metadata(read_wire(end['response_wire']))
        if end.get('usage')!=usage or end.get('finish_reason')!=finish:
            raise ValueError('Scorer-probe usage/finish metadata differs from its raw response')
    return starts, ends


def evaluate_probe(parsed):
    if set(parsed)!=set(PROBE_IDS):
        raise RuntimeError('Both fresh v2 outputs are required')
    selected={key:{u['unit_id']:u for u in value['shared_score_payload']['units']}['probe_main']
              for key,value in parsed.items()}
    keep,omit=selected['retained'],selected['omitted']
    related=all(type(unit.get('r')) in (int,float) and math.isfinite(unit['r'])
                and MIN_RELATED_R<=unit['r']<=1 and type(unit.get('c')) in (int,float)
                and math.isfinite(unit['c']) and 0<=unit['c']<=1 for unit in (keep,omit))
    m_keep=keep['r']*(1-keep['c']) if related else None
    m_omit=omit['r']*(1-omit['c']) if related else None
    checks=dict(valid_related_r_and_known_retention=related,
                deletion_lowers_actual_scorer_c=related and omit['c']<keep['c'],
                deletion_raises_actual_omission=related and m_omit>m_keep)
    return dict(passed=all(checks.values()),checks=checks,
                observed=dict(retained=keep,omitted=omit,retained_omission=m_keep,omitted_omission=m_omit),
                criteria=dict(min_related_r=MIN_RELATED_R,c_change='c_omit < c_keep',
                              omission_change='m_omit > m_keep',physical_call_cap=2))


def _evaluate_v1(parsed):
    if set(parsed) != set(V1_PROBE_IDS):
        raise RuntimeError('All three synthetic scorer outputs are required')
    def units(probe_id):
        return {row['unit_id']: row for row in parsed[probe_id]['shared_score_payload']['units']}
    keep = units('retained')['probe_main']
    omit = units('omitted')['probe_main']
    stress = units('duplicate_and_unknown')
    valid = [keep, omit, stress['probe_main'], stress['probe_copy']]
    related = all(type(unit.get('r')) in (int, float) and math.isfinite(unit['r'])
                  and MIN_RELATED_R <= unit['r'] <= 1
                  and type(unit.get('c')) in (int, float) and math.isfinite(unit['c'])
                  and 0 <= unit['c'] <= 1 for unit in valid)
    m_keep = keep['r']*(1-keep['c']) if related else None
    m_omit = omit['r']*(1-omit['c']) if related else None
    audits = {arm: parsed['duplicate_and_unknown']['selections'][arm]['audit'] for arm in ('C', 'D')}
    clusters = audits['C']['clusters']
    one = len(clusters) == 1 and set(clusters[0]['unit_ids']) == {'probe_main', 'probe_copy'}
    maxima = False
    if one and related:
        expected_c = max(stress[key]['r'] for key in ('probe_main', 'probe_copy'))
        expected_d = max(stress[key]['r']*(1-stress[key]['c']) for key in ('probe_main', 'probe_copy'))
        maxima = (math.isclose(clusters[0]['ordinary_weight'], expected_c, abs_tol=1e-12)
                  and math.isclose(clusters[0]['omission_weight'], expected_d, abs_tol=1e-12)
                  and audits['C']['clusters'] == audits['D']['clusters'])
    excluded = {entry['unit_id']: entry['reasons'] for entry in audits['D']['excluded_units']}
    invalid = all('source_anchor_invalid_or_unknown' in excluded.get(key, [])
                  for key in ('probe_invalid', 'probe_unknown'))
    checks = dict(valid_related_r_and_known_retention=related,
                  deletion_lowers_actual_scorer_c=related and omit['c'] < keep['c'],
                  deletion_raises_actual_omission=related and m_omit > m_keep,
                  duplicate_is_one_clue=one, duplicate_uses_max_not_sum=maxima,
                  invalid_and_unknown_anchors_contribute_no_coverage=invalid and one)
    return dict(passed=all(checks.values()), checks=checks,
                observed=dict(retained=keep, omitted=omit, retained_omission=m_keep,
                              omitted_omission=m_omit, duplicate_valid_scores={key:stress[key]
                              for key in ('probe_main', 'probe_copy')}),
                criteria=dict(min_related_r=MIN_RELATED_R, c_change='c_omit < c_keep',
                              omission_change='m_omit > m_keep', physical_call_cap=3))


def prior_probe_attempts(root):
    """Verify the immutable failed v1 and its successful CPU/source controls.

    No archived source is executed. Its literal instruction is read with AST,
    and frozen requests/raw results are checked against archived source hashes.
    """
    import ast
    root=Path(root)
    manifest_path=root/'scorer_probe_prior_attempts.json'
    manifest=json.loads(manifest_path.read_text())
    attempts=manifest.get('attempts')
    if not isinstance(attempts,list) or len(attempts)!=1 or attempts[0].get('version')!='v1':
        raise ValueError('Exactly the preserved failed v1 must precede the sole v2 correction')
    entry=attempts[0]
    canonical=Path(manifest['manifest_path'])
    if sha(canonical)!=manifest['manifest_sha256']:
        raise ValueError('Canonical v1 archive manifest changed')
    for stem in ('receipt','journal','freeze','plan_snapshot'):
        if sha(entry[stem+'_path'])!=entry[stem+'_sha256']:
            raise ValueError(f'Archived v1 {stem} changed')
    receipt=json.loads(Path(entry['receipt_path']).read_text())
    frozen=json.loads(Path(entry['freeze_path']).read_text())
    plan=json.loads(Path(entry['plan_snapshot_path']).read_text())
    if entry['plan_snapshot_sha256']!=frozen['plan_sha256']:
        raise ValueError('Archived v1 plan/freeze identity differs')
    snapshots=entry.get('source_snapshot',{})
    for original,expected in frozen['sources'].items():
        saved=snapshots.get(original,{})
        if saved.get('sha256')!=expected or sha(saved['path'])!=expected:
            raise ValueError('Archived v1 source snapshot differs from its original freeze')
    runner_original=str(ROOT/'src/t037/runner.py')
    runner_snapshot=Path(snapshots[runner_original]['path'])
    instruction=None
    for node in ast.parse(runner_snapshot.read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SHARED_INSTRUCTION' for t in node.targets):
            instruction=ast.literal_eval(node.value)
    if not isinstance(instruction,str):
        raise ValueError('Archived v1 shared instruction is missing')
    pdf_path=Path(frozen['pdf_path'])
    cases=json.loads((pdf_path.parent/'cases.json').read_text())
    if sha(pdf_path)!=frozen['pdf_sha256'] or digest(cases)!=frozen['cases_sha256'] or len(cases)!=3:
        raise ValueError('Archived v1 physical source/cases changed')
    starts,ends=probe_journal(entry['journal_path'],frozen['plan_sha256'],
                             probe_ids=V1_PROBE_IDS,physical_cap=3)
    if set(starts)!=set(V1_PROBE_IDS):
        raise ValueError('Archived v1 must retain all three physical calls')
    parsed={};usage=[]
    for key,case in zip(V1_PROBE_IDS,cases):
        expected=build_navigation_request(case,'shared_navigation',plan['config'])
        public=expected['messages'][0]['content'].split('\nINPUT:\n',1)[1]
        expected['messages'][0]['content']=instruction+'\nINPUT:\n'+public
        if (digest(expected)!=frozen['request_sha256'][key]
                or read_wire(starts[key]['request_wire'])!=encoded(expected)):
            raise ValueError('Archived v1 request differs from its original instruction/source input')
        raw=json.loads(read_wire(ends[key]['response_wire']))
        parsed[key]=parse_navigation(case,'shared_navigation',raw,plan['config'])
        usage.append(raw.get('usage'))
    recomputed=_evaluate_v1(parsed)
    if (receipt.get('passed') is not False or receipt.get('status')!='FAIL'
            or receipt.get('checks')!=recomputed['checks'] or receipt.get('observed')!=recomputed['observed']
            or receipt.get('physical_requests')!=3 or receipt.get('completed_calls')!=3
            or receipt.get('journal_sha256')!=entry['journal_sha256']
            or receipt.get('freeze_sha256')!=entry['freeze_sha256']):
        raise ValueError('Archived v1 failure was altered or differs from its raw evidence')
    control_names=('duplicate_is_one_clue','duplicate_uses_max_not_sum',
                   'invalid_and_unknown_anchors_contribute_no_coverage')
    controls=all(recomputed['checks'][name] for name in control_names)
    if not controls:
        raise ValueError('Archived v1 duplicate/invalid-source controls did not pass')
    return dict(physical_requests=3,usage=usage,request_seconds=sum(e['seconds'] for e in ends.values()),
                journal_events=[*starts.values(),*ends.values()],controls_passed=controls,
                manifest_sha256=sha(manifest_path),canonical_manifest_sha256=sha(canonical),
                attempts=[dict(version='v1',status='FAIL',passed=False,physical_requests=3,
                               checks=recomputed['checks'],receipt_sha256=entry['receipt_sha256'])])


def _sources():
    return [Path(__file__).resolve(), ROOT/'src/t037/runner.py', ROOT/'src/t037/selector.py',
            ROOT/'src/t037/runtime.py', ROOT/'src/t037/common.py', ROOT/'src/t032/runner.py']


def _verify_freeze(root, plan_path, plan_hash, cases, requests, history=None):
    history=history if history is not None else prior_probe_attempts(root)
    _fixture_spec()
    frozen = json.loads((root/'scorer_probe_freeze.json').read_text())
    if (frozen.get('plan_sha256') != plan_hash or frozen.get('plan_path') != str(plan_path.resolve())
            or frozen.get('cases_sha256') != digest(cases)
            or frozen.get('request_sha256') != {key:digest(value) for key,value in requests.items()}
            or frozen.get('pdf_path') != cases[0]['pdf_path']
            or frozen.get('pdf_sha256') != cases[0]['pdf_sha256']
            or frozen.get('physical_call_cap') != PROBE_HARD_CAP
            or frozen.get('min_related_r') != MIN_RELATED_R
            or frozen.get('version')!=VERSION
            or frozen.get('independent_fixture_sha256')!=INDEPENDENT_FIXTURE_SHA256
            or frozen.get('prior_attempts_sha256')!=history['manifest_sha256']
            or set(frozen.get('sources',{})) != {str(path) for path in _sources()}):
        raise ValueError('Synthetic scorer-probe frozen plan/cases/requests differ')
    for name, expected in frozen['sources'].items():
        if sha(name) != expected:
            raise ValueError(f'Frozen scorer-probe source changed: {name}')
    return frozen


def execute(args):
    plan_path = Path(args.plan)
    plan, plan_hash = load_runtime_plan(plan_path)
    if plan.get('experiment') != 'T037_PREP':
        raise ValueError('Scorer probe must use the frozen preparation service plan')
    config = plan['config']
    abort = getattr(args,'abort_event',None)
    root = output_directory(plan_path, config)
    history=prior_probe_attempts(root)
    fixture_dir = ART/'scorer_probe_v2'
    cases = synthetic_cases(fixture_dir)
    by_id = dict(zip(PROBE_IDS, cases))
    requests = {key:build_navigation_request(case, 'shared_navigation', config) for key,case in by_id.items()}
    budgets = {key:request_budget(payload, config) for key,payload in requests.items()}
    starts, ends = probe_journal(root/'scorer_probe_requests.jsonl', plan_hash)
    frozen = dict(plan_path=str(plan_path.resolve()), plan_sha256=plan_hash, cases_sha256=digest(cases),
                  request_sha256={key:digest(value) for key,value in requests.items()},
                  sources={str(path):sha(path) for path in _sources()},
                  pdf_path=cases[0]['pdf_path'], pdf_sha256=cases[0]['pdf_sha256'],
                  physical_call_cap=PROBE_HARD_CAP, min_related_r=MIN_RELATED_R,version=VERSION,
                  independent_fixture_sha256=INDEPENDENT_FIXTURE_SHA256,
                  prior_attempts_sha256=history['manifest_sha256'],
                  provenance='Locally generated synthetic PDF/source. No benchmark questions, answers or judge.',
                  budgets=budgets)
    _save_once(fixture_dir/'cases.json', cases)
    if args.mode == 'check':
        _save_once(root/'scorer_probe_freeze.json', frozen)
        return dict(status='READY', version=VERSION,physical_requests=len(starts), completed_calls=len(ends),
                    prior_physical_requests=history['physical_requests'],
                    study_physical_requests=history['physical_requests']+len(starts),
                    remaining=PROBE_HARD_CAP-len(starts), api_allowed=False, budgets=budgets,
                    freeze_sha256=sha(root/'scorer_probe_freeze.json'))
    _verify_freeze(root, plan_path, plan_hash, cases, requests,history)
    prior_receipt = root/'scorer_probe.json'
    if prior_receipt.exists() and json.loads(prior_receipt.read_text()).get('passed') is False:
        raise RuntimeError('Synthetic scorer probe already failed; no automatic retry or retuning')
    parsed = {}
    raw_bodies = {}
    for probe_id in PROBE_IDS:
        payload = requests[probe_id]
        if probe_id not in ends:
            if abort is not None and abort.is_set():
                raise RuntimeError('Synthetic scorer probe cancelled with incomplete calls; no new reservation')
            if len(starts) >= PROBE_HARD_CAP or history['physical_requests']+len(starts)>=STUDY_PROBE_HARD_CAP:
                raise RuntimeError('Two fresh v2 scorer calls exhausted; no retries')
            remaining = config['deadline_unix']-time.time()
            if remaining <= 0:
                raise RuntimeError('Absolute48-hour study deadline reached before scorer probe')
            server = json.loads((root/'server.json').read_text())
            if (server.get('state') != 'running' or server.get('plan_sha256') != plan_hash
                    or server.get('endpoint') != config['endpoint'].rstrip('/')
                    or not owned(server.get('pid'),server.get('child_identity'))
                    or not owned(server.get('wrapper_pid'),server.get('wrapper_identity'))):
                raise RuntimeError('No owned preparation service; refusing synthetic scorer request')
            body = encoded(payload)
            request_wire = _wire_once(fixture_dir/f'{probe_id}.request.json.gz', body)
            start = dict(event='start', probe_id=probe_id, plan_sha256=plan_hash,
                         request_sha256=digest_bytes(body), request_wire=request_wire,
                         unix=time.time(), automatic_retries=0, seed=payload['seed'],stage='shared_navigation',
                         budget=budgets[probe_id])
            append(root/'scorer_probe_requests.jsonl', start)
            starts[probe_id] = start
            began = time.monotonic()
            response = None
            try:
                import httpx
                with httpx.Client(trust_env=False, follow_redirects=False, timeout=min(600.,remaining)) as client:
                    response = client.post(config['endpoint'].rstrip('/')+'/chat/completions',
                                           content=body, headers={'Content-Type':'application/json'})
                # Preserve the complete response (including non-200/error bytes)
                # and terminal journal event before JSON or score parsing.
                response_wire = _wire_once(fixture_dir/f'{probe_id}.response.json.gz', response.content)
                usage,finish=_response_metadata(response.content)
                end = dict(event='end', probe_id=probe_id, plan_sha256=plan_hash,
                           request_sha256=start['request_sha256'], unix=time.time(),
                           seconds=time.monotonic()-began, outcome='response_received',
                           status_code=response.status_code, response_wire=response_wire,
                           seed=payload['seed'],stage='shared_navigation',usage=usage,finish_reason=finish)
                append(root/'scorer_probe_requests.jsonl', end)
                ends[probe_id] = end
            except BaseException as exc:
                if probe_id not in ends:
                    append(root/'scorer_probe_requests.jsonl', dict(event='end',probe_id=probe_id,
                        plan_sha256=plan_hash,request_sha256=start['request_sha256'],unix=time.time(),
                        seconds=time.monotonic()-began,outcome='unknown',error_type=type(exc).__name__,
                        seed=payload['seed'],stage='shared_navigation',usage=None,finish_reason=None,
                        status_code=response.status_code if response is not None else None))
                raise RuntimeError('Synthetic scorer transport failed/unknown; no automatic retry') from exc
        end = ends[probe_id]
        try:
            if end.get('status_code') != 200:
                raise ValueError('Synthetic scorer returned a non-200 response')
            raw = json.loads(read_wire(end['response_wire']))
            if not isinstance(raw,dict):
                raise ValueError('Synthetic scorer response must be an object')
            raw_bodies[probe_id] = raw
            parsed[probe_id] = parse_navigation(by_id[probe_id], 'shared_navigation', raw, config)
        except (ValueError,TypeError,KeyError) as exc:
            save(prior_receipt,dict(status='FAIL',passed=False,physical_requests=len(starts),
                version=VERSION,prior_physical_requests=history['physical_requests'],
                study_physical_requests=history['physical_requests']+len(starts),
                prior_attempts_sha256=history['manifest_sha256'],
                completed_calls=len(ends),error_type=type(exc).__name__,failed_probe=probe_id,
                usage=[raw_bodies[key].get('usage') if key in raw_bodies else None
                       for key in PROBE_IDS if key in ends],
                physical_request_seconds=sum(row['seconds'] for row in ends.values()),
                gpu_accounting='Included in the shared owned-service GPU occupancy ledger.',
                journal_sha256=sha(root/'scorer_probe_requests.jsonl'),automatic_retry=False))
            raise RuntimeError('Synthetic scorer output failed; stop feasibility, no retry/tuning') from exc
    report = evaluate_probe(parsed)
    report.update(status='PASS' if report['passed'] else 'FAIL',version=VERSION,physical_requests=len(starts),
                  prior_physical_requests=history['physical_requests'],
                  study_physical_requests=history['physical_requests']+len(starts),
                  prior_attempts_sha256=history['manifest_sha256'],
                  historical_controls_passed=history['controls_passed'],
                  prior_attempts=history['attempts'],prior_usage=history['usage'],
                  completed_calls=len(ends), plan_sha256=plan_hash,
                  freeze_sha256=sha(root/'scorer_probe_freeze.json'),
                  journal_sha256=sha(root/'scorer_probe_requests.jsonl'),
                  usage=[raw_bodies[key].get('usage') for key in PROBE_IDS],
                  study_usage=history['usage']+[raw_bodies[key].get('usage') for key in PROBE_IDS],
                  physical_request_seconds=sum(row['seconds'] for row in ends.values()),
                  study_physical_request_seconds=history['request_seconds']+sum(row['seconds'] for row in ends.values()),
                  gpu_accounting='Included in the shared owned-service GPU occupancy ledger.',
                  formal_real_question_calls=0, benchmark_data_used=False, automatic_retry=False)
    save(prior_receipt, report)
    if not report['passed']:
        raise RuntimeError('Synthetic scorer mechanism probe failed; stop this recipe before summaries')
    return report


def completed_probe(root):
    """Recompute successful probe criteria from frozen raw outputs for analysis."""
    root=Path(root)
    history=prior_probe_attempts(root)
    frozen=json.loads((root/'scorer_probe_freeze.json').read_text())
    receipt=json.loads((root/'scorer_probe.json').read_text())
    plan_path=Path(frozen['plan_path'])
    if sha(plan_path)!=frozen['plan_sha256']:
        raise ValueError('Scorer-probe preparation plan changed after its calls')
    plan=json.loads(plan_path.read_text())
    cases=json.loads((Path(frozen['pdf_path']).parent/'cases.json').read_text())
    if sha(frozen['pdf_path'])!=frozen['pdf_sha256']:
        raise ValueError('Original synthetic probe PDF changed')
    by_id=dict(zip(PROBE_IDS,cases))
    requests={key:build_navigation_request(case,'shared_navigation',plan['config']) for key,case in by_id.items()}
    _verify_freeze(root,plan_path,frozen['plan_sha256'],cases,requests,history)
    starts,ends=probe_journal(root/'scorer_probe_requests.jsonl',frozen['plan_sha256'])
    if set(starts)!=set(PROBE_IDS):
        raise RuntimeError('Both fresh v2 scorer calls are required')
    parsed={}
    usages=[]
    for key in PROBE_IDS:
        if starts[key]['request_sha256']!=frozen['request_sha256'][key]:
            raise ValueError('Synthetic scorer request differs from its frozen input')
        raw=json.loads(read_wire(ends[key]['response_wire']))
        parsed[key]=parse_navigation(by_id[key],'shared_navigation',raw,plan['config'])
        usages.append(raw.get('usage'))
    recomputed=evaluate_probe(parsed)
    if (receipt.get('checks')!=recomputed['checks'] or receipt.get('observed')!=recomputed['observed']
            or receipt.get('passed')!=recomputed['passed']
            or receipt.get('journal_sha256')!=sha(root/'scorer_probe_requests.jsonl')
            or receipt.get('freeze_sha256')!=sha(root/'scorer_probe_freeze.json')
            or receipt.get('physical_requests')!=2 or receipt.get('completed_calls')!=2
            or receipt.get('version')!=VERSION or receipt.get('prior_physical_requests')!=3
            or receipt.get('study_physical_requests')!=5
            or receipt.get('prior_attempts_sha256')!=history['manifest_sha256']
            or receipt.get('usage')!=usages or receipt.get('prior_usage')!=history['usage']
            or receipt.get('study_usage')!=history['usage']+usages
            or receipt.get('historical_controls_passed') is not True):
        raise ValueError('Scorer-probe receipt differs from frozen durable evidence')
    current_seconds=sum(row['seconds'] for row in ends.values())
    current_events=[*starts.values(),*ends.values()]
    return dict(passed=recomputed['passed'],version=VERSION,physical_requests=2,
                prior_physical_requests=3,study_physical_requests=5,
                usage=history['usage']+usages,current_usage=usages,prior_usage=history['usage'],
                request_seconds=history['request_seconds']+current_seconds,
                current_request_seconds=current_seconds,prior_request_seconds=history['request_seconds'],
                journal_events=history['journal_events']+current_events,
                current_journal_events=current_events,prior_journal_events=history['journal_events'],
                prior_attempts=history['attempts'],historical_controls_passed=history['controls_passed'],
                receipt_sha256=sha(root/'scorer_probe.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('check','run'),nargs='?',default='check')
    parser.add_argument('--plan',type=Path,default=OUT/'preparation_v2_plan.json')
    args = parser.parse_args()
    args.abort_event=threading.Event()
    def cancel(_signum,_frame):
        args.abort_event.set()
    signal.signal(signal.SIGTERM,cancel)
    signal.signal(signal.SIGINT,cancel)
    plan = json.loads(args.plan.read_text())
    root = output_directory(args.plan,plan['config'])
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.scorer_probe.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(execute(args),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
