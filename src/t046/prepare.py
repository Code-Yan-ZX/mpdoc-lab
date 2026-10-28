"""CPU-only preparation. --check never freezes; --freeze requires settled C166.

Page decisions are computed from public source ranking before outcomes are read.
Truth is separately bound for judging and never supplied to build_qa or runner.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import logging
import math
from pathlib import Path
import time
from types import SimpleNamespace

from src.t046.common import (ROOT, ART, OUT, ARM, digest, encoded, sha, rows, immutable,
    immutable_bytes, wire, read_wire, process_identity, require_server_identity,
    PUBLIC_GENERATION_FIELDS, FINAL_EXTRACTION_FIELDS)

OLD_ART = Path('/home/yzx/doct/artifacts/T045')
OLD_OUT = ROOT / 'research/results/T045'
EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
EXPECTED = {'interface': 6, 'formal': 160}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def public_reference_generation(result, provenance, reference_payload_sha256):
    """Project only generation outputs/identity/cost, never benchmark metadata.

    The full original SHA is an opaque prebound identity, not the SHA of this
    projection. Private reference_cases retains the complete original result
    so judging/reporting can independently verify that identity.
    """
    full_sha = digest(result)
    require(provenance['original_generation_sha256'] == full_sha, 'Original full result SHA drift')
    projected = {key: deepcopy(result[key]) for key in PUBLIC_GENERATION_FIELDS if key in result}
    if isinstance(projected.get('final_extraction'), dict):
        projected['final_extraction'] = {key: deepcopy(projected['final_extraction'][key])
            for key in FINAL_EXTRACTION_FIELDS if key in projected['final_extraction']}
    return dict(sample_id=result['sample_id'], split=result['split'], generation=projected,
        original_generation_sha256=full_sha, projection_sha256=digest(projected),
        reference_payload_sha256=reference_payload_sha256,
        reference_provenance={key: deepcopy(provenance[key])
            for key in ('original_plan_sha256', 'original_generation_sha256', 'request')})


def bind_pdf_sources(case, old_freeze, *, documents_dir=None):
    """Bind the reader's alias only to this case's original frozen PDF path.

    No same-name/hash lookup is allowed. The old manifest remains unchanged;
    T046 explicitly records both paths and the original canonical resource key.
    """
    documents_dir = Path(documents_dir) if documents_dir is not None else ROOT / 'data/MMLongBench/documents'
    doc_id = case['input']['doc_id']
    require(Path(doc_id).name == doc_id, 'PDF doc_id must name the original document directly')
    alias = documents_dir / doc_id
    canonical = Path(case['pdf_path'])
    require(canonical.is_absolute() and canonical.resolve(strict=True) == canonical,
            'Original case PDF path is not canonical')
    require(alias.resolve(strict=True) == canonical, 'QA PDF alias resolves outside this case original PDF path')
    expected = old_freeze['resources'].get(str(canonical))
    require(expected == case['pdf_sha256'], 'Original canonical PDF resource SHA differs from case binding')
    require(sha(canonical) == expected, 'Original canonical PDF bytes changed')
    require(sha(alias) == expected, 'QA PDF alias bytes differ from original canonical PDF')
    require(alias.resolve(strict=True) == canonical, 'QA PDF alias changed during source verification')
    return ({str(canonical): expected, str(alias): expected},
            dict(sample_id=case['sample_id'], alias_path=str(alias), canonical_path=str(canonical),
                 resolved_path=str(canonical), pdf_sha256=expected,
                 reference_resource_category='resources', reference_resource_key=str(canonical),
                 reference_resource_sha256=expected))


def select_pages(ranking):
    """Strict zero test; deterministic score ties; no answer/result argument."""
    pages = ranking['pages']
    require(bool(pages), 'Empty source ranking')
    require(sorted(p['page_1based'] for p in pages) == list(range(1, len(pages) + 1)),
            'Ranking must cover every physical page exactly once')
    require(all(type(p['bm25_score']) in (int, float) and math.isfinite(p['bm25_score'])
                and type(p['colqwen_score']) in (int, float) and math.isfinite(p['colqwen_score'])
                for p in pages), 'Nonfinite/nonnumeric source score')
    visual = [p['page_1based'] for p in sorted(pages,
              key=lambda p: (-p['colqwen_score'], p['page_1based']))]
    require(visual == ranking['colqwen_ranked_pages'], 'Cached visual tie/order disagreement')
    require(ranking['page_budget'] == 8, 'Original C page budget changed')
    zero = all(p['bm25_score'] == 0 for p in pages)
    selected = sorted(visual[:8]) if zero else list(ranking['selected_reader_pages'])
    old = ranking['selected_reader_pages']
    require(old == sorted(ranking['selected_ranked_pages']) and len(old) == min(8, len(pages)),
            'Original selected C pages malformed')
    return dict(bm25_all_zero=zero, selected_reader_pages=selected,
                original_reader_pages=old, pages_changed=selected != old,
                reuse_generation=selected == old)


def build_payload(public, selected):
    from src.t029.bridge import build_qa
    require(set(public) == {'doc_id', 'question', 'seed'}, 'Private fields reached QA builder')
    qa = build_qa({k: public[k] for k in ('doc_id', 'question')}, selected, '', 'c0n0o0q0', {})
    require(qa['pages'] == selected, 'QA silently changed selected pages')
    # Exact normalization applied by T045 Recorder; n was absent, meaning one.
    payload = dict(messages=[dict(role='user', content=qa['content'])], temperature=.1,
        top_p=.001, repetition_penalty=1.05, model='docmemo-model', max_tokens=16384,
        seed=public['seed'], stream=False, chat_template_kwargs={'enable_thinking': False})
    return payload


def source_decisions(cases, old_freeze):
    decisions = []
    for case in cases:
        require(set(case['input']) == {'doc_id', 'question'}, 'Private annotations reached source selector')
        path = OLD_ART / 'rankings' / (case['sample_id'] + '.json')
        require(old_freeze['prepared_resources'].get(str(path)) == sha(path), 'Original ranking not frozen')
        ranking = json.loads(path.read_text())
        require(ranking['doc_id'] == case['input']['doc_id'], 'Ranking document drift')
        require(ranking['question_sha256'] == digest(case['input']['question']), 'Ranking question drift')
        decision = select_pages(ranking)
        decisions.append(dict(sample_id=case['sample_id'], split=case['split'],
            doc_id=case['input']['doc_id'], question=case['input']['question'],
            pdf_sha256=case['pdf_sha256'], seed=case['seed'],
            ranking_path=str(path), ranking_sha256=sha(path), **decision))
    changed = Counter(c['split'] for c in decisions if c['pages_changed'])
    require(dict(changed) == {'interface': 3, 'formal': 46}, 'Prespecified 3+46 changed-source count mismatch')
    require(sum(c['reuse_generation'] for c in decisions) == 117, 'Prespecified 117 reuse count mismatch')
    return decisions


def readiness(cases, generations, judgments, old_ph):
    """No performance totals. Missing/unresolved identities cannot become zero."""
    expected = {c['sample_id']: c for c in cases}
    require(len(expected) == len(cases), 'Duplicate cohort identity')
    gs, js = {}, {}
    for row in generations:
        require(row['sample_id'] not in gs, 'Duplicate C generation')
        require(row['sample_id'] in expected and row['arm'] == 'C_hybrid', 'Foreign C generation')
        gs[row['sample_id']] = row
    for row in judgments:
        if row['arm'] != 'C_hybrid':
            continue
        require(row['sample_id'] not in js, 'Duplicate C judgment')
        require(row['sample_id'] in expected, 'Foreign C judgment')
        js[row['sample_id']] = row
    invalid, unsettled = [], []
    for sid, result in gs.items():
        case = expected[sid]
        require(result['plan_sha256'] == old_ph and result['split'] == case['split']
            and result['pdf_sha256'] == case['pdf_sha256'] and result['input_sha256'] == digest(case['input']),
            f'C generation identity drift: {sid}')
        if sid not in js:
            continue
        j = js[sid]
        if j.get('unresolved_judge') is not False:
            unsettled.append(sid); continue
        if (type(j.get('score')) is not int or j['score'] not in (0, 1)
            or j.get('generation_fingerprint') != digest(dict(result=result, input=case['input'], pdf_sha256=case['pdf_sha256']))
            or j.get('predicted_answer') != result['predicted_answer'] or j.get('plan_sha256') != old_ph
            or j.get('pdf_sha256') != case['pdf_sha256'] or j.get('split') != case['split']
            or j.get('evaluator_sha256') != EVALUATOR_SHA or j.get('judge_model') != 'gpt-6-luna'
            or j.get('judge_max_tokens') != 512 or j.get('judge_temperature') != 0
            or j.get('add_notanswerable') is not True):
            invalid.append(sid)
    require(not invalid, 'Invalid settled reference bindings: ' + ','.join(invalid))
    missing_g = sorted(expected.keys() - gs.keys())
    missing_j = sorted(expected.keys() - js.keys())
    return dict(status='READY_FOR_CPU_FREEZE' if not (missing_g or missing_j or unsettled) else 'NOT_READY',
        model_api_calls=0, judge_api_calls=0, required=EXPECTED,
        generation_count=len(gs), settled_label_count=len(js) - len(unsettled),
        missing_generations=missing_g, missing_labels=missing_j, unresolved_labels=unsettled), gs, js


class ReplayMismatch(BaseException):
    pass


class Replay:
    def __init__(self, payload, body):
        self.payload, self.body, self.calls = payload, body, 0
    def create(self, **kwargs):
        if encoded(kwargs) != encoded(self.payload):
            raise ReplayMismatch('Reference evaluator payload mismatch')
        self.calls += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c['message'].get('content')),
            finish_reason=c.get('finish_reason')) for c in self.body['choices']])


def evaluator_functions():
    path = ROOT / 'evaluation/evaluate_responses.py'
    require(sha(path) == EVALUATOR_SHA, 'Standing evaluator changed')
    names = {'normalize_pages', 'get_item_doc_question', 'get_item_evidence_pages',
             'resolve_ground_truth_row', 'evaluate_response', 'extract_answer_from_original', 'process_item'}
    selected = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in selected} == names, 'Evaluator function set changed')
    ns = dict(ast=ast, json=json, logger=logging.getLogger('t046.prepare'))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def index_events(events):
    starts, ends = {}, {}
    for event in events:
        target = starts if event['event'] == 'start' else ends
        require(event['request_id'] not in target, 'Duplicate physical event')
        target[event['request_id']] = event
    return starts, ends


def copy_spec(spec, directory):
    value = read_wire(spec)
    target = directory / Path(spec['path']).name
    immutable_bytes(target, Path(spec['path']).read_bytes())
    return dict(path=str(target), sha256=sha(target), decoded_sha256=digest(value),
                original_path=spec['path'], original_sha256=spec['sha256'])


def verify_reference_generation(case, result, events, target, decision):
    from src.t021_revision.response import extract_final
    starts, ends = index_events(events)
    ids = result['request_ids']
    require(len(ids) == result['calls'] == 1 and set(starts) == set(ends) == set(ids),
            'Reference C must have exactly one settled original QA wire; no failure retry permitted')
    rid = ids[0]; start, end = starts[rid], ends[rid]
    require(start['stage'] == 'qa' and start['step'] == 1 and end['outcome'] == 'received', 'Unsettled/non-QA reference')
    for event in (start, end):
        require(event['sample_id'] == case['sample_id'] and event['split'] == case['split']
                and event['arm'] == 'C_hybrid' and event['plan_sha256'] == result['plan_sha256'], 'Reference wire identity')
    original = read_wire(start['request']); response = read_wire(end['response'])
    require(start['payload_sha256'] == digest(original) and original['seed'] == case['seed'], 'Original payload binding')
    usage = response.get('usage')
    require(end.get('usage') == usage, 'Reference usage differs from actual response')
    expected_cost = dict(calls=1, request_ids=[rid], prompt_tokens=(usage or {}).get('prompt_tokens', 0),
        completion_tokens=(usage or {}).get('completion_tokens', 0), unknown_usage_calls=int(not isinstance(usage, dict)),
        model_http_seconds=end['seconds'], image_exposures=start['image_count'] * start['n'],
        length_choices=sum(c.get('finish_reason') == 'length' for c in response.get('choices', [])))
    require(all(result.get(k) == v for k, v in expected_cost.items()), 'Reference logical method cost differs from actual receipt')
    expected = target if decision['reuse_generation'] else build_payload(
        {k: decision[k] for k in ('doc_id', 'question', 'seed')}, decision['original_reader_pages'])
    require(encoded(expected) == encoded(original), 'Original actual wire differs from original C reader reconstruction')
    if decision['reuse_generation']:
        require(encoded(target) == encoded(original), '117 unchanged payload/seed bytes not exactly equal')
    else:
        require(encoded(target) != encoded(original), 'Changed pages unexpectedly yield identical payload')
    if end['status_code'] == 200 and len(response.get('choices', [])) == 1:
        choice = response['choices'][0]
        final = extract_final(choice['message'].get('content') or '', finish_reason=choice.get('finish_reason'))
        require(result['final_extraction'] == final and result['predicted_answer'] == final['answer']
                and result['execution_status'] == ('success' if final['status'] == 'success' else 'failed')
                and result['final_finish_reason'] == choice.get('finish_reason'), 'Original terminal response binding')
    else:
        require(result['execution_status'] == 'failed', 'Invalid original HTTP declared successful')
    require(sha(result['trace_path']) == result['trace_sha256'], 'Original trace changed')
    return start, end


def reference_judge_proof(case, result, judgment, candidates, functions):
    if result['execution_status'] == 'failed':
        require(judgment['score'] == 0 and judgment['execution_failure'] is True
                and judgment['judgment_source'] == 'execution_failure_zero', 'Original known failure grade drift')
        return None, None
    require(judgment['execution_failure'] is False and judgment['judgment_source'] == 'standing_evaluator', 'Original judge source')
    raw = read_wire(dict(path=judgment['raw_result_path'], sha256=judgment['raw_result_sha256']))
    require(type(raw.get('score')) is int and raw['score'] == judgment['score']
            and raw.get('ground_truth') == case['input']['answer']
            and raw.get('predicted_answer') == result['predicted_answer'] and not raw.get('error'), 'Raw judge identity')
    inp = case['input']; key = (inp['doc_id'], inp['question'])
    exact = {(*key, functions['normalize_pages'](inp.get('evidence_pages', []))): inp}
    for start, end, payload, body in candidates.get(raw.get('explanation'), []):
        replay = Replay(payload, body)
        try:
            with redirect_stdout(io.StringIO()):
                reproduced = functions['process_item'](dict(input=inp, final_answer=result['predicted_answer'],
                    processed_response=result['predicted_answer']), replay, 'gpt-6-luna', exact, {key: [inp]}, 512, 0, True)
        except ReplayMismatch:
            continue
        if replay.calls == 1 and encoded(reproduced) == encoded(raw):
            explanation = json.loads(raw['explanation'])
            require(type(explanation.get('binary_correctness')) in (int, float)
                    and explanation['binary_correctness'] in (0, 1)
                    and explanation['binary_correctness'] == raw['score'], 'Invalid binary judgment')
            return raw, (start, end)
    raise ValueError('No original actual judge request/response reproduces settled C raw judgment: ' + case['sample_id'])


def prepare(freeze=False):
    if (OUT / 'freeze.json').exists():
        from src.t046.common import load_frozen
        plan, ph, _ = load_frozen()
        return dict(status='ALREADY_FROZEN', plan_sha256=ph, deadline_unix=plan['deadline_unix'], model_api_calls=0, judge_api_calls=0)
    require(not (OUT / 'generation_requests.jsonl').exists() and not (OUT / 'judge_requests.jsonl').exists(),
            'Requests exist before immutable freeze')
    old_plan = json.loads((OLD_OUT / 'plan.json').read_text()); old_ph = sha(OLD_OUT / 'plan.json')
    old_freeze = json.loads((OLD_OUT / 'freeze.json').read_text())
    require(old_freeze['plan_sha256'] == old_ph, 'Original plan changed')
    require(sha(old_plan['cases_path']) == old_plan['cases_sha256'], 'Original cases changed')
    cases = rows(old_plan['cases_path'])
    require(dict(Counter(c['split'] for c in cases)) == EXPECTED and len(cases) == 166, 'Original cohort count')
    # Only source inputs influence selection. Read results strictly after this.
    source_cases = [dict(sample_id=c['sample_id'], split=c['split'], pdf_sha256=c['pdf_sha256'], seed=c['seed'],
                        input={key: c['input'][key] for key in ('doc_id', 'question')}) for c in cases]
    decisions = source_decisions(source_cases, old_freeze)
    status, gs, js = readiness(cases, rows(OLD_OUT / 'arms/C_hybrid/results.jsonl'),
                                rows(OLD_OUT / 'judgments.jsonl'), old_ph)
    if status['status'] != 'READY_FOR_CPU_FREEZE' or not freeze:
        return status
    require(time.time() < old_plan['deadline_unix'], 'Original scientific deadline already reached')
    server_path = OLD_ART / 'server.json'
    server = json.loads(server_path.read_text())
    require(server['pid'] == 595227 and server['pgid'] == 595227 and server['gpus'] == [2]
            and server.get('quantization') is None, 'Shared server receipt differs from authorized running service')
    command = (Path('/proc') / str(server['pid']) / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    require([part.decode() for part in command] == server['command'], 'Actual server command differs from receipt')
    server_identity = dict(processes=[process_identity(pid) for pid in (server['pid'], 595646)],
        original_server_receipt_sha256=sha(server_path),
        model_config_sha256={str(p): sha(p) for p in Path(old_plan['model_path']).glob('*.json')},
        note='Same live server process and model configuration; no retrospective claim of T045 weight-shard hashes')
    for path, expected in old_freeze['sources'].items():
        require(sha(path) == expected, 'Original source changed: ' + path)
    events = [r for r in rows(OLD_OUT / 'generation_requests.jsonl') if r['arm'] == 'C_hybrid']
    judge_events = rows(OLD_OUT / 'judge_requests.jsonl')
    starts, ends = index_events(judge_events)
    candidates = {}
    for rid, end in ends.items():
        if not end.get('success') or not starts[rid]['label'].startswith('grade:'):
            continue
        payload, body = read_wire(starts[rid]['request']), read_wire(end['response'])
        if len(body.get('choices', [])) != 1 or body['choices'][0].get('finish_reason') == 'length':
            continue
        content = body['choices'][0]['message'].get('content')
        if isinstance(content, str):
            candidates.setdefault(content.strip(), []).append((starts[rid], end, payload, body))
    functions = evaluator_functions()
    public, truths, refs, genrefs, copied_events, judge_proofs = [], [], [], [], [], []
    source_hashes, absent_paths, resolved_pdf_bindings = {}, [], []
    for case, decision in zip(cases, decisions):
        sid = case['sample_id']; result, judgment = gs[sid], js[sid]
        pdf_hashes, pdf_binding = bind_pdf_sources(case, old_freeze)
        source_hashes.update(pdf_hashes); resolved_pdf_bindings.append(pdf_binding)
        for path in (Path(decision['ranking_path']),
                     ROOT / 'data/MMLongBench/text_doc' / decision['doc_id'].replace('.pdf', '.txt')):
            if path.exists():
                expected = old_freeze['resources'].get(str(path), old_freeze['prepared_resources'].get(str(path)))
                require(expected == sha(path), 'C source not originally frozen or changed: ' + str(path))
                source_hashes[str(path)] = expected
            else:
                require(str(path) in old_freeze['absent_paths'], 'C input unexpectedly absent')
                absent_paths.append(str(path))
        payload = build_payload({k: decision[k] for k in ('doc_id', 'question', 'seed')}, decision['selected_reader_pages'])
        case_events = [r for r in events if r['sample_id'] == sid]
        start, end = verify_reference_generation(case, result, case_events, payload, decision)
        raw, proof = reference_judge_proof(case, result, judgment, candidates, functions)
        dest = ART / 'reference/wire' / sid
        copied = []
        for event in (start, end):
            row = deepcopy(event)
            row['request'] = copy_spec(event['request'], dest)
            if 'response' in event:
                row['response'] = copy_spec(event['response'], dest)
            copied.append(row)
        copied_events.extend(copied)
        if proof:
            pair = []
            for event in proof:
                row = deepcopy(event); row['request'] = copy_spec(event['request'], ART / 'reference/judge_wire')
                if 'response' in event:
                    row['response'] = copy_spec(event['response'], ART / 'reference/judge_wire')
                pair.append(row)
            judge_proofs.extend(pair)
        trace_target = ART / 'reference/traces' / (sid + '.json')
        immutable_bytes(trace_target, Path(result['trace_path']).read_bytes())
        target_spec = wire(ART / 'payloads' / (sid + '.json.gz'), payload)
        public.append(dict(decision, input_sha256=digest(case['input']),
            target_payload_spec=target_spec, target_payload_sha256=digest(payload),
            reference_payload_sha256=start['payload_sha256']))
        truth = {k: deepcopy(case[k]) for k in ('sample_id', 'split', 'group', 'pdf_sha256', 'input')}
        truths.append(truth)
        provenance = dict(original_plan_sha256=old_ph, original_generation_sha256=digest(result),
            request=copied[0]['request'], response=copied[1]['response'], trace_path=str(trace_target),
            trace_sha256=sha(trace_target), original_judgment_sha256=digest(judgment),
            original_judge_request_ids=[proof[0]['request_id']] if proof else [])
        refs.append(dict(truth, generation=result, judgment=judgment, raw_judgment=raw, reference_provenance=provenance))
        genrefs.append(public_reference_generation(result, provenance, start['payload_sha256']))
        print(json.dumps(dict(prepared=sid, split=case['split'], reuse_generation=decision['reuse_generation'])), flush=True)
    # Re-read C subset at the end: ongoing other methods may append their own labels.
    _, gs_after, js_after = readiness(cases, rows(OLD_OUT / 'arms/C_hybrid/results.jsonl'), rows(OLD_OUT / 'judgments.jsonl'), old_ph)
    require(encoded(gs_after) == encoded(gs) and encoded(js_after) == encoded(js), 'Reference C changed during snapshot')
    artifacts = {}
    def write_rows(name, path, values):
        immutable_bytes(path, b''.join(encoded(r) + b'\n' for r in values))
        artifacts[name] = dict(path=str(path), sha256=sha(path))
    write_rows('public_cases', ART / 'public_cases.jsonl', public)
    write_rows('truth_cases', ART / 'truth_cases.jsonl', truths)
    write_rows('reference_cases', ART / 'reference/cases.jsonl', refs)
    write_rows('reference_public_generations', ART / 'reference/public_generations.jsonl', genrefs)
    write_rows('reference_generation_requests', ART / 'reference/generation_requests.jsonl', copied_events)
    unique_judge = {(r['request_id'], r['event']): r for r in judge_proofs}
    write_rows('reference_judge_requests', ART / 'reference/judge_requests.jsonl', unique_judge.values())
    for name, path in [('original_plan', OLD_OUT / 'plan.json'), ('original_freeze', OLD_OUT / 'freeze.json'),
                       ('original_cases', Path(old_plan['cases_path'])), ('original_server', server_path)]:
        target = ART / 'reference' / (name + path.suffix)
        immutable_bytes(target, path.read_bytes()); artifacts[name] = dict(path=str(target), sha256=sha(target))
    frozen_time = time.time()
    plan = dict(version=1, experiment='T046', arm=ARM, reference_arm='C_hybrid', reference_plan_sha256=old_ph,
        design='source-only conventional fallback; internal development control, not independent confirmation or SOTA',
        primary_comparison=ARM + ' minus C_hybrid', formal_questions=160, interface_questions=6,
        expected_new_generations=49, expected_reused_generations=117, expected_changed_by_split={'interface': 3, 'formal': 46},
        model=old_plan['model'], model_alias=old_plan['model_alias'], model_path=old_plan['model_path'],
        endpoint=old_plan['endpoint'], context_tokens=131072, max_output_tokens=16384,
        enable_thinking=False, n=1, sdk_max_retries=0, judge=old_plan['judge'],
        evaluator_sha256=EVALUATOR_SHA, frozen_unix=frozen_time,
        deadline_unix=min(frozen_time + 21600, old_plan['deadline_unix']),
        limits=dict(generation_http=166, per_case_generation_http=1, judge_http=220),
        max_generation_requests=166, max_judge_requests=220, artifacts=artifacts,
        automatic_full1091_or_training=False, source_hashes=source_hashes,
        resolved_pdf_bindings=resolved_pdf_bindings, shared_server_identity=server_identity)
    require(plan['model'] == 'Qwen3.5-9B' and plan['model_alias'] == 'docmemo-model'
            and plan['endpoint'] == 'http://127.0.0.1:8045/v1', 'Original service/model drift')
    sources = list((ROOT / 'src/t046').glob('*.py')) + [ROOT / 'src/t029/bridge.py',
        ROOT / 'src/t021_revision/response.py', ROOT / 'prompts/doc_qa_prompt.txt',
        ROOT / 'evaluation/evaluate_responses.py', ROOT / 'research/protocols/T046_zero_bm25_fallback.md']
    # Pure reporting sources may evolve; all generation/judge/preparation dependencies freeze.
    source_files = {str(p): sha(p) for p in sources if p.name not in ('analysis.py', 'test_analysis.py')}
    prepared_resources = {str(p): sha(p) for p in ART.rglob('*') if p.is_file()}
    prepared_resources.update(source_hashes)
    prepared_resources.update(server_identity['model_config_sha256'])
    private_paths = {artifacts[name]['path'] for name in ('truth_cases', 'reference_cases',
                     'reference_judge_requests', 'original_cases')}
    private_paths.update(str(p) for p in (ART / 'reference/judge_wire').rglob('*') if p.is_file())
    # Full original traces are not needed by generation; keep them private even
    # though current C traces contain model output rather than benchmark labels.
    private_paths.update(str(p) for p in (ART / 'reference/traces').rglob('*') if p.is_file())
    require_server_identity(plan)
    immutable(OUT / 'plan.json', plan)
    immutable(OUT / 'freeze.json', dict(plan_sha256=sha(OUT / 'plan.json'), sources=source_files,
        prepared_resources=prepared_resources, absent_paths=sorted(set(absent_paths)),
        private_resource_paths=sorted(private_paths),
        reference_ready_counts=EXPECTED, payload_match_count=117, source_changed_count=49))
    return dict(status='FROZEN', plan_sha256=sha(OUT / 'plan.json'), deadline_unix=plan['deadline_unix'],
                new_generation_count=49, reused_generation_count=117, model_api_calls=0, judge_api_calls=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True); mode.add_argument('--check', action='store_true'); mode.add_argument('--freeze', action='store_true')
    args = p.parse_args(); result = prepare(freeze=args.freeze)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['status'] != 'NOT_READY' else 2

if __name__ == '__main__':
    raise SystemExit(main())
