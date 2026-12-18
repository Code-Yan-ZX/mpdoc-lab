#!/usr/bin/env python3
"""Independent, CPU-only T062 closeout replay; never constructs a network client.

Run with the frozen T057 Python from the repository root after workflow output
is complete. Only closeout_audit.json in this directory is written. Reading the
private truth is restricted to the offline standing evaluator replay.
"""
from __future__ import annotations

import base64
from collections import Counter
import contextlib
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EXPECTED_PLAN = '0f30cd27f11bddea3c1b07c1b9f347ed709741bb0853fd4f3cac485de8a64ae0'
sys.path.insert(0, str(ROOT))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    p = Path(path)
    if not p.exists():
        return []
    data = p.read_bytes()
    if data and not data.endswith(b'\n'):
        raise ValueError('Incomplete JSONL: ' + str(p))
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def unique(items, key):
    output = {}
    for item in items:
        identity = key(item)
        if identity in output:
            raise ValueError('Duplicate identity: ' + repr(identity))
        output[identity] = item
    return output


def usage_valid(usage):
    fields = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    return (isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in fields)
            and usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'])


def usage_totals(usages, expected):
    valid = [u for u in usages if usage_valid(u)]
    complete = len(valid) == expected
    return dict(valid_records=len(valid), expected_records=expected, unknown_records=expected-len(valid),
                totals={k: sum(u[k] for u in valid) if complete else None
                        for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')})


def checked_bytes(spec):
    if sha(spec['path']) != spec['sha256']:
        raise ValueError('Wire byte hash changed: ' + spec['path'])
    return Path(spec['path']).read_bytes()


def process_identity_live(pid, ticks):
    p = Path('/proc') / str(pid) / 'stat'
    try:
        fields = p.read_text().rsplit(')', 1)[1].split()
        return int(fields[19]) == int(ticks) and fields[0] != 'Z'
    except FileNotFoundError:
        return False


class Audit:
    def __init__(self):
        self.checks, self.failures, self.pending, self.metrics = [], [], [], {}

    def check(self, name, condition, **detail):
        entry = dict(name=name, passed=bool(condition), **detail)
        self.checks.append(entry)
        if not condition:
            self.failures.append(name)
        return bool(condition)

    def section(self, name, function):
        try:
            function()
        except Exception as exc:
            self.check(name, False, error_type=type(exc).__name__, error=str(exc))


def main():
    audit = Audit()
    plan = json.loads((OUT/'plan.json').read_text())
    ph = sha(OUT/'plan.json')
    art = Path(plan['public_cases_path']).parent
    cases = rows(plan['public_cases_path'])
    case_by = unique(cases, lambda c: c['sample_id'])
    state_at_start = json.loads((OUT/'workflow_state.json').read_text())
    gate = json.loads((OUT/'smoke_gate.json').read_text()) if (OUT/'smoke_gate.json').exists() else None
    results, labels = rows(OUT/'results.jsonl'), rows(OUT/'judgments.jsonl')
    result_by = unique(results, lambda r: (r['sample_id'], r['arm']))
    label_by = unique(labels, lambda l: (l['sample_id'], l['arm']))
    expected_keys = {(c['sample_id'], a) for c in cases for a in plan['arms']}
    stopped_at_interface = (gate is not None and gate.get('pass') is False
                            and state_at_start.get('error', {}).get('message') == 'Stage failed: smoke'
                            and not any(r['split'] == 'formal' for r in results))
    execution_keys = {(c['sample_id'], a) for c in cases if not stopped_at_interface or c['split'] == 'smoke'
                      for a in plan['arms']}
    audit.check('plan_sha256', ph == EXPECTED_PLAN, actual=ph, expected=EXPECTED_PLAN)

    def frozen():
        bad = [p for p, h in plan['manifest'].items() if not Path(p).is_absolute() or sha(p) != h]
        audit.check('frozen_43_manifest', len(plan['manifest']) == 43 and not bad,
                    entries=len(plan['manifest']), mismatches=bad)
        private_bad = [p for p, h in plan['private_manifest'].items() if sha(p) != h]
        audit.check('private_identity_manifest', not private_bad, entries=len(plan['private_manifest']), mismatches=private_bad)
        baseline = json.loads((ROOT/'research/baselines/sd_docmemo_summary_v1.json').read_text())
        bad_baseline = [x['path'] for x in baseline['assets'] if sha(ROOT/x['path']) != x['sha256']]
        raw = baseline['effective_raw_judgments']
        raw_path = ROOT/raw['path']
        raw_ok = raw_path.exists() and sha(raw_path) == raw['sha256']
        audit.check('historical_baseline_protected', not bad_baseline and raw_ok,
                    baseline_assets=len(baseline['assets']), mismatches=bad_baseline,
                    raw_judgments_hash_matches=raw_ok, fixed_reference_correct=baseline['reference']['correct'],
                    fixed_reference_questions=baseline['reference']['questions'])
    audit.section('frozen_inputs_and_baseline', frozen)

    audit.check('cohort_denominators', len(cases) == 18 and len({c['pdf_sha256'] for c in cases}) == 18
                and Counter(c['split'] for c in cases) == {'smoke': 2, 'formal': 16},
                cases=len(cases), splits=dict(Counter(c['split'] for c in cases)))
    audit.check('result_denominator', set(result_by) == execution_keys, generated=len(results), expected_executed=len(execution_keys),
                full_frozen_target=len(expected_keys), missing_executed=sorted(execution_keys-set(result_by)),
                unexpected=sorted(set(result_by)-execution_keys), formal_not_executed=sorted(expected_keys-execution_keys))
    audit.check('judgment_denominator', set(label_by) == execution_keys, judgments=len(labels), expected_executed=len(execution_keys),
                missing=sorted(execution_keys-set(label_by)), unexpected=sorted(set(label_by)-execution_keys))
    if stopped_at_interface:
        smoke = [r for r in results if r['split'] == 'smoke']
        expected_gate = dict(expected=6, generated=len(smoke), all_known=all(r['outcome_known'] for r in smoke),
                             valid_per_arm={a: sum(r['arm'] == a and r['valid'] for r in smoke) for a in plan['arms']},
                             valid_plans=all(r['shared_plan']['valid'] for r in smoke),
                             anchored_records=sum(len(r.get('mechanism', {}).get('observations', [])) for r in smoke))
        expected_gate['pass'] = (expected_gate['generated'] == expected_gate['expected'] and expected_gate['all_known']
                                 and expected_gate['valid_plans'] and all(expected_gate['valid_per_arm'].values())
                                 and expected_gate['anchored_records'] > 0 and not any('error' in r for r in smoke))
        audit.check('preregistered_interface_stop_reproduced', gate == expected_gate and gate['pass'] is False
                    and not any(s['name'] == 'formal' for s in state_at_start.get('stages', [])), gate=gate,
                    effectiveness='NOT_EVALUATED', formal_results=0, formal_target=48)
    audit.metrics['execution_outcome'] = 'STOPPED_AT_INTERFACE' if stopped_at_interface else 'FORMAL_EXECUTED'
    audit.metrics['effectiveness'] = 'NOT_EVALUATED' if stopped_at_interface else 'REQUIRES_PAIRED_SUMMARY'

    ge = rows(OUT/'generation_requests.jsonl')
    gs = unique([e for e in ge if e['event'] == 'start'], lambda e: e['request_id'])
    gn = unique([e for e in ge if e['event'] == 'end'], lambda e: e['request_id'])
    je = rows(OUT/'judge_requests.jsonl')
    js = unique([e for e in je if e['event'] == 'start'], lambda e: e['request_id'])
    jn = unique([e for e in je if e['event'] == 'end'], lambda e: e['request_id'])
    audit.check('generation_request_sequence_cap', set(gs) == set(range(1, len(gs)+1))
                and len(gs) <= plan['limits']['generation_http'] and set(gn) <= set(gs),
                physical_requests=len(gs), cap=plan['limits']['generation_http'])
    audit.check('judge_request_sequence_cap', set(js) == set(range(1, len(js)+1))
                and len(js) <= plan['max_judge_requests'] and set(jn) <= set(js),
                physical_requests=len(js), cap=plan['max_judge_requests'])
    generation_pending, judge_pending = sorted(set(gs)-set(gn)), sorted(set(js)-set(jn))
    audit.check('all_physical_requests_have_terminal_events', not generation_pending and not judge_pending,
                generation_pending=generation_pending, judge_pending=judge_pending)
    audit.pending += [('generation', x) for x in generation_pending] + [('judge', x) for x in judge_pending]
    audit.check('all_journals_bound_and_no_automatic_retry', all(e.get('plan_sha256') == ph for e in ge+je)
                and all(e.get('sdk_max_retries') == 0 for e in list(gs.values())+list(js.values()))
                and len({e['payload_sha256'] for e in gs.values()}) == len(gs)
                and len({e['label'] for e in js.values()}) == len(js))
    audit.check('requests_within_deadlines', all(plan['created_unix'] <= e['unix'] < plan['deadline_unix'] for e in gs.values())
                and all(plan['created_unix'] <= e['unix'] < plan['judge_deadline_unix'] for e in js.values()))

    from src.t062.client import API, UnknownOutcome
    from src.t062 import explore
    gen_payloads, gen_bodies = {}, {}
    rendered = {}
    pdf_handles = {}
    image_count = 0

    def rendered_pdf_image(case, page):
        import fitz
        from PIL import Image
        key = (case['pdf_sha256'], page)
        if key not in rendered:
            if case['pdf_sha256'] not in pdf_handles:
                pdf_handles[case['pdf_sha256']] = fitz.open(case['pdf_path'])
            doc = pdf_handles[case['pdf_sha256']]
            pix = doc[page-1].get_pixmap(matrix=fitz.Matrix(150/72, 150/72), alpha=False)
            im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            im.thumbnail((plan['limits']['image_long_edge'],)*2, Image.Resampling.LANCZOS)
            stream = io.BytesIO(); im.save(stream, format='PNG')
            rendered[key] = (hashlib.sha256(stream.getvalue()).hexdigest(), im.width, im.height)
        return rendered[key]

    def generation_wire():
        nonlocal image_count
        from PIL import Image
        for rid, start in sorted(gs.items()):
            if sha(start['request_path']) != start['request_sha256']:
                raise ValueError('Generation request hash changed: ' + str(rid))
            payload = json.loads(gzip.decompress(Path(start['request_path']).read_bytes()))
            if digest(payload) != start['payload_sha256']:
                raise ValueError('Generation payload hash changed: ' + str(rid))
            gen_payloads[rid] = payload
            case = case_by[start['sample_id']]
            if payload['model'] != plan['model_alias'] or payload['temperature'] != 0 or payload['chat_template_kwargs'] != {'enable_thinking': False}:
                raise ValueError('Generation sampling drift: ' + str(rid))
            if payload['response_format'] != {'type': 'json_object'} or not 1 <= payload['max_tokens'] <= plan['limits']['max_tokens']:
                raise ValueError('Generation schema/budget drift: ' + str(rid))
            parts = payload['messages'][1]['content']
            if len(parts) != 1+2*len(start['pages']) or len(start['images']) != len(start['pages']):
                raise ValueError('Wire page/image count differs: ' + str(rid))
            if len(start['images']) > plan['limits']['max_images']:
                raise ValueError('Image budget exceeded: ' + str(rid))
            for index, (page, spec) in enumerate(zip(start['pages'], start['images'])):
                if type(page) is not int or not 1 <= page <= case['n_pages']:
                    raise ValueError('Invalid physical page: ' + str(rid))
                label, part = parts[1+2*index:3+2*index]
                if label != {'type': 'text', 'text': f'Physical PDF page {page} (1-based).'} or part['type'] != 'image_url':
                    raise ValueError('Wire page label differs: ' + str(rid))
                expected_path = art/'images'/case['pdf_sha256']/f'p{page:04d}.png'
                if Path(spec['path']).resolve() != expected_path.resolve() or sha(spec['path']) != spec['source_sha256']:
                    raise ValueError('Source image identity differs: ' + str(rid))
                url = part['image_url']['url']
                if not url.startswith('data:image/png;base64,'):
                    raise ValueError('Unexpected wire image encoding')
                data = base64.b64decode(url.split(',', 1)[1], validate=True)
                wire_hash = hashlib.sha256(data).hexdigest()
                expected_hash, width, height = rendered_pdf_image(case, page)
                with Image.open(io.BytesIO(data)) as im:
                    dimensions = im.size
                if (wire_hash != spec['wire_sha256'] or wire_hash != expected_hash or dimensions != (width, height)
                        or spec['width'] != width or spec['height'] != height or spec['pixels'] != width*height):
                    raise ValueError('Wire image differs from original PDF rendering: ' + str(rid))
                image_count += 1
            end = gn.get(rid)
            if end is None or end['outcome'] != 'received':
                continue
            if sha(end['raw_response_path']) != end['raw_response_sha256']:
                raise ValueError('Raw generation response hash changed: ' + str(rid))
            body = json.loads(gzip.decompress(Path(end['response_path']).read_bytes()))
            if digest(body) != end['response_sha256'] or body.get('usage') != end.get('usage'):
                raise ValueError('Generation response/usage changed: ' + str(rid))
            raw = gzip.decompress(Path(end['raw_response_path']).read_bytes())
            try:
                original = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                original = {'error': {'status': end['status_code'], 'body': raw.decode('utf-8', errors='replace')[:2000]}}
            if not isinstance(original, dict):
                original = {'error': {'status': end['status_code'], 'non_object_json': original}}
            if original != body:
                raise ValueError('Normalized response differs from raw wire: ' + str(rid))
            gen_bodies[rid] = body
        audit.check('generation_raw_hashes_and_pdf_bound_wire_images', True, requests=len(gs), wire_images=image_count,
                    unique_original_pdf_pages=len(rendered), inspected_labels=True, rerendered_from_pdf=True)
    try:
        audit.section('generation_wire', generation_wire)
    finally:
        for handle in pdf_handles.values():
            handle.close()
    g_usage = usage_totals([e.get('usage') for e in gn.values() if e.get('outcome') == 'received'], len(gs))
    audit.metrics['physical_generation_usage'] = g_usage
    audit.metrics['invalid_or_unknown_generation_usage_request_ids'] = [rid for rid in gs if rid not in gn or gn[rid].get('outcome') != 'received' or not usage_valid(gn[rid].get('usage'))]

    class GenerationReplay:
        def __init__(self, case, calls):
            self.case, self.calls, self.index = case, calls, 0

        def ask(self, case, stage, prompt, pages, images=None, max_tokens=2048, temperature=0):
            if self.index >= len(self.calls):
                raise ValueError('Replay requested an unrecorded generation call')
            call = self.calls[self.index]; self.index += 1
            rid = call['request_id']; start = gs[rid]; payload = gen_payloads[rid]
            expected_seed = int(digest([plan['seed'], case['sample_id'], stage])[:8], 16) % (2**31-1)
            if (call['stage'] != stage or call['pages'] != list(pages) or start['pages'] != list(pages)
                    or payload['seed'] != expected_seed or payload['max_tokens'] != max_tokens
                    or payload['temperature'] != temperature or images is not None
                    or payload['messages'][1]['content'][0] != {'type': 'text', 'text': 'Question: '+case['question']+'\n\n'+prompt}):
                raise ValueError('Frozen scheduler/prompt replay differs: '+str(rid))
            if rid not in gen_bodies:
                raise UnknownOutcome('Recorded request unresolved: '+str(rid))
            return API.unpack(gen_bodies[rid], rid, call['cached'], list(pages), start['images'])

    def logical_replay():
        seen, bounds, replayed = set(), {}, 0
        for key, result in result_by.items():
            case = case_by[key[0]]
            if result['plan_sha256'] != ph or result['case_sha256'] != digest(case) or result['pdf_sha256'] != case['pdf_sha256']:
                raise ValueError('Result identity differs: ' + repr(key))
            calls = result['logical_calls']
            images = sum(len(c.get('images') or []) for c in calls)
            if len(calls) > 7 or images > 10:
                raise ValueError('Per-arm logical budget exceeded: ' + repr(key))
            bounds[str(key)] = dict(calls=len(calls), image_instances=images)
            for call in calls:
                rid = call['request_id']; seen.add(rid)
                if rid not in gs or gs[rid]['sample_id'] != key[0] or call['pages'] != gs[rid]['pages']:
                    raise ValueError('Logical call is not bound to its physical request')
                if call.get('outcome') == 'unknown':
                    if rid in gen_bodies:
                        raise ValueError('Unknown logical request has received response')
                    continue
                parsed = API.unpack(gen_bodies[rid], rid, call['cached'], call['pages'], gs[rid]['images'])
                for field in ('images', 'usage', 'usage_valid', 'finish_reason'):
                    if call.get(field) != parsed[field]:
                        raise ValueError('Logical raw-response metadata differs: '+field)
            if 'error' not in result:
                prefix = GenerationReplay(case, calls[:2])
                initial = explore.shared(case, prefix)
                replay = GenerationReplay(case, calls[2:])
                output = explore.run(case, replay, key[1], initial)
                if prefix.index != 2 or replay.index != len(calls)-2 or any(result.get(k) != v for k, v in output.items()):
                    raise ValueError('Frozen shared/scheduler/parser/result replay differs: ' + repr(key))
                if result['predicted_answer'] != output['answer'] or result['execution_status'] != ('success' if output['valid'] else 'failed'):
                    raise ValueError('Raw final parser to result answer differs')
                replayed += 1
            elif result.get('valid') or result.get('predicted_answer') != '':
                raise ValueError('Execution error acquired an answer')
        if seen != set(gs):
            raise ValueError('Physical requests missing from logical accounting: '+repr(sorted(set(gs)-seen)))
        for sid in case_by:
            group = [result_by[(sid, a)] for a in plan['arms'] if (sid, a) in result_by]
            successful = [r for r in group if r.get('error', {}).get('stage') != 'shared_prefix']
            if successful:
                ids = [[c['request_id'] for c in r['logical_calls'][:2]] for r in successful]
                if any(x != ids[0] for x in ids) or any([c['stage'] for c in r['logical_calls'][:2]] != ['shared_plan', 'shared_read'] for r in successful):
                    raise ValueError('Shared prefix is not counted once per arm and physically shared')
        audit.check('logical_budgets_shared_billing_and_full_generation_replay', True,
                    arm_results=len(result_by), fully_replayed_results=replayed,
                    max_calls=max([b['calls'] for b in bounds.values()], default=0),
                    max_image_instances=max([b['image_instances'] for b in bounds.values()], default=0),
                    referenced_physical_requests=len(seen))
        audit.metrics['logical_arm_case_budgets'] = bounds
        all_calls = [c for r in results for c in r['logical_calls']]
        audit.metrics['all_executed_logical_cost'] = dict(logical_calls=len(all_calls),
            image_instances=sum(len(c.get('images') or []) for c in all_calls),
            pixels=sum(i['pixels'] for c in all_calls for i in (c.get('images') or [])),
            usage=usage_totals([c.get('usage') if c.get('usage_valid') else None for c in all_calls], len(all_calls)))
    audit.section('logical_generation_replay', logical_replay)

    judge_payloads, judge_responses = {}, {}
    from src.t053 import judge as standing
    from src.t062 import judge as grading

    def judge_wire():
        for rid, start in sorted(js.items()):
            payload = json.loads(gzip.decompress(checked_bytes(start['request'])))
            if digest(payload) != start['payload_sha256'] or set(payload) != {'model', 'messages', 'max_tokens', 'temperature'} or payload['model'] != standing.MODEL or payload['max_tokens'] != 512 or payload['temperature'] != 0:
                raise ValueError('Standing judge wire/configuration drift: '+str(rid))
            judge_payloads[rid] = payload
            end = jn.get(rid)
            if end is None:
                continue
            if end.get('label') != start['label']:
                raise ValueError('Judge start/end identity differs')
            if 'response' in end:
                data = checked_bytes(end['response'])
                if end.get('outcome') == 'received':
                    response = standing.inspect_response(data, end['status_code'])
                    if response['usage'] != end.get('usage'):
                        raise ValueError('Judge raw usage differs')
                    judge_responses[rid] = response
        audit.check('standing_raw_wire_hashes_and_config', True, physical_requests=len(js), received=len(judge_responses))
    audit.section('standing_wire', judge_wire)
    audit.metrics['physical_judge_usage'] = usage_totals([r['usage'] for r in judge_responses.values()], len(js))

    def standing_replay():
        truth = unique(rows(plan['truth_path']), lambda c: c['sample_id'])
        request_by_label = unique(list(js.values()), lambda e: e['label'])
        replayed, unknown, failed = 0, [], []
        for key, result in result_by.items():
            grading.validate_result(result, case_by, ph)
            label = label_by.get(key)
            if label is None:
                unknown.append(list(key)); continue
            grading.validate_judgment(label, result, truth[key[0]], ph)
            if not result['outcome_known']:
                if label.get('score') is not None or label.get('unresolved_judge') is not True or label.get('judgment_source') != 'generation_unknown':
                    raise ValueError('Unknown generation converted into a score')
            if label.get('unresolved_judge') is True:
                if label.get('score') is not None:
                    raise ValueError('Unknown standing outcome converted into zero')
                unknown.append(list(key)); continue
            if result['execution_status'] == 'failed':
                if label.get('score') != 0 or not result['outcome_known']:
                    raise ValueError('Known failure overlay differs')
                failed.append(list(key)); continue
            start = request_by_label.get(label['cache_identity'])
            if start is None or start['request_id'] not in judge_responses:
                raise ValueError('Settled label lacks a received physical judge request')
            rid = start['request_id']; response = judge_responses[rid]
            expected_ids = [rid] if label['judgment_source'] == 'standing_evaluator' else []
            if label['judge_request_ids'] != expected_ids:
                raise ValueError('Cached/direct label request accounting differs')

            class Replay:
                calls = 0

                def create(self, **payload):
                    self.calls += 1
                    if payload != judge_payloads[rid]:
                        raise ValueError('Standing evaluator replay payload differs')
                    return standing.objectify(response['body'])

            replay = Replay()
            with contextlib.redirect_stdout(io.StringIO()):
                raw = standing.evaluate(truth[key[0]], result['predicted_answer'], replay)
            if replay.calls != 1 or raw != label['raw_judgment'] or raw['score'] != label['score']:
                raise ValueError('Standing raw response/evaluator/label replay differs: '+repr(key))
            replayed += 1
        audit.check('standing_offline_replay_and_unknown_policy', True, replayed_labels=replayed,
                    known_execution_failure_zero=failed, unresolved_labels=unknown,
                    network_clients_created=0, private_truth_used_only_for_offline_replay=True)
        audit.pending += [('label', x) for x in unknown]
    audit.section('standing_evaluator_replay', standing_replay)

    def summary_metrics():
        import numpy as np
        summary = json.loads((OUT/'summary.json').read_text())
        if stopped_at_interface:
            if summary.get('status') not in ('STOPPED_AT_INTERFACE', 'INCOMPLETE'):
                raise ValueError('Interface stop acquired a complete/formal efficacy status')
            if summary.get('effectiveness', 'NOT_EVALUATED') != 'NOT_EVALUATED':
                raise ValueError('Formal effectiveness was evaluated after interface stop')
            for name, comparison in summary.get('comparisons', {}).items():
                if comparison.get('complete') or any(k in comparison for k in ('delta_pp', 'paired_pdf_bootstrap_95ci_pp')):
                    raise ValueError('Formal paired comparison was reported despite no formal executions: '+name)
            audit.check('interface_summary_retains_unevaluated_formal_effectiveness', True,
                        summary_status=summary['status'], formal_generated=0, formal_target=48,
                        effectiveness='NOT_EVALUATED', bootstrap='NOT_EVALUATED')
            interface = json.loads((OUT/'interface_summary.json').read_text())
            expected_scalars = dict(plan_sha256=ph, status='STOPPED_AT_INTERFACE',
                executed_outputs_settled=True, effectiveness='NOT_EVALUATED',
                formal_cases_executed=0, formal_cases_planned=16, smoke_cases=2,
                generated_results=len(results), settled_labels=len(labels),
                known_execution_failures=sum(r.get('known_execution_failure', False) for r in results),
                physical_generation=len(gs), physical_received=len(gen_bodies),
                physical_unknown=len(gs)-len(gen_bodies), physical_judge_requests=len(js),
                usage_valid=g_usage['unknown_records'] == 0, physical_usage=g_usage['totals'],
                gate=gate, comparisons_evaluated=False)
            if any(interface.get(k) != value for k, value in expected_scalars.items()):
                raise ValueError('Interface summary status, accounting or denominator differs')
            for arm in plan['arms']:
                records = [r for r in results if r['arm'] == arm]
                calls = [c for r in records for c in r['logical_calls']]
                expected_cost = dict(logical_calls=len(calls), images=sum(len(c.get('images') or []) for c in calls),
                                     pixels=sum(i['pixels'] for c in calls for i in (c.get('images') or [])))
                for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    values = [(c.get('usage') or {}).get(field) if usage_valid(c.get('usage')) and c.get('usage_valid') else None for c in calls]
                    good = [v for v in values if type(v) is int]
                    expected_cost[field] = sum(good) if len(good) == len(values) else None
                    expected_cost[field+'_unknown'] = len(values)-len(good)
                expected_arm = dict(interface_correct=sum(l['score'] for l in labels if l['arm'] == arm),
                    interface_n=len(records), valid=sum(r['valid'] for r in records),
                    early_merge=sum(r['mechanism']['early_merge'] for r in records),
                    accepted_records=sum(len(r['mechanism']['observations']) for r in records), cost=expected_cost)
                if interface['arms'][arm] != expected_arm:
                    raise ValueError('Interface arm cost/parser/score summary differs: '+arm)
            audit.check('interface_summary_counts_and_actual_cost_reproduced', True,
                        generated_results=len(results), physical_generation=len(gs), physical_judge_requests=len(js),
                        logical_calls=sum(len(r['logical_calls']) for r in results),
                        physical_usage=g_usage['totals'], settled_labels=len(labels))
            audit.metrics['comparisons'] = 'NOT_EVALUATED'
            return
        formal = [c for c in cases if c['split'] == 'formal']
        rng = np.random.default_rng(plan['seed'])
        comparisons = {}
        for lhs, rhs in [('dynamic', 'dedup'), ('dynamic', 'static'), ('static', 'dedup')]:
            settled = all((c['sample_id'], a) in label_by and label_by[(c['sample_id'], a)].get('unresolved_judge') is False and type(label_by[(c['sample_id'], a)].get('score')) is int for c in formal for a in (lhs, rhs))
            expected = {'complete': settled}
            if settled:
                delta = np.array([label_by[(c['sample_id'], lhs)]['score']-label_by[(c['sample_id'], rhs)]['score'] for c in formal])
                boot = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)*100
                expected.update(wins=int((delta == 1).sum()), losses=int((delta == -1).sum()), net=int(delta.sum()),
                                delta_pp=float(delta.mean()*100), paired_pdf_bootstrap_95ci_pp=np.quantile(boot, [.025, .975]).tolist())
            name = lhs+' - '+rhs; comparisons[name] = expected
            if summary['comparisons'][name] != expected:
                raise ValueError('Paired bootstrap/comparison differs: '+name)
        for arm in plan['arms']:
            group = [result_by[(c['sample_id'], arm)] for c in formal if (c['sample_id'], arm) in result_by]
            calls = [call for r in group for call in r['logical_calls']]
            expected_cost = dict(logical_calls=len(calls), images=sum(len(c.get('images') or []) for c in calls),
                                 pixels=sum(i['pixels'] for c in calls for i in (c.get('images') or [])))
            for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                values = [(c.get('usage') or {}).get(field) if usage_valid(c.get('usage')) and c.get('usage_valid') else None for c in calls]
                good = [v for v in values if type(v) is int]
                expected_cost[field] = sum(good) if len(good) == len(values) else None
                expected_cost[field+'_unknown'] = len(values)-len(good)
            if summary['arms'][arm]['cost'] != expected_cost:
                raise ValueError('Logical arm cost differs: '+arm)
            correct = sum(label_by[(c['sample_id'], arm)]['score'] for c in formal) if summary['arms'][arm]['complete'] else None
            if summary['arms'][arm]['correct'] != correct:
                raise ValueError('Correct-answer denominator differs: '+arm)
        if summary['physical_generation']['requests'] != len(gs) or summary['physical_judge_requests'] != len(js):
            raise ValueError('Summary physical request totals differ')
        if summary['physical_generation']['usage'] != g_usage['totals']:
            raise ValueError('Reported physical token total is not valid; use audit-derived null/unknown totals')
        all_known = len(result_by) == len(expected_keys) and len(label_by) == len(expected_keys) and all(l.get('unresolved_judge') is False and type(l.get('score')) is int and l['score'] in (0, 1) for l in labels) and not generation_pending and not judge_pending
        if (summary['status'] == 'COMPLETE') != all_known:
            raise ValueError('Summary settlement status differs')
        audit.check('denominators_cost_and_paired_bootstrap_reproduced', True, comparisons=comparisons,
                    formal_pdf_pairs=len(formal), bootstrap_draws=10000, summary_status=summary['status'])
        audit.metrics['comparisons'] = comparisons
    audit.section('summary_recalculation', summary_metrics)

    def owner_release():
        state = json.loads((OUT/'workflow_state.json').read_text())
        release = json.loads((art/'services/reader/server_released.json').read_text())
        live = [int(pid) for pid, ticks in release.get('observed_owned_processes', {}).items() if process_identity_live(pid, ticks)]
        owner_path = Path('/proc')/str(state.get('owner_pid'))/'cmdline'
        owner_alive = owner_path.exists() and b'src.t062.runtime' in owner_path.read_bytes()
        ok = (release.get('plan_sha256') == ph and release.get('released') is True and not live and not owner_alive
              and state.get('plan_sha256') == ph and state.get('owner_exit_code') == 0 and state.get('release_verified') is True
              and 'finished_unix' in state)
        audit.check('owner_exited_and_owned_descendants_released', ok, live_owned_pids=live,
                    owner_runtime_still_alive=owner_alive, owner_exit_code=state.get('owner_exit_code'),
                    release_reason=release.get('release_reason'), release_unix=release.get('ended_unix'),
                    workflow_status=state.get('status'))
        judge_stage = next((s for s in state.get('stages', []) if s['name'] == 'judge'), None)
        if judge_stage:
            audit.check('standing_started_after_verified_release', judge_stage['started_unix'] >= release['ended_unix'])
        audit.check('physical_standing_started_after_release', all(e['unix'] >= release['ended_unix'] for e in js.values()))
    audit.section('owner_release', owner_release)

    artifact = dict(experiment='T062', audit_kind='independent_cpu_closeout_replay', audit_unix=time.time(),
                    audit_script_sha256=sha(__file__), plan_sha256=ph,
                    status='FAIL' if audit.failures else 'INCOMPLETE' if audit.pending else 'PASS_PROTOCOL_STOP' if stopped_at_interface else 'PASS',
                    failures=audit.failures, unresolved=audit.pending, checks=audit.checks, metrics=audit.metrics,
                    safety=dict(model_calls=0, judge_calls=0, gpu_queries=0, frozen_files_changed=0),
                    errata=['Frozen protocol says six formal PDFs lack native text; actual empty-native cohort is one smoke and five formal.'],
                    limits=['Literal-source heuristics do not certify semantic sufficiency; separate source_review.json remains required.',
                            'Full preparation extraction elapsed time was not independently recorded; it is not treated as zero.'])
    target = OUT/'closeout_audit.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(artifact, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    temporary.replace(target)
    print(json.dumps(dict(path=str(target), status=artifact['status'], failures=audit.failures,
                          unresolved_count=len(audit.pending), checks=len(audit.checks)), ensure_ascii=False))
    return 0 if artifact['status'] in ('PASS', 'PASS_PROTOCOL_STOP') else 1


if __name__ == '__main__':
    raise SystemExit(main())
