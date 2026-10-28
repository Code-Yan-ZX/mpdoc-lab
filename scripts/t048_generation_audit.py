"""Read-only physical-wire/replay audit; this script never constructs a client.

--split interface checks the twelve inherited interface records before formal
work. --split all additionally requires all 332 B/D records and no unsettled
new request, and writes the exact-snapshot receipt required by T048 analysis.
PASS means record consistency, never retroactive T045 input coverage or SOTA.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t048.common import ART, OUT, ARMS, COST_FIELDS, OUTCOME_FIELDS, FINAL_EXTRACTION_FIELDS
from src.t048.common import digest, encoded, sha, rows, save, load_frozen, usage_cost

OLD_OUT = ROOT / 'research/results/T045'
DEADLINE = 1793310344
INTERRUPTED = {('B_doclens', 'mmlb-1086'): '93695745f94448cdbcbd16c4a4fc3703',
               ('D_docpilot', 'mmlb-0495'): '928d272f28694fa5ae04d32bee40ff70'}


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Nonfinite JSON number: ' + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def wire(spec):
    if sha(spec['path']) != spec['sha256']:
        raise ValueError('Stored wire bytes changed: ' + spec['path'])
    data = gzip.decompress(Path(spec['path']).read_bytes())
    if hashlib.sha256(data).hexdigest() != spec['decoded_sha256']:
        raise ValueError('Decoded wire bytes changed: ' + spec['path'])
    value = strict_json(data)
    if data != encoded(value):
        raise ValueError('Wire is not the original canonical JSON')
    return value


def index_events(events):
    starts, ends = {}, {}
    for event in events:
        target = starts if event.get('event') == 'start' else ends if event.get('event') == 'end' else None
        rid = event.get('request_id')
        if target is None or not isinstance(rid, str) or not rid or rid in target:
            raise ValueError('Duplicate or malformed physical event')
        target[rid] = event
    for rid, end in ends.items():
        if rid not in starts or any(end.get(k) != v for k, v in starts[rid].items() if k not in ('event', 'unix')):
            raise ValueError('Terminal receipt changed its original request identity')
    return starts, ends


def empty_cost():
    return {key: [] if key == 'request_ids' else 0 for key in COST_FIELDS}


def total_cost(values):
    result = empty_cost()
    for value in values:
        for key in COST_FIELDS:
            result[key] += value[key]
    return result


def cost_equal(actual, expected):
    if not isinstance(actual, dict) or set(actual) != set(COST_FIELDS):
        return False
    return all(math.isclose(actual[k], expected[k], rel_tol=1e-10, abs_tol=1e-6)
               if k == 'model_http_seconds' else actual[k] == expected[k] for k in COST_FIELDS)


def projected_outcome(record):
    result = {key: record[key] for key in OUTCOME_FIELDS if key in record}
    if isinstance(result.get('final_extraction'), dict):
        result['final_extraction'] = {k: result['final_extraction'][k] for k in FINAL_EXTRACTION_FIELDS
                                      if k in result['final_extraction']}
    return result


class Audit:
    def __init__(self, split):
        self.split, self.errors = split, []
        self.wires_checked = 0
        self.replacement_ids = []

    def require(self, condition, reason):
        if not condition:
            raise ValueError(reason)

    def physical(self, start, end, case, *, new=False, ph=None):
        self.require(start['sample_id'] == case['sample_id'] and start['split'] == case['split']
                     and start['arm'] in ARMS and start['seed'] == case['seed'], 'Physical case/seed identity differs')
        request = wire(start['request']); self.wires_checked += 1
        self.require(digest(request) == start['payload_sha256'], 'Actual request payload SHA differs')
        self.require(request.get('model') == 'docmemo-model' and request.get('seed') == case['seed']
                     and request.get('max_tokens') == 16384 and request.get('stream') is False
                     and request.get('chat_template_kwargs', {}).get('enable_thinking') is False
                     and type(request.get('n', 1)) is int and request.get('n', 1) == start['n']
                     and 1 <= start['n'] <= 8, 'Actual backbone, decoding envelope or candidate count drifted')
        if new:
            self.require(start['plan_sha256'] == ph and start.get('sdk_max_retries') == 0
                         and start['unix'] < DEADLINE, 'New request config, hidden retry or deadline drift')
            self.require(end.get('outcome') != 'received' or end.get('status_code', 0) < 500,
                         'New HTTP5xx is a service interruption, never a scored method failure')
        images = []
        for message in request['messages']:
            if isinstance(message.get('content'), list):
                for part in message['content']:
                    if part.get('type') == 'image_url':
                        import base64
                        url = part['image_url']['url']
                        self.require(url.startswith('data:'), 'Remote image is not a bound inline input')
                        value = base64.b64decode(url.split(',', 1)[1], validate=True)
                        images.append(dict(bytes=len(value), sha256=hashlib.sha256(value).hexdigest()))
        self.require(images == start['images'] and len(images) == start['image_count'], 'Actual image receipt differs')
        body = None
        if end['outcome'] == 'received':
            body = wire(end['response']); self.wires_checked += 1
            choices = body.get('choices', []) if isinstance(body, dict) else []
            choices = choices if isinstance(choices, list) else []
            self.require(end.get('usage') == body.get('usage') and
                         end.get('finish_reasons', []) == [c.get('finish_reason') for c in choices if isinstance(c, dict)],
                         'Raw response usage or completion finish reasons differ')
            if 'choices_count' in end:
                self.require(end['choices_count'] == len(choices), 'Observed generated candidate count differs')
        else:
            self.require(not new and end['outcome'] == 'unknown' and start['request_id'] in INTERRUPTED.values(),
                         'A new, pending or undeclared unknown cannot become a scored record')
            choices = []
            self.require(end.get('usage') is None and 'response' not in end, 'Original unknown gained fabricated usage/response')
        cost = dict(calls=1, **usage_cost(body.get('usage') if body else None),
                    image_exposures=len(images) * start['n'], image_blocks_sent=len(images),
                    model_http_seconds=end['seconds'], request_ids=[start['request_id']],
                    requested_candidates=start['n'], generated_candidates=len(choices),
                    length_choices=sum(c.get('finish_reason') == 'length' for c in choices if isinstance(c, dict)))
        return body, cost

    def terminal(self, result, trace, logical, starts, bodies):
        for key in OUTCOME_FIELDS:
            if key in result or key in trace:
                self.require(result.get(key) == trace.get(key), 'Result/trace outcome differs: ' + key)
        if 'raw_final_response' not in trace:
            self.require(result['execution_status'] == 'failed' and not result['predicted_answer']
                         and bool(trace.get('error_type')) and bool(trace.get('error_traceback')),
                         'Missing native terminal is not a recorded known execution exception')
            return
        arm = result['arm']
        suffix = 'answer_generation' if arm == 'D_docpilot' else 'Adjudicator'
        candidates = [rid for rid in logical if starts[rid]['stage'].endswith(suffix)]
        actual = [(c['message'].get('content') or '', c.get('finish_reason'))
                  for rid in candidates for c in bodies[rid]['choices']]
        raw, finish = trace['raw_final_response'], trace['final_finish_reason']
        self.require((raw, finish) in actual or not candidates and not raw and finish is None,
                     'Native final is not present in an actual returned model completion')
        if arm == 'B_doclens':
            from src.t021_revision.response import extract_final
            final = extract_final(raw, finish_reason=finish)
            self.require(final == trace['final_extraction'] and final['answer'] == result['predicted_answer']
                         and result['execution_status'] == ('success' if final['status'] == 'success' else 'failed'),
                         'DocLens final parser replay differs')
        else:
            last = bodies[candidates[-1]]['choices'][0] if candidates else {}
            self.require((last.get('message', {}).get('content') or '') == raw and last.get('finish_reason') == finish,
                         'DocPilot raw final is not its last answer generation')
            native = trace['state'].get('candidate_answer')
            self.require(native == trace['final_extraction']['native_candidate']
                         and (native.get('answer', '') if native else '') == result['predicted_answer'],
                         'DocPilot native candidate state differs')
            calls = trace['calls']
            self.require(len(calls) == len(logical), 'DocPilot logical model calls were duplicated, discarded or counted as physical replays')
            for call, rid in zip(calls, logical):
                self.require(call['stage'] == starts[rid]['stage'] and call.get('response') == bodies[rid],
                             'DocPilot logical call does not bind its actual returned response')
            settings = trace['settings']
            self.require(trace['model'] == 'Qwen3.5-9B' and settings['max_steps'] == 16
                         and settings['max_tokens'] == 16384 and settings['enable_thinking'] is False,
                         'DocPilot native settings drifted')
        self.require((result['execution_status'] == 'success') == bool(result['predicted_answer']), 'Native execution status differs')

    def run(self):
        paths = [OUT/'generation_requests.jsonl'] + [OUT/'arms'/arm/'results.jsonl' for arm in ARMS]
        watched = paths + [OUT/'generation_budget.json', OLD_OUT/'generation_requests.jsonl'] + [OLD_OUT/'arms'/arm/'results.jsonl' for arm in ARMS]
        before = {str(p):sha(p) if p.exists() else None for p in watched}
        plan, ph, cases = load_frozen()
        self.require(plan['deadline_unix'] == DEADLINE and plan['original_generation_physical_calls'] == 2950,
                     'Original scientific limits were reset')
        public = {c['sample_id']:c for c in cases}
        old_events = rows(plan['artifacts']['original_generation_requests']['path'])
        self.require(digest(old_events) == digest(rows(OLD_OUT/'generation_requests.jsonl')), 'Original journal was changed')
        old_s, old_e = index_events(old_events)
        new_s, new_e = index_events(rows(OUT/'generation_requests.jsonl'))
        self.require(self.split != 'interface' or not new_s,
                     'All twelve interface records are inherited; no new HTTP may precede this gate')
        self.require(len(old_s) == len(old_e) == 2950 and len(old_s)+len(new_s) <= 9000,
                     'Old unknowns disappeared or total physical 9000 cap exceeded')
        self.require(new_s.keys() == new_e.keys(), 'New requests remain pending or have unmatched replies')
        self.require(not set(old_s) & set(new_s), 'A new physical call reused an old request identity')
        if new_s:
            anchor = strict_json((OUT/'generation_budget.json').read_bytes())
            self.require(anchor['plan_sha256'] == ph and anchor['reserved'] == len(new_s)
                         and anchor['journal_sha256'] == sha(OUT/'generation_requests.jsonl'), 'Cumulative budget anchor drifted')
        original_unknown = {rid for rid,e in old_e.items() if e['outcome'] != 'received'}
        self.require(original_unknown == set(INTERRUPTED.values()), 'Original unknown set changed')
        references = {(r['arm'],r['sample_id']):r for arm in ARMS for r in rows(OLD_OUT/'arms'/arm/'results.jsonl')}
        results = {(r['arm'],r['sample_id']):r for p in paths[1:] for r in rows(p)}
        self.require(len(results) == sum(len(rows(p)) for p in paths[1:]), 'Duplicate recovery result')
        selected = [c for c in cases if self.split == 'all' or c['split'] == 'interface']
        expected = {(arm,c['sample_id']) for arm in ARMS for c in selected}
        self.require(expected <= results.keys(), 'Selected interface/cohort results are incomplete')
        self.require(all(arm in ARMS and sid in public for arm,sid in results), 'Foreign result identity')
        checked = Counter(); linked = []
        for arm,sid in sorted(expected):
            case, result = public[sid], results[arm,sid]
            self.require(all(result.get(k) == v for k,v in dict(arm=arm,sample_id=sid,split=case['split'],
                         pdf_sha256=case['pdf_sha256'],input_sha256=case['input_sha256'],plan_sha256=ph).items()), 'Result identity differs')
            self.require(result.get('outcome_known') is True and result['execution_status'] in ('success','failed'), 'Unknown result cannot be scored')
            old_result = references.get((arm,sid)); source = case['source_status'][arm]
            old_ids = (old_result['request_ids'] if old_result else
                       [rid for rid,s in sorted(old_s.items(),key=lambda x:x[1]['step']) if s['arm']==arm and s['sample_id']==sid])
            new_ids = [rid for rid,s in sorted(new_s.items(),key=lambda x:x[1]['step']) if s['arm']==arm and s['sample_id']==sid]
            self.require(len(old_ids)+len(new_ids) <= 64, 'Original per-case 64 cap excludes unknown or replacement')
            bodies, costs_old, costs_new = {}, [], []
            starts = dict(old_s,**new_s)
            for rid in old_ids + new_ids:
                s,e = (old_s[rid],old_e[rid]) if rid in old_s else (new_s[rid],new_e[rid])
                body,cost = self.physical(s,e,case,new=rid in new_s,ph=ph)
                bodies[rid]=body
                (costs_old if rid in old_s else costs_new).append(cost)
            reference_cost,new_cost = total_cost(costs_old),total_cost(costs_new)
            full_cost=total_cost([reference_cost,new_cost])
            self.require(cost_equal(result['reference_cost'],reference_cost) and cost_equal(result['new_cost'],new_cost)
                         and all(math.isclose(result[k],full_cost[k],rel_tol=1e-10,abs_tol=1e-6)
                                 if k=='model_http_seconds' else result[k]==full_cost[k] for k in COST_FIELDS), 'Actual inherited/new/full physical cost differs')
            logical=[rid for rid in old_ids+new_ids if bodies[rid] is not None and
                     (old_e if rid in old_e else new_e)[rid].get('status_code')==200
                     and len(bodies[rid].get('choices',[]))==starts[rid]['n']]
            self.require(result['logical_request_ids']==logical and result['new_request_ids']==new_ids
                         and result['reference_request_ids']==old_ids, 'Logical replay and physical request identities differ')
            self.require(result['new_http_calls']==len(new_ids) and result['reused_http_calls']==len(old_ids), 'New/reused physical partition differs')
            if old_result is not None:
                self.require(source==result['generation_source']=='reference_reuse' and not new_ids
                             and projected_outcome(result)==projected_outcome(old_result), 'Completed original outcome was changed or rerun')
                self.require(result['old_unknown_request_ids']==[] and result['prior_unknown_http_calls']==0, 'Completed result acquired an unknown')
                terminal_result=old_result
            else:
                terminal_result=result
                if (arm,sid) in INTERRUPTED:
                    unknown=INTERRUPTED[arm,sid]
                    self.require(source=='replay_unknown' and result['generation_source']=='technical_continuation'
                                 and result['old_unknown_request_ids']==[unknown] and result['prior_unknown_http_calls']==1
                                 and result['replayed_http_calls']==len(old_ids)-1, 'Interrupted prefix or unknown cost was discarded')
                    replacements=[rid for rid in new_ids if new_s[rid].get('replaces_unknown_request_id')]
                    self.require(len(replacements)==1 and replacements[0]==new_ids[0], 'Unknown replaced more than once or after a new branch')
                    fresh,old=new_s[replacements[0]],old_s[unknown]
                    self.require(fresh['replaces_unknown_request_id']==unknown and fresh['technical_replacement'] is True
                                 and all(fresh[k]==old[k] for k in ('payload_sha256','stage','attempt','n','seed'))
                                 and fresh['logical_step']==old['step'], 'Technical replacement changed the original actual payload/control flow')
                    self.replacement_ids.append(replacements[0])
                else:
                    self.require(source=='new_generation' and result['generation_source']=='new_http' and not old_ids
                                 and result['old_unknown_request_ids']==[] and result['prior_unknown_http_calls']==0, 'Unstarted case gained an inherited or replacement call')
                for index,rid in enumerate(new_ids):
                    self.require(new_s[rid]['step']==len(old_ids)+index+1 and
                                 (new_s[rid].get('replaces_unknown_request_id') is not None)==(index==0 and (arm,sid) in INTERRUPTED),
                                 'New physical steps/replacement count changed')
            self.require(sha(terminal_result['trace_path'])==terminal_result['trace_sha256'], 'Actual generation trace changed')
            trace=strict_json(Path(terminal_result['trace_path']).read_bytes())
            self.terminal(terminal_result,trace,logical,starts,bodies)
            linked.extend(new_ids);checked[arm]+=1
        if self.split=='all':
            self.require(set(linked)==set(new_s) and len(linked)==len(set(linked)), 'Unattributed or double-attributed new physical request')
            self.require(len(results)==332 and checked==Counter({arm:166 for arm in ARMS}), 'Complete recovery requires 332 records')
        from src.t048.namespace import verify_host_unchanged
        host=verify_host_unchanged(strict_json(Path(plan['namespace_spec']['path']).read_bytes()))
        after={str(p):sha(p) if p.exists() else None for p in watched}
        self.require(before==after, 'Outputs changed during independent audit')
        bound={str(p):sha(p) if p.exists() else None for p in paths}
        return dict(version=1,experiment='T048',plan_sha256=ph,passed=True,errors=[],split=self.split,
                    scope='record_consistency_only',reviewed_unix=time.time(),auditor_sha256=sha(__file__),
                    bound_output_sha256=bound,checked_results=dict(checked),stored_wires_checked=self.wires_checked,
                    original_physical_http_calls=len(old_s),new_physical_http_calls=len(new_s),
                    total_physical_http_calls_including_original=len(old_s)+len(new_s),
                    original_unknown_requests=sorted(original_unknown),technical_replacement_request_ids=self.replacement_ids,
                    old_completed_outcomes_reused_without_selection=True,host_inputs=host,
                    original_T045_D_prelaunch_input_coverage_complete=False,
                    limitations=['Original T045 DocPilot content JSON prelaunch binding gap remains unchanged.',
                                 'Native algorithm exceptions are retained as recorded execution failures; unknown transport outcomes never become zero.',
                                 'Raw final/state/cost consistency is not a claim of answer correctness, evidence faithfulness, novel method, or external SOTA.'],
                    model_api_calls=0,judge_api_calls=0,service_actions=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=('interface','all'),default='all')
    args=parser.parse_args()
    audit=Audit(args.split)
    try:receipt=audit.run()
    except (OSError,ValueError,RuntimeError,KeyError,TypeError,IndexError) as exc:
        receipt=dict(version=1,experiment='T048',passed=False,split=args.split,scope='record_consistency_only',
                     errors=[str(exc)],auditor_sha256=sha(__file__),model_api_calls=0,judge_api_calls=0,
                     original_T045_D_prelaunch_input_coverage_complete=False)
    path=OUT/('generation_audit_interface.json' if args.split=='interface' else 'generation_audit.json')
    save(path,receipt)
    print(json.dumps({k:receipt[k] for k in ('passed','errors','split')}))
    return 0 if receipt['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
