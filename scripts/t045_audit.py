"""Offline T045 artifact audit. Never creates a model client or re-judges an answer.

Run with the mpdoc Python environment. --progress permits unfinished work and
writes /tmp/T045_audit_progress.json. --final requires all 6 * (6 + 160)
generations and settled judgments, and writes research/results/T045/final_audit.json.
Both modes read every referenced byte, including image request wires. The final
mode also rejects any journal/result change during its audit. No frozen input is
written. Judge replay supplies the recorded response to the original evaluator's
pure functions; it does not ask a model for a new decision.
"""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
ART = Path('/home/yzx/doct/artifacts/T045')
OUT = ROOT / 'research/results/T045'
ARMS = ('A_sd', 'B_doclens', 'C_hybrid', 'D_docpilot', 'E_plain', 'F_context')
EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
BASELINE_RECEIPT_SHA = '73f7d3abe702d1e412e716fbd9ef31bec070e7e4815bdc85a87d6098190e079e'


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class ReplayMismatch(BaseException):
    """Must escape the standing evaluator's broad `except Exception`."""


class ReplayClient:
    def __init__(self, payload, body):
        self.payload, self.body, self.calls = payload, body, 0

    def create(self, **payload):
        self.calls += 1
        if payload != self.payload:
            raise ReplayMismatch('Original evaluator reconstructed a different judge request')
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=c['message'].get('content')),
            finish_reason=c.get('finish_reason')) for c in self.body['choices']])


def evaluator_functions(path):
    """Compile the unchanged pure evaluator functions without importing clients."""
    names = {'normalize_pages', 'get_item_doc_question', 'get_item_evidence_pages',
             'resolve_ground_truth_row', 'evaluate_response',
             'extract_answer_from_original', 'process_item'}
    tree = ast.parse(Path(path).read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in names]
    if {node.name for node in selected} != names:
        raise ValueError('Standing evaluator pure-function set changed')
    namespace = {'ast': ast, 'json': json, 'logger': logging.getLogger('t045.audit')}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def valid_judgment(raw):
    if not raw or raw.get('error'):
        return False
    try:
        explanation = json.loads(raw['explanation'])
    except (ValueError, TypeError, KeyError):
        return False
    score = explanation.get('binary_correctness') if isinstance(explanation, dict) else None
    return (type(score) in (int, float) and score in (0, 1) and
            type(raw.get('score')) in (int, float) and raw.get('score') == score)


class Audit:
    def __init__(self, final=False):
        self.final = final
        self.errors, self.pending, self.warnings = [], [], []
        self.snapshots, self.hashes, self.wires, self.file_stats = {}, {}, {}, {}
        self.started = time.time()
        self.report = {'mode': 'final' if final else 'progress',
                       'started_unix': self.started, 'script_sha256': sha(__file__),
                       'network_calls': 0, 'new_judge_decisions': 0}

    def check(self, condition, code, **details):
        if not condition:
            self.errors.append(dict(code=code, **details))
        return bool(condition)

    def incomplete(self, condition, code, **details):
        if not condition:
            (self.errors if self.final else self.pending).append(dict(code=code, **details))

    def filehash(self, path):
        path = str(Path(path))
        if path not in self.hashes:
            self.hashes[path] = sha(path)
            stat = Path(path).stat()
            self.file_stats[path] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return self.hashes[path]

    def checkhash(self, path, expected, code):
        path = Path(path)
        if self.check(path.is_file(), code + '_missing', path=str(path)):
            return self.check(self.filehash(path) == expected, code, path=str(path), expected=expected,
                              actual=self.filehash(path))
        return False

    def json(self, path):
        path = Path(path)
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if path == OUT / 'request_budget.json':
            # This is allowed to advance during a progress audit.
            self.snapshots[str(path)] = actual
        else:
            self.check(actual == self.hashes.get(str(path), actual), 'json_changed_since_hash', path=str(path))
            self.hashes[str(path)] = actual
            stat = path.stat()
            self.file_stats[str(path)] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return json.loads(raw)

    def rows(self, path):
        path = Path(path)
        if not path.exists():
            self.snapshots[str(path)] = None
            return []
        data = path.read_bytes()
        self.snapshots[str(path)] = hashlib.sha256(data).hexdigest()
        if data and not data.endswith(b'\n'):
            self.incomplete(False, 'incomplete_jsonl_tail', path=str(path))
            data = data[:data.rfind(b'\n') + 1]
        return [json.loads(line) for line in data.splitlines() if line.strip()]

    def wire(self, spec):
        path = Path(spec['path'])
        raw = path.read_bytes()
        compressed_sha = hashlib.sha256(raw).hexdigest()
        self.check(compressed_sha == spec['sha256'], 'wire_compressed_sha', path=str(path))
        decoded = gzip.decompress(raw)  # Includes gzip CRC/trailer validation.
        decoded_sha = hashlib.sha256(decoded).hexdigest()
        if 'decoded_sha256' in spec:
            self.check(decoded_sha == spec['decoded_sha256'], 'wire_decoded_sha', path=str(path))
        value = json.loads(decoded)
        self.check(encoded(value) == decoded, 'wire_canonical_json', path=str(path))
        self.wires[str(path)] = dict(sha256=compressed_sha, decoded_sha256=decoded_sha,
                                     compressed_bytes=len(raw), decoded_bytes=len(decoded))
        self.hashes[str(path)] = compressed_sha
        stat = path.stat()
        self.file_stats[str(path)] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return value

    def index_events(self, events, name):
        starts, ends = {}, {}
        for event in events:
            kind, rid = event.get('event'), event.get('request_id')
            if not self.check(kind in ('start', 'end') and isinstance(rid, str),
                              'invalid_event', ledger=name):
                continue
            target = starts if kind == 'start' else ends
            self.check(rid not in target, 'duplicate_event', ledger=name, request_id=rid, event=kind)
            target[rid] = event
        self.check(not (ends.keys() - starts.keys()), 'end_without_start', ledger=name)
        self.incomplete(starts.keys() == ends.keys(), 'pending_requests', ledger=name,
                        request_ids=sorted(starts.keys() - ends.keys()))
        for rid in starts.keys() & ends.keys():
            for key, value in starts[rid].items():
                if key not in ('event', 'unix'):
                    self.check(ends[rid].get(key) == value, 'start_end_binding',
                               ledger=name, request_id=rid, field=key)
            self.check(ends[rid]['unix'] >= starts[rid]['unix'], 'event_time_order', request_id=rid)
        return starts, ends

    def sources_and_cases(self):
        self.plan, self.freeze = self.json(OUT / 'plan.json'), self.json(OUT / 'freeze.json')
        self.ph = sha(OUT / 'plan.json')
        self.check(self.freeze['plan_sha256'] == self.ph, 'frozen_plan')
        self.check(self.plan['arms'] == list(ARMS), 'six_fixed_arms')
        self.check(self.plan['formal_questions'] == 160 and self.plan['interface_questions'] == 6,
                   'fixed_cohort_counts')
        self.check(self.plan['model'] == 'Qwen3.5-9B' and self.plan['model_alias'] == 'docmemo-model'
                   and self.plan['max_output_tokens'] == 16384 and self.plan['enable_thinking'] is False,
                   'fixed_generation_plan')
        self.check(self.plan['judge'] == dict(model='gpt-6-luna', max_tokens=512, temperature=0,
                                             add_notanswerable=True), 'fixed_judge_plan')
        counts = {}
        for category in ('sources', 'resources', 'prepared_resources'):
            for path, expected in self.freeze[category].items():
                self.checkhash(path, expected, 'frozen_' + category)
            counts[category] = len(self.freeze[category])
        for path in self.freeze['absent_paths']:
            self.check(not Path(path).exists(), 'frozen_absent_path_appeared', path=path)
        self.checkhash(OUT / 'selection.json', self.freeze['selection_sha256'], 'selection_receipt')
        selection = self.json(OUT / 'selection.json')
        self.checkhash(selection['source_path'], selection['source_sha256'], 'cohort_source')
        self.checkhash(self.plan['cases_path'], self.plan['cases_sha256'], 'case_file')
        self.check(selection['cases_sha256'] == self.plan['cases_sha256'], 'selection_case_binding')
        source = {r['sample_id']: r for r in self.rows(selection['source_path'])}
        cases = self.rows(self.plan['cases_path'])
        self.cases = {r['sample_id']: r for r in cases}
        self.check(len(self.cases) == len(cases) == 166, 'case_unique_count')
        dataset = self.json(ROOT / 'data/MMLongBench/samples.json')
        for case in cases:
            sid = case['sample_id']
            old = source[sid]
            self.check(case['input'] == old['analysis_input'] == dataset[case['dataset_index']],
                       'exact_input_GT_dataset_binding', sample_id=sid)
            self.check(case['dataset_index'] == old['dataset_index'] and case['group'] == old['group'],
                       'case_original_identity', sample_id=sid)
            self.check(case['candidate_pages'] == old['candidate_pages_by_level']['0'],
                       'original_A_candidates', sample_id=sid)
            self.check(case['seed'] == self.plan['seed'] + case['dataset_index'], 'case_seed', sample_id=sid)
            self.check(case['question_sha256'] == digest(case['input']['question']), 'question_sha', sample_id=sid)
            for key in ('pdf', 'summary'):
                self.checkhash(case[key + '_path'], case[key + '_sha256'], 'case_' + key)
                self.check(self.freeze['resources'].get(case[key + '_path']) == case[key + '_sha256'],
                           'case_frozen_resource_binding', sample_id=sid, resource=key)
            self.checkhash(ROOT / 'data/MMLongBench/documents' / case['input']['doc_id'],
                           case['pdf_sha256'], 'public_document_alias')
            resources = self.freeze['case_resources'].get(sid, {})
            self.check(bool(resources), 'missing_case_resources', sample_id=sid)
            for path, expected in resources.items():
                self.check(self.freeze['resources'].get(path) == expected, 'case_resource_manifest', path=path)
                self.checkhash(path, expected, 'case_resource')
        expected_counts = {'interface:single': 2, 'interface:multi': 2, 'interface:NA': 2,
                           'formal:single': 70, 'formal:multi': 52, 'formal:NA': 36, 'formal:unannotated': 2}
        actual_counts = dict(Counter(c['split'] + ':' + c['group'] for c in cases))
        self.check(actual_counts == selection['counts_by_split_group'] == expected_counts, 'cohort_strata')
        # Replay the frozen selection algorithm, without consulting scores/answers.
        from src.t045.prepare import select, hashed
        grouped = defaultdict(list)
        for row in source.values():
            grouped[row['group']].append(row)
        chosen, excluded = [], set()
        for split, quotas in [('interface', {'single': 2, 'multi': 2, 'NA': 2}),
                              ('formal', {'single': 70, 'multi': 52, 'NA': 36, 'unannotated': 2})]:
            for group, count in quotas.items():
                found = select(grouped[group], count, excluded)
                chosen.extend((split, r['sample_id']) for r in found)
                excluded.update(r['sample_id'] for r in found)
        chosen.sort(key=lambda pair: (pair[0] != 'interface', hashed(pair[1])))
        self.check(chosen == [(c['split'], c['sample_id']) for c in cases], 'deterministic_selection_replay')
        evaluator = ROOT / 'evaluation/evaluate_responses.py'
        if not self.checkhash(evaluator, EVALUATOR_SHA, 'standing_evaluator'):
            raise ValueError('Refusing to execute a changed evaluator')
        self.check(self.freeze['evaluator_sha256'] == EVALUATOR_SHA, 'frozen_evaluator_sha')
        self.eval = evaluator_functions(evaluator)
        protection = OUT / 'baseline_protection_running.json'
        self.checkhash(protection, BASELINE_RECEIPT_SHA, 'baseline_protection_receipt')
        baseline = self.json(protection)['checks']
        self.check(len(baseline) == len({r['path'] for r in baseline}) == 22, 'baseline22_count')
        for entry in baseline:
            self.checkhash(ROOT / entry['path'], entry['expected'], 'baseline22_protected')
        self.report['source_audit'] = dict(counts, absent_paths=len(self.freeze['absent_paths']),
            case_resource_sets=len(self.freeze['case_resources']), baseline_protected_files=len(baseline),
            cohort_counts=actual_counts, dataset_sha256=sha(ROOT / 'data/MMLongBench/samples.json'),
            plan_sha256=self.ph, freeze_sha256=sha(OUT / 'freeze.json'))
        # This audit must not turn a present-day hash into a prelaunch guarantee.
        # DocPilot's adapter reads legacy JSON blocks in addition to DocLens's
        # JPEG/Markdown/crop list. The original freeze did not enumerate them.
        uncovered = {}
        for case in cases:
            directory = Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents') / Path(case['input']['doc_id']).stem
            for path in directory.glob('MinerU_Page*/*_content_list.json'):
                if str(path) not in self.freeze['resources'] and str(path) not in uncovered:
                    stat = path.stat()
                    uncovered[str(path)] = dict(current_sha256=self.filehash(path), bytes=stat.st_size,
                                                mtime_ns=stat.st_mtime_ns, historical_sha256=None)
        self.report['runtime_resource_coverage'] = dict(
            all_DocPilot_legacy_JSON_prelaunch_bound=not uncovered,
            uncovered_DocPilot_legacy_JSON=uncovered,
            note='Current SHA and old mtime cannot establish a missing prelaunch SHA. No freeze was amended.')
        direct_inputs = {}
        for arm in ('A_sd', 'C_hybrid', 'E_plain', 'F_context'):
            missing = []
            for case in cases:
                sid = case['sample_id']
                path = (Path(case['summary_path']) if arm == 'A_sd' else
                        ART / 'rankings' / (sid + '.json') if arm == 'C_hybrid' else
                        ART / 'cards' / arm / (sid + '.json'))
                for resource in (str(path), case['pdf_path']):
                    if resource not in self.freeze['resources']:
                        missing.append(resource)
                text = str(ROOT / 'data/MMLongBench/text_doc' / case['input']['doc_id'].replace('.pdf', '.txt'))
                if text not in self.freeze['resources'] and text not in self.freeze['absent_paths']:
                    missing.append(text)
            direct_inputs[arm] = dict(all_direct_runtime_inputs_prelaunch_bound=not missing,
                                     uncovered_paths=sorted(set(missing)))
            self.check(not missing, 'simple_direct_input_coverage', arm=arm, paths=sorted(set(missing)))
        self.report['runtime_resource_coverage']['A_C_E_F_direct_inputs'] = direct_inputs
        self.report['protocol_gaps'] = []
        if uncovered:
            self.warnings.append(dict(code='prelaunch_DocPilot_legacy_JSON_coverage_gap', files=len(uncovered),
                                      severity='provenance_limitation'))
            self.report['protocol_gaps'].append(dict(
                code='D_content_list_JSON_not_prelaunch_SHA_bound', affected_arm='D_docpilot', files=len(uncovered),
                input_freeze_coverage='incomplete', records_and_wire_consistency='audited separately',
                denominator_policy='Retain all 166 D results and judgments; do not exclude cases or regrade.',
                reporting='Actual same-Qwen3.5-9B DocPilot port with an explicit legacy JSON input-binding gap.'))

    def snapshots_and_results(self):
        # Read in causal order: judgments -> generations -> sample events -> physical journals.
        self.judgments = self.rows(OUT / 'judgments.jsonl')
        self.results, self.sample_events = {}, {}
        for arm in ARMS:
            for result in self.rows(OUT / 'arms' / arm / 'results.jsonl'):
                key = (arm, result['sample_id'])
                self.check(key not in self.results, 'duplicate_generation_result', key=list(key))
                self.results[key] = result
        for arm in ARMS:
            self.sample_events[arm] = self.rows(OUT / 'arms' / arm / 'samples.jsonl')
        self.gs, self.ge = self.index_events(self.rows(OUT / 'generation_requests.jsonl'), 'generation')
        self.js, self.je = self.index_events(self.rows(OUT / 'judge_requests.jsonl'), 'judge')
        self.responses, self.reqmeta = {}, {}

    def generation_wires(self):
        parameter_counts = defaultdict(Counter)
        by_case = defaultdict(list)
        for index, (rid, start) in enumerate(self.gs.items()):
            if index % 100 == 0:
                print(f'audit generation wires: {index}/{len(self.gs)}', flush=True)
            sid, arm = start['sample_id'], start['arm']
            self.check(sid in self.cases and arm in ARMS, 'request_identity', request_id=rid)
            case = self.cases[sid]
            req = self.wire(start['request'])
            self.check(digest(req) == start['payload_sha256'], 'request_payload_sha', request_id=rid)
            self.check(start['plan_sha256'] == self.ph and start['split'] == case['split'],
                       'request_plan_split', request_id=rid)
            required = dict(model='docmemo-model', max_tokens=16384, seed=case['seed'], stream=False)
            self.check(all(req.get(k) == v for k, v in required.items()) and
                       req.get('chat_template_kwargs', {}).get('enable_thinking') is False and
                       'max_completion_tokens' not in req, 'request_fixed_parameters', request_id=rid)
            n = req.get('n', 1)
            self.check(type(n) is int and 1 <= n <= 8 and n == start['n'], 'request_n', request_id=rid)
            self.check(start['step'] <= self.plan['max_calls_per_sample'] and
                       start['unix'] <= self.plan['deadline_unix'], 'request_budget', request_id=rid)
            for key in ('temperature', 'top_p', 'seed', 'max_tokens'):
                self.check(req.get(key) == start.get(key), 'recorded_actual_parameter', request_id=rid, field=key)
            image_metadata = []
            for message in req['messages']:
                if isinstance(message.get('content'), list):
                    for part in message['content']:
                        if part.get('type') == 'image_url':
                            url = part['image_url']['url']
                            self.check(url.startswith('data:'), 'nonlocal_image', request_id=rid)
                            raw = base64.b64decode(url.split(',', 1)[1], validate=True)
                            image_metadata.append(dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
            self.check(image_metadata == start['images'] and len(image_metadata) == start['image_count'],
                       'actual_image_bytes', request_id=rid)
            parameters = {k: req.get(k) for k in ('n', 'temperature', 'top_p', 'top_k', 'min_p',
                                                   'repetition_penalty', 'response_format')}
            parameters['n'] = n
            parameter_counts[arm][encoded(parameters).decode()] += 1
            self.reqmeta[rid] = dict(parameters=parameters, image_metadata=image_metadata,
                                    payload_sha256=start['payload_sha256'])
            by_case[(arm, sid)].append(rid)
            end = self.ge.get(rid)
            if end:
                self.check(end.get('outcome') == 'received', 'generation_unknown_outcome', request_id=rid)
                if 'response' in end:
                    body = self.wire(end['response'])
                    self.responses[rid] = body
                    if end.get('status_code') == 200:
                        self.check(body.get('model') == 'docmemo-model', 'generation_response_model', request_id=rid)
                        self.check(len(body.get('choices', [])) == n == end['choices_count'],
                                   'generation_choice_count', request_id=rid)
                        self.check([c.get('finish_reason') for c in body['choices']] == end['finish_reasons'],
                                   'generation_finish_reasons', request_id=rid)
                        self.check(all(not c.get('message', {}).get('reasoning_content') for c in body['choices']),
                                   'generation_reasoning_content', request_id=rid)
                        usage = body.get('usage')
                        self.check(isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0
                                   for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')),
                                   'generation_known_usage', request_id=rid)
                        if isinstance(usage, dict):
                            self.check(usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'],
                                       'generation_usage_sum', request_id=rid)
                            self.check(usage['completion_tokens'] <= n * 16384, 'completion_limit', request_id=rid)
                    else:
                        self.warnings.append(dict(code='received_http_error', request_id=rid,
                                                  status_code=end.get('status_code')))
                    self.check(body.get('usage') == end.get('usage'), 'response_usage_binding', request_id=rid)
            if arm in ('A_sd', 'C_hybrid', 'E_plain', 'F_context'):
                self.simple_wire(case, arm, start, req, by_case[(arm, sid)])
        self.by_case = by_case
        for (arm, sid), rids in by_case.items():
            self.check(len(rids) <= self.plan['max_calls_per_sample'] and
                       [self.gs[rid]['step'] for rid in rids] == list(range(1, len(rids) + 1)),
                       'physical_per_sample_budget_and_step_sequence', arm=arm, sample_id=sid)
        self.check(len(self.gs) <= self.plan['max_generation_requests'], 'global_request_bound')
        budget = self.json(OUT / 'request_budget.json')
        self.check(budget['plan_sha256'] == self.ph and len(self.gs) <= budget['reserved'] <=
                   self.plan['max_generation_requests'], 'physical_budget_ledger')
        self.incomplete(budget['reserved'] == len(self.gs), 'budget_snapshot_advanced',
                        starts=len(self.gs), reserved=budget['reserved'])
        self.report['generation'] = dict(starts=len(self.gs), ends=len(self.ge),
            pending_ids=sorted(self.gs.keys() - self.ge.keys()),
            status_counts=dict(Counter(str(e.get('status_code')) for e in self.ge.values())),
            actual_parameter_profiles={arm: [dict(json.loads(k), requests=v) for k, v in values.items()]
                                       for arm, values in parameter_counts.items()},
            simple_input_reconstruction='Every A/C/E/F navigation and QA request is rebuilt, including original PDF PNG bytes')

    def simple_wire(self, case, arm, start, req, case_rids):
        from src.t029.bridge import build_qa, parse_navigation
        sid, stage = case['sample_id'], start['stage']
        if stage == 'navigation':
            if arm == 'A_sd':
                source = self.json(case['summary_path'])['pages']
                candidates = case['candidate_pages']
                cards = {str(p): source[str(p)]['summary'] for p in candidates if str(p) in source}
            else:
                data = self.json(ART / 'cards' / arm / (sid + '.json'))
                candidates, cards = data['candidate_pages'], data['cards']
            formatted = ''.join(f'Page {p}: {cards[str(p)]}\n\n' for p in sorted(candidates)
                                if str(p) in cards and cards[str(p)])
            prompt = (ROOT / 'prompts/page_retrieval_prompt.txt').read_text().format(
                PAGE_SUMMARIES=formatted, USER_QUERY=case['input']['question'])
            self.check(req['messages'] == [dict(role='user', content=prompt)],
                       'navigation_prompt_reconstruction', request_id=start['request_id'])
            self.check(req.get('temperature') == .6 and req.get('top_p') == .95 and
                       req.get('top_k') == 20 and req.get('min_p') == 0,
                       'simple_navigation_sampling', request_id=start['request_id'])
        elif stage == 'qa':
            if arm == 'C_hybrid':
                ranking = self.json(ART / 'rankings' / (sid + '.json'))
                selected, overview = ranking['selected_reader_pages'], ''
                self.check(selected == sorted(selected) and len(selected) <= 8, 'C_reader_order', sample_id=sid)
            else:
                navs = [rid for rid in case_rids if self.gs[rid]['stage'] == 'navigation']
                self.check(len(navs) == 1 and navs[0] in self.responses, 'navigation_before_QA', sample_id=sid, arm=arm)
                choice = self.responses[navs[0]]['choices'][0]
                selected, overview = parse_navigation(choice['message'].get('content') or '', 0,
                                                        choice.get('finish_reason'))
            public = {k: case['input'][k] for k in ('doc_id', 'question')}
            qa = build_qa(public, selected, overview, 'c0n0o0q0', {})
            self.check(req['messages'] == [dict(role='user', content=qa['content'])],
                       'QA_original_pdf_prompt_bytes', request_id=start['request_id'])
            self.check(req.get('temperature') == .1 and req.get('top_p') == .001 and
                       req.get('repetition_penalty') == 1.05, 'simple_QA_sampling', request_id=start['request_id'])
            self.reqmeta[start['request_id']]['pages_for_qa'] = qa['pages']
        else:
            self.check(False, 'unknown_simple_stage', arm=arm, stage=stage)

    def generation_results(self):
        from src.t021_revision.response import extract_final
        counts = defaultdict(Counter)
        for (arm, sid), result in self.results.items():
            case = self.cases[sid]
            for key, expected in dict(arm=arm, sample_id=sid, split=case['split'], group=case['group'],
                    pdf_sha256=case['pdf_sha256'], input_sha256=digest(case['input']), plan_sha256=self.ph).items():
                self.check(result.get(key) == expected, 'result_identity', arm=arm, sample_id=sid, field=key)
            self.checkhash(result['trace_path'], result['trace_sha256'], 'generation_trace')
            trace = self.json(result['trace_path'])
            if arm in ('B_doclens', 'D_docpilot') and 'input' in trace:
                self.check(trace['input'] == {k: case['input'][k] for k in ('doc_id', 'question')},
                           'native_public_input_projection', arm=arm, sample_id=sid)
            for key in ('predicted_answer', 'execution_status', 'final_extraction', 'final_finish_reason',
                        'pages_for_qa', 'error_type', 'error'):
                if key in result or key in trace:
                    self.check(result.get(key) == trace.get(key), 'result_trace_binding', arm=arm,
                               sample_id=sid, field=key)
            rids = result['request_ids']
            self.check(rids == self.by_case.get((arm, sid), []) and len(rids) == len(set(rids)),
                       'result_physical_request_set', arm=arm, sample_id=sid)
            self.check(all(rid in self.ge for rid in rids), 'result_unsettled_request', arm=arm, sample_id=sid)
            ends = [self.ge[rid] for rid in rids if rid in self.ge]
            self.check(result['calls'] == len(ends), 'result_call_count', arm=arm, sample_id=sid)
            known = [e['usage'] for e in ends if isinstance(e.get('usage'), dict)]
            expected = dict(prompt_tokens=sum(u.get('prompt_tokens', 0) for u in known),
                completion_tokens=sum(u.get('completion_tokens', 0) for u in known),
                unknown_usage_calls=len(ends) - len(known),
                image_exposures=sum(e['image_count'] * e['n'] for e in ends),
                length_choices=sum(f == 'length' for e in ends for f in e['finish_reasons']))
            for key, value in expected.items():
                self.check(result[key] == value, 'result_cost', arm=arm, sample_id=sid, field=key)
            self.check(math.isclose(result['model_http_seconds'], sum(e['seconds'] for e in ends),
                                    rel_tol=1e-10, abs_tol=1e-6), 'result_http_seconds', arm=arm, sample_id=sid)
            if 'raw_final_response' in trace:
                target = ('answer_generation' if arm == 'D_docpilot' else
                          'Adjudicator' if arm == 'B_doclens' else 'qa')
                candidates = [e for e in ends if e['stage'].endswith(target) and e['request_id'] in self.responses]
                actual = [(c['message'].get('content') or '', c.get('finish_reason'))
                          for e in candidates for c in self.responses[e['request_id']].get('choices', [])]
                self.check((trace['raw_final_response'], trace['final_finish_reason']) in actual or
                           (not candidates and not trace['raw_final_response'] and trace['final_finish_reason'] is None),
                           'raw_final_generation_response', arm=arm, sample_id=sid)
                if arm != 'D_docpilot':
                    replay = extract_final(trace['raw_final_response'], finish_reason=trace['final_finish_reason'])
                    self.check(replay == trace['final_extraction'], 'terminal_parser_replay', arm=arm, sample_id=sid)
                    self.check(result['predicted_answer'] == replay['answer'] and
                               result['execution_status'] == ('success' if replay['status'] == 'success' else 'failed'),
                               'prediction_is_replayed_terminal', arm=arm, sample_id=sid)
                else:
                    last = self.responses[candidates[-1]['request_id']]['choices'][0] if candidates else {}
                    self.check(trace['raw_final_response'] == (last.get('message', {}).get('content') or '') and
                               trace['final_finish_reason'] == last.get('finish_reason'),
                               'DocPilot_last_answer_generation', sample_id=sid)
                    native = trace['state'].get('candidate_answer')
                    self.check(native == trace['final_extraction']['native_candidate'] and
                               (native.get('answer', '') if native else '') == result['predicted_answer'],
                               'DocPilot_native_state_answer', sample_id=sid)
                    for call, rid in zip(trace['calls'], rids):
                        self.check(call['stage'] == self.gs[rid]['stage'] and
                                   call.get('response') == self.responses.get(rid),
                                   'DocPilot_native_call_wire', sample_id=sid, request_id=rid)
                    self.check(len(trace['calls']) == len(rids), 'DocPilot_native_call_count', sample_id=sid)
                    self.check(trace['model'] == 'Qwen3.5-9B' and trace['settings']['max_steps'] == 16 and
                               trace['settings']['max_tokens'] == 16384 and trace['settings']['enable_thinking'] is False,
                               'DocPilot_native_settings', sample_id=sid)
                self.check((result['execution_status'] == 'success') == bool(result['predicted_answer']),
                           'execution_terminal_consistency', arm=arm, sample_id=sid)
            if arm in ('A_sd', 'C_hybrid', 'E_plain', 'F_context') and 'image_sha256' in trace:
                qas = [rid for rid in rids if self.gs[rid]['stage'] == 'qa']
                self.check(len(qas) == 1, 'simple_single_QA', arm=arm, sample_id=sid)
                if qas:
                    meta = self.reqmeta[qas[0]]
                    self.check(trace['pages_for_qa'] == meta['pages_for_qa'] and
                               trace['image_sha256'] == [v['sha256'] for v in meta['image_metadata']],
                               'simple_trace_page_image_mapping', arm=arm, sample_id=sid)
            if arm == 'B_doclens' and 'stage_calls' in trace:
                settings = trace['effective_doclens_config']
                self.check(settings['phase1_candidate_num'] == settings['phase2_candidate_num'] == 8 and
                           settings['temperature'] == .7 and settings['model_alias'] == 'docmemo-model',
                           'DocLens_native_settings', sample_id=sid)
                for call in trace['stage_calls']:
                    native_n = 1 if call['stage'] == 'Adjudicator' else 8
                    temperature = 0 if call['stage'] == 'Adjudicator' else .7
                    self.check(call['candidate_num'] == native_n and call['temperature'] == temperature,
                               'DocLens_stage_settings', sample_id=sid, stage=call['stage_id'])
                    events = [self.gs[rid] for rid in rids if self.gs[rid]['stage'] == call['stage_id']]
                    self.check(len(events) == call['attempts'] and all(e['temperature'] == temperature and
                               1 <= e['n'] <= native_n for e in events) and
                               (not events or events[0]['n'] == native_n),
                               'DocLens_stage_actual_calls', sample_id=sid, stage=call['stage_id'])
            counts[arm][case['split']] += 1
        for arm in ARMS:
            starts = [r['sample_id'] for r in self.sample_events[arm] if r['event'] == 'start']
            ends = [r['sample_id'] for r in self.sample_events[arm] if r['event'] == 'end']
            self.check(len(starts) == len(set(starts)) and len(ends) == len(set(ends)),
                       'duplicate_sample_event', arm=arm)
            self.check(set(ends) <= set(starts), 'sample_end_without_start', arm=arm)
            completed = {sid for a, sid in self.results if a == arm}
            self.check(completed <= set(starts), 'result_without_sample_start', arm=arm)
            self.incomplete(set(ends) == completed == set(starts), 'active_or_unmaterialized_samples', arm=arm,
                            active=sorted(set(starts) - completed), result_end_difference=sorted(set(ends) ^ completed))
            for event in self.sample_events[arm]:
                self.check(event['plan_sha256'] == self.ph and event['sample_id'] in self.cases,
                           'sample_event_identity', arm=arm)
            self.incomplete(dict(counts[arm]) == {'interface': 6, 'formal': 160},
                            'incomplete_generation_arm', arm=arm, counts=dict(counts[arm]))
        self.report['generation_result_counts'] = {a: dict(c) for a, c in counts.items()}

    def replay_judge(self, payload, body, case=None, prediction=None, probe=None):
        client = ReplayClient(payload, body)
        with redirect_stdout(io.StringIO()):
            if probe is not None:
                raw = self.eval['evaluate_response'](client, 'gpt-6-luna', probe, '5', 'What is 2 plus 3?', 512, 0)
            else:
                normal = self.eval['normalize_pages']
                exact, byq = {}, defaultdict(list)
                for c in self.cases.values():
                    if c['split'] == case['split']:
                        inp = c['input']
                        exact[(inp['doc_id'], inp['question'], normal(inp['evidence_pages']))] = inp
                        byq[(inp['doc_id'], inp['question'])].append(inp)
                raw = self.eval['process_item'](dict(input=case['input'], final_answer=prediction,
                    processed_response=prediction), client, 'gpt-6-luna', exact, byq, 512, 0, True)
        if client.calls != 1:
            raise ReplayMismatch('Standing evaluator replay did not consume exactly one recorded response')
        return raw

    def judges(self):
        self.check(len(self.js) <= self.plan['max_judge_requests'], 'judge_global_budget')
        label_events, bindings, probes = defaultdict(list), defaultdict(list), {}
        for rid, start in self.js.items():
            payload = self.wire(start['request'])
            self.check(digest(payload) == start['payload_sha256'] and start['plan_sha256'] == self.ph,
                       'judge_request_binding', request_id=rid)
            self.check(payload.get('model') == 'gpt-6-luna' and payload.get('max_tokens') == 512 and
                       payload.get('temperature') == 0 and start['sdk_max_retries'] == 0,
                       'judge_fixed_parameters', request_id=rid)
            label_events[start['label']].append(start)
            end = self.je.get(rid)
            if not end:
                continue
            if not end['success']:
                self.check(end.get('usage') is None and end.get('unknown_usage') is True,
                           'failed_judge_unknown_usage_preserved', request_id=rid)
                continue
            body = self.wire(end['response'])
            self.check(body.get('model') == 'gpt-6-luna', 'judge_response_model', request_id=rid)
            self.check(body.get('usage') == end['usage'], 'judge_usage_binding', request_id=rid)
            self.check(len(body.get('choices', [])) == 1 and body['choices'][0]['finish_reason'] == end['finish_reason'],
                       'judge_response_shape', request_id=rid)
            label = start['label']
            if label.startswith('probe:'):
                index = int(label.split(':')[1])
                self.check(index in (0, 1), 'unknown_probe', label=label)
                prediction = ('5', '17')[index]
                raw = self.replay_judge(payload, body, probe=prediction)
                probes[index] = dict(expected=(1, 0)[index], valid=valid_judgment(raw) and
                                     end['finish_reason'] != 'length', **raw)
                continue
            prefix, arm, sid = label.split(':')
            if not self.check(prefix == 'grade' and arm in ARMS and sid in self.cases,
                              'judge_label_identity', label=label):
                continue
            if (arm, sid) not in self.results:
                self.incomplete(False, 'judge_result_advanced_beyond_snapshot', label=label)
                continue
            result, case = self.results[(arm, sid)], self.cases[sid]
            raw = self.replay_judge(payload, body, case, result['predicted_answer'])
            key = digest([case['input'], result['predicted_answer']])
            bindings[key].append(dict(request_id=rid, source_arm=arm, source_sample_id=sid, raw=raw,
                                     valid=valid_judgment(raw) and end['finish_reason'] != 'length'))
        for label, events in label_events.items():
            events.sort(key=lambda e: e['attempt'])
            self.check([e['attempt'] for e in events] in ([1], [1, 2]), 'judge_retry_sequence', label=label)
            if len(events) == 2:
                first, second = events
                old = self.je.get(first['request_id'], {})
                self.check(old.get('success') is False and old.get('error_type') in
                           ('APIConnectionError', 'APITimeoutError') and
                           first['payload_sha256'] == second['payload_sha256'], 'judge_retry_policy', label=label)
        connectivity = self.json(OUT / 'judge_connectivity.json')
        self.check(connectivity['plan_sha256'] == self.ph and connectivity['passed'] is True,
                   'judge_connectivity_record')
        self.check(len(probes) == 2 and connectivity['probes'] == [probes.get(i) for i in range(2)] and
                   all(p['valid'] and p['score'] == p['expected'] for p in probes.values()), 'probe_raw_replay')
        seen, proof, counts, used_judge_requests = set(), [], defaultdict(Counter), set()
        for judgment in self.judgments:
            arm, sid = judgment['arm'], judgment['sample_id']
            key = (arm, sid)
            self.check(key not in seen and key in self.results, 'judgment_generation_identity', key=list(key))
            seen.add(key)
            result, case = self.results[key], self.cases[sid]
            fp = digest(dict(result=result, input=case['input'], pdf_sha256=case['pdf_sha256']))
            expected = dict(split=case['split'], group=case['group'], pdf_sha256=case['pdf_sha256'],
                predicted_answer=result['predicted_answer'], generation_fingerprint=fp, plan_sha256=self.ph,
                evaluator_sha256=EVALUATOR_SHA, execution_failure=result['execution_status'] != 'success',
                judge_model='gpt-6-luna', judge_max_tokens=512, judge_temperature=0, add_notanswerable=True)
            for field, value in expected.items():
                self.check(judgment.get(field) == value, 'judgment_full_binding', arm=arm, sample_id=sid, field=field)
            self.check(judgment.get('unresolved_judge') is False, 'unresolved_judgment', arm=arm, sample_id=sid)
            self.check(type(judgment.get('score')) in (int, float) and judgment.get('score') in (0, 1),
                       'judgment_binary_score_type', arm=arm, sample_id=sid)
            if expected['execution_failure']:
                self.check(judgment['score'] == 0 and judgment['judgment_source'] == 'execution_failure_zero'
                           and judgment.get('raw_result') is None and 'raw_result_path' not in judgment,
                           'execution_failure_zero_policy', arm=arm, sample_id=sid)
                proof.append(dict(arm=arm, sample_id=sid, source='execution_failure_zero'))
            else:
                raw = self.wire(dict(path=judgment['raw_result_path'], sha256=judgment['raw_result_sha256']))
                cachekey = digest([case['input'], result['predicted_answer']])
                matched = [b for b in bindings.get(cachekey, []) if encoded(b['raw']) == encoded(raw) and b['valid']]
                self.check(judgment['judgment_source'] == 'standing_evaluator' and matched and
                           valid_judgment(raw) and judgment['score'] == raw['score'],
                           'judge_raw_response_replay_binding', arm=arm, sample_id=sid)
                self.check(raw.get('ground_truth') == case['input']['answer'] and
                           raw.get('predicted_answer') == result['predicted_answer'],
                           'judge_exact_GT_and_prediction', arm=arm, sample_id=sid)
                proof.append(dict(arm=arm, sample_id=sid, source='standing_evaluator',
                    cache_identity_sha256=cachekey, raw_result_decoded_sha256=self.wires[judgment['raw_result_path']]['decoded_sha256'],
                    matching_original_request_ids=[b['request_id'] for b in matched]))
                used_judge_requests.update(b['request_id'] for b in matched)
            counts[arm][case['split']] += 1
        for arm in ARMS:
            self.incomplete(dict(counts[arm]) == {'interface': 6, 'formal': 160},
                            'incomplete_judgment_arm', arm=arm, counts=dict(counts[arm]))
        self.incomplete(seen == set(self.results), 'ungraded_completed_results',
                        keys=[list(k) for k in sorted(set(self.results) - seen)])
        original_grade_requests = {b['request_id'] for values in bindings.values() for b in values}
        self.incomplete(original_grade_requests <= used_judge_requests, 'unmaterialized_judge_responses',
                        request_ids=sorted(original_grade_requests - used_judge_requests))
        known_usage = [e['usage'] for e in self.je.values() if isinstance(e.get('usage'), dict)]
        self.report['judge'] = dict(starts=len(self.js), ends=len(self.je),
            pending_ids=sorted(self.js.keys() - self.je.keys()),
            failed_transport_attempts=[rid for rid, e in self.je.items() if not e['success']],
            known_prompt_tokens=sum(u.get('prompt_tokens', 0) for u in known_usage),
            known_completion_tokens=sum(u.get('completion_tokens', 0) for u in known_usage),
            unknown_usage_calls=len(self.je) - len(known_usage),
            judgment_counts={a: dict(c) for a, c in counts.items()}, replay_bindings=proof,
            semantics='Exact saved judge response replay through unchanged evaluator; no new model judgment')

    def finish(self):
        changes = []
        for path, expected in self.snapshots.items():
            current = sha(path) if Path(path).exists() else None
            if current != expected:
                changes.append(path)
        self.incomplete(not changes, 'live_snapshot_advanced_during_audit', paths=changes)
        # Detect static file changes after their hash was read, without another
        # full multi-GB read when their stat identity is unchanged.
        for path, previous_stat in self.file_stats.items():
            try:
                stat = Path(path).stat()
                current_stat = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if current_stat != previous_stat:
                    self.check(sha(path) == self.hashes[path], 'hashed_file_changed_during_audit', path=path)
            except FileNotFoundError:
                self.check(False, 'hashed_file_removed_during_audit', path=path)
        provenance_gap = bool(self.report.get('runtime_resource_coverage', {}).get('uncovered_DocPilot_legacy_JSON'))
        self.report.update(finished_unix=time.time(), elapsed_seconds=time.time() - self.started,
            status='FAIL' if self.errors else ('PASS_FINAL_WITH_PROVENANCE_GAP' if provenance_gap else 'PASS_FINAL')
                   if self.final else 'PASS_PROGRESS_WITH_PROVENANCE_GAP' if provenance_gap else 'PASS_PROGRESS',
            errors=self.errors, pending=self.pending, warnings=self.warnings,
            record_consistency_passed=not self.errors,
            prelaunch_input_coverage_complete=not provenance_gap,
            snapshot_files=self.snapshots, wire_files_verified=len(self.wires), wire_manifest=self.wires,
            limitations=[
                'This verifies execution/provenance and original judge replay, not subjective correctness or SOTA.',
                'Every A/C/E/F page image is reconstructed. B/D wire bytes and source assets are hashed; all B/D crop/page semantics are not independently rerun here. The prior real-wire audit covers their first multimodal requests.',
                'Common backbone and safety limits do not imply equal actual tokens, calls, image exposure, or native method compute.',
                'The original freeze binds model metadata/index files, not every model weight shard; this audit does not invent missing historical weight hashes.',
                'A progress report is a live snapshot and may be incomplete; only PASS_FINAL certifies complete stable outputs.'])
        destination = OUT / 'final_audit.json' if self.final else Path('/tmp/T045_audit_progress.json')
        # This is the sole experiment-tree mutation, and is permitted only by --final.
        destination.write_bytes(encoded(self.report) + b'\n')
        print(json.dumps(dict(status=self.report['status'], errors=len(self.errors),
                              pending=len(self.pending), output=str(destination))), flush=True)
        return 1 if self.errors else 0

    def run(self):
        try:
            self.sources_and_cases()
            self.snapshots_and_results()
            self.generation_wires()
            self.generation_results()
            self.judges()
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            self.errors.append(dict(code='audit_exception', error_type=type(exc).__name__, error=str(exc)))
        return self.finish()


def self_test():
    """Small CPU fixtures: response replay, mismatch fail-closed, gzip integrity."""
    import tempfile
    import unittest

    class Fixtures(unittest.TestCase):
        def test_original_evaluator_replay(self):
            functions = evaluator_functions(ROOT / 'evaluation/evaluate_responses.py')
            class Capture:
                payload = None
                def create(self, **payload):
                    self.payload = payload
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                        content='{"binary_correctness": 0}'), finish_reason='stop')])
            capture = Capture()
            with redirect_stdout(io.StringIO()):
                raw = functions['evaluate_response'](capture, 'gpt-6-luna', '17', '5', 'What is 2 plus 3?', 512, 0)
            body = {'choices': [{'message': {'content': '{"binary_correctness": 0}'}, 'finish_reason': 'stop'}]}
            replay = ReplayClient(capture.payload, body)
            with redirect_stdout(io.StringIO()):
                repeated = functions['evaluate_response'](replay, 'gpt-6-luna', '17', '5', 'What is 2 plus 3?', 512, 0)
            self.assertEqual(raw, repeated)
            self.assertTrue(valid_judgment(repeated))
            with self.assertRaises(ReplayMismatch), redirect_stdout(io.StringIO()):
                functions['evaluate_response'](ReplayClient(capture.payload, body), 'gpt-6-luna', '17', '6', 'What is 2 plus 3?', 512, 0)

        def test_wire_digest_and_pending_policy(self):
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / 'wire.gz'
                value = {'choices': [], 'image_bytes_fixture': 'abc'}
                path.write_bytes(gzip.compress(encoded(value)))
                spec = dict(path=str(path), sha256=sha(path), decoded_sha256=digest(value))
                audit = Audit()
                self.assertEqual(audit.wire(spec), value)
                self.assertEqual(audit.errors, [])
                audit.wire(dict(spec, decoded_sha256='0' * 64))
                self.assertEqual(audit.errors[-1]['code'], 'wire_decoded_sha')
                progress, final = Audit(), Audit(final=True)
                progress.incomplete(False, 'pending_fixture')
                final.incomplete(False, 'pending_fixture')
                self.assertFalse(progress.errors)
                self.assertEqual(len(progress.pending), 1)
                self.assertEqual(len(final.errors), 1)

        def test_invalid_judge_cannot_settle_as_zero(self):
            self.assertFalse(valid_judgment({'score': 0, 'explanation': 'Evaluation error: timeout'}))
            self.assertFalse(valid_judgment({'score': 0, 'explanation': '{"binary_correctness": false}'}))
            self.assertFalse(valid_judgment({'score': 0, 'explanation': '{"binary_correctness": 1}'}))
            self.assertFalse(valid_judgment({'score': True, 'explanation': '{"binary_correctness": 1}'}))

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Fixtures))
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--final', action='store_true')
    mode.add_argument('--progress', action='store_true')
    mode.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    return self_test() if args.self_test else Audit(final=args.final).run()


if __name__ == '__main__':
    raise SystemExit(main())
