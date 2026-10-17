"""Independent final T017 audit; never generate answers or invoke the judge.

Requires the full frozen 240-row A/B/C study, judgments, metrics, trace archives
and a stopped owned server. Missing/contradictory evidence raises an error and
does not write a successful audit. Statistical calculations below do not import
the experiment analyzer or its statistical helpers. Run only after cleanup.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, DecimalException, ROUND_HALF_UP
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT/'research/results/T017'
sys.path.insert(0, str(ROOT))

EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
BASELINE_SHA = '9a0732f8931547f66ef5f561583f7dfe4afebf8379922fb1b4cfbe1f1c462f6e'
LEGACY_LOG_SHA = 'abe97aacb170b85c062d5c2526828d39de282d90344549515c8552a11e318f25'
CAPS = {'grounding': 2400, 'selection': 1000, 'final': 2000}
FORMAT_VERSION = 'structured_v3'
V2_FORMAT_VERSION = 'guided_selection_v2'
V2_STRUCTURED_OUTPUTS = {'regex':'<selected_pages>[0-9]+(, [0-9]+)?</selected_pages>'}
GENERATION_ORIGINS = ('smoke_v1','smoke_v2','smoke_v3','boundary_v2','boundary_v3','study_generated')
REPROJECTIONS = {'smoke':'smoke_v3','boundary':'boundary_v3','study':'study_generated'}
TRACE_DIRECTORIES = GENERATION_ORIGINS + tuple(REPROJECTIONS)
FACT_FIELDS = ('id', 'statement', 'quote', 'entity', 'year', 'metric', 'value', 'unit', 'basis')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    data = Path(path).read_text()
    return json.loads(data) if data.lstrip().startswith('[') else [json.loads(line) for line in data.splitlines() if line.strip()]


def full_identity(row):
    original = row.get('input', row)
    doc = row.get('doc_id', original.get('doc_id'))
    question = row.get('question', original.get('question'))
    pages = row.get('gt_evidence_pages', row.get('evidence_pages', original.get('evidence_pages')))
    require(isinstance(doc, str) and isinstance(question, str) and isinstance(pages, list), 'Incomplete full sample identity')
    normalized = tuple(sorted(int(page) for page in pages))
    require(all(not isinstance(page, bool) and str(page).strip() == str(int(page)) for page in pages), 'Invalid evidence-page identity')
    if original is not row:
        require(doc == original['doc_id'] and question == original['question']
                and normalized == tuple(sorted(original['evidence_pages'])), 'Contradictory input/top-level identity')
    return doc, question, normalized


def index(path, key='sample_id'):
    rows = read(path)
    result = {row[key]: row for row in rows}
    require(len(rows) == len(result), f'Duplicate {key}: {path}')
    return result


def equivalent(left, right, path='value'):
    if isinstance(left, dict) and isinstance(right, dict):
        require(set(left) == set(right), f'Dictionary fields differ: {path}')
        for key in left:
            equivalent(left[key], right[key], path+'.'+str(key))
    elif isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        require(len(left) == len(right), f'List lengths differ: {path}')
        for number, (a, b) in enumerate(zip(left, right)):
            equivalent(a, b, path+f'[{number}]')
    elif isinstance(left, float) or isinstance(right, float):
        require(isinstance(left, (int, float)) and isinstance(right, (int, float))
                and math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-9), f'Numeric mismatch: {path}: {left!r} != {right!r}')
    else:
        require(left == right, f'Mismatch: {path}: {left!r} != {right!r}')


def is_correct(row):
    return int(row.get('score') == 1 and not row.get('error'))


def refusal(answer):
    if isinstance(answer, list):
        answer = ' '.join(str(value).strip() for value in answer).strip()
    value = str(answer or '').strip()
    wrapper = re.fullmatch(r'\s*<answer>\s*(.*?)\s*</answer>\s*', value, re.S | re.I)
    if wrapper:
        value = wrapper[1]
    return re.sub(r'\s+', ' ', value).strip().rstrip('.!。！').strip().casefold() == 'not answerable'


def paired_statistics(a, b, ids):
    import numpy as np
    ordered = sorted(ids)
    differences = np.array([is_correct(a[sid])-is_correct(b[sid]) for sid in ordered], dtype=float)
    wins, losses = int(sum(differences == 1)), int(sum(differences == -1))
    n = len(ordered)
    values, counts = np.unique(differences, return_counts=True)
    draws = np.random.default_rng(20261017).multinomial(n, counts/n, size=100000)
    interval = np.quantile(draws @ values/n*100, [.025, .975]).tolist()
    discordant = wins+losses
    exact_p = min(1., 2*sum(math.comb(discordant, k) for k in range(min(wins, losses)+1))/2**discordant) if discordant else 1.
    return dict(n=n, delta_pp=float(differences.mean()*100), paired_bootstrap_ci95_pp=interval,
        n_expected=n, n_missing_pairs=0, status='complete', correct_a=sum(is_correct(a[s]) for s in ids),
        correct_b=sum(is_correct(b[s]) for s in ids), wins=wins, losses=losses,
        ties=n-discordant, mcnemar_exact_p=exact_p)


def raw_object(raw, marker):
    clean = re.sub(r'<think\b[^>]*>.*?</think\s*>', '', raw or '', flags=re.S | re.I)
    clean = re.sub(r'<think\b[^>]*>.*$', '', clean, flags=re.S | re.I).strip()
    found, position, decoder = [], 0, json.JSONDecoder()
    while True:
        start = clean.find('{', position)
        if start < 0:
            return found[-1] if found else None
        try:
            value, position = decoder.raw_decode(clean, start)
        except ValueError:
            position = start+1
            continue
        if isinstance(value, dict) and marker in value:
            found.append(value)


def expected_structure(prompt, stage, pages):
    """Rebuild the v3 prediction-time contract without importing model_io."""
    if stage=='selection':
        value = json.loads(prompt.rsplit('\nInput: ',1)[1])
        candidates = list(dict.fromkeys(row['page'] for row in value['candidates']))
        require(candidates and all(type(page) is int and page>0 for page in candidates),'Invalid displayed-page contract')
        alternatives = '(?:'+'|'.join(map(str,candidates))+')'
        return {'regex':'<selected_pages>'+alternatives+'(?:, '+alternatives+')?</selected_pages>'}
    require(stage in {'grounding','final'},'Unknown structured stage')
    page_schema = {'type':'integer'}
    if pages: page_schema['enum'] = sorted(pages)
    fact_schema = {'type':'array','items':{'type':'object','properties':{
        'page':page_schema,'quote':{'type':'string'},'statement':{'type':'string'}},
        'required':['page','quote','statement'],'additionalProperties':True}}
    if not pages: fact_schema['maxItems'] = 0
    properties = {'facts':fact_schema,'missing':{'type':'array'},'conflicts':{'type':'array'}}
    if stage=='grounding':
        properties.update(constraints={'type':'array'},next_query={'type':'string'},sufficient={'type':'boolean'})
    else:
        supporting = {'type':'array','items':page_schema}
        if not pages: supporting['maxItems'] = 0
        properties.update(answer={'type':'string'},revise={'type':'boolean'},supporting_pages=supporting,
            reason={'type':'string'},status={'type':'string','enum':['found','insufficient','budget_exhausted','document_not_provided']})
    return {'json':{'type':'object','properties':properties,'required':list(properties),'additionalProperties':True}}


def valid_page(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r'\s*\d+\s*', value) and int(value) > 0:
        return int(value)
    return None


def accepted_facts(value, pages):
    facts, rejected, seen = [], [], set()
    if not isinstance(value, list):
        return [], ['facts_is_not_a_list']
    for row in value:
        if not isinstance(row, dict):
            reason = 'fact_is_not_an_object'
        elif valid_page(row.get('page')) not in pages:
            reason = 'citation_not_in_read_pages'
        elif not isinstance(row.get('quote'), str) or not row['quote'].strip():
            reason = 'missing_visible_quote'
        elif not isinstance(row.get('statement'), str) or not row['statement'].strip():
            reason = 'missing_statement'
        else:
            normalized = {key: row.get(key, '') for key in FACT_FIELDS}
            normalized['page'] = valid_page(row['page'])
            key = (normalized['page'], normalized['statement'], normalized['quote'])
            if key in seen:
                reason = 'duplicate_fact'
            else:
                facts.append(normalized)
                seen.add(key)
                continue
        rejected.append(reason)
    return facts, rejected


def independent_arithmetic(value):
    """Recompute finite arithmetic and reported-precision ROUND_HALF_UP only."""
    result = dict(provided=value is not None,checked=False,valid=None if value is None else False,
                  validation_mode=None,rounding_quantum=None,rounded_evaluated_result=None)
    if value is None:
        return result
    if not isinstance(value, dict):
        return result
    expression, claimed = value.get('expression'), value.get('result')
    if (not isinstance(expression, str) or not expression.strip() or len(expression) > 512
            or isinstance(claimed, bool) or not isinstance(claimed, (int, float)) or not math.isfinite(claimed)):
        return result
    try:
        tree = ast.parse(expression, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 100:
            return result

        def calculate(node):
            if isinstance(node, ast.Expression):
                result = calculate(node.body)
            elif isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
                result = float(node.value)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                result = calculate(node.operand)*(1 if isinstance(node.op, ast.UAdd) else -1)
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                left, right = calculate(node.left), calculate(node.right)
                result = left+right if isinstance(node.op, ast.Add) else left-right if isinstance(node.op, ast.Sub) else left*right if isinstance(node.op, ast.Mult) else left/right
            else:
                raise ValueError('Forbidden arithmetic')
            if not math.isfinite(result):
                raise ValueError('Nonfinite arithmetic')
            return result

        evaluated = calculate(tree)
    except (ValueError, SyntaxError, TypeError, OverflowError, ZeroDivisionError, RecursionError):
        return result
    result.update(checked=True,valid=math.isclose(evaluated,claimed,rel_tol=1e-6,abs_tol=1e-8),
                  evaluated_result=evaluated,validation_mode='exact')
    if not result['valid']:
        reported = Decimal(str(claimed))
        exponent = reported.as_tuple().exponent
        if -12<=exponent<=0:
            quantum = Decimal(1).scaleb(exponent)
            try:
                rounded = Decimal(str(evaluated)).quantize(quantum,rounding=ROUND_HALF_UP)
            except DecimalException:
                pass
            else:
                result.update(valid=rounded==reported,validation_mode='reported_precision_rounding',
                              rounding_quantum=str(quantum),rounded_evaluated_result=str(rounded))
    return result


def arithmetic_valid(value):
    result = independent_arithmetic(value)
    return not result['provided'] or result['valid'] is True


def independent_pool(query, summaries, count, legacy, read_pages):
    words = lambda value: re.findall(r'[a-z0-9]+|[\u3400-\u9fff]', value.lower())
    terms = {page: Counter(words(text)) for page, text in summaries.items()}
    lengths = {page: sum(value.values()) for page, value in terms.items()}
    average = (sum(lengths.values())/len(lengths) if lengths else 1) or 1
    query_terms = set(words(query))
    dfs = {term:sum(term in value for value in terms.values()) for term in query_terms}
    scores = {}
    for page in sorted(terms):
        total = 0.
        for term in query_terms:
            frequency = terms[page][term]
            if frequency:
                df = dfs[term]
                total += math.log(1+(len(terms)-df+.5)/(df+.5))*frequency*2.5/(frequency+1.5*(.25+.75*lengths[page]/average))
        scores[page] = round(total, 12)
    ranked = sorted(scores, key=lambda page: (-scores[page], page))
    top20 = ranked[:20]
    legacy = [page for page in dict.fromkeys(legacy[:30]) if 1 <= page <= count and page in summaries]
    neighbors = sorted({page+delta for page in read_pages for delta in (-1, 1)
                        if 1 <= page+delta <= count and page+delta in summaries})
    sources = {}
    for name, values in [('legacy_top30', legacy), ('bm25_top20', top20), ('read_page_neighbor', neighbors)]:
        for page in values:
            sources.setdefault(page, []).append(name)
    ordering = {page: rank for rank, page in enumerate(legacy)}
    union = sorted(sources, key=lambda page: (-scores.get(page, 0), ordering.get(page, 10**9), page))
    rows = [dict(page=page, summary=summaries.get(page, ''), bm25_score=scores.get(page, 0.), sources=sources[page],
                 already_read=page in read_pages, candidate_rank=rank) for rank, page in enumerate(union, 1)]
    unread = [row for row in rows if not row['already_read']]
    return dict(query=query, bm25_top20=[dict(page=page, bm25_score=scores[page]) for page in top20],
                legacy_top30=legacy, neighbor_pages=neighbors, ranked_union=rows,
                displayed=unread[:50], unread_union_count=len(unread))


def render_page(item):
    import fitz
    doc, page = item
    with fitz.open(ROOT/'data/MMLongBench/documents'/doc) as pdf:
        png = pdf[page-1].get_pixmap(dpi=150).tobytes('png')
    return item, hashlib.sha256(png).hexdigest()


def process_state(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return dict(start_ticks=int(fields[19]), pgid=int(fields[2]))
    except (FileNotFoundError, ProcessLookupError):
        return None


def verify_runtime():
    record = json.loads((DEST/'server.json').read_text())
    completion = json.loads((DEST/'runtime_completion.json').read_text())
    require(completion['server_live'] is False, 'Cleanup record does not declare stopped service')
    state = process_state(record['pid'])
    require(state is None or state['start_ticks'] != record['start_ticks'], 'Original server PID is still live')
    group_members = []
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            state = process_state(int(path.name))
            if state and state['pgid'] == record['pgid']:
                group_members.append(int(path.name))
    require(not group_members, f'Owned server group still has live processes: {group_members}')
    with socket.socket() as connection:
        connection.settimeout(2)
        closed = connection.connect_ex(('127.0.0.1', record['port'])) != 0
    require(closed, 'Owned serving port is still listening')
    generation = json.loads((DEST/'formal_generation_process.json').read_text())
    state = process_state(generation['pid'])
    require(state is None or state['start_ticks']!=generation['start_ticks'], 'Original formal generation handle is still live')
    return dict(checked_unix=time.time(), original_pid_live=False, process_group_live_members=[],
                port=record['port'], port_closed=True, original_formal_generation_live=False,
                server_record_sha256=digest(DEST/'server.json'))


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def audit_lineage():
    """Verify CPU-only reprojection against immutable generation call payloads."""
    snapshot = DEST/'smoke_v3_source'
    proof = json.loads((DEST/'arithmetic_reprojection_proof.json').read_text())
    old_engine = snapshot/'src/t017/engine.py'
    new_engine = ROOT/'src/t017/engine.py'
    require(proof['old_engine_sha256']==digest(old_engine) and proof['new_engine_sha256']==digest(new_engine),
            'Arithmetic correction proof does not bind the actual engines')
    old_tree,new_tree = ast.parse(old_engine.read_text()),ast.parse(new_engine.read_text())
    old_functions = {node.name:node for node in old_tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}
    new_functions = {node.name:node for node in new_tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}
    require('check_calculation' in old_functions and 'check_calculation' in new_functions,'Arithmetic function missing')
    require(ast.dump(old_functions['check_calculation'])!=ast.dump(new_functions['check_calculation']),
            'Claimed arithmetic correction has no actual AST change')
    old_tree.body = [node for node in old_tree.body if getattr(node,'name',None)!='check_calculation']
    new_tree.body = [node for node in new_tree.body if getattr(node,'name',None)!='check_calculation']
    require(ast.dump(old_tree)==ast.dump(new_tree),'Engine code outside check_calculation changed')
    require(proof['only_check_calculation_changed'] is True and proof['other_engine_AST_identical'] is True
            and proof['model_calls_added_by_local_reprojection']==0,'Arithmetic proof contradicts actual scope')
    # Local parser execution imports no generation SDK/client. Raw before/after
    # payload comparison below, rather than this flag, proves no observed call
    # or request/response/cost/provenance field changed during projection.
    changed_trace_fields = {'final','final_answer','revised','final_call','calls','config_sha256',
                            'generation_config_sha256','postprocess'}
    final_parser_fields = {'parse_valid','parser_notes'}
    summary = {}
    for target,origin in REPROJECTIONS.items():
        source_dir,output_dir = DEST/origin,DEST/target
        original_config = json.loads((source_dir/'config.json').read_text())
        current_config = json.loads((output_dir/'config.json').read_text())
        report = json.loads((output_dir/'reprojection.json').read_text())
        added_config_fields = {'generation_source_sha256','generation_config_sha256','generation_traces_sha256',
            'generation_directory','postprocessing_source_sha256','mode','postprocessing_version'}
        require(set(current_config)==set(original_config)|added_config_fields,'Reprojection added unexpected config fields')
        require({key:value for key,value in current_config.items() if key not in added_config_fields|{'source_sha256'}}==
                {key:value for key,value in original_config.items() if key!='source_sha256'},'Generation configuration changed during reprojection')
        require(current_config['mode']=='local_raw_reprojection_no_model_calls'
                and current_config['postprocessing_version']=='reported_precision_rounding_v1','Unknown reprojection method')
        require(Path(current_config['generation_directory']).resolve()==source_dir.resolve(),'Reprojection references wrong origin')
        require(current_config['generation_config_sha256']==digest(source_dir/'config.json')
                and current_config['generation_traces_sha256']==digest(source_dir/'traces.jsonl'),'Generation source-byte hash differs')
        equivalent(current_config['generation_source_sha256'],original_config['source_sha256'])
        require(set(current_config['source_sha256'])==set(original_config['source_sha256']), 'Generation source inventory changed')
        for path,expected in original_config['source_sha256'].items():
            if path not in {'src/t017/engine.py','research/protocols/T017_evidence_completion.md'}:
                require(current_config['source_sha256'][path]==expected,'Non-arithmetic generation source changed: '+path)
        require(current_config['generation_source_sha256']['src/t017/engine.py']==digest(old_engine),'Origin was not generated by the frozen pre-correction engine')
        require(set(current_config['postprocessing_source_sha256'])=={'src/t017/engine.py','src/t017/reproject.py'},'Postprocessor code fingerprint incomplete')
        for path,expected in current_config['postprocessing_source_sha256'].items():
            require(digest(ROOT/path)==expected,'Postprocessing source changed: '+path)
        original_rows,current_rows = read(source_dir/'traces.jsonl'),read(output_dir/'traces.jsonl')
        source = {(row['sample_id'],row['policy']):row for row in original_rows}
        current = {(row['sample_id'],row['policy']):row for row in current_rows}
        details = {(row['sample_id'],row['policy']):row for row in report['details']}
        require(len(source)==len(original_rows)==len(current)==len(current_rows)==len(details)
                and set(source)==set(current)==set(details),'Reprojection missing/duplicate identity')
        changes,metadata_changes,parser_changes = 0,0,0
        for key,before in source.items():
            after,detail = current[key],details[key]
            require(full_identity(before)==full_identity(after),'Reprojection changed benchmark identity')
            require({key:value for key,value in before.items() if key not in changed_trace_fields}==
                    {key:value for key,value in after.items() if key not in changed_trace_fields},'An untouched trajectory field changed')
            require(before['config_sha256']==digest(source_dir/'config.json')
                    and after['generation_config_sha256']==before['config_sha256']
                    and after['config_sha256']==digest(output_dir/'config.json'),'Generation/postprocess trace fingerprints differ')
            equivalent(after['postprocess'],dict(version='reported_precision_rounding_v1',
                source_trace_sha256=canonical_digest(before),model_calls_added=0))
            require(len(before['calls'])==len(after['calls']),'Reprojection added/removed a model call')
            for old_call,new_call in zip(before['calls'],after['calls']):
                if old_call['stage']=='final':
                    require({name:value for name,value in old_call.items() if name not in final_parser_fields}==
                            {name:value for name,value in new_call.items() if name not in final_parser_fields},'Final model-call payload changed')
                else:
                    require(old_call==new_call,'Non-final model-call payload changed')
            require({name:value for name,value in before['final_call'].items() if name not in final_parser_fields}==
                    {name:value for name,value in after['final_call'].items() if name not in final_parser_fields},'Standalone final model-call payload changed')
            require(detail['source_trace_sha256']==canonical_digest(before)
                    and detail['output_trace_sha256']==canonical_digest(after),'Canonical complete-trace lineage hash differs')
            require(detail['source_answer_sha256']==canonical_digest(before['final_answer'])
                    and detail['output_answer_sha256']==canonical_digest(after['final_answer']),'Answer lineage hash differs')
            answer_changed = before['final_answer']!=after['final_answer']
            metadata_changed = before['final']!=after['final'] or before['final_call']!=after['final_call'] or before['revised']!=after['revised']
            parser_changed = any(before['final_call'].get(field)!=after['final_call'].get(field) for field in final_parser_fields)
            require(detail['answer_changed']==answer_changed and detail['metadata_changed']==metadata_changed
                    and detail['final_parser_metadata_changed']==parser_changed,'Reprojection change counters differ')
            changes += answer_changed; metadata_changes += metadata_changed; parser_changes += parser_changed
        require(report['source_config_sha256']==digest(source_dir/'config.json')
                and report['source_traces_sha256']==digest(source_dir/'traces.jsonl')
                and report['output_config_sha256']==digest(output_dir/'config.json')
                and report['output_traces_sha256']==digest(output_dir/'traces.jsonl'),'Reprojection report source/output bytes differ')
        for name,expected in report['output_predictions_sha256'].items(): require(digest(output_dir/name)==expected,'Reprojected prediction byte hash differs')
        require(report['n_traces']==len(source) and report['answer_changes']==changes
                and report['metadata_changes']==metadata_changes and report['final_parser_metadata_changes']==parser_changes
                and report['model_calls_added']==0,'Reprojection summary/count/cost differs')
        summary[target] = dict(origin=origin,n_traces=len(source),answer_changes=changes,
            metadata_changes=metadata_changes,all_model_call_payloads_unchanged=True,model_calls_added=0)
    return dict(engine_change_only_check_calculation_verified_by_AST=True,projections=summary,
        rounding_semantics='Exact float tolerance first; otherwise Decimal(str(reported)) exponent -12..0, ROUND_HALF_UP to that reported precision.',
        limitations=['Reported precision is not verification of question-required precision, answer text, operand provenance, statistical basis or units.',
                    'Reprojection changes no generation or model observations, but can change admitted answers before judging.'])


def audit_traces(directory, cohort, predictions, workers):
    from src.t017.prompts import grounding_prompt, selection_prompt, final_prompt
    from src.t017.archive import verify_archive
    config = json.loads((directory/'config.json').read_text())
    require(set(config['selected_sample_ids'])==set(cohort), 'Study config does not bind the complete cohort')
    require(config['tokens'] == CAPS and config['rounds'] == config['new_pages'] == 2, 'Budget differs from registration')
    require(config['thinking'] is False and config['dpi'] == 150 and config['model'] == 'docmemo-model', 'Backbone/image settings changed')
    equivalent({key:config[key] for key in ('temperature','top_p','repetition_penalty')},
               dict(temperature=.1, top_p=.001, repetition_penalty=1.05))
    for path, expected in config['source_sha256'].items():
        require(digest(ROOT/path) == expected, 'Frozen source changed: '+path)
    require('src/t017/model_io.py' in config['source_sha256'], 'Formal configuration does not bind the format-only adapter')
    for name, expected in config.get('model_source_sha256', {}).items():
        require(digest(Path(config['model_path'])/name)==expected, 'Model/tokenizer configuration changed: '+name)
    trace_rows = read(directory/'traces.jsonl')
    traces = {(row['sample_id'], row['policy']):row for row in trace_rows}
    expected = {(sid, policy) for sid in cohort for policy in ('generic', 'constraint')}
    require(len(trace_rows) == len(traces) and set(traces) == expected, 'Missing/duplicate/extra study trajectories')
    images, summary_cache, raw_reasons = {}, {}, Counter()
    per_policy = {policy:Counter() for policy in ('generic', 'constraint')}
    physical_keys = []
    for (sid, policy), trace in traces.items():
        row = cohort[sid]
        require(not trace.get('error'), f'Unresolved generation error: {sid}/{policy}')
        require(full_identity(trace) == full_identity(row), 'Trace identity differs')
        require(trace['baseline_answer'] == row['baseline_answer'], 'Trace baseline differs')
        require(trace['initial_pages'] == row['initial_pages'], 'Trace original image set differs')
        require(trace['config_sha256'] == digest(directory/'config.json'), 'Trace config fingerprint differs')
        doc = row['input']['doc_id']
        summary_path = Path('/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries')/(doc+'.json')
        if doc not in summary_cache:
            require(digest(summary_path) == row['summary_sha256'], 'Page-summary source changed')
            require(digest(ROOT/'data/MMLongBench/documents'/doc) == row['pdf_sha256'], 'Original PDF changed')
            values = json.loads(summary_path.read_text())['pages']
            summary_cache[doc] = {int(page):str(value.get('summary','') if isinstance(value,dict) else value)
                                  for page,value in values.items() if str(page).isdigit() and 1 <= int(page) <= row['page_count']}
        counters = per_policy[policy]
        counters['traces'] += 1
        visited, previous, assembled_calls = set(row['initial_pages']), None, []
        require(len(trace['rounds']) <= 2, 'Excess grounding rounds')
        for step in trace['rounds']:
            equivalent(step['read_pages_before'], sorted(visited))
            call = step['grounding']
            require(call['pages'] == sorted(visited), 'Grounding image pages differ')
            require(call['prompt'] == grounding_prompt(policy, row['input']['question'], row['baseline_answer'], sorted(visited), previous, step['round']), 'Grounding prompt differs or metadata leaked')
            obj = raw_object(call['raw'], 'facts')
            schema = {'facts':list,'constraints':list,'missing':list,'conflicts':list,'next_query':str,'sufficient':bool}
            valid = obj is not None and all(isinstance(obj.get(key),kind) for key,kind in schema.items())
            require(step['state']['parse_valid'] == valid == call['parse_valid'], 'Raw grounding format mislabeled')
            if valid:
                facts, rejected = accepted_facts(obj['facts'], visited)
                equivalent(step['state']['facts'], facts)
                equivalent([x['reason'] for x in step['state']['rejected_facts']], rejected)
                raw_reasons.update(rejected)
            previous = step['state']
            query = previous['next_query'].strip() or row['input']['question']
            require(step['query'] == query, 'Updated query dropped')
            pool = independent_pool(query, summary_cache[doc], row['page_count'], row['candidate_pages'], sorted(visited))
            equivalent(step['candidate_pool'], pool, f'{sid}.{policy}.candidate_pool')
            assembled_calls.append(call)
            if 'selection' not in step:
                require(not pool['displayed'], 'Selection skipped despite unread candidates')
                continue
            selection = step['selection']
            require(selection.get('format_version')==FORMAT_VERSION,
                    'Formal selection reused a v1/v2 observation')
            require(selection['prompt'] == selection_prompt(row['input']['question'], query, previous, sorted(visited), pool['displayed'], 2), 'Selection prompt differs or metadata leaked')
            allowed = [value['page'] for value in pool['displayed']]
            clean = re.sub(r'<think\b[^>]*>.*?</think\s*>', '', selection['raw'], flags=re.S|re.I)
            clean = re.sub(r'<think\b[^>]*>.*$', '', clean, flags=re.S|re.I)
            blocks = re.findall(r'<selected_pages>(.*?)</selected_pages>', clean, flags=re.S|re.I)
            block = blocks[-1].strip() if blocks else ''
            selection_valid = bool(re.fullmatch(r'\d+(?:\s*,\s*\d+)*',block))
            reported = list(map(int, block.split(','))) if selection_valid else []
            selection_valid = bool(selection_valid and len(reported)==len(set(reported)) and len(reported)<=2 and set(reported)<=set(allowed))
            selected = reported if selection_valid else allowed[:2]
            require(selection['parse_valid'] == selection_valid and step['selection_result']['parse_valid'] == selection_valid, 'Raw selection format mislabeled')
            require(step['selected_pages'] == selected and 0<len(selected)<=2 and not visited.intersection(selected), 'Invalid actual supplementary pages')
            require({image['page'] for image in step['selected_page_read_mapping']} == set(selected), 'Selected pages never read')
            assembled_calls.append(selection)
            visited.update(selected)
            require(step['read_pages_after'] == sorted(visited), 'Read-page accumulation differs')
        require(trace['final_pages'] == sorted(visited) and trace['new_pages'] == sorted(visited-set(row['initial_pages'])), 'Final page set differs')
        require(len(visited)<=13 and len(trace['new_pages'])<=4, 'Page budget exceeded')
        require(trace['completed_rounds']==sum('selection' in step for step in trace['rounds']), 'Completed supplement rounds miscounted')
        if trace['completed_rounds']<2:
            require(trace['stop_reason'] in {'candidate_pool_exhausted','all_document_pages_read'}, 'Unjustified early stopping')
        final_call, final = trace['final_call'], trace['final']
        require(final_call['pages'] == sorted(visited), 'Final lacks accumulated original pages')
        require(final_call['prompt'] == final_prompt(row['input']['question'],row['baseline_answer'],sorted(visited),trace['new_pages'],previous,trace['stop_reason']), 'Final prompt differs or metadata leaked')
        obj = raw_object(final_call['raw'], 'facts')
        schema = {'facts':list,'answer':str,'revise':bool,'supporting_pages':list,'reason':str,'missing':list,'conflicts':list,'status':str}
        valid = bool(obj is not None and all(isinstance(obj.get(key),kind) for key,kind in schema.items())
                     and obj['status'] in {'found','insufficient','budget_exhausted','document_not_provided'}
                     and (obj['revise'] is False or bool(obj['answer'].strip())))
        require(final['parse_valid'] == valid == final_call['parse_valid'], 'Raw final format mislabeled')
        facts, rejected = accepted_facts(obj.get('facts',[]) if obj else [], visited)
        equivalent(final['facts'],facts)
        equivalent([x['reason'] for x in final['rejected_facts']],rejected)
        raw_reasons.update(rejected)
        raw_support = obj.get('supporting_pages',[]) if obj else []
        support = []
        for value in raw_support if isinstance(raw_support,list) else []:
            page = valid_page(value)
            if page is not None and page<=max(visited,default=0) and page not in support:
                support.append(page)
        support_valid = isinstance(raw_support,list) and len(support)==len(raw_support) and set(support)<=visited
        counters['invalid_supporting_pages'] += not support_valid
        new_support = sorted({fact['page'] for fact in facts}&set(trace['new_pages'])&set(support))
        proposed = obj.get('answer','') if obj and isinstance(obj.get('answer'),str) else ''
        proposed = 'Not answerable' if re.fullmatch(r'\s*not answerable[.!]?\s*',proposed,re.I) else proposed.strip()
        calculation = independent_arithmetic(obj.get('calculation') if obj else None)
        for key,value in calculation.items():
            equivalent(final['calculation_check'][key],value,'independent reported-precision arithmetic.'+key)
        revised = bool(valid and support_valid and arithmetic_valid(obj.get('calculation') if obj else None)
                       and obj['revise'] is True and new_support and proposed != row['baseline_answer'])
        require(trace['revised'] == final['revised'] == revised, 'Revision admission differs from raw new-page source gate')
        require(trace['final_answer'] == (proposed if revised else row['baseline_answer']), 'Admitted answer or preserved baseline differs')
        arm = 'B' if policy=='generic' else 'C'
        require(predictions[arm][sid]['final_answer'] == trace['final_answer'], 'Prediction differs from trace')
        assembled_calls.append(final_call)
        for number,step in enumerate(trace['rounds']):
            if not step.get('selected_pages'): continue
            actual_read = trace['rounds'][number+1]['grounding'] if number+1<len(trace['rounds']) else final_call
            equivalent(step['selected_page_read_mapping'], [image for image in actual_read['image_mapping'] if image['page'] in step['selected_pages']])
            require(step['selected_page_read_stage']==actual_read['stage'], 'Supplement mapping points to wrong actual reader')
        equivalent(trace['calls'],assembled_calls)
        require(len(assembled_calls)<=5, 'Call budget exceeded')
        for call in assembled_calls:
            require(isinstance(call.get('finish_reason'),str) and bool(call['finish_reason']), 'Missing actual finish reason')
            require(call.get('format_version')==FORMAT_VERSION,'Formal call reused an earlier output-contract version')
            equivalent(call.get('structured_outputs'),expected_structure(call['prompt'],call['stage'],call['pages']),
                       'actual v3 request contract')
            counters['calls'] += 1
            counters['length_calls'] += call['finish_reason']=='length'
            counters['final_invalid' if call['stage']=='final' else 'intermediate_invalid'] += not call['parse_valid']
            if call['stage']!='final': counters['intermediate_calls'] += 1
            require(call['max_tokens'] == CAPS[call['stage']], 'Output budget changed')
            require(call['pages'] == sorted(set(call['pages'])) == [image['page'] for image in call['image_mapping']], 'Image order or PDF page mapping differs')
            usage = call['usage']
            require(all(isinstance(usage.get(key),int) and usage[key]>=0 for key in ('prompt_tokens','completion_tokens','total_tokens')), 'Missing actual token usage')
            require(usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens'], 'Token accounting does not add up')
            seed = int(hashlib.sha256(json.dumps([call['stage'],call['prompt'],call['pages']],ensure_ascii=False).encode()).hexdigest()[:8],16)
            require(call['seed']==seed, 'Recorded request seed differs')
            payload = ['docmemo-model',call['stage'],call['prompt'],call['pages'],call['image_mapping'],call['max_tokens'],seed,'thinking_false_T0.1_top_p0.001_rep1.05']
            key = hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            require(call['cache_key']==key and call['physical_request'] != call['cache_reused'], 'Cache key/physical accounting differs')
            namespace = FORMAT_VERSION
            cached = Path('/home/yzx/doct/artifacts/t017/cache')/namespace/(key+'.json')
            saved = json.loads(cached.read_text())
            require(saved['raw']==call['raw'] and saved['record']['usage']==call['usage']
                    and saved['record']['prompt']==call['prompt'], 'Response differs from its declared versioned cache source')
            if call['physical_request']: physical_keys.append((namespace,key))
            for image in call['image_mapping']:
                key = doc,image['page']
                require(key not in images or images[key]==image['sha256'], 'Same PDF page has inconsistent images')
                images[key] = image['sha256']
    require(len(physical_keys)==len(set(physical_keys)), 'Duplicated physical cache fills in study')
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for key, expected_digest in executor.map(render_page, sorted(images)):
            require(images[key]==expected_digest, f'Original PDF image mismatch: {key}')
    computed_policy = {}
    for policy, counters in per_policy.items():
        final_rate = counters['final_invalid']/counters['traces']
        middle_rate = counters['intermediate_invalid']/counters['intermediate_calls']
        length_rate = counters['length_calls']/counters['calls']
        computed_policy[policy] = dict(final_invalid_pct=100*final_rate,intermediate_invalid_pct=100*middle_rate,
                                      length_pct=100*length_rate,passed=final_rate<=.05 and middle_rate<=.1 and length_rate<=.05)
    quality = json.loads((directory/'audit.json').read_text())['quality']
    equivalent(quality['per_policy'],computed_policy)
    total = Counter()
    for value in per_policy.values(): total.update(value)
    for field in ('final_invalid','intermediate_invalid','length_calls'):
        require(quality[field]==total[field], 'Aggregate raw quality count differs: '+field)
    equivalent(quality['final_invalid_pct'],100*total['final_invalid']/total['traces'])
    equivalent(quality['intermediate_invalid_pct'],100*total['intermediate_invalid']/total['intermediate_calls'])
    equivalent(quality['length_pct'],100*total['length_calls']/total['calls'])
    require(quality['raw_unread_citations']==raw_reasons['citation_not_in_read_pages'], 'Raw source violations miscounted')
    require(quality['invalid_supporting_pages']==sum(c['invalid_supporting_pages'] for c in per_policy.values()), 'Raw supporting-page violations miscounted')
    equivalent(quality['rejected_fact_reasons'],dict(raw_reasons))
    quality_passed = all(value['passed'] for value in computed_policy.values()) and quality['raw_unread_citations']==0 and quality['invalid_supporting_pages']==0
    require(quality['passed']==quality_passed, 'Quality gate differs from raw measurements')
    archives = {}
    for name in TRACE_DIRECTORIES:
        folder = DEST/name
        if (folder/'traces.jsonl').exists():
            archive = verify_archive(folder/'trace_archive',cohort_path=DEST/'cohort.jsonl')
            require(archive['source']['sha256']==digest(folder/'traces.jsonl'), 'Archive is not the actual retained trace')
            archives[name] = dict(lines=archive['source']['lines'],sha256=archive['source']['sha256'])
    require(set(TRACE_DIRECTORIES)<=set(archives), 'A historical or final experiment directory was not preserved')
    for label in ('smoke_v1','smoke_v2','smoke_v3'):
        snapshot = DEST/(label+'_source')
        frozen = json.loads((snapshot/'index.json').read_text())['source_sha256']
        equivalent(json.loads((DEST/label/'config.json').read_text())['source_sha256'],frozen)
        for path,expected in frozen.items():
            require(digest(snapshot/path)==expected, 'Preserved historical source changed: '+label+'/'+path)
    for origin,snapshot_name in [('boundary_v2','smoke_v2_source'),('boundary_v3','smoke_v3_source'),('study_generated','smoke_v3_source')]:
        origin_config = json.loads((DEST/origin/'config.json').read_text())
        frozen = json.loads((DEST/snapshot_name/'index.json').read_text())['source_sha256']
        equivalent(origin_config['source_sha256'],frozen,'immutable origin generation sources.'+origin)
    return dict(n_traces=len(traces),unique_original_images_rerendered=len(images),quality_passed=quality_passed,
                per_policy_quality=computed_policy,raw_rejected_fact_reasons=dict(raw_reasons),archives=archives)


def audit_costs(directory, metrics):
    """Recompute retained nominal/physical costs without summing cache latency."""
    rows = read(directory/'traces.jsonl')
    legacy = metrics['cost']['A']
    for field in ('logical_calls','physical_requests','cache_hits','physical_tokens','mean_tokens',
                  'maximum_input_tokens','image_presentations','retained_model_seconds'):
        require(legacy[field] is None,'Unavailable legacy cost was represented as measured: '+field)
    require(legacy['tokens']==dict(prompt_tokens=None,completion_tokens=None,total_tokens=None)
            and legacy['legacy_cost_status']=='unknown','Historical token costs are not explicitly unknown')
    cohort = read(DEST/'cohort.jsonl')
    require(legacy['known_first_qa_page_instances']==sum(len(row['initial_pages']) for row in cohort),
            'Known historical first-QA image count differs')
    for policy,arm in [('generic','B'),('constraint','C')]:
        selected = [row for row in rows if row['policy']==policy]
        calls = [call for row in selected for call in row['calls']]
        physical = [call for call in calls if call.get('physical_request')]
        calculated = dict(logical_calls=len(calls),physical_requests=len(physical),
            cache_hits=sum(call.get('cache_reused',False) for call in calls),
            tokens={key:sum(call['usage'][key] for call in calls) for key in ('prompt_tokens','completion_tokens','total_tokens')},
            physical_tokens=sum(call['usage']['total_tokens'] for call in physical),
            physical_tokens_by_type={field:sum(call['usage'][field] for call in physical) for field in ('prompt_tokens','completion_tokens','total_tokens')},
            mean_tokens=sum(call['usage']['total_tokens'] for call in calls)/len(selected),
            maximum_input_tokens=max(call['usage']['prompt_tokens'] for call in calls),
            image_presentations=sum(len(call['pages']) for call in calls),
            physical_image_presentations=sum(len(call['pages']) for call in physical),
            initial_page_instances=sum(len(row['initial_pages']) for row in selected),
            new_page_instances=sum(len(row['new_pages']) for row in selected),
            final_page_instances=sum(len(row['final_pages']) for row in selected),
            retained_model_seconds=sum(call['seconds'] for call in physical),
            sample_wall_seconds_sum=sum(row['seconds'] for row in selected),
            mean_logical_calls=len(calls)/len(selected),mean_new_pages=sum(len(row['new_pages']) for row in selected)/len(selected),
            mean_image_presentations=sum(len(call['pages']) for call in calls)/len(selected),parallel_wall_seconds=None)
        for key,value in calculated.items(): equivalent(metrics['cost'][arm][key],value,'incremental_cost.'+arm+'.'+key)
        finals = [row['final'] for row in selected]
        diagnostic = dict(revised=sum(row['revised'] for row in selected),retained_baseline=sum(not row['revised'] for row in selected),
            requested_revisions=sum(final['requested_revise'] is True for final in finals),
            rejected_revisions=sum(final['requested_revise'] is True and not final['revised'] for final in finals),
            final_format_failures=sum(not final['parse_valid'] for final in finals),
            intermediate_format_failures=sum(not call['parse_valid'] for call in calls if call['stage']!='final'),
            finish_reasons=dict(Counter(call['finish_reason'] for call in calls)),
            finish_reasons_by_stage={stage:dict(Counter(call['finish_reason'] for call in calls if call['stage']==stage)) for stage in ('grounding','selection','final')},
            length_calls=sum(call['finish_reason']=='length' for call in calls),
            final_length_calls=sum(call['stage']=='final' and call['finish_reason']=='length' for call in calls),
            final_status=dict(Counter(final['status'] for final in finals)),
            runtime_stop_reasons=dict(Counter(row['stop_reason'] for row in selected)),
            completed_rounds=dict(Counter(str(row['completed_rounds']) for row in selected)),
            would_stop_rounds=sum(step['would_stop'] for row in selected for step in row['rounds']),
            query_fallback_rounds=sum(step['query_fallback_to_original'] for row in selected for step in row['rounds']),
            selection_fallback_rounds=sum(step.get('selection_result',{}).get('fallback',False) for row in selected for step in row['rounds']),
            calculation_checks=sum(final.get('calculation_check',{}).get('checked',False) for final in finals),
            invalid_calculations=sum(final.get('calculation_check',{}).get('provided',False) and not final.get('calculation_check',{}).get('valid',False) for final in finals),
            calculation_validation_modes=dict(Counter(final.get('calculation_check',{}).get('validation_mode') or 'not_checked' for final in finals)),
            budget_exhausted_samples=sum(row['stop_reason']=='budget_exhausted' for row in selected),
            budget_exhausted_with_reported_missing=sum(row['stop_reason']=='budget_exhausted' and bool(row['final']['missing']) for row in selected),
            empty_initial_page_samples=sum(not row['initial_pages'] for row in selected),
            historical_list_baseline_samples=sum(isinstance(row['baseline_answer'],list) for row in selected))
        for key,value in diagnostic.items(): equivalent(metrics['diagnostics'][arm][key],value,'all_trace_diagnostics.'+arm+'.'+key)
    physical = []
    for name in GENERATION_ORIGINS:
        path = DEST/name/'traces.jsonl'
        if path.exists(): physical.extend(call for row in read(path) for call in row['calls'] if call.get('physical_request'))
    capacity = DEST/'capacity_probe.json'
    if capacity.exists(): physical.append(json.loads(capacity.read_text())['call'])
    probe_path = DEST/'format_probe.json'
    probe = json.loads(probe_path.read_text())
    probe_call = probe.get('call',probe.get('record'))
    require(probe['passed'] is True and probe.get('error') is None and probe.get('benchmark_question_or_answer_in_prompt') is False,
            'Shared-format probe missing or unsuccessful')
    require(probe_call['format_version']==V2_FORMAT_VERSION and probe_call['structured_outputs']==V2_STRUCTURED_OUTPUTS,
            'Historical v2 probe did not use its declared common format constraint')
    require(re.fullmatch(V2_STRUCTURED_OUTPUTS['regex'],probe_call['raw']) is not None,'Historical v2 probe output violates its declared format')
    physical.append(probe_call)
    probe_v3 = json.loads((DEST/'format_probe_v3.json').read_text())
    require(probe_v3.get('passed') is True and probe_v3.get('error') is None,'V3 structural probe missing or unsuccessful')
    require(probe_v3.get('benchmark_question_or_answer_in_prompt') is False,'V3 structural probe used benchmark labels')
    v3_calls = probe_v3['calls']
    require(isinstance(v3_calls,list) and 1<=len(v3_calls)<=2,'V3 probe call accounting differs')
    for value in v3_calls:
        call = value.get('call',value.get('record',value))
        require(call['format_version']==FORMAT_VERSION,'V3 probe used an earlier contract')
        equivalent(call['structured_outputs'],expected_structure(call['prompt'],call['stage'],call['pages']),'v3 probe request contract')
        require(call.get('physical_request') is True and call['usage'] is not None,'V3 probe physical cost missing')
        physical.append(call)
    reported = metrics['experiment_generation_cost']
    require(reported['retained_physical_requests']==len(physical),'Retained physical experiment requests miscounted')
    require(reported['retained_physical_tokens']==sum(call['usage']['total_tokens'] for call in physical),'Retained physical experiment tokens miscounted')
    # Legacy payload hashes can be identical across versions; namespaces must
    # remain distinct because v1, v2 and v3 have different output contracts.
    cache_keys = [(call.get('format_version',''),call['cache_key']) for call in physical if call.get('cache_key')]
    require(len(cache_keys)==len(set(cache_keys)),'Shared physical request counted more than once across immutable generation origins')
    detail = detailed_origin_cost(metrics['experiment_generation_cost'])
    return dict(per_arm_nominal_physical_tokens_calls_pages_and_time_verified=True,
                total_retained_physical_requests=len(physical),total_retained_physical_tokens=reported['retained_physical_tokens'],
                detailed_origin_and_journal_evidence=detail,
                limitation='Retained successful physical responses only; unavailable legacy history and remote judge costs are separate.')


def detailed_origin_cost(reported, journal_directory=Path('/home/yzx/doct/artifacts/t017/call_journals')):
    token_fields = ('prompt_tokens','completion_tokens','total_tokens')
    by_origin,source_hashes,all_physical,generation_physical = {},{},[],[]

    def summarize(calls):
        require(all(type(call.get('physical_request')) is bool for call in calls),'Origin physical-request provenance missing')
        require(all(type(call.get('usage',{}).get(field)) is int and call['usage'][field]>=0
                    for call in calls for field in token_fields),'Origin measured usage missing')
        issued = [call for call in calls if call['physical_request']]
        return dict(logical_calls=len(calls),cache_hits=sum(bool(call.get('cache_reused')) for call in calls),physical_requests=len(issued),
            nominal_tokens={field:sum(call['usage'][field] for call in calls) for field in token_fields},
            physical_tokens={field:sum(call['usage'][field] for call in issued) for field in token_fields},
            nominal_image_presentations=sum(len(call['pages']) for call in calls),physical_image_presentations=sum(len(call['pages']) for call in issued),
            retained_physical_model_seconds=sum(call['seconds'] for call in issued)),issued

    for origin in GENERATION_ORIGINS:
        folder = DEST/origin
        config = json.loads((folder/'config.json').read_text())
        traces = read(folder/'traces.jsonl')
        keys = [(trace['sample_id'],trace['policy']) for trace in traces]
        require(len(keys)==len(set(keys)) and set(keys)=={(sid,policy) for sid in config['selected_sample_ids'] for policy in ('generic','constraint')},
                'Incomplete or duplicated immutable origin: '+origin)
        require(all(not trace.get('error') and not trace.get('calls_incomplete') and trace['config_sha256']==digest(folder/'config.json') for trace in traces),
                'Failed or unbound immutable origin: '+origin)
        require(config.get('mode')!='local_raw_reprojection_no_model_calls','Projected observations counted as a new physical origin')
        calls = [call for trace in traces for call in trace['calls']]
        counts,issued = summarize(calls)
        counts.update(n_traces=len(traces),n_samples=len(config['selected_sample_ids']))
        by_origin[origin] = counts
        generation_physical.extend(issued);all_physical.extend(issued)
        source_hashes.update({str((folder/name).relative_to(ROOT)):digest(folder/name) for name in ('config.json','traces.jsonl')})
    for origin,filename in [('capacity_probe','capacity_probe.json'),('format_probe_v2','format_probe.json'),('format_probe_v3','format_probe_v3.json')]:
        path = DEST/filename
        probe = json.loads(path.read_text())
        require(probe['status']=='completed' and not probe.get('error'),'Missing successful origin probe: '+origin)
        calls = probe['calls'] if origin=='format_probe_v3' else [probe.get('call',probe.get('record'))]
        counts,issued = summarize(calls)
        require(len(issued)==len(calls),'Probe cache was unexpectedly reused')
        by_origin[origin] = counts;all_physical.extend(issued)
        source_hashes[str(path.relative_to(ROOT))] = digest(path)
    require(set(reported['by_origin'])==set(by_origin),'Whole-experiment physical-origin list differs')
    for origin,counts in by_origin.items():
        for field,value in counts.items():equivalent(reported['by_origin'][origin][field],value,'whole_experiment.'+origin+'.'+field)
    equivalent(reported['source_sha256'],source_hashes,'immutable origin/probe source hashes')
    equivalent(reported['retained_physical_tokens_by_type'],{field:sum(call['usage'][field] for call in all_physical) for field in token_fields})
    equivalent(reported['retained_physical_image_presentations'],sum(len(call['pages']) for call in all_physical))
    equivalent(reported['retained_physical_model_seconds'],sum(call['seconds'] for call in all_physical))

    fields = ('stage','raw','prompt','pages','image_mapping','usage','finish_reason','seed','seconds','cache_key','format_version','structured_outputs')
    signature = lambda call:canonical_digest({field:call.get(field) for field in fields})
    journal_directory = Path(journal_directory)
    journal_paths = sorted(journal_directory.glob('*.jsonl')) if journal_directory.exists() else []
    journal_calls = [call for path in journal_paths for call in read(path) if call.get('physical_request') is True]
    origin_counts = Counter(signature(call) for call in generation_physical)
    journal_counts = Counter(signature(call) for call in journal_calls)
    missing,extra = origin_counts-journal_counts,journal_counts-origin_counts
    representative = {signature(call):call for call in journal_calls}
    extra_tokens = sum(representative[key]['usage']['total_tokens']*number for key,number in extra.items())
    journal = dict(available=bool(journal_paths),files=len(journal_paths),successful_generation_physical_requests=len(journal_calls),
        matched_origin_physical_requests=sum((origin_counts&journal_counts).values()),origin_physical_requests_not_found_in_journals=sum(missing.values()),
        journal_only_physical_requests=sum(extra.values()),journal_only_physical_tokens=extra_tokens,
        successful_generation_calls_fully_matched=bool(journal_paths) and not missing and not extra,
        source_sha256={str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):digest(path) for path in journal_paths})
    for field,value in journal.items():equivalent(reported['journal_coverage'][field],value,'journal_coverage.'+field)
    archived_journals = verify_journal_archive(DEST/'journal_archive',journal_directory,journal['source_sha256'])
    require(reported['all_observed_physical_requests_including_journal_only']==len(all_physical)+sum(extra.values()),'Observed physical request total differs')
    require(reported['all_observed_physical_tokens_including_journal_only']==sum(call['usage']['total_tokens'] for call in all_physical)+extra_tokens,'Observed physical token total differs')
    return dict(origins=list(by_origin),source_hashes_verified=len(source_hashes),journal_files=len(journal_paths),
                journal_only_physical_requests=sum(extra.values()),unmatched_origin_physical_requests=sum(missing.values()),
                journal_archive=archived_journals,
                limitation='Journals prove successful responses only; they do not measure usage of HTTP failures without a response.')


def verify_journal_archive(archive_directory,journal_directory,analysis_sources,process_record=None):
    """Independently reconstruct every journal from actual indexed gzip bytes."""
    archive_directory,journal_directory = Path(archive_directory),Path(journal_directory)
    process_record = Path(process_record) if process_record is not None else DEST/'formal_generation_process.json'
    index_path = archive_directory/'index.json'
    manifest = json.loads(index_path.read_text())
    require(manifest['format']=='t017-call-journals-gzip-v1','Unknown successful-call journal archive format')
    require(manifest['compression']==dict(codec='gzip',level=9,mtime=0,filename=''),'Journal archive compression contract differs')
    require(manifest['limits']==dict(raw_fragment_bytes=8388608,max_compressed_bytes_exclusive=50000000),'Journal archive fragment limits differ')
    handle = json.loads(process_record.read_text())
    sealed = manifest['formal_generation_terminal']
    require(sealed['record_sha256']==digest(process_record) and sealed['pid']==handle['pid'] and sealed['start_ticks']==handle['start_ticks'],
            'Journal seal does not bind the actual original generation handle')
    live = process_state(handle['pid'])
    require(live is None or live['start_ticks']!=handle['start_ticks'],'Archived original generation is actually still live')
    names = [entry['filename'] for entry in manifest['files']]
    require(names and names==sorted(set(names)) and manifest['n_files']==len(names),'Journal archive filename/count mismatch')
    require(set(path.name for path in journal_directory.glob('*.jsonl'))==set(names),'External journal set differs from archived complete set')
    fragments,total_bytes,expected_sources = [],0,{}
    for entry in manifest['files']:
        name = entry['filename']
        require(Path(name).name==name and name.endswith('.jsonl'),'Unsafe journal filename')
        require(entry['fragments'],'Journal file has no archived byte fragment')
        reconstructed,position,line_count,last = hashlib.sha256(),0,0,b''
        for part in entry['fragments']:
            filename = f'part-{len(fragments):05d}.gz'
            require(part['filename']==filename,'Journal fragment names/order are not contiguous')
            fragments.append(filename)
            compressed = (archive_directory/filename).read_bytes()
            require(len(compressed)==part['compressed_bytes'] and len(compressed)<50000000
                    and hashlib.sha256(compressed).hexdigest()==part['compressed_sha256'],'Compressed journal fragment differs: '+filename)
            require(compressed[:8]==b'\x1f\x8b\x08\x00\x00\x00\x00\x00','Journal fragment gzip header is not deterministic')
            raw = gzip.decompress(compressed)
            require(len(raw)==part['raw_bytes'] and len(raw)<=8388608 and part['offset']==position
                    and hashlib.sha256(raw).hexdigest()==part['raw_sha256'],'Restored journal fragment bytes/offset differ: '+filename)
            reconstructed.update(raw);position+=len(raw);line_count+=raw.count(b'\n')
            if raw:last=raw[-1:]
        if last and last!=b'\n':line_count+=1
        require(position==entry['bytes'] and line_count==entry['lines'] and reconstructed.hexdigest()==entry['sha256'],
                'Complete reconstructed journal differs: '+name)
        actual = journal_directory/name
        require(actual.stat().st_size==position and digest(actual)==entry['sha256'],
                'External journal is not the actual archived bytes: '+name)
        key = str(actual.relative_to(ROOT)) if actual.is_relative_to(ROOT) else str(actual)
        expected_sources[key] = entry['sha256'];total_bytes+=position
    require(sorted(path.name for path in archive_directory.glob('*.gz'))==fragments,'Missing/extra journal gzip fragments')
    require(total_bytes==manifest['source_bytes'],'Complete journal archive byte total differs')
    equivalent(analysis_sources,expected_sources,'analysis journal-coverage source set versus actual archive')
    return dict(index_sha256=digest(index_path),files=len(names),fragments=len(fragments),source_bytes=total_bytes,
                all_compressed_and_reconstructed_hashes_verified=True,external_journal_hash_bytes_and_analysis_set_match=True,
                original_generation_handle_terminal_now=True)


def audit_increments(directory,cohort,predictions,evaluations,metrics):
    traces = {(row['sample_id'],row['policy']):row for row in read(directory/'traces.jsonl')}
    saved = read(DEST/'page_increments.jsonl')
    saved_by_key = {(row['sample_id'],row['arm'],row['round']):row for row in saved}
    require(len(saved_by_key)==len(saved),'Duplicate evidence-increment records')
    expected = {}
    for sid in cohort:
        for policy,arm in [('generic','B'),('constraint','C')]:
            trace = traces[sid,policy]
            for number,step in enumerate(trace['rounds']):
                added = set(step.get('selected_pages',[]))
                if not added: continue
                later = trace['rounds'][number+1]['state'] if number+1<len(trace['rounds']) else trace['final']
                consumer = trace['rounds'][number+1]['grounding'] if number+1<len(trace['rounds']) else trace['final_call']
                facts = [fact for fact in later['facts'] if fact['page'] in added]
                key = sid,arm,step['round']
                expected[key] = dict(sample_id=sid,arm=arm,round=step['round'],query=step['query'],new_pages=sorted(added),
                    outside_legacy_top30=sorted(added-set(cohort[sid]['candidate_pages'])),
                    annotated_page_increment=sorted(added&set(cohort[sid]['input']['evidence_pages'])),
                    reported_fact_pages=sorted({fact['page'] for fact in facts}),reported_facts=facts,
                    consumer_stage=consumer['stage'],consumer_finish_reason=consumer['finish_reason'],
                    consumer_parse_valid=later['parse_valid'],consumer_parser_notes=later['parser_notes'],
                    consumer_raw_sha256=hashlib.sha256(consumer['raw'].encode()).hexdigest(),
                    fact_count_can_be_incomplete=not later['parse_valid'] or consumer['finish_reason']=='length')
    require(set(saved_by_key)==set(expected),'Missing/extra evidence-increment records')
    for key,value in expected.items():
        for field,data in value.items(): equivalent(saved_by_key[key][field],data,'page_increment.'+str(key)+'.'+field)
    for arm in ('B','C'):
        values = [row for row in expected.values() if row['arm']==arm]
        increment = dict(supplementary_readings=len(values),new_page_instances=sum(len(row['new_pages']) for row in values),
            outside_legacy_top30_instances=sum(len(row['outside_legacy_top30']) for row in values),
            annotated_page_increment=sum(len(row['annotated_page_increment']) for row in values),
            readings_with_annotated_increment=sum(bool(row['annotated_page_increment']) for row in values),
            reported_fact_page_instances=sum(len(row['reported_fact_pages']) for row in values),
            readings_with_reported_new_facts=sum(bool(row['reported_facts']) for row in values),
            readings_with_truncated_consumer=sum(row['consumer_finish_reason']=='length' for row in values),
            readings_with_invalid_consumer_schema=sum(not row['consumer_parse_valid'] for row in values),
            readings_with_incomplete_fact_count=sum(row['fact_count_can_be_incomplete'] for row in values))
        for key,value in increment.items(): equivalent(metrics['evidence_increments'][arm][key],value,'evidence_increment.'+arm+'.'+key)
    transitions = index(DEST/'transitions.jsonl')
    require(set(transitions)==set(cohort),'Transition denominator differs')
    for sid,row in transitions.items():
        require(row['input']==cohort[sid]['input'],'Transition identity differs')
        equivalent(row['correct'],{arm:is_correct(evaluations[arm][sid]) for arm in evaluations})
        equivalent(row['predictions'],{arm:predictions[arm][sid]['final_answer'] for arm in predictions})
        equivalent(row['new_pages'],{arm:traces[sid,policy]['new_pages'] for arm,policy in [('B','generic'),('C','constraint')]})
        equivalent(row['revisions'],{arm:traces[sid,policy]['final'] for arm,policy in [('B','generic'),('C','constraint')]})
    return dict(increment_records=len(expected),transitions=len(transitions),reported_facts_and_annotation_proxies_verified=True,
                limitation='These remain model-reported and annotation-overlap proxies, not semantic verification.')


def audit(args):
    directory = args.directory.resolve()
    protocol = (ROOT/'research/protocols/T017_evidence_completion.md').read_text()
    require(all(value in protocol for value in ('240','1091','+2pp','−1pp','95%','5%','10%')), 'Registered gate/protocol missing')
    require(digest(ROOT/'evaluation/evaluate_responses.py')==EVALUATOR_SHA,'Official evaluator changed')
    require(digest(ROOT/'research/results/T002/full_R2_results.json')==BASELINE_SHA,'Original R2 predictions changed')
    require(digest(ROOT/'research/results/T002/logs/full_R2.log')==LEGACY_LOG_SHA,'Original R2 log changed')
    cohort = index(DEST/'cohort.jsonl')
    manifest = json.loads((DEST/'manifest.json').read_text())
    old_manifest = json.loads((ROOT/'research/results/T015/manifest.json').read_text())
    require(len(cohort)==240 and set(cohort)==set(manifest['selected_sample_ids'])==set(old_manifest['selected_sample_ids']), 'Original 240-row cohort not preserved')
    samples = json.loads((ROOT/'data/MMLongBench/samples.json').read_text())
    legacy_rows = read(ROOT/'research/results/T002/full_R2_results.json')
    legacy = {full_identity(row):row for row in legacy_rows}
    require(len(legacy_rows)==len(legacy),'Legacy full identities duplicated')
    for path, expected_digest in manifest['sources'].items():
        require(digest(ROOT/path)==expected_digest,'Cohort source changed: '+path)
    logs, current = {}, None
    for line in (ROOT/'research/results/T002/logs/full_R2.log').open():
        try: value=json.loads(line)
        except ValueError: continue
        if not isinstance(value,dict): continue
        if 'answer' in value and 'evidence_pages' in value:
            current = {'input':value,'retrievals':[],'qa':[]}
            logs[full_identity(value)] = current
        elif current is not None and 'response_type' in value: current['qa'].append(value)
        elif current is not None and 'relevant_pages' in value: current['retrievals'].append(value)
    predictions = {'A':index(DEST/'A_predictions.jsonl'),**{arm:index(directory/f'{arm}_predictions.jsonl') for arm in ('B','C')}}
    evaluations = {arm:index(DEST/f'{arm}_eval_gpt6luna.jsonl') for arm in ('A','B','C')}
    for sid,row in cohort.items():
        original = samples[int(sid[5:])]
        require(row['input']==original,'Cohort benchmark row differs')
        key = full_identity(row)
        require(row['baseline_answer']==legacy[key]['final_answer']==predictions['A'][sid]['final_answer'],'Baseline was rewritten')
        initial = sorted(set(page for page in logs[key]['retrievals'][0]['relevant_pages'][:9]
                             if isinstance(page,int) and 1<=page<=row['page_count']))
        require(initial==row['initial_pages'],'Legacy first image set was reconstructed incorrectly')
    for arm in predictions:
        require(set(predictions[arm])==set(evaluations[arm])==set(cohort),'Missing/extra prediction or judge identity')
        for sid,row in cohort.items():
            predicted,judged = predictions[arm][sid],evaluations[arm][sid]
            require(full_identity(predicted)==full_identity(judged)==full_identity(row),'Prediction/judge full identity differs')
            require(predicted['final_answer']==judged['predicted_answer'],'Judge prediction differs')
            require(judged.get('judge_model')=='gpt-6-luna' and judged.get('score') in (0,1) and not judged.get('error'),'Invalid or unresolved judgment')
            require(not str(judged.get('explanation','')).startswith(('Evaluation error:','Exception during')),'Hidden judge failure')
    groups = {'all':set(cohort),'answerable':{sid for sid,row in cohort.items() if row['input']['answer']!='Not answerable'},
              'NA':{sid for sid,row in cohort.items() if row['input']['answer']=='Not answerable'},
              'single_or_no_evidence':{sid for sid,row in cohort.items() if row['input']['answer']!='Not answerable' and len(row['input']['evidence_pages'])<2},
              'multi':{sid for sid,row in cohort.items() if row['input']['answer']!='Not answerable' and len(row['input']['evidence_pages'])>=2},
              **{kind:{sid for sid,row in cohort.items() if row['question_type']==kind} for kind in ('calculation','comparison','other')}}
    require(len(groups['answerable'])==186 and len(groups['NA'])==54,'Answerability strata differ')
    metrics = json.loads((DEST/'metrics.json').read_text())
    scores,comparisons = {},{}
    for arm in predictions:
        scores[arm] = {}
        for name,ids in groups.items():
            good = sum(is_correct(evaluations[arm][sid]) for sid in ids)
            scores[arm][name] = dict(n=len(ids),correct=good,accuracy_pct=100*good/len(ids) if ids else None,
                explicit_refusals=sum(refusal(predictions[arm][sid]['final_answer']) for sid in ids),
                wrong_refusals=sum(cohort[sid]['input']['answer']!='Not answerable' and refusal(predictions[arm][sid]['final_answer']) and not is_correct(evaluations[arm][sid]) for sid in ids))
            tagged = {sid for sid in ids if refusal(predictions[arm][sid]['final_answer']) or
                      (predictions[arm][sid]['final_answer']==cohort[sid]['baseline_answer'] and cohort[sid]['legacy_qa']['response_type']=='not_answerable')}
            scores[arm][name].update(explicit_or_inherited_legacy_tag_refusals=len(tagged),
                wrong_explicit_or_inherited_legacy_tag_refusals=sum(cohort[sid]['input']['answer']!='Not answerable' and not is_correct(evaluations[arm][sid]) for sid in tagged))
    equivalent(metrics['scores'],scores,'all reported scores')
    for arm,baseline in [('C','B'),('C','A'),('B','A')]:
        comparisons[f'{arm}-{baseline}'] = {name:paired_statistics(evaluations[arm],evaluations[baseline],ids) for name,ids in groups.items()}
    equivalent(metrics['paired'],comparisons,'all reported paired statistics')
    lineage_evidence = audit_lineage()
    trace_evidence = audit_traces(directory,cohort,predictions,args.workers)
    cost_evidence = audit_costs(directory,metrics)
    increment_evidence = audit_increments(directory,cohort,predictions,evaluations,metrics)
    cb,ca,answerable = comparisons['C-B']['all'],comparisons['C-A']['all'],comparisons['C-A']['answerable']
    checks = dict(quality=trace_evidence['quality_passed'],C_minus_B_at_least_2pp=cb['delta_pp']>=2,
        C_minus_B_CI_lower_positive=cb['paired_bootstrap_ci95_pp'][0]>0,C_minus_A_nonnegative=ca['delta_pp']>=0,
        C_minus_A_answerable_at_least_minus_1pp=answerable['delta_pp']>=-1)
    gate = json.loads((DEST/'gate.json').read_text())
    equivalent(gate['checks'],checks,'registered expansion gate')
    require(gate['expand_1091']==all(checks.values()) and metrics['gate']==gate,'Expansion decision differs')
    require(gate['decision']==('expand' if all(checks.values()) else 'stop_current_pilot_without_full_expansion'),'Gate decision wording contradicts checks')
    runtime = verify_runtime()
    recovery = index(DEST/'legacy_cache_recovery.jsonl')
    require(set(recovery)==set(cohort),'Legacy recovery silently dropped rows')
    recovery_summary = json.loads((DEST/'legacy_cache_recovery_summary.json').read_text())
    for sid,row in recovery.items():
        require(full_identity(row)==full_identity(cohort[sid]),'Recovery full identity differs')
        if row['status']!='exact_observation_recovered':
            require(all(row[key] is None for key in ('raw','usage','finish_reason','request_text','request_config','image_mapping')),'Unavailable historical observation was fabricated')
    for path,expected_digest in recovery_summary['source_sha256'].items():
        require(digest(path)==expected_digest,'Recovery source changed: '+path)
    required_paths = [ROOT/'evaluation/evaluate_responses.py',ROOT/'research/results/T002/full_R2_results.json',
        ROOT/'research/results/T002/logs/full_R2.log',ROOT/'research/results/T015/manifest.json',
        DEST/'manifest.json',DEST/'cohort.jsonl',DEST/'metrics.json',DEST/'gate.json',
        directory/'config.json',directory/'audit.json',directory/'traces.jsonl',
        ROOT/'research/protocols/T017_evidence_completion.md',Path(__file__),ROOT/'src/t017/engine.py',ROOT/'src/t017/reproject.py',
        DEST/'arithmetic_reprojection_proof.json',DEST/'formal_generation_process.json',
        DEST/'journal_archive/index.json',ROOT/'src/t017/journal_archive.py',
        *[DEST/f'{arm}_eval_gpt6luna.jsonl' for arm in ('A','B','C')],
        *[DEST/name/file for name in TRACE_DIRECTORIES for file in ('config.json','traces.jsonl','trace_archive/index.json')],
        *[DEST/name/'reprojection.json' for name in REPROJECTIONS],
        *[DEST/(name+'_source')/'index.json' for name in ('smoke_v1','smoke_v2','smoke_v3')]]
    result = dict(status='passed',scope='complete frozen 240-row pilot audit; not a semantic fact/judge re-evaluation',
        checked_unix=time.time(),n_samples=240,n_predictions_and_judgments=720,
        full_identity_and_exact_predictions_verified=True,legacy_predictions_and_log_preserved=True,
        evaluator_unchanged=True,all_scores_and_24_paired_statistics_independently_recomputed=True,
        bootstrap=dict(draws=100000,seed=20261017),lineage=lineage_evidence,traces=trace_evidence,costs=cost_evidence,evidence_increments=increment_evidence,gate=gate,runtime=runtime,
        original_legacy_raw_available=sum(row['raw'] is not None for row in recovery.values()),
        requires_full1091_followup=bool(gate['expand_1091']),
        source_sha256={str(path.relative_to(ROOT)):digest(path) for path in required_paths},
        limitations=['Model quotes/facts are structurally checked, not independently certified as true.',
                    'Report claims, manual source-case attribution and commit/push are separate completion requirements.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    os.replace(temporary,args.output)
    print(json.dumps(dict(status='passed',n_samples=240,quality=checks['quality'],expand_1091=gate['expand_1091'],output=str(args.output))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=DEST/'study')
    parser.add_argument('--output',type=Path,default=DEST/'independent_final_audit.json')
    parser.add_argument('--workers',type=int,default=8,help='CPU workers for independent original-PDF rendering')
    args = parser.parse_args()
    require(args.workers>0,'workers must be positive')
    audit(args)


if __name__=='__main__':
    main()
