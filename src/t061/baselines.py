"""Source-bound, budgeted mechanism controls for T061.

These are explicitly local budget adaptations, not official paper reproductions.
They share supplied summaries and raw PDF renders, and read no reference labels.
The complete official DocAtlas loop/MinerU tree builder and DocPilot trained policy
are not represented by these scores. Metadata is returned with every result.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import random
import re

from .common import answer_result, digest, extract_json, sha

ROOT = Path(__file__).resolve().parents[2]
DOCMEMO = Path('/home/yzx/doct/artifacts/DocMemo')
DOCLENS = Path('/home/yzx/doct/artifacts/DocLens')
ARMS = ('b_simpledoc', 'b_docmemo', 'b_doclens', 'b_docatlas_protocol', 'b_docpilot_prompt')
SOURCES = {
    'b_simpledoc': {'method': 'SimpleDoc-budget', 'url': 'https://github.com/ag2ai/SimpleDoc',
        'scope': 'local_dual_cue_summary_navigation_and_original_page_QA',
        'deviations': ['common static summaries', 'top3 image budget', 'JSON output', 'single retrieval/read pass']},
    'b_docmemo': {'method': 'DocMemo-budget', 'url': 'https://github.com/Harrygof/DocMemo',
        'scope': 'source_derived_beta_memory_with_local_two_pass_QA',
        'deviations': ['retrieval-rank prior replaces raw embedding scores', 'common summaries', '2+1 page reads', 'JSON output']},
    'b_doclens': {'method': 'DocLens-budget', 'url': 'https://github.com/dwzhu-pku/DocLens',
        'scope': 'official_prompt_sampling_adjudication_with_local_navigation',
        'deviations': ['common summaries replace full OCR navigator', '3 answer samples instead of 8',
                       '3 original pages without MinerU crops', 'JSON field translated to answer']},
    'b_docatlas_protocol': {'method': 'DocAtlas-protocol-local', 'url': 'https://github.com/microsoft/DocAtlas-Harness',
        'scope': 'local_search_read_note_review_protocol_only',
        'official_harness_executed': False,
        'deviations': ['official harness and PageIndex unavailable in migrated artifacts',
                       'CPU summary tree replaces MinerU/PageIndex', 'local bounded tool protocol', 'no RL policy']},
    'b_docpilot_prompt': {'method': 'DocPilot-prompt-local', 'url': 'https://github.com/HKUSTDial/DocPilot',
        'scope': 'local_prompted_search_read_calculate_orchestration_only',
        'official_agent_executed': False,
        'deviations': ['original author checkout unavailable in migrated artifacts',
                       'local JSON action prompt', 'common summaries and PDF pages', 'no curriculum training']},
}


def public(case):
    forbidden = {'answer', 'evidence_pages', 'historical_scores', 'truth'} & set(case)
    if forbidden:
        raise ValueError('Private fields supplied to baseline: ' + str(sorted(forbidden)))


def pool(case):
    pages = []
    for p in case.get('candidate_pages', []):
        if type(p) is int and 1 <= p <= case['n_pages'] and p not in pages:
            pages.append(p)
    return pages[:30]


def valid_pages(value, case, *, limit=3, allowed=None):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if not isinstance(value, list):
        return []
    allowed = set(range(1, case['n_pages'] + 1) if allowed is None else allowed)
    selected = []
    for page in value:
        if type(page) is int and page in allowed and page not in selected:
            selected.append(page)
    return selected[:limit]


def cards(case, pages=None, chars=300):
    return '\n'.join(f'Physical page {p}: {case.get("summaries", {}).get(str(p), "")[:chars]}'
                     for p in (pool(case) if pages is None else pages))


def parsed(response):
    if response.get('finish_reason') != 'stop':
        raise ValueError('Incomplete baseline response: ' + str(response.get('finish_reason')))
    value = extract_json(response)
    if not isinstance(value, dict):
        raise ValueError('Expected baseline JSON object')
    return value


def event(response, stage, pages):
    return {'stage': stage, 'request_id': response.get('request_id'), 'pages': pages,
            'finish_reason': response.get('finish_reason')}


def select(case, api, *, stage='shared_summary_navigation', limit=3):
    """Question and supplied navigation summaries only; reusable by new arms."""
    response = api.ask(case, stage, 'Select the most promising physical PDF pages to answer the question. '
        'Summaries are incomplete navigation hints, not verified answer evidence. '
        f'Return JSON {{"pages":[up to {limit} integer physical page indices],"overview":"brief navigation notes"}}.\n'
        + cards(case), [], max_tokens=768, temperature=0)
    value = parsed(response)
    pages = valid_pages(value.get('pages'), case, limit=limit, allowed=pool(case))
    if not pages:
        raise ValueError('No valid navigation pages returned')
    return pages, value, response


def finish(response, trace, arm, extra=None):
    value = extract_json(response)
    if isinstance(value, dict) and 'answer' not in value and isinstance(value.get('prediction'), str):
        response = dict(response, parsed={**value, 'answer': value['prediction']})
    return answer_result(response, trace=trace,
        mechanism={'baseline': dict(SOURCES[arm]), **(extra or {})})


FINAL = ('Read the supplied original page images and answer the question from them. '
         'Return JSON {"answer":"concise string answer"}. Use Not answerable when the '
         'document evidence does not support an answer. Physical PDF page indices identify sources; '
         'printed page numbers may differ. Do not use a summary as verified source evidence.')


def simpledoc(case, api):
    pages, value, nav = select(case, api)
    response = api.ask(case, 'simpledoc_qa', FINAL + '\nNavigation overview: '
                       + str(value.get('overview', ''))[:1500], pages)
    return finish(response, [event(nav, 'navigation', []), event(response, 'qa', pages)],
                  'b_simpledoc', {'selected_pages': pages})


def beta_update(prior, useful, irrelevant, n_pages):
    """DocMemo PageMemory formulas, using only observed page assessments.

    PRIOR_STRENGTH=5, radius=2, locality_decay=.5 match the local author code.
    """
    lo, hi = min(prior), max(prior)
    scaled = [(v - lo) / (hi - lo + 1e-8) for v in prior]
    alpha = [v * 5 + 1 for v in scaled]
    beta = [(1 - v) * 5 + 1 for v in scaled]
    for page in useful:
        if not 1 <= page <= n_pages:
            continue
        i = page - 1
        alpha[i] += 1
        for radius in (1, 2):
            for j in (i-radius, i+radius):
                if 0 <= j < n_pages:
                    alpha[j] += .5 ** radius
    for page in irrelevant:
        if 1 <= page <= n_pages:
            beta[page-1] += 1
    return scaled, alpha, beta


def docmemo(case, api):
    pages, _, nav = select(case, api, stage='docmemo_initial_navigation', limit=2)
    read = api.ask(case, 'docmemo_first_read', 'Read these pages and report a provisional answer and what remains missing. '
        'Return JSON {"answer":"string","useful_pages":[integers],"irrelevant_pages":[integers],'
        '"missing":"string","notes":"brief facts with physical source pages"}.', pages)
    value = parsed(read)
    useful = valid_pages(value.get('useful_pages', []), case, allowed=pages)
    irrelevant = valid_pages(value.get('irrelevant_pages', []), case, allowed=pages)
    ranked = pool(case)
    prior = [0.] * case['n_pages']
    for rank, p in enumerate(ranked):
        prior[p-1] = (len(ranked) - rank) / len(ranked)
    base, alpha, beta = beta_update(prior, useful, irrelevant, case['n_pages'])
    rng = random.Random(int(digest([case['sample_id'], 'DocMemo'])[:16], 16))
    thompson = {p: .7 * base[p-1] + .3 * rng.betavariate(alpha[p-1], beta[p-1]) for p in ranked}
    remaining = [p for p in ranked if p not in pages]
    selected = max(remaining, key=lambda p: thompson[p]) if remaining else None
    second = [] if selected is None else [selected]
    read2 = api.ask(case, 'docmemo_second_read',
        'Read the new page and update the accumulated evidence notes. Return JSON '
        '{"notes":"source grounded observations","answer":"provisional string"}.\nPrevious notes:\n'
        + json.dumps(value, ensure_ascii=False), second)
    val2 = parsed(read2)
    final_pages = pages + second
    response = api.ask(case, 'docmemo_final', FINAL + '\nAccumulated reading notes:\n'
        + json.dumps([value, val2], ensure_ascii=False), final_pages[:3])
    trace = [event(nav, 'navigation', []), event(read, 'first_read', pages),
             event(read2, 'second_read', second), event(response, 'final', final_pages[:3])]
    source = DOCMEMO / 'agent/page_memory.py'
    return finish(response, trace, 'b_docmemo', {'read_pages': final_pages, 'useful_pages': useful,
        'irrelevant_pages': irrelevant, 'thompson_scores': thompson,
        'page_memory_source_sha256': sha(source) if source.exists() else None})


def official_doclens_prompt(name):
    """Read literal prompt constants without importing upstream side effects."""
    source = DOCLENS / 'prompts/agent_prompts.py'
    tree = ast.parse(source.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise ValueError('Missing official DocLens prompt: ' + name)


def doclens(case, api):
    pages, _, nav = select(case, api, stage='doclens_budget_navigation')
    prompt = official_doclens_prompt('ANSWER_SAMPLER_SYSTEM_PROMPT')
    samples, trace = [], [event(nav, 'navigation', [])]
    for i in range(3):
        response = api.ask(case, f'doclens_sample_{i}', prompt, pages, max_tokens=1536, temperature=.7)
        value = parsed(response)
        if not isinstance(value.get('prediction'), str):
            raise ValueError('DocLens candidate missing prediction')
        samples.append(value)
        trace.append(event(response, f'sample_{i}', pages))
    response = api.ask(case, 'doclens_adjudicate', official_doclens_prompt('ADJUDICATOR_SYSTEM_PROMPT')
        + '\nQuestion: ' + case['question'] + '\nList of Agent Analyses and Answers:\n'
        + json.dumps(samples, ensure_ascii=False), [], max_tokens=1536, temperature=0)
    trace.append(event(response, 'adjudicate', []))
    source = DOCLENS / 'prompts/agent_prompts.py'
    return finish(response, trace, 'b_doclens', {'selected_pages': pages, 'samples': samples,
        'official_prompt_source_sha256': sha(source)})


def tokens(text):
    stop = set('the a an is are was were how what which from with and for page document in of to'.split())
    return {x for x in re.findall(r'\w+', str(text).casefold()) if x not in stop and len(x) > 1}


def search(case, query, exclude=(), limit=2, node_texts=None, return_receipt=False):
    """Search the supplied current tree snapshot, or initial static summaries.

    The receipt hashes exactly the queried text and records all scores, rather
    than claiming that writing a note guarantees a different retrieval result.
    """
    wanted = tokens(query)
    excluded = set(exclude)
    ranked = pool(case)
    source = case.get('summaries', {}) if node_texts is None else node_texts
    snapshot = {p: str(source.get(p, source.get(str(p), ''))) for p in ranked if p not in excluded}
    scores = {p: len(wanted & tokens(text)) for p, text in snapshot.items()}
    selected = sorted(snapshot, key=lambda p: (-scores[p], ranked.index(p)))[:limit]
    receipt = dict(query=query, query_sha256=digest(query), queried_snapshot_sha256=digest(snapshot),
                   queried_pages=list(snapshot), scores=scores, selected_pages=selected,
                   source='mutable_nodes' if node_texts is not None else 'static_summaries')
    return (selected, receipt) if return_receipt else selected


def docatlas(case, api):
    """Clearly labelled local harness protocol; no official harness claim."""
    # The notes mutate the searchable tree: each new source note is appended to
    # its source node before the second search. This is an executed state change.
    nodes = {p: case.get('summaries', {}).get(str(p), '')[:300] for p in pool(case)}
    response = api.ask(case, 'docatlas_local_search', 'Choose an initial search query and explain what evidence is needed. '
        'Return JSON {"query":"string"}.\nDocument navigation:\n' + cards(case), [], max_tokens=512)
    plan = parsed(response)
    selected, initial_search = search(case, str(plan.get('query', case['question'])),
                                     node_texts=nodes, return_receipt=True)
    first = api.ask(case, 'docatlas_local_read_note', 'Read original images and write source grounded notes. '
        'Return JSON {"notes":"facts with physical page references","next_query":"missing evidence query","answer":"provisional string"}.', selected)
    note = parsed(first)
    for p in selected:
        nodes[p] += '\nSource reading notes: ' + str(note.get('notes', ''))[:1200]
    # Search the mutated nodes. A note can make a previously read source the
    # most promising result; that genuine reread is charged to the same budget.
    new, second_search = search(case, str(note.get('next_query', case['question'])),
                               limit=1, node_texts=nodes, return_receipt=True)
    second = api.ask(case, 'docatlas_local_second_read', 'Read this page and add source grounded evidence. '
        'Return JSON {"notes":"facts with physical page references"}.\nEarlier notes:\n'
        + str(note.get('notes', ''))[:2200], new)
    more = parsed(second)
    for p in new:
        nodes[p] += '\nSource reading notes: ' + str(more.get('notes', ''))[:1200]
    final_pages = list(dict.fromkeys(selected + new))
    review = api.ask(case, 'docatlas_local_review', FINAL + '\nReview stored page notes:\n'
        + json.dumps({str(p): nodes[p] for p in final_pages}, ensure_ascii=False), final_pages)
    trace = [event(response, 'search', []), event(first, 'read_note', selected),
             event(second, 'second_read_note', new), event(review, 'review', final_pages)]
    return finish(review, trace, 'b_docatlas_protocol', {'read_pages': final_pages,
        'search_receipts': [initial_search, second_search],
        'reread_pages': [p for p in new if p in selected],
        'mutable_node_hash_before': digest({p: case.get('summaries', {}).get(str(p), '')[:300] for p in nodes}),
        'mutable_node_hash_after': digest(nodes)})


def calculate(expression):
    """Bounded numeric AST interpreter; never eval or execute model code."""
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError('Invalid calculation expression')
    tree = ast.parse(expression, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 60:
        raise ValueError('Expression too complex')
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): value = a + b
            elif isinstance(node.op, ast.Sub): value = a - b
            elif isinstance(node.op, ast.Mult): value = a * b
            else: value = a / b
        else:
            raise ValueError('Only numeric arithmetic is allowed')
        if not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError('Nonfinite or excessive calculation')
        return value
    return format(visit(tree), '.12g')


def docpilot(case, api):
    """Local prompt/tool port, explicitly excluding original agent and training."""
    memory, read_pages, trace, pending = [], [], [], []
    response = None
    for step in range(5):
        response = api.ask(case, f'docpilot_local_step_{step}',
            'Solve the document question by choosing one action each step. Available actions: '
            'search(query) searches page summaries; read(pages) reads up to 3 original pages; '
            'calculate(expression) performs numeric + - * /; finish(answer) submits a concise answer. '
            'Return JSON {"action":"search|read|calculate|finish","query":"string",'
            '"pages":[integers],"expression":"string","answer":"string","notes":"brief source observations"}. '
            'The images, if present, are results of your previous read action. Preserve their useful facts in notes. '
            f'Remaining actions including this one: {6-step}.\nNavigation:\n' + cards(case)
            + '\nTool history:\n' + json.dumps(memory, ensure_ascii=False)[-9000:], pending,
            max_tokens=1024)
        value = parsed(response)
        trace.append(event(response, f'tool_step_{step}', pending))
        if pending:
            read_pages.extend(p for p in pending if p not in read_pages)
        pending = []
        action = value.get('action')
        if action == 'finish':
            return finish(response, trace, 'b_docpilot_prompt', {'tool_history': memory,
                'read_pages': read_pages, 'adaptive_stop': True})
        if action == 'read':
            pending = valid_pages(value.get('pages'), case, allowed=pool(case))
            memory.append({'action': 'read', 'pages': pending, 'observation': 'images supplied next turn',
                           'prior_notes': str(value.get('notes', ''))[:1800]})
        elif action == 'calculate':
            try:
                result = calculate(value.get('expression'))
            except (ValueError, ZeroDivisionError, SyntaxError, OverflowError) as exc:
                result = {'error': str(exc)}
            memory.append({'action': 'calculate', 'expression': value.get('expression'), 'result': result,
                           'prior_notes': str(value.get('notes', ''))[:1800]})
        elif action == 'search':
            found = search(case, str(value.get('query', case['question'])), limit=3)
            memory.append({'action': 'search', 'query': value.get('query'), 'result': cards(case, found),
                           'prior_notes': str(value.get('notes', ''))[:1800]})
        else:
            memory.append({'action': 'invalid', 'error': 'Unsupported action', 'raw': value})
    response = api.ask(case, 'docpilot_local_finalize', FINAL + '\nAction budget exhausted. Use collected '
        'source observations and the supplied images to provide a final answer.\nTool history:\n'
        + json.dumps(memory, ensure_ascii=False)[-9000:], pending, max_tokens=1024)
    trace.append(event(response, 'finalize', pending))
    read_pages.extend(p for p in pending if p not in read_pages)
    return finish(response, trace, 'b_docpilot_prompt', {'tool_history': memory,
        'read_pages': read_pages, 'adaptive_stop': False})


def run(case, api, arm, workdir=None):
    public(case)
    if not pool(case):
        raise ValueError('Empty valid candidate pool')
    functions = dict(zip(ARMS, (simpledoc, docmemo, doclens, docatlas, docpilot)))
    return functions[arm](case, api)
