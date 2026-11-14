"""Five source-aware interventions, each paired with a shared-resource control.

These are exploratory algorithms, not claims of new or calibrated inference.
No reference answers or evidence annotations are accepted by this module.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation, DecimalException, localcontext
from .common import answer_result, digest, normalize_answer

ARMS = ['r6_fixed', 'r6_adaptive', 'r7_vote', 'r7_witness',
        'r8_language', 'r8_union', 'r9_language', 'r9_typed',
        'r10_append', 'r10_transaction']


def parsed(response):
    value = response.get('parsed')
    return value if isinstance(value, dict) and response.get('finish_reason') == 'stop' else {}


def pages(case, values, k=3):
    result = []
    for v in values if isinstance(values, list) else []:
        if type(v) is int and 1 <= v <= case['n_pages'] and v not in result:
            result.append(v)
    return result[:k]


def exact_witness(case, record, exposed):
    """Native text only certifies a literal occurrence, never semantic truth."""
    page = record.get('page')
    quote = record.get('quote')
    if type(page) is not int or page not in exposed or not isinstance(quote, str):
        return False
    norm = lambda x: ' '.join(str(x).casefold().split())
    return len(norm(quote)) >= 6 and norm(quote) in norm(case.get('native_texts', {}).get(str(page), ''))


def candidate_weights(case, records, exposed, witness):
    """A missing observation is not a refutation. Repeated source votes collapse."""
    result, seen = [], set()
    for record in records:
        answer = record.get('answer', '')
        key = (record.get('page'), normalize_answer(record.get('quote', '')))
        grounded = exact_witness(case, record, exposed)
        absent = record.get('observation') in ('not_observed', 'missing')
        weight = 1.0
        if witness:
            valid_source = type(record.get('page')) is int and record['page'] in exposed
            weight = 0.0 if absent or key in seen or not valid_source else 2.0 if grounded else 1.0
        # A missing/invalid observation must not suppress a later actual witness.
        if weight > 0:
            seen.add(key)
        result.append(dict(record, weight=weight, literal_witness=grounded))
    return result


def union_items(case, items, exposed):
    unique = {}
    rejected = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get('name'), str):
            rejected.append(item); continue
        key = normalize_answer(item['name'])
        name_in_quote = bool(re.search(r'(?<!\w)'+re.escape(key)+r'(?!\w)', normalize_answer(item.get('quote', '')))) if key else False
        if not key or not name_in_quote or not exact_witness(case, item, exposed):
            rejected.append(item); continue
        unique.setdefault(key, item)
    return list(unique.values()), rejected


def numeric_tokens(text):
    """Whole numeric lexemes; 2 cannot be witnessed merely inside 2020."""
    matches = re.findall(r"(?<![\w.])[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])", str(text))
    result = []
    for raw in matches:
        try:
            number = Decimal(raw.replace(',', ''))
            if number.is_finite(): result.append(number)
        except InvalidOperation:
            pass
    return result


def complete_enumeration_scope(case, exposed):
    """Certify full physical coverage, or an explicitly physical-page question.

    A model assertion that a table or local list is complete does not certify
    that it exhausts a document-wide question. Printed page numbers are not
    assumed to equal physical indices.
    """
    if set(exposed) == set(range(1, case['n_pages'] + 1)):
        return True, 'all_physical_document_pages_read'
    q = case['question'].casefold()
    refs = [int(x) for x in re.findall(r'\bphysical (?:pdf )?page\s+(\d+)\b', q)]
    if refs and set(refs) <= set(exposed):
        return True, 'explicit_physical_page_scope_read'
    return False, 'document_scope_incomplete'


def compile_calculation(case, record, exposed):
    """Execute a bounded, dimension-checked Decimal DSL from literal operands.

    These are executable consistency checks, not semantic correctness proofs:
    a page can contain several years and several values even when every literal
    check succeeds. Images remain available to the shared extraction/final call.
    """
    operands = record.get('operands')
    if not isinstance(operands, list) or not 1 <= len(operands) <= 8:
        return None, 'no_operands'
    values, entities, metrics, units = {}, set(), set(), set()
    qnorm = normalize_answer(case['question'])
    question_years = set(re.findall(r'\b(?:19|20)\d{2}\b', qnorm))
    for item in operands:
        if not isinstance(item, dict) or not exact_witness(case, item, exposed):
            return None, 'operand_without_literal_witness'
        name = item.get('id')
        raw = str(item.get('value', '')).replace(',', '').strip()
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,15}', name) or name in values:
            return None, 'invalid_operand_id'
        if len(raw) > 64 or not re.fullmatch(r'[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?', raw):
            return None, 'invalid_number'
        try:
            number = Decimal(raw)
            if not number.is_finite() or abs(number) > Decimal('1e30') or abs(number.as_tuple().exponent) > 30:
                return None, 'invalid_number'
        except (InvalidOperation, ValueError):
            return None, 'invalid_number'
        if number not in numeric_tokens(item.get('quote', '')):
            return None, 'value_not_in_quote'
        entity = normalize_answer(item.get('entity', ''))
        metric = normalize_answer(item.get('metric', ''))
        unit = normalize_answer(item.get('unit', ''))
        year = str(item.get('year', '')).strip()
        if not entity or not metric: return None, 'missing_scope'
        native = normalize_answer(case.get('native_texts', {}).get(str(item['page']), ''))
        if entity not in native or metric not in native:
            return None, 'scope_not_in_source_page'
        if question_years and (year not in question_years):
            return None, 'requested_year_mismatch'
        if re.fullmatch(r'(?:19|20)\d{2}', year) and year not in native:
            return None, 'year_not_in_source_page'
        entities.add(entity); metrics.add(metric); units.add(unit)
        values[name] = (number, unit)
    if len(entities) > 1 and not all(entity in qnorm for entity in entities):
        return None, 'entity_scope_mismatch'
    if len(metrics) > 1 and not all(metric in qnorm for metric in metrics):
        return None, 'metric_scope_mismatch'
    if len(units) != 1 or '' in units: return None, 'unit_mismatch'
    aliases = {'usd':('usd','us dollar','dollars','$'), 'dollar':('dollar','$'),
               'dollars':('dollar','$'), 'eur':('eur','euro','€'),
               '%':('%','percent'), 'percent':('%','percent'), 'percentage':('%','percent')}
    for item in operands:
        unit = normalize_answer(item.get('unit', ''))
        native = normalize_answer(case.get('native_texts', {}).get(str(item['page']), ''))
        if not any(alias in native for alias in aliases.get(unit, (unit,))):
            return None, 'unit_not_in_source_page'
    expression = record.get('expression')
    if not isinstance(expression, dict): return None, 'no_expression'
    node_count = 0
    def execute(node, depth=0):
        nonlocal node_count
        node_count += 1
        if node_count > 64: raise ValueError('expression_size')
        if depth > 5: raise ValueError('expression_depth')
        if isinstance(node, str) and node in values: return values[node]
        if not isinstance(node, dict) or set(node) != {'op', 'args'}: raise ValueError('unsafe_expression')
        op, args = node['op'], node['args']
        if not isinstance(args, list) or not 1 <= len(args) <= 8: raise ValueError('expression_arity')
        numbers = [execute(x, depth+1) for x in args]
        dimensions = {dimension for _, dimension in numbers}
        if len(dimensions) != 1: raise ValueError('expression_unit_mismatch')
        dimension = next(iter(dimensions))
        if op == 'sum': return sum((v for v, _ in numbers), Decimal(0)), dimension
        if op == 'mean': return sum((v for v, _ in numbers), Decimal(0))/len(numbers), dimension
        if len(numbers) != 2: raise ValueError('binary_arity')
        a, b = numbers[0][0], numbers[1][0]
        if op == 'sub': return a-b, dimension
        if op == 'ratio':
            if not b: raise ValueError('zero_denominator')
            return a/b, ''
        if op == 'percent_change':
            if not a: raise ValueError('zero_denominator')
            return (b-a)/abs(a)*100, '%'
        raise ValueError('unsupported_operation')
    try:
        with localcontext() as ctx:
            ctx.prec = 40
            value, dimension = execute(expression)
    except (ValueError, DecimalException, ZeroDivisionError) as exc:
        return None, str(exc)
    if not value.is_finite(): return None, 'nonfinite_result'
    formatted = format(value, '.8f').rstrip('0').rstrip('.')
    if formatted in ('', '-0', '+0'): formatted = '0'
    suffix = '%' if dimension == '%' else ' '+dimension if dimension else ''
    return formatted+suffix, 'executed'


def transactional_revision(case, initial, audit, exposed):
    proposal = audit.get('answer')
    corrections = audit.get('corrections', [])
    if not isinstance(proposal, str) or not proposal.strip(): return initial, 'invalid_proposal'
    if normalize_answer(proposal) == normalize_answer(initial): return initial, 'noop'
    grounded = [r for r in corrections if isinstance(r, dict) and exact_witness(case, r, exposed)] if isinstance(corrections, list) else []
    # Reject deleting a positive answer merely because another reading omitted it.
    if not grounded: return initial, 'no_literal_correction_witness'
    if normalize_answer(proposal) == 'not answerable': return initial, 'absence_not_certified'
    proposed_norm = normalize_answer(proposal)
    numeric_proposal = re.fullmatch(r'[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?', proposed_norm)
    if numeric_proposal:
        try: supported = any(Decimal(proposed_norm.replace(',', '')) in numeric_tokens(r.get('quote', '')) for r in grounded)
        except InvalidOperation: supported = False
    else:
        supported = any(re.search(r'(?<!\w)'+re.escape(proposed_norm)+r'(?!\w)', normalize_answer(r.get('quote', ''))) for r in grounded)
    if not supported:
        return initial, 'proposed_value_not_in_witness'
    return proposal, 'committed_literal_revision'


def final(case, api, stage, facts, exposed, mechanism, images=True):
    response = api.ask(case, stage, 'Answer the question using the following source records and supplied pages. '
        'A literal occurrence is not a semantic correctness certificate; check scope. '
        'Return JSON {"answer":"concise string"}.\n'+json.dumps(facts, ensure_ascii=False),
        exposed if images else [], max_tokens=1536)
    return answer_result(response, mechanism=mechanism)


def run(case, api, arm, workdir):
    if {'answer','evidence_pages','historical_scores','truth'} & set(case):
        raise ValueError('Private fields supplied to reasoning module')
    pool = pages(case, case['candidate_pages'], 12)
    exposed = pool[:3]
    if arm.startswith('r6_'):
        summaries = {str(p):case['summaries'].get(str(p), '')[:260] for p in pool}
        nav = parsed(api.ask(case, 'r6_navigation', 'Select two useful physical pages. '
            'Return {"pages":[1,2]}.\n'+json.dumps(summaries), [], max_tokens=512))
        chosen = [p for p in pages(case, nav.get('pages', []), 2) if p in pool] or pool[:2]
        from .retrieval import bm25_scores, ranked
        scores = bm25_scores(case['question'], {p:case.get('native_texts',{}).get(str(p),'') for p in pool})
        alternatives = ranked(scores,pool)[:2]
        disagreement = len(set(chosen)^set(alternatives))/max(1, len(set(chosen)|set(alternatives)))
        renavigate = arm == 'r6_fixed' or disagreement >= .5
        records = []
        if renavigate:
            second = parsed(api.ask(case, 'r6_navigation_second', 'Choose the best two pages; resolve these alternatives. '
                'Return {"pages":[1,2]}.\n'+json.dumps(dict(summaries=summaries, first=nav, lexical_alternative=alternatives)), [], max_tokens=512))
            chosen = [p for p in pages(case, second.get('pages', []), 2) if p in pool] or chosen
        for i in range(2 if renavigate else 3):
            response = api.ask(case, 'r6_read_'+str(i), 'Read and answer from these pages; return '
                '{"answer":"string","page":1,"quote":"source observation","observation":"observed or missing"}.',
                chosen, max_tokens=512, temperature=.5)
            records.append(parsed(response))
        return final(case,api,'r6_final',records,chosen,dict(arm=arm,disagreement=disagreement,
            allocation='2nav_2read' if renavigate else '1nav_3read',
            lexical_pages=alternatives,lexical_scores=scores,is_calibrated_uncertainty=False,
            activated=arm=='r6_adaptive' and not renavigate),images=False)
    if arm.startswith('r7_'):
        records=[]
        for p in exposed:
            response=api.ask(case,'r7_page_'+str(p), 'Give a candidate answer and an exact supporting quote. '
                'If the answer was not observed, distinguish that from refutation. Return '
                '{"answer":"string","page":'+str(p)+',"quote":"literal quote","observation":"observed or not_observed"}.',
                [p],max_tokens=768)
            records.append(parsed(response))
        weighted=candidate_weights(case,records,exposed,arm=='r7_witness')
        return final(case,api,'r7_final',weighted,exposed,dict(arm=arm,weights=weighted,
            activated=any(r['weight']!=1 for r in weighted)))
    if arm.startswith('r8_'):
        response=api.ask(case,'r8_extract','Extract distinct objects relevant to the requested enumeration or count. '
            'Do not invent objects. Return {"answer":"your ordinary answer","operation":"count or list or none",'
            '"items":[{"name":"canonical object name","page":1,"quote":"exact supporting text"}]}.',exposed,max_tokens=1536)
        record=parsed(response)
        items,rejected=union_items(case,record.get('items',[]),exposed)
        operation=record.get('operation')
        q=case['question'].casefold()
        applicable=(operation=='count' and ('how many' in q or 'number of' in q)) or (operation=='list' and ('list' in q or 'which' in q))
        scope_complete, scope_status = complete_enumeration_scope(case, exposed)
        certificate=dict(items=items,rejected_count=len(rejected),coverage=scope_status,
                         full_scope_certified=scope_complete,local_distinct_count=len(items))
        facts = record if arm=='r8_language' else dict(extraction=record, literal_union=certificate,
            restriction='The local union is a lower bound when full_scope_certified=false. Do not substitute its size for a whole-document count.')
        language=final(case,api,'r8_final',facts,exposed,dict(arm=arm,activated=arm=='r8_union' and bool(items),program_used=False))
        if arm=='r8_union' and applicable and items and not rejected and scope_complete:
            value=str(len(items)) if operation=='count' else ', '.join(i['name'] for i in items)
            language.update(answer=value,valid=True)
            language['mechanism'].update(program_used=True,program_answer=value)
        language['mechanism']['certificate']=certificate
        return language
    if arm.startswith('r9_'):
        response=api.ask(case,'r9_extract','Extract operands and a proposed arithmetic expression only if the question requires calculation. '
            'Return {"answer":"ordinary answer","operands":[{"id":"a","value":"123",'
            '"entity":"name","metric":"measure","year":"year","unit":"unit","page":1,"quote":"exact source text"}],'
            '"expression":{"op":"sub","args":["a","b"]}}. Operations: sum, mean, sub, ratio, '
            'percent_change (args=[old,new]). Otherwise operands=[] and expression=null.',exposed,max_tokens=1536)
        record=parsed(response)
        value,reason=compile_calculation(case,record,exposed)
        result=final(case,api,'r9_final',record,exposed,dict(arm=arm,activated=False,compiler_status=reason))
        if arm=='r9_typed' and value is not None:
            result.update(answer=value,valid=True)
            result['mechanism'].update(activated=True,program_answer=value)
        return result
    if arm.startswith('r10_'):
        first=api.ask(case,'r10_first','Answer from these pages; return {"answer":"concise string"}.',exposed,max_tokens=768)
        initial=answer_result(first)
        audit=parsed(api.ask(case,'r10_audit','Review the proposed answer against the same original pages. '
            'Return {"answer":"retain or correct answer","corrections":[{"page":1,"quote":"exact corrective source text"}]}. '
            'A missing observation is not evidence of absence. Proposed answer: '+initial['answer'],exposed,max_tokens=1024))
        proposal=audit.get('answer')
        proposed_valid=isinstance(proposal,str) and bool(proposal.strip())
        chosen,status=transactional_revision(case,initial['answer'],audit,exposed)
        if arm=='r10_append': chosen=proposal if proposed_valid else initial['answer']
        return dict(answer=chosen,valid=bool(chosen),trace=[],mechanism=dict(arm=arm,initial=initial['answer'],
            audit=audit,transaction_status=status,activated=arm=='r10_transaction' and chosen!=proposal))
    raise ValueError('Unknown reasoning arm: '+arm)
