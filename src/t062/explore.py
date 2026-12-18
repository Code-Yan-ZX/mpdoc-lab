"""Observed relation state drives real page reads; no private labels are used."""
from __future__ import annotations

import math
import re
from collections import Counter

from .common import answer_result, digest, encoded, extract_json

ARMS = ('dedup', 'static', 'dynamic')
STOPWORDS = set('a an the is are was were in on at of to for and or what which how many much please write answer format according this that it with from as by be'.split())


def norm(value):
    return re.sub(r'\s+', ' ', str(value)).strip().casefold()


def tokens(value):
    return [w for w in re.findall(r'[\w]+', norm(value)) if w not in STOPWORDS and len(w) > 1]


def parsed(response):
    value = extract_json(response)
    return value if isinstance(value, dict) else {}


def dumps(value):
    return encoded(value).decode()


def needs_scope(question):
    return bool(re.search(r'\b(how many|all|total|list|distinct|every|any|none|only|another|other|not .*(?:found|present))\b', question, re.I))


def relation_plan(case, response):
    value = parsed(response)
    relations = []
    for item in value.get('relations', []) if isinstance(value.get('relations'), list) else []:
        if not isinstance(item, dict):
            continue
        if not all(isinstance(item.get(k), str) and item[k].strip() for k in ('subject', 'attribute', 'scope', 'query')):
            continue
        if len(relations) == 4:
            break
        relations.append(dict(id='r'+str(len(relations)+1), **{k:item[k][:500] for k in ('subject','attribute','scope','query')}))
    valid = bool(relations) and response.get('finish_reason') == 'stop'
    if not relations:
        relations = [dict(id='r1', subject='question target', attribute=case['question'], scope='exact question scope', query=case['question'])]
    return dict(relations=relations, scope_required=needs_scope(case['question']) or value.get('exhaustive') is not False,
                valid=valid, provenance='question_only_model_plan', guarantee=False)


def rank_pages(case, query, excluded):
    """Same deterministic lexical ranker and candidate universe for all arms."""
    ranked = list(dict.fromkeys(case['candidate_pages'] + list(range(1, case['n_pages']+1))))
    docs = {p: Counter(tokens(str(case['summaries'].get(str(p), '')) + ' ' +
                            str(case.get('native_text', {}).get(str(p), ''))[:12000])) for p in ranked}
    query_tokens = set(tokens(query))
    df = {t:sum(t in doc for doc in docs.values()) for t in query_tokens}
    average = sum(sum(doc.values()) for doc in docs.values()) / max(1, len(docs))
    def score(page):
        doc = docs[page]
        length = sum(doc.values())
        return sum(math.log(1+(len(docs)-df[t]+.5)/(df[t]+.5))*
                   doc[t]*2.2/(doc[t]+1.2*(.25+.75*length/max(1,average)))
                   for t in query_tokens if doc[t])
    position = {p:i for i,p in enumerate(ranked)}
    return sorted((p for p in ranked if p not in excluded), key=lambda p:(-score(p),position[p],p))


def accept_observations(case, response, page, plan):
    """Check actual page and literal source anchoring, without claiming entailment."""
    obj = parsed(response)
    ids = {r['id'] for r in plan['relations']}
    accepted, rejected = [], []
    source = norm(case.get('native_text', {}).get(str(page), ''))
    values = obj.get('observations', [])
    for raw in values if isinstance(values, list) else []:
        if not isinstance(raw, dict):
            continue
        reason = None
        if raw.get('relation_id') not in ids or type(raw.get('page')) is not int or raw['page'] != page:
            reason = 'invalid_relation_or_source_page'
        elif raw.get('status') not in ('supported', 'refuted', 'unknown'):
            reason = 'invalid_status'
        elif raw['status'] == 'unknown':
            continue
        elif not isinstance(raw.get('value'), str) or not raw['value'].strip():
            reason = 'missing_value'
        elif not isinstance(raw.get('quote'), str) or len(norm(raw['quote'])) < 8 or norm(raw['quote']) not in source:
            reason = 'quote_not_literal_native_source'
        if reason:
            rejected.append(dict(observation=raw, reason=reason))
        else:
            accepted.append({k:raw[k] for k in ('relation_id','page','status','value','quote')})
    return accepted, rejected


def states(plan, observations):
    result = {}
    for relation in plan['relations']:
        evidence = [o for o in observations if o['relation_id'] == relation['id']]
        supported = [o for o in evidence if o['status']=='supported']
        # Conflicting values or a refutation leave the relation open.
        values = {norm(o['value']) for o in supported}
        conflict = len(values)>1 or any(o['status']=='refuted' for o in evidence)
        def binding_guard(observation):
            quote=norm(observation['quote'])
            # Conservative lexical guards for early stopping, not an entailment model.
            subject=set(tokens(relation['subject']))
            attribute=set(tokens(relation['attribute']))
            source=set(tokens(quote))
            years=set(re.findall(r'\b(?:19|20)\d{2}\b',relation['scope']))
            return bool(subject & source and attribute & source and
                        norm(observation['value']) in quote and all(y in quote for y in years))
        result[relation['id']] = dict(status='conflict' if conflict else 'anchored' if supported else 'unknown',
                                     values=sorted(values), pages=sorted({o['page'] for o in evidence}),
                                     merge_safe=not conflict and any(binding_guard(o) for o in supported))
    return result


def can_merge(case, plan, observations, read_pages):
    state = states(plan, observations)
    return bool(plan['valid'] and all(s['status']=='anchored' and s['merge_safe'] for s in state.values()) and
                (not plan['scope_required'] or len(set(read_pages)) == case['n_pages']))


def observation_prompt(plan, observations, target):
    return ('Inspect the single supplied physical page for facts needed to answer the question. '
            'Identify subject, attribute, time/unit/scope together; a number alone is not support. '
            'Existing records are provisional; report contradictions. Read any relevant relation, '
            'even when a priority is supplied. Never infer document-wide absence or completeness from one page. '
            '\nRequired relations: '+dumps(plan['relations'])+
            '\nCurrent shared observations: '+dumps(observations)+
            '\nPriority: '+dumps(target)+
            '\nReturn {"observations":[{"relation_id":"r1","page":1,"status":"supported|refuted|unknown",'
            '"value":"precise answer fact with scope/unit", "quote":"verbatim contiguous source text"}],'
            '"unresolved":"missing correspondence or conflicting scope"}. '
            'The physical page is labeled beside the image. Use that page number. '
            'If no readable literal source text supports a mapping, mark unknown.')


def shared(case, api):
    planner = api.ask(case, 'shared_plan',
        'Using only the question, decompose the required answer into at most four distinct factual '
        'correspondences, such as subject/year -> value, label -> unit, named group -> membership. '
        'Do not answer, guess values, or invent facts. Set exhaustive=true for document-wide counts, '
        'lists, absence, or completeness claims. Return {"relations":[{"subject":"target entity",'
        '"attribute":"needed attribute or comparison operand","scope":"time/unit/inclusion scope",'
        '"query":"lexical source search"}],"exhaustive":false}.', [], max_tokens=1024)
    plan = relation_plan(case, planner)
    page = rank_pages(case, case['question'], set())[0]
    first = api.ask(case, 'shared_read', observation_prompt(plan, [], 'question relevance'), [page], max_tokens=1024)
    accepted, rejected = accept_observations(case, first, page, plan)
    return dict(plan=plan, first_page=page, accepted=accepted, rejected=rejected,
                responses=[planner,first])


def run(case, api, arm, initial):
    if arm not in ARMS:
        raise ValueError('Unknown exploration arm')
    plan = initial['plan']
    observations = list(initial['accepted'])
    rejected = list(initial['rejected'])
    read = [initial['first_page']]
    attempts = Counter()
    history = []
    rounds = 0
    stopped = False
    for round_index in range(2):
        if arm=='dynamic' and can_merge(case, plan, observations, read):
            stopped = True
            break
        before = states(plan, observations)
        available = list(plan['relations'])
        if arm=='dynamic':
            available = [r for r in available if before[r['id']]['status']!='anchored' or not before[r['id']]['merge_safe']]
            available.sort(key=lambda r:(before[r['id']]['status']!='conflict',attempts[r['id']],r['id']))
            # If only scope coverage remains, continue ordinary new-page exploration.
        jobs = []
        reserved = set(read)
        for branch in range(2):
            target = None
            if arm=='static':
                target = plan['relations'][(round_index*2+branch) % len(plan['relations'])]
            elif arm=='dynamic' and available:
                target = available[branch % len(available)]
            query = case['question'] if target is None else target['query']+' '+target['subject']+' '+target['attribute']+' '+target['scope']
            pages = rank_pages(case, query, reserved)
            if not pages:
                continue
            page = pages[0]
            reserved.add(page)
            jobs.append((branch,page,target))
        # A barrier between rounds ensures both branches observe the same ledger.
        # Jobs execute in sequence within a case; independent cases run concurrently.
        new = []
        for branch,page,target in jobs:
            response = api.ask(case, f'{arm}_round{round_index}_branch{branch}',
                              observation_prompt(plan, observations, target or 'question relevance and new evidence'),
                              [page], max_tokens=1024)
            accepted, bad = accept_observations(case, response, page, plan)
            new.extend(accepted)
            rejected.extend(bad)
            if target:
                attempts[target['id']] += 1
            history.append(dict(round=round_index, branch=branch, page=page, target=target,
                                state_before=before, accepted=accepted, rejected=bad,
                                parsed=parsed(response), request_id=response['request_id']))
        observations.extend(new)
        read.extend(page for _,page,_ in jobs)
        rounds += 1
    closure = can_merge(case, plan, observations, read)
    final = api.ask(case, 'final_'+digest([read,observations])[:16],
        'Answer the question using the supplied original pages and provisional evidence ledger. '
        'Verify correspondences, units, years and scope in the images. Literal quote matches are '
        'source anchors, not proof of entailment or completeness. Resolve contradictions; do not '
        'treat agreement or missing evidence as proof. Return {"answer":"concise final answer"}.'+
        '\nRequired relations: '+dumps(plan['relations'])+
        '\nEvidence ledger: '+dumps(observations)+
        '\nState: '+dumps(states(plan,observations))+
        '\nDocument page count: '+str(case['n_pages'])+'; pages supplied: '+dumps(read),
        read, max_tokens=2048)
    output = answer_result(final)
    output['mechanism'] = dict(plan=plan, read_pages=read, observations=observations,
        rejected=rejected, history=history, final_state=states(plan,observations),
        rounds=rounds, early_merge=stopped, merge_eligible=closure,
        anchored_relations=sum(s['status']=='anchored' for s in states(plan,observations).values()),
        source_anchor_is_semantic_proof=False)
    output['final_request_id'] = final['request_id']
    return output
