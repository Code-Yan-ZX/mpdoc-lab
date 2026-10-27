"""Source-only T044 page selectors and matched reader messages.

The selectors have no model client, labels, predictions or evaluator dependency.
B and C differ only in added page identities; their reader instructions are equal.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re


VERSION = 'T044-source-closure-v1'
EXTRA_PAGES = 4
TOKEN = re.compile(r'[a-z0-9]+', re.I)
STOP = set('a an and are as at be by does for from how in is it many of on or the '
           'there this to was what which with all document report paper article '
           'slides guidebook answer format please write give'.split())
EXTRACTION = (
    'Read the supplied source pages for the question. Extract relevant facts and '
    'any individually countable records, preserving page numbers, entity names, '
    'values, units and qualifications. Distinguish observed instances from '
    'reported totals, and repeated mentions from distinct instances. Do not '
    'assume the supplied pages cover the whole document. Return concise ordinary '
    'reading notes; report uncertainty and do not invent missing records. '
    'These notes will be checked alongside original document images.'
)
NOTES = (
    '\nAdditional reading notes from the same document follow. These notes are '
    'fallible, not verified facts. Check them against the available original '
    'images and document context. Missing observations do not establish absence. '
    'Keep the final answer format required above.\n'
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def terms(text):
    return [w.lower() for w in TOKEN.findall(text) if w.lower() not in STOP]


def bm25(question, pages):
    docs = [Counter(terms(page['text'])) for page in pages]
    df = Counter(term for doc in docs for term in doc)
    lengths = [sum(doc.values()) for doc in docs]
    avg = sum(lengths) / len(docs) if docs else 1
    query = Counter(terms(question)); output = {}
    for page, doc, length in zip(pages, docs, lengths):
        score = 0.
        for word, count in query.items():
            tf = doc[word]
            if tf:
                idf = math.log(1 + (len(docs) - df[word] + .5) / (df[word] + .5))
                score += count * idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * length / (avg or 1)))
        output[page['page']] = score
    return output


def select_pages(question, original_pages, index, maximum=EXTRA_PAGES):
    """B: global native BM25 + generic proximity. C: same + source edges.

    No source signal changes task eligibility. Absent structural edges, C=B.
    All edge metadata is exposed to both selectors and kept out of the prompts.
    """
    if type(maximum) is not int or not 0 <= maximum <= EXTRA_PAGES:
        raise ValueError('T044 adds between zero and four pages')
    pages = index['pages']; valid = {p['page'] for p in pages}
    if len(valid) != len(pages) or not set(original_pages) <= valid:
        raise ValueError('Duplicate index pages or invalid original physical pages')
    originals = set(original_pages)
    raw = bm25(question, pages); high = max(raw.values(), default=0.) or 1.
    common = {}
    for p in valid - originals:
        distance = min((abs(p - a) for a in originals), default=len(pages))
        common[p] = raw[p] / high + .20 / (distance or 1)
    b = sorted(common, key=lambda p: (-common[p], p))[:maximum]
    candidate_edges = []
    by_candidate = {}
    for edge in index.get('structure_edges', []):
        a, bpage = edge['from_page'], edge['to_page']
        if a not in valid or bpage not in valid or a == bpage:
            raise ValueError('Foreign or self structural edge')
        if a in originals and bpage not in originals:
            candidate_edges.append(edge)
            by_candidate.setdefault(bpage, []).append(edge)
    bonus = {p: .35 * max((e['strength'] for e in by_candidate.get(p, [])), default=0.)
             for p in common}
    c = sorted(common, key=lambda p: (-(common[p] + bonus[p]), p))[:maximum]
    if not candidate_edges:
        assert b == c
    return dict(version=VERSION, B=b, C=c, extra_page_budget=maximum,
                source_structure_available=bool(candidate_edges), selections_differ=b != c,
                triggered_edges=candidate_edges,
                selected_edges=[e for e in candidate_edges if e['to_page'] in c],
                ranking=[dict(page=p, bm25=raw[p], common_score=common[p],
                              structure_bonus=bonus[p], B_selected=p in b, C_selected=p in c)
                         for p in sorted(common)])


def load_source(case):
    context = case['method_context']
    path = Path(context['source_index_path'])
    if sha(path) != context['source_index_sha256']:
        raise ValueError('Full-document common source index changed')
    result = json.loads(path.read_bytes())
    if result['pdf_sha256'] != case['pdf_sha256']:
        raise ValueError('Source index belongs to another PDF')
    return result


def _source_payload(case):
    path = Path(case['source_qa_payload_path'])
    if sha(path) != case['source_qa_payload_sha256']:
        raise ValueError('Frozen original baseline payload changed')
    return json.loads(path.read_bytes())


def _allowed(case, page):
    if page not in {image['page'] for image in case['images']}:
        raise ValueError('Page absent from the frozen image whitelist')
    return dict(type='image_ref', page=page)


def added_pages(case, arm, config=None):
    if arm not in ('B', 'C'):
        return []
    context = case['method_context']
    result = list(context['selected_pages'][arm])
    if len(result) != len(set(result)) or len(result) > EXTRA_PAGES:
        raise ValueError('Invalid frozen extra-page selection')
    if set(result) & set(context['original_pages']):
        raise ValueError('Additional pages duplicate original pages')
    for page in result:
        _allowed(case, page)
    return result


def full_native_map_text(case, index):
    source = '\n\n'.join(f"PHYSICAL PDF PAGE {p['page']}\n{p['text']}" for p in index['pages'])
    return (EXTRACTION + '\nQuestion: ' + case['input']['question'] +
            '\nFull native text follows (image-only information can be absent):\n' + source)


def execution_arm(case, arm):
    if arm == 'D' and case['method_context'].get('D_execution_arm') == 'B':
        return 'B'
    return arm


def build_initial(case, arm, config=None):
    arm = execution_arm(case, arm)
    if arm == 'A':
        return baseline_messages(case)
    question = case['input']['question']
    if arm == 'D':
        index = load_source(case)
        # A data-time exact tokenizer check freezes a neutral B fallback when
        # this whole-text reference is over the declared input budget.
        content = [dict(type='text', text=full_native_map_text(case, index))]
    elif arm in ('B', 'C'):
        pages = added_pages(case, arm, config)
        content = [dict(type='text', text=EXTRACTION + '\nQuestion: ' + question +
                        '\nAdditional physical PDF pages: ' + ', '.join(map(str, pages)))]
        for page in pages:
            content.extend([dict(type='text', text=f'Physical PDF page {page}.'), _allowed(case, page)])
    else:
        raise ValueError('Unknown T044 arm')
    return [dict(role='user', content=content)]


def baseline_messages(case):
    """Message-equivalent A; the runner should use its whole exact payload."""
    payload = _source_payload(case)
    messages = deepcopy(payload['messages'])
    originals = case['method_context']['original_pages']
    image_i = 0
    for message in messages:
        if isinstance(message.get('content'), list):
            for i, part in enumerate(message['content']):
                if part.get('type') == 'image_url':
                    if image_i >= len(originals):
                        raise ValueError('Too many original baseline images')
                    message['content'][i] = _allowed(case, originals[image_i]); image_i += 1
    if image_i != len(originals):
        raise ValueError('Original baseline page/image mismatch')
    return messages


def build_final(case, arm, initial_text, config=None):
    arm = execution_arm(case, arm)
    if arm == 'A':
        return None
    messages = baseline_messages(case)
    if arm not in ('B', 'C', 'D'):
        raise ValueError('Unknown T044 arm')
    if not isinstance(initial_text, str):
        raise ValueError('Notes must be raw received text, including empty text')
    parts = messages[0]['content']
    if len(messages) != 1 or messages[0]['role'] != 'user' or parts[0].get('type') != 'text':
        raise ValueError('Expected original single-user baseline conversation')
    extra = added_pages(case, arm, config)
    pages = case['method_context']['original_pages'] + extra
    pattern = r'(<retrieved_pages>\s*)[^<]*(</retrieved_pages>)'
    parts[0]['text'], n = re.subn(pattern, lambda m: m[1] + ', '.join(map(str, pages)) + '\n' + m[2], parts[0]['text'])
    if n != 1:
        raise ValueError('Missing unique original retrieved_pages declaration')
    parts.append(dict(type='text', text=NOTES + initial_text))
    for page in extra:
        parts.extend([dict(type='text', text=f'Physical PDF page {page}.'), _allowed(case, page)])
    return messages
