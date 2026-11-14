"""Five paired, label-free retrieval interventions for T061.

The first four pairs change actual page allocation before an identical one-call
reader. The fifth pair shares a region proposal and supplies three equal-pixel
original-source crops. Scores are heuristics, never certified relevance or scope.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import math
from pathlib import Path
import re
from typing import Any

from .common import ART, answer_result, digest, extract_json, save, sha

ARMS = ('r1_sum', 'r1_minimax', 'r2_rrf', 'r2_quota', 'r3_open', 'r3_scope',
        'r4_neighbor', 'r4_closure', 'r5_zoom', 'r5_context')
K = 3
CROP_EDGE = 768
STOP = set('a an the is are was were be been of in on at for to from and or by as what which how much many does did do according document report please provide give this that these those with between than into all whole entire'.split())
QA_PROMPT = ('Read the supplied original PDF pages and answer the question. '
             'Use the specified entity, period, metric, unit, and requested scope. '
             'Do not use outside knowledge to invent missing information. '
             'Return JSON only: {"answer":"concise answer string"}.')
CROP_PROMPT = ('Answer the question from these three original-source crops. '
               'The source mapping lists physical PDF pages and normalized crop bounds in image order. '
               'Treat crops from the same page as overlapping observations, not independent votes. '
               'Return JSON only: {"answer":"concise answer string"}.')


def tokens(value: Any) -> set[str]:
    return {t for t in re.findall(r'[\w]+(?:[.,][0-9]+)?', str(value).casefold())
            if t not in STOP and (len(t) > 1 or t.isdigit())}


def page_value(case: dict, field: str, page: int, default=''):
    mapping = case.get(field, {})
    if not isinstance(mapping, dict):
        return default
    return mapping.get(str(page), mapping.get(page, default))


def candidate_pool(case: dict) -> list[int]:
    return list(dict.fromkeys(p for p in case.get('candidate_pages', [])
                             if type(p) is int and 1 <= p <= case['n_pages']))


def all_pages(case: dict) -> list[int]:
    return list(range(1, case['n_pages'] + 1))


def question_slots(question: str) -> list[dict]:
    """Deterministic question-only facets; no model, labels or old predictions.

    Explicit periods and quoted names are separate dependencies. Remaining
    content terms are facets too; this is a lexical proxy, not semantic parsing.
    """
    groups = []
    years = re.findall(r'\b(?:19|20)\d{2}\b', question)
    for year in dict.fromkeys(years):
        groups.append({'kind': 'year', 'text': year, 'terms': [year], 'weight': 2.0})
    for phrase in re.findall(r'["“]([^"”]+)["”]', question):
        ts = sorted(tokens(phrase))
        if ts:
            groups.append({'kind': 'quoted_entity', 'text': phrase, 'terms': ts, 'weight': 2.0})
    used = set().union(*(set(g['terms']) for g in groups)) if groups else set()
    for term in sorted(tokens(question) - used):
        groups.append({'kind': 'content', 'text': term, 'terms': [term], 'weight': 1.0})
    return groups


def bm25_scores(question: str, documents: dict[int, str]) -> dict[int, float]:
    """CPU BM25 with stable zero-query and empty-document behavior."""
    q = tokens(question)
    counts = {p: Counter(re.findall(r'\w+', str(text).casefold())) for p, text in documents.items()}
    lengths = {p: sum(c.values()) for p, c in counts.items()}
    avg = sum(lengths.values()) / max(1, len(lengths)) or 1.0
    scores = {p: 0.0 for p in documents}
    for term in q:
        df = sum(term in c for c in counts.values())
        idf = math.log(1 + (len(counts) - df + .5) / (df + .5))
        for page, c in counts.items():
            f = c.get(term, 0)
            scores[page] += idf * f * 2.2 / (f + 1.2 * (.25 + .75 * lengths[page] / avg)) if f else 0
    return scores


def ranked(scores: dict[int, float], pool: list[int]) -> list[int]:
    tie = {p: i for i, p in enumerate(pool)}
    return sorted(pool, key=lambda p: (-scores.get(p, 0.), tie[p]))


def combined_scores(case: dict, pool: list[int]) -> dict[int, float]:
    # Both arms see exactly the same summary/native index and old visual rank.
    question = case.get('question', '')
    native = bm25_scores(question, {p: page_value(case, 'native_texts', p) for p in pool})
    summary = bm25_scores(question, {p: page_value(case, 'summaries', p) for p in pool})
    old = {p: i for i, p in enumerate(candidate_pool(case))}
    nn = max(native.values(), default=0.) or 1.
    sn = max(summary.values(), default=0.) or 1.
    return {p: native[p]/nn + summary[p]/sn + .1/(1+old[p]) if p in old
            else native[p]/nn + summary[p]/sn for p in pool}


def choose_slots(case: dict, minimax: bool) -> tuple[list[int], dict]:
    pool = candidate_pool(case)[:30]
    if not pool:
        pool = all_pages(case)[:30]
    slots = question_slots(str(case.get('question', '')))
    per_page = {p: tokens(page_value(case, 'summaries', p)) for p in pool}
    weights = [s['weight'] for s in slots]
    coverage = {p: [len(set(s['terms']) & per_page[p])/len(s['terms']) for s in slots] for p in pool}
    totals = {p: sum(w*x for w, x in zip(weights, coverage[p])) for p in pool}
    ordinary = ranked(totals, pool)[:K]
    k = min(K, len(pool))
    if not minimax or not slots or not k:
        selected = ordinary
    else:
        # Exhaustive set objective at <=30 choose3: bottleneck first, number
        # of covered dependencies second, then weighted coverage and relevance.
        def objective(bundle):
            union = [max(coverage[p][i] for p in bundle) for i in range(len(slots))]
            return (min(union), sum(x > 0 for x in union),
                    sum(w*x for w, x in zip(weights, union)), sum(totals[p] for p in bundle))
        selected = list(max(combinations(pool, k), key=objective))
    return selected, {'slots': slots, 'page_slot_coverage': coverage, 'sum_scores': totals,
                      'ordinary_pages': ordinary, 'same_candidate_pool': pool,
                      'objective': 'bottleneck_then_dependency_coverage' if minimax else 'sum_per_page',
                      'coverage_is_semantic_truth': False}


def choose_channels(case: dict, quota: bool) -> tuple[list[int], dict]:
    pool = all_pages(case)
    visual = candidate_pool(case)
    visual = visual + [p for p in pool if p not in visual]
    native = bm25_scores(case['question'], {p: page_value(case, 'native_texts', p) for p in pool})
    summary = bm25_scores(case['question'], {p: page_value(case, 'summaries', p) for p in pool})
    channels = {'visual': visual, 'native': ranked(native, pool), 'summary': ranked(summary, pool)}
    positions = {name: {p: i+1 for i, p in enumerate(order)} for name, order in channels.items()}
    scores = {p: sum(1/(60+r[p]) for r in positions.values()) for p in pool}
    ordinary = ranked(scores, pool)[:K]
    if quota:
        selected = []
        for channel in channels.values():
            if len(selected) == min(K, len(pool)):
                break
            item = next((p for p in channel if p not in selected), None)
            if item is not None:
                selected.append(item)
    else:
        selected = ordinary
    return selected, {'channels': channels, 'rrf_scores': scores, 'ordinary_pages': ordinary,
                      'same_candidate_pool': pool, 'native_scores': native, 'summary_scores': summary,
                      'quota_policy': 'one_unique_page_per_visual_native_summary_channel' if quota else None,
                      'source_independence_claim': False}


def _blocks(case: dict, page: int) -> list[dict]:
    items = page_value(case, 'native_blocks', page, [])
    return [x for x in items if isinstance(x, dict) and valid_box(x.get('bbox'))]


def heading_text(case: dict, page: int) -> str:
    blocks = _blocks(case, page)
    if blocks:
        return '\n'.join(str(b.get('text', '')) for b in blocks if b['bbox'][1] < .3)
    return '\n'.join(str(page_value(case, 'native_texts', page)).splitlines()[:8])


def infer_scope(case: dict) -> dict:
    question = case['question'].casefold()
    n = case['n_pages']
    headings = {p: heading_text(case, p) for p in all_pages(case)}
    appendix_starts = [p for p, h in headings.items() if re.search(r'^\s*(?:appendix|appendices)\b', h, re.I | re.M)]
    if re.search(r'\b(?:appendix|appendices|supplementary)\b', question) and appendix_starts:
        first = min(appendix_starts)
        specific = re.search(r'\bappendix\s+([a-z])\b', question)
        if specific:
            label = specific.group(1)
            starts = [p for p, h in headings.items() if re.search(r'^\s*appendix\s+'+re.escape(label)+r'\b', h, re.I | re.M)]
            if starts:
                first = min(starts)
                last = min((p for p in appendix_starts if p > first), default=n+1)-1
                return {'type': 'specific_appendix', 'scope_pages': list(range(first, last+1)), 'label': label}
        return {'type': 'appendix', 'scope_pages': list(range(first, n+1))}
    if re.search(r'\bmain (?:text|body|paper)\b', question) and appendix_starts:
        return {'type': 'main_body', 'scope_pages': list(range(1, min(appendix_starts)))}
    section = re.search(r'\b(?:section|chapter)\s+([0-9]+(?:\.[0-9]+)*|[ivxlcdm]+)\b', question)
    if section:
        label = section.group(1)
        pattern = r'^\s*(?:(?:section|chapter)\s+)?'+re.escape(label)+r'(?:[.)\s:]|$)'
        starts = [p for p, h in headings.items() if re.search(pattern, h, re.I | re.M)]
        if starts:
            first = min(starts)
            generic = r'^\s*(?:(?:section|chapter)\s+)[0-9ivxlcdm]+\b'
            following = [p for p, h in headings.items() if p > first and re.search(generic, h, re.I | re.M)]
            last = min(following, default=n+1)-1
            return {'type': 'section', 'scope_pages': list(range(first, last+1)), 'label': label}
    printed = re.search(r'\b(?:printed\s+)?pages?\s+(\d+)\s*(?:through|to|[-–])\s*(\d+)\b', question)
    if printed:
        lo, hi = map(int, printed.groups())
        hits = []
        for p in all_pages(case):
            footer = '\n'.join(str(b.get('text', '')) for b in _blocks(case, p) if b['bbox'][1] >= .85)
            if any(lo <= int(v) <= hi for v in re.findall(r'^\s*(\d{1,4})\s*$', footer, re.M)):
                hits.append(p)
        if hits:
            return {'type': 'printed_page_range', 'scope_pages': hits, 'printed_range': [lo, hi]}
    return {'type': 'no_detectable_explicit_scope', 'scope_pages': all_pages(case)}


def choose_scope(case: dict, constrained: bool) -> tuple[list[int], dict]:
    pool = all_pages(case)
    scores = combined_scores(case, pool)
    ordinary = ranked(scores, pool)[:K]
    scope = infer_scope(case)
    allowed = set(scope['scope_pages'])
    order = ranked(scores, pool)
    selected = ([p for p in order if p in allowed]+[p for p in order if p not in allowed])[:K] if constrained else ordinary
    return selected, {'scope': scope, 'scope_is_certified': False, 'scores': scores,
                      'ordinary_pages': ordinary, 'same_candidate_pool': pool,
                      'out_of_scope_budget_fill': [p for p in selected if p not in allowed]}


def _title_terms(case: dict, page: int) -> set[str]:
    return tokens(heading_text(case, page))


def choose_closure(case: dict, closure: bool) -> tuple[list[int], dict]:
    pool = all_pages(case)
    scores = combined_scores(case, pool)
    order = ranked(scores, pool)
    if not order:
        return [], {'ordinary_pages': [], 'same_candidate_pool': [], 'edge_scores': {}}
    seed = order[0]
    ordinary = list(dict.fromkeys([seed]+[p for p in (seed-1, seed+1) if p in pool]+order))[:K]
    seed_text = str(page_value(case, 'native_texts', seed))
    seed_terms = tokens(seed_text)
    title = _title_terms(case, seed)
    question = tokens(case['question'])
    # Table identifiers and repeated column labels establish a lexical relation;
    # continuity is a heuristic, not a guarantee that the table has ended.
    ids = set(v.casefold() for v in re.findall(r'\btable\s+([a-z]?\d+(?:[.-]\d+)*)', seed_text, re.I))
    edge_scores, edges = {}, {}
    for p in pool:
        if p == seed:
            continue
        text = str(page_value(case, 'native_texts', p))
        ts = tokens(text)
        other_title = _title_terms(case, p)
        title_overlap = len(title & other_title)/max(1, len(title | other_title))
        shared = len((seed_terms & ts) & question)/max(1, len(question))
        other_ids = set(v.casefold() for v in re.findall(r'\btable\s+([a-z]?\d+(?:[.-]\d+)*)', text, re.I))
        same_table = bool(ids & other_ids)
        continued = bool(re.search(r'\b(?:continued|continuation|cont\.|footnote|notes?:)\b', text, re.I))
        distance = abs(p-seed)
        near = distance <= 2
        edge_scores[p] = (3*same_table + 2*title_overlap + shared + float(continued and near)
                          + .25/(1+distance) + .05*scores[p])
        edges[p] = {'same_table_id': same_table, 'title_jaccard': title_overlap,
                    'query_column_overlap': shared, 'continuation_or_note': continued,
                    'distance': distance, 'score': edge_scores[p]}
    selected = ([seed]+ranked(edge_scores, [p for p in pool if p != seed])[:K-1]) if closure else ordinary
    return selected, {'seed_page': seed, 'edge_scores': edges, 'ordinary_pages': ordinary,
                      'same_candidate_pool': pool, 'closure_is_certified': False,
                      'seed_table_ids': sorted(ids)}


def valid_box(box) -> bool:
    return (isinstance(box, (list, tuple)) and len(box) == 4 and
            all(type(v) in (float, int) and math.isfinite(v) for v in box) and
            0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)


def expanded(box, factor):
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    width, height = (box[2]-box[0])*factor, (box[3]-box[1])*factor
    return [max(0., cx-width/2), max(0., cy-height/2), min(1., cx+width/2), min(1., cy+height/2)]


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def choose_crop_boxes(case: dict, page: int, box: list[float], context: bool) -> tuple[list[list[float]], dict]:
    ordinary = [list(box), expanded(box, 1.7), expanded(box, 2.5)]
    blocks = _blocks(case, page)
    selected = []
    role_scores = []
    for block in blocks:
        b = block['bbox']
        if b[0] >= box[0] and b[1] >= box[1] and b[2] <= box[2] and b[3] <= box[3]:
            continue
        vertical_overlap = max(0., min(b[3], box[3])-max(b[1], box[1]))
        horizontal_overlap = max(0., min(b[2], box[2])-max(b[0], box[0]))
        text = str(block.get('text', ''))
        role = ('row_label' if b[2] <= box[0]+.005 and vertical_overlap > 0
                else 'column_header' if b[3] <= box[1]+.005 and horizontal_overlap > 0
                else 'unit_or_footnote' if re.search(r'\b(?:units?|million|billion|thousand|percent|note|source)\b|[%$€£]', text, re.I)
                else 'other')
        distance = abs((b[0]+b[2]-box[0]-box[2])/2)+abs((b[1]+b[3]-box[1]-box[3])/2)
        score = {'row_label': 2., 'column_header': 2., 'unit_or_footnote': 1.8, 'other': 0.}[role]
        score += .3*len(tokens(case['question']) & tokens(text))-.2*distance
        role_scores.append({'bbox': b, 'role': role, 'score': score, 'text_sha256': digest(text)})
    # One focal crop plus two nonredundant relation witnesses. The candidates
    # are original native-layout blocks; no invented header text is rendered.
    used_roles = set()
    for item in sorted(role_scores, key=lambda x: (-x['score'], x['bbox'][1], x['bbox'][0])):
        if item['role'] == 'other' or item['role'] in used_roles:
            continue
        selected.append(item)
        used_roles.add(item['role'])
        if len(selected) == 2:
            break
    context_boxes = [list(box)] + [_union(box, s['bbox']) for s in selected]
    while len(context_boxes) < 3:
        context_boxes.append(ordinary[len(context_boxes)])
    return context_boxes if context else ordinary, {'ordinary_boxes': ordinary,
        'context_boxes': context_boxes, 'relation_blocks': selected, 'block_scores': role_scores,
        'native_block_count': len(blocks), 'roles_are_geometric_proxies': True, 'pixel_budget_per_arm': 3*CROP_EDGE*CROP_EDGE}


def render_crops(case: dict, page: int, boxes: list[list[float]], arm: str) -> tuple[list[Path], list[dict]]:
    import fitz
    from PIL import Image
    case_key = digest([case.get('pdf_sha256', ''), case['sample_id'], page])[:20]
    directory = ART/'retrieval_crops'/case_key/arm
    directory.mkdir(parents=True, exist_ok=True)
    paths, mappings = [], []
    with fitz.open(case['pdf_path']) as pdf:
        source = pdf[page-1]
        for i, box in enumerate(boxes):
            if not valid_box(box):
                raise ValueError('Invalid crop bounds')
            rect = source.rect
            clip = fitz.Rect(rect.x0+box[0]*rect.width, rect.y0+box[1]*rect.height,
                             rect.x0+box[2]*rect.width, rect.y0+box[3]*rect.height)
            scale = CROP_EDGE/max(clip.width, clip.height)
            pix = source.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
            image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            image.thumbnail((CROP_EDGE, CROP_EDGE), Image.Resampling.LANCZOS)
            canvas = Image.new('RGB', (CROP_EDGE, CROP_EDGE), 'white')
            offset = ((CROP_EDGE-image.width)//2, (CROP_EDGE-image.height)//2)
            canvas.paste(image, offset)
            path = directory/f'{i+1}_{digest(box)[:12]}.png'
            canvas.save(path)
            paths.append(path)
            mappings.append({'source_page': page, 'bbox': list(box), 'path': str(path),
                             'sha256': sha(path), 'width': CROP_EDGE, 'height': CROP_EDGE,
                             'source_pdf_sha256': case.get('pdf_sha256'),
                             'content_size': list(image.size), 'letterbox_offset': list(offset)})
    return paths, mappings


def _event(stage, result, pages, **extra):
    return {'stage': stage, 'request_id': result.get('request_id'), 'pages': list(pages), **extra}


def _r5(case, api, arm, workdir):
    initial = candidate_pool(case)[:2] or all_pages(case)[:2]
    prompt = ('Locate the single original visual region most relevant to the question. '
              'Return JSON {"page":1,"bbox":[0.1,0.1,0.9,0.9]}; page must be one of the supplied '
              'physical PDF pages and bbox is [left,top,right,bottom] in normalized full-page coordinates. '
              'Give a tight region containing the target value, object, table body or chart; do not answer the question.')
    proposal = api.ask(case, 'r5_shared_proposal', prompt, initial, max_tokens=1024, temperature=0)
    trace = [_event('r5_shared_proposal', proposal, initial)]
    parsed = extract_json(proposal)
    mechanism = {'arm': arm, 'family': 'context_closure_crops', 'initial_pages': initial,
                 'same_proposal': True, 'logical_call_budget': 2, 'source': 'original_pdf_and_native_layout'}
    if (proposal.get('finish_reason') != 'stop' or not isinstance(parsed, dict) or
            type(parsed.get('page')) is not int or parsed['page'] not in initial or
            not valid_box(parsed.get('bbox'))):
        mechanism.update(failure='invalid_shared_region_proposal', intervention_active=False, noop=False)
        return {'answer': '', 'valid': False, 'trace': trace, 'mechanism': mechanism}
    page, box = parsed['page'], list(parsed['bbox'])
    boxes, diagnostic = choose_crop_boxes(case, page, box, arm == 'r5_context')
    images, mapping = render_crops(case, page, boxes, arm)
    active = diagnostic['ordinary_boxes'] != diagnostic['context_boxes']
    mechanism.update(diagnostic, selected_page=page, selected_bbox=box, image_mapping=mapping,
                     intervention_active=active, activated=active, noop=not active)
    # Same stage yields the same paired seed. Source mapping is factual input,
    # not an arm-specific instruction; actual payload differs with crop bounds.
    source_map = [{k: m[k] for k in ('source_page', 'bbox')} for m in mapping]
    response = api.ask(case, 'r5_shared_read', CROP_PROMPT+'\nSource mapping: '+__import__('json').dumps(source_map),
                       [page], images=images, max_tokens=2048, temperature=0)
    trace.append(_event('r5_shared_read', response, [page], image_mapping=mapping))
    result = answer_result(response, trace=trace, mechanism=mechanism)
    save(Path(workdir)/(arm+'_mechanism.json'), mechanism)
    return result


def run(case, api, arm, workdir):
    if arm not in ARMS:
        raise ValueError('Unregistered retrieval arm: '+str(arm))
    if any(k in case for k in ('answer', 'evidence_pages', 'historical_scores')):
        raise ValueError('Private label in retrieval case')
    if type(case.get('n_pages')) is not int or case['n_pages'] < 1:
        raise ValueError('Invalid PDF physical page count')
    if arm.startswith('r5_'):
        return _r5(case, api, arm, workdir)
    family = arm.split('_')[0]
    functions = {'r1': lambda: choose_slots(case, arm == 'r1_minimax'),
                 'r2': lambda: choose_channels(case, arm == 'r2_quota'),
                 'r3': lambda: choose_scope(case, arm == 'r3_scope'),
                 'r4': lambda: choose_closure(case, arm == 'r4_closure')}
    pages, diagnostic = functions[family]()
    baseline = diagnostic['ordinary_pages']
    # The ordinary arm also records whether its paired intervention would act.
    paired = {'r1': lambda: choose_slots(case, True), 'r2': lambda: choose_channels(case, True),
              'r3': lambda: choose_scope(case, True), 'r4': lambda: choose_closure(case, True)}
    treated, _ = paired[family]()
    selected_rank_order = list(pages)
    # Common physical order isolates which pages were acquired from order effects.
    pages = sorted(pages)
    active = set(treated) != set(baseline)
    mechanism = dict(diagnostic, arm=arm, family=family, read_pages=pages,
                     selected_rank_order=selected_rank_order, ordinary_read_pages=sorted(baseline),
                     page_set_changed=active, read_order_policy='ascending_physical_page',
                     paired_intervention_pages=treated, intervention_active=active, activated=active, noop=not active,
                     logical_call_budget=1, requested_k=K, actual_k=len(pages),
                     source='question_static_summaries_native_pdf_index_and_cached_visual_rank',
                     private_label_access=False,
                     index_sha256=digest({f: case.get(f, {}) for f in ('candidate_pages', 'summaries', 'native_texts', 'native_blocks')}))
    stage = family+'_shared_read'
    response = api.ask(case, stage, QA_PROMPT, pages, max_tokens=2048, temperature=0)
    result = answer_result(response, trace=[_event(stage, response, pages)], mechanism=mechanism)
    save(Path(workdir)/(arm+'_mechanism.json'), mechanism)
    return result
