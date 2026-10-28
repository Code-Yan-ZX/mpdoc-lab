"""Source-only full-document BM25 + ColQwen RRF control for T045.

``rank(question, doc_id, pool_info, page_budget=8)`` is pure CPU code. It
requires every physical page in both channels; a historical top-30 list is
not an acceptable visual input. BM25 and RRF60 reuse the frozen T039 functions.
No entry point loads an encoder, calls an API, or starts a GPU process.

Existing T029 full-page scores can be reused for the exact question and PDF.
That reuse avoids new encoding, but historical indexing/query costs are not
zero. For new questions, the caller must separately own, freeze, and account
for query encoding before using ``score_cached_embeddings``.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
import math
from pathlib import Path
import re

from src.t039 import headroom_retrieve as previous


RULES = {
    'version': 't045_full_native_colqwen_rrf60_v1',
    'bm25': deepcopy(previous.RULES['bm25']),
    'tokenizer': previous.RULES['tokenizer'],
    'stopwords': list(previous.RULES['stopwords']),
    'native_text': 'entire_available_native_page_no_summary_or_prefix',
    'unknown_native_text': 'explicit_status_and_zero_BM25_text',
    'fusion': deepcopy(previous.RULES['fusion']),
    'tie_break': 'score_descending_then_physical_page_ascending',
    'selection': 'top_min_page_budget_total_pages_then_physical_reader_order',
    'default_page_budget': 8,
    'cache_cost': 'reused_not_free_historical_build_cost_separate',
}
RULES_SHA256 = previous.digest(RULES)
CARD_RULES = {
    'version': 't045_source_card_line_bm25_context_v1',
    'max_unit_characters': 240,
    'default_char_budget': 1200,
    'ranking': 'T039_BM25_over_native_line_units_then_source_offset',
    'plain': 'ranked_units',
    'context': 'best_unit_then_nearest_up_to2_prior_and2_following_anchors_then_immediate_neighbors_then_ranked_units',
    'prior_anchor_window': 8,
    'following_anchor_window': 6,
    'assembly': 'priority_order_source_substrings_newline_separated_clip_final_unit',
    'no_query_overlap': 'context_equals_plain',
    'source_budget': 'min(char_budget,len(original_page_text))_including_inserted_newlines',
}
CARD_RULES_SHA256 = previous.digest(CARD_RULES)
_ANCHOR = re.compile(
    r'\b(?:table|figure|note|notes|footnote|source|sources|continued|currency|unit|units|'
    r'thousand|thousands|million|millions|billion|billions|percent|percentage|'
    r'year\s+ended|years\s+ended|fiscal|quarter|quarters|unaudited|restated)\b|'
    r'[$€£¥%]|\b(?:USD|EUR|GBP|RMB|CNY)\b|'
    r'(?:单位|注：|注:|备注|续表|万元|亿元|截至|年度)', re.IGNORECASE)
_POOL_KEYS = frozenset(('doc_id', 'pdf_sha256', 'native_pages', 'colqwen_scores',
                        'visual_question_sha256', 'visual_pdf_sha256', 'visual_source'))
_PAGE_KEYS = frozenset(('page_1based', 'text', 'native_text_status'))
_SOURCE_KEYS = frozenset(('kind', 'artifact_path', 'artifact_sha256', 'score_origin'))


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _pages(pages):
    _need(isinstance(pages, list) and pages, 'Require all physical native pages')
    for number, page in enumerate(pages, 1):
        _need(isinstance(page, dict) and set(page) == _PAGE_KEYS,
              'Native page accepts only physical page, text, and status; no labels')
        _need(type(page['page_1based']) is int and page['page_1based'] == number,
              'Physical pages must be contiguous, one-based, and unique')
        _need(isinstance(page['text'], str) and page['native_text_status'] in
              ('available', 'unknown_no_valid_native_text'), 'Invalid native page content/status')
    return pages


def _scores(scores, total_pages):
    _need(isinstance(scores, list) and len(scores) == total_pages,
          'ColQwen must score every physical page, not a top-k pool')
    _need(all(type(value) in (int, float) and math.isfinite(value) for value in scores),
          'Visual scores must be finite numbers, never missing or boolean')
    return {number: float(value) for number, value in enumerate(scores, 1)}


def make_pool(question, doc_id, native_index, visual):
    """Project separately validated source-only native/visual artifacts.

    ``native_index`` is the output of ``load_native_index``. ``visual`` is
    the exact output of ``load_t029_visual_scores`` or an equivalent caller-
    frozen record with full scores and query/PDF provenance. Never pass a
    whole benchmark case or a result record to this function.
    """
    _need(isinstance(native_index, dict) and set(native_index) ==
          {'pdf_path', 'pdf_sha256', 'pages', 'extraction'}, 'Unexpected native-index fields')
    _need(isinstance(visual, dict) and set(visual) ==
          {'scores', 'question_sha256', 'pdf_sha256', 'source'}, 'Unexpected visual fields')
    pool = dict(doc_id=doc_id, pdf_sha256=native_index['pdf_sha256'],
                native_pages=deepcopy(native_index['pages']),
                colqwen_scores=list(visual['scores']),
                visual_question_sha256=visual['question_sha256'],
                visual_pdf_sha256=visual['pdf_sha256'], visual_source=deepcopy(visual['source']))
    _validate(question, doc_id, pool, RULES['default_page_budget'])
    return pool


def _validate(question, doc_id, pool_info, page_budget):
    _need(isinstance(question, str) and question.strip(), 'Question must be nonempty text')
    _need(isinstance(doc_id, str) and doc_id.strip(), 'Document identity is required')
    _need(type(page_budget) is int and page_budget > 0, 'Page budget must be a positive integer')
    _need(isinstance(pool_info, dict) and set(pool_info) == _POOL_KEYS,
          'Only registered source-only pool fields are accepted; no GT/result fields')
    _need(pool_info['doc_id'] == doc_id, 'Pool document identity differs')
    _need(previous._hash(pool_info['pdf_sha256']), 'Missing PDF SHA256')
    _need(pool_info['visual_pdf_sha256'] == pool_info['pdf_sha256'], 'Visual/native PDF identity differs')
    _need(pool_info['visual_question_sha256'] == previous.digest(question), 'Visual query identity differs')
    source = pool_info['visual_source']
    _need(isinstance(source, dict) and set(source) == _SOURCE_KEYS and
          all(isinstance(value, str) and value for value in source.values()) and
          previous._hash(source['artifact_sha256']), 'Visual provenance is incomplete or has unknown fields')
    _need(Path(source['artifact_path']).is_absolute(), 'Visual provenance path must be absolute')
    return _pages(pool_info['native_pages'])


def rank(question, doc_id, pool_info, *, page_budget=8):
    """Rank all physical pages and select the fixed-budget reader input.

    Returns complete per-channel rankings, per-page scores, selected ranked
    pages, and physically sorted reader pages. The only query input is the
    original question. No answer, support annotation, or model outcome is
    accepted. All pages, including those without native text, remain eligible.
    """
    pages = _validate(question, doc_id, pool_info, page_budget)
    visual = _scores(pool_info['colqwen_scores'], len(pages))
    bm25 = previous.full_bm25_scores(pages, question)
    result = previous.fuse_scores(bm25, visual, len(pages))
    chosen = result['rrf_ranked_pages'][:min(page_budget, len(pages))]
    result.update(selected_ranked_pages=chosen, selected_reader_pages=sorted(chosen),
                  doc_id=doc_id, pdf_sha256=pool_info['pdf_sha256'],
                  question_sha256=previous.digest(question), total_pages=len(pages),
                  page_budget=page_budget, rules_sha256=RULES_SHA256,
                  pool_sha256=previous.digest(pool_info),
                  visual_source=deepcopy(pool_info['visual_source']),
                  native_text_unknown_pages=[p['page_1based'] for p in pages
                                             if p['native_text_status'] != 'available'])
    return result


def load_native_index(pdf_path, expected_pdf_sha256, *, index_path=None, expected_index_sha256=None):
    """Read an exact source cache or extract the complete PDF on CPU.

    Returns only page text/status and provenance. Does not write caches or
    silently fall back after a cache/hash failure. Native extraction is not
    OCR, so scanned pages remain explicitly unknown in the lexical channel.
    """
    pdf_path = Path(pdf_path).resolve()
    _need(previous.sha(pdf_path) == expected_pdf_sha256, 'PDF differs from frozen source')
    if index_path is None:
        _need(expected_index_sha256 is None, 'Index SHA given without index path')
        index = previous.mine.extract_pdf(pdf_path, expected_pdf_sha256)
    else:
        _need(previous._hash(expected_index_sha256) and previous.sha(index_path) == expected_index_sha256,
              'Native cache SHA differs')
        index = json.loads(Path(index_path).read_text())
        _need(set(index) == {'pdf_path', 'pdf_sha256', 'pages', 'extraction'},
              'Expected source-only extraction cache, never a mined/label file')
    previous._reject_labels(index)
    _need(index['pdf_sha256'] == expected_pdf_sha256 and Path(index['pdf_path']).resolve() == pdf_path,
          'Native cache refers to another PDF')
    import pymupdf
    with pymupdf.open(pdf_path) as pdf:
        _need(len(index['pages']) == len(pdf), 'Native cache does not cover the complete PDF')
    pages = [{key: page[key] for key in _PAGE_KEYS} for page in index['pages']]
    _pages(pages)
    _need(previous.sha(pdf_path) == expected_pdf_sha256, 'PDF changed during source read')
    return dict(pdf_path=str(pdf_path), pdf_sha256=expected_pdf_sha256, pages=pages,
                extraction=index['extraction'])


@lru_cache(maxsize=2)
def _t029_projection(resources_path, resources_sha256):
    """Isolate retrieval fields once; no QA/answer/status is exposed downstream."""
    _need(previous.sha(resources_path) == resources_sha256, 'T029 resource artifact SHA differs')
    raw = json.loads(Path(resources_path).read_text())
    projected = {}
    for value in raw['cases'].values():
        key = (value['doc_id'], value['question'])
        row = (tuple(value['colqwen_scores']), value['score_source'])
        if key in projected:
            _need(projected[key] == row, 'Duplicate document/question has different legacy visual scores')
        projected[key] = row
    return projected


def load_t029_visual_scores(question, doc_id, total_pages, *, pdf_path,
                            resource_manifest_path, expected_manifest_sha256,
                            resources_path=None):
    """Reuse full visual scores only under T029's frozen artifact/PDF hashes.

    Historical scores are indexed by physical page, not candidate-list order.
    The resource artifact contains unrelated run metadata; this loader reads
    only doc_id, question, colqwen_scores, and score_source into its projection.
    New queries fail explicitly and require separately accounted encoding.
    """
    manifest_path = Path(resource_manifest_path).resolve()
    _need(previous.sha(manifest_path) == expected_manifest_sha256, 'T029 resource manifest SHA differs')
    manifest = json.loads(manifest_path.read_text())
    resources_path = Path(resources_path or manifest_path.with_name('docmemo_resources.json')).resolve()
    expected_resources = manifest.get(str(resources_path))
    _need(previous._hash(expected_resources), 'Visual resource artifact absent from frozen manifest')
    pdf_path = Path(pdf_path).resolve()
    expected_pdf = manifest.get(str(pdf_path))
    _need(previous._hash(expected_pdf) and previous.sha(pdf_path) == expected_pdf,
          'PDF is absent from frozen manifest or its bytes changed')
    _need(previous.sha(resources_path) == expected_resources, 'T029 resource artifact SHA differs')
    projected = _t029_projection(str(resources_path), expected_resources)
    _need((doc_id, question) in projected, 'Exact query absent from cache; separately encode it')
    scores, origin = projected[(doc_id, question)]
    _scores(list(scores), total_pages)
    return dict(scores=list(scores), question_sha256=previous.digest(question), pdf_sha256=expected_pdf,
                source=dict(kind='reused_full_T029_ColQwen_scores', artifact_path=str(resources_path),
                            artifact_sha256=expected_resources, score_origin=origin))


def score_cached_embeddings(query_embedding, page_embeddings_path, *, expected_sha256,
                            total_pages, batch_size=16):
    """CPU float32 MaxSim over all cached page vectors, without encoding.

    Query embedding must already be on CPU and separately bound to the query
    and encoder. The caller owns that provenance and its encoding cost. This
    helper returns numeric page scores only; ``rank`` additionally requires
    question/PDF provenance. Historical vectors retain their original padding.
    """
    _need(type(total_pages) is int and total_pages > 0 and type(batch_size) is int and batch_size > 0,
          'Invalid full-page count/batch size')
    _need(previous._hash(expected_sha256) and previous.sha(page_embeddings_path) == expected_sha256,
          'Page embedding cache SHA differs')
    import torch
    _need(isinstance(query_embedding, torch.Tensor) and query_embedding.device.type == 'cpu',
          'Provide an already encoded CPU query tensor')
    query = query_embedding.detach()
    if query.ndim == 3 and query.shape[0] == 1:
        query = query[0]
    _need(query.ndim == 2 and all(query.shape) and bool(torch.isfinite(query).all()), 'Invalid query embedding')
    pages = torch.load(page_embeddings_path, map_location='cpu', weights_only=True)
    _need(isinstance(pages, (torch.Tensor, list, tuple)) and len(pages) == total_pages,
          'Cached page embedding count differs from full PDF')
    if isinstance(pages, torch.Tensor):
        _need(pages.ndim == 3, 'Expected [pages, patches, dimensions] embeddings')
    for page in pages:
        _need(isinstance(page, torch.Tensor) and page.ndim == 2 and all(page.shape) and
              page.shape[1] == query.shape[1] and bool(torch.isfinite(page).all()), 'Invalid page embedding')
    values = []
    with torch.inference_mode():
        query = query.float()
        for start in range(0, total_pages, batch_size):
            batch = torch.nn.utils.rnn.pad_sequence(
                [page.float() for page in pages[start:start + batch_size]], batch_first=True)
            scores = torch.einsum('qd,psd->pqs', query, batch).amax(dim=-1).sum(dim=-1)
            values.extend(scores.tolist())
    _scores(values, total_pages)
    return values


def source_card_details(question, page_text, char_budget=1200, dependency=False):
    """Build equal-length source excerpts with auditable original offsets.

    Both arms see the identical complete page and use the same BM25 seed.
    ``dependency`` changes only the priority of nearby header/unit/note-like
    units and adjacent context. This is a fixed, untrained heuristic, not a
    semantic sufficiency certificate. Every non-separator character is copied
    from the source. No answer, page annotation, or generated fact is used.
    """
    _need(isinstance(question, str) and question.strip(), 'Question must be nonempty text')
    _need(isinstance(page_text, str), 'Page text must be a string')
    _need(type(char_budget) is int and char_budget > 0, 'Card budget must be a positive integer')
    _need(type(dependency) is bool, 'Dependency switch must be boolean')
    target = min(char_budget, len(page_text))
    if len(page_text) <= char_budget:
        return dict(text=page_text, spans=[dict(start=0, end=len(page_text))] if page_text else [],
                    source_characters=len(page_text), output_characters=len(page_text),
                    char_budget=char_budget, dependency=dependency, seed_unit=None,
                    unit_priority=[], rules_sha256=CARD_RULES_SHA256,
                    source_sha256=previous.digest(page_text))
    units = []
    cursor = 0
    for line in page_text.splitlines(keepends=True):
        for offset in range(0, len(line), CARD_RULES['max_unit_characters']):
            end = min(len(line), offset + CARD_RULES['max_unit_characters'])
            units.append(dict(page_1based=len(units) + 1, start=cursor + offset,
                              end=cursor + end, text=line[offset:end]))
        cursor += len(line)
    _need(cursor == len(page_text) and units, 'Source segmentation lost characters')
    scores = previous.mine.bm25_scores(units, question)
    ordered = sorted(range(len(units)), key=lambda i: (-scores[i + 1], units[i]['start']))
    seed = ordered[0]
    priority = list(ordered)
    if dependency and scores[seed + 1] > 0:
        preceding = [i for i in range(seed - 1, max(-1, seed - 9), -1)
                     if _ANCHOR.search(units[i]['text'])][:2]
        following = [i for i in range(seed + 1, min(len(units), seed + 7))
                     if _ANCHOR.search(units[i]['text'])][:2]
        # Original offsets, not asserted semantic relationships, determine
        # vicinity. Plain and context use precisely the same lexical seed.
        proposals = [seed] + preceding + following + [seed - 1, seed + 1] + ordered
        priority = list(dict.fromkeys(i for i in proposals if 0 <= i < len(units)))
    chunks, spans = [], []
    used = 0
    for i in priority:
        if used == target:
            break
        if chunks:
            chunks.append('\n'); used += 1
            if used == target:
                break
        take = min(target - used, units[i]['end'] - units[i]['start'])
        start, end = units[i]['start'], units[i]['start'] + take
        chunks.append(page_text[start:end]); used += take
        spans.append(dict(start=start, end=end))
    card = ''.join(chunks)
    _need(len(card) == target, 'Card did not fill its fixed character budget')
    return dict(text=card, spans=spans, source_characters=sum(s['end'] - s['start'] for s in spans),
                output_characters=len(card), char_budget=char_budget, dependency=dependency,
                seed_unit=seed, unit_priority=priority, rules_sha256=CARD_RULES_SHA256,
                source_sha256=previous.digest(page_text))


def source_card(question, page_text, char_budget=1200, dependency=False):
    """Return a fixed-budget excerpt; use source_card_details for source offsets."""
    return source_card_details(question, page_text, char_budget, dependency)['text']
