"""Offline source-only diagnostic. Writes only /tmp, never T045 inputs/results."""
from __future__ import annotations
import collections
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path('/home/yzx/doct/mpdoc-lab')
ART = Path('/home/yzx/doct/artifacts/T045')
OUT = ROOT / 'research/results/T045'
REPORT = Path('/tmp/T045_zero_bm25_diagnostic.json')
sys.path.insert(0, str(ROOT))
reads = {}


def sha(path):
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    reads[str(path)] = {'sha256': h.hexdigest(), 'bytes': after.st_size, 'mtime_ns': after.st_mtime_ns}
    return h.hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


freeze_path = OUT / 'freeze.json'
freeze_hash = sha(freeze_path)
freeze = json.loads(freeze_path.read_text())
plan_path = OUT / 'plan.json'
assert sha(plan_path) == freeze['plan_sha256']
plan = json.loads(plan_path.read_text())
source_paths = [ROOT / p for p in ('src/t045/retrieval.py', 'src/t045/prepare_inputs.py',
    'src/t045/runner.py', 'src/t039/headroom_retrieve.py', 'src/t039/mine.py',
    'prompts/page_retrieval_prompt.txt')]
for path in source_paths:
    assert sha(path) == freeze['sources'][str(path)]

# Import these CPU-only pure source functions, never CLI/encoding/model entry points.
from src.t045.retrieval import source_card_details, RULES_SHA256, CARD_RULES_SHA256
from src.t039.headroom_retrieve import full_bm25_scores, fuse_scores
from src.t039.mine import tokens, STOPWORDS

case_path = Path(plan['cases_path'])
assert sha(case_path) == plan['cases_sha256']
cases = []
for line in case_path.read_text().splitlines():
    row = json.loads(line)
    # This is the ONLY projection accessed from the mixed case artifact.
    # No answer/evidence/group/question-type/correctness field is accessed.
    cases.append({'sample_id': row['sample_id'], 'split': row['split'],
        'question': row['input']['question'], 'doc_id': row['input']['doc_id'],
        'pdf_path': row['pdf_path'], 'pdf_sha256': row['pdf_sha256'],
        'question_sha256': row['question_sha256']})
    del row
assert len(cases) == 166 and collections.Counter(c['split'] for c in cases) == {'interface': 6, 'formal': 160}
assert {c['sample_id'] for c in cases} == set(freeze['case_resources'])
template = (ROOT / 'prompts/page_retrieval_prompt.txt').read_text()
rows = []


def bound_json(path):
    expected = freeze['prepared_resources'][str(path)]
    assert sha(path) == expected
    return json.loads(path.read_text())


def nav_prompt(question, candidates, cards):
    formatted = ''.join(f'Page {p}: {cards[str(p)]}\n\n'
        for p in sorted(candidates) if str(p) in cards and cards[str(p)])
    return template.format(PAGE_SUMMARIES=formatted, USER_QUERY=question)


def comparison(old, new):
    return {'rrf_ranked': old, 'control_ranked': new,
        'rrf_physical_order': sorted(old), 'control_physical_order': sorted(new),
        'rank_order_changed': old != new, 'page_set_changed': set(old) != set(new),
        'physical_order_changed': sorted(old) != sorted(new),
        'removed_from_rrf': sorted(set(old) - set(new)),
        'added_by_control': sorted(set(new) - set(old)),
        'overlap_pages': len(set(old) & set(new)),
        'replacements': len(set(new) - set(old))}


for case in cases:
    sid = case['sample_id']
    ranking_path = ART / 'rankings' / (sid + '.json')
    native_path = ART / 'native' / (sid + '.json')
    rank = bound_json(ranking_path)
    native = bound_json(native_path)
    n = rank['total_pages']
    assert rank['doc_id'] == case['doc_id']
    assert rank['question_sha256'] == case['question_sha256'] == digest(case['question'])
    assert rank['pdf_sha256'] == native['pdf_sha256'] == case['pdf_sha256']
    assert native['pdf_path'] == case['pdf_path']
    if case['pdf_path'] not in reads:
        assert sha(case['pdf_path']) == case['pdf_sha256']
    assert freeze['case_resources'][sid][case['pdf_path']] == case['pdf_sha256']
    assert rank['rules_sha256'] == RULES_SHA256 and rank['page_budget'] == 8
    assert len(native['pages']) == n
    assert [p['page_1based'] for p in native['pages']] == list(range(1, n + 1))
    bm = {p['page_1based']: p['bm25_score'] for p in rank['pages']}
    visual = {p['page_1based']: p['colqwen_score'] for p in rank['pages']}
    assert all(type(v) in (int, float) and math.isfinite(v) for v in list(bm.values()) + list(visual.values()))
    assert full_bm25_scores(native['pages'], case['question']) == bm
    replay = fuse_scores(bm, visual, n)
    assert all(rank[k] == replay[k] for k in replay)
    assert rank['hybrid_pages'] == rank['rrf_ranked_pages']
    origin = rank['visual_source']
    if origin['artifact_path'] not in reads:
        # Opaque byte hashing only: never parse legacy QA/outcome metadata.
        assert sha(origin['artifact_path']) == origin['artifact_sha256']
    assert reads[origin['artifact_path']]['sha256'] == origin['artifact_sha256']
    pool = dict(doc_id=case['doc_id'], pdf_sha256=case['pdf_sha256'], native_pages=native['pages'],
        colqwen_scores=[visual[p] for p in range(1, n + 1)],
        visual_question_sha256=case['question_sha256'], visual_pdf_sha256=case['pdf_sha256'],
        visual_source=origin)
    assert digest(pool) == rank['pool_sha256']
    zero = all(v == 0 for v in bm.values())
    col = sorted(visual, key=lambda p: (-visual[p], p))
    assert col == rank['colqwen_ranked_pages']
    if zero:
        assert rank['bm25_ranked_pages'] == list(range(1, n + 1))
    control = col if zero else rank['rrf_ranked_pages']
    top8 = comparison(rank['rrf_ranked_pages'][:8], control[:8])
    assert top8['rrf_physical_order'] == rank['selected_reader_pages']
    top30 = comparison(rank['rrf_ranked_pages'][:30], control[:30])
    texts = {p['page_1based']: p['text'] for p in native['pages']}
    query_terms = set(tokens(case['question'])) - STOPWORDS
    available_source_terms = set()
    for page in native['pages']:
        if page['native_text_status'] == 'available':
            available_source_terms.update(tokens(page['text']))
    overlap = query_terms & available_source_terms
    if zero:
        assert not overlap
    cards_info = {}
    bindings = {'ranking': {'path': str(ranking_path), 'sha256': reads[str(ranking_path)]['sha256']},
        'native': {'path': str(native_path), 'sha256': reads[str(native_path)]['sha256']},
        'pdf': {'path': case['pdf_path'], 'sha256': case['pdf_sha256']},
        'visual_upstream': origin}
    for arm, dependency in [('E_plain', False), ('F_context', True)]:
        path = ART / 'cards' / arm / (sid + '.json')
        saved = bound_json(path)
        assert saved['candidate_pages'] == top30['rrf_ranked']
        assert saved['question_sha256'] == case['question_sha256']
        assert saved['pdf_sha256'] == case['pdf_sha256']
        assert saved['rules_sha256'] == CARD_RULES_SHA256
        if zero:
            # Reproduce source-only excerpts; no model inference or outputs.
            old_cards = {str(p): source_card_details(case['question'], texts[p], 1200, dependency)['text']
                         for p in top30['rrf_ranked']}
            assert old_cards == saved['cards']
            new_cards = {str(p): source_card_details(case['question'], texts[p], 1200, dependency)['text']
                         for p in top30['control_ranked']}
        else:
            old_cards = new_cards = saved['cards']
        old_prompt = nav_prompt(case['question'], top30['rrf_ranked'], old_cards)
        new_prompt = nav_prompt(case['question'], top30['control_ranked'], new_cards)
        cards_info[arm] = {'rrf_nonempty_presented_pages': sorted(int(p) for p,v in old_cards.items() if v),
            'control_nonempty_presented_pages': sorted(int(p) for p,v in new_cards.items() if v),
            'rrf_all_cards_empty': not any(old_cards.values()),
            'control_all_cards_empty': not any(new_cards.values()),
            'navigation_prompt_bytes_changed': old_prompt != new_prompt,
            'rrf_navigation_prompt_sha256': hashlib.sha256(old_prompt.encode()).hexdigest(),
            'control_navigation_prompt_sha256': hashlib.sha256(new_prompt.encode()).hexdigest()}
        bindings[arm] = {'path': str(path), 'sha256': reads[str(path)]['sha256']}
    rows.append({'sample_id': sid, 'split': case['split'], 'doc_id': case['doc_id'],
        'pdf_sha256': case['pdf_sha256'], 'question_sha256': case['question_sha256'], 'total_pages': n,
        'bm25_all_zero': zero, 'bm25_positive_pages': sum(v > 0 for v in bm.values()),
        'native_all_text_empty': not any(texts.values()),
        'native_all_status_unknown': all(p['native_text_status'] != 'available' for p in native['pages']),
        'native_nonempty_pages': sum(bool(v) for v in texts.values()),
        'native_available_pages': sum(p['native_text_status'] == 'available' for p in native['pages']),
        'retained_query_term_count': len(query_terms),
        'available_native_query_term_overlap_count': len(overlap),
        'zero_channel_reason': ('empty_native_source' if not any(texts.values()) else
            'no_retained_query_terms' if not query_terms else
            'no_retained_query_term_overlap_in_available_native') if zero else None,
        'top8': top8, 'top30': top30, 'navigation': cards_info, 'bindings': bindings})


def summarize(items):
    affected = [r for r in items if r['bm25_all_zero']]
    return {'cases': len(items), 'bm25_all_zero_cases': len(affected),
        'bm25_all_zero_case_ids': [r['sample_id'] for r in affected],
        'native_all_text_empty_cases': sum(r['native_all_text_empty'] for r in items),
        'all_zero_with_nonempty_native_cases': sum(not r['native_all_text_empty'] for r in affected),
        'all_zero_unique_doc_ids': len({r['doc_id'] for r in affected}),
        'all_zero_unique_physical_pdfs': len({r['pdf_sha256'] for r in affected}),
        'all_zero_cases_with_over30_pages': sum(r['total_pages'] > 30 for r in affected),
        **{f'{k}_{metric}_cases': sum(r[k][metric] for r in items)
           for k in ('top8','top30') for metric in ('rank_order_changed','page_set_changed','physical_order_changed')},
        **{f'{k}_replacements_total': sum(r[k]['replacements'] for r in items) for k in ('top8','top30')},
        **{f'{k}_replacement_histogram': dict(sorted(collections.Counter(r[k]['replacements'] for r in affected).items()))
           for k in ('top8','top30')},
        **{arm+'_navigation_prompt_changed_cases': sum(r['navigation'][arm]['navigation_prompt_bytes_changed'] for r in items)
           for arm in ('E_plain','F_context')},
        **{arm+'_top30_changed_only_omitted_cards_cases': sum(r['top30']['page_set_changed']
            and not r['navigation'][arm]['navigation_prompt_bytes_changed']
            and r['navigation'][arm]['rrf_all_cards_empty']
            and r['navigation'][arm]['control_all_cards_empty'] for r in items)
           for arm in ('E_plain','F_context')},
        **{arm+'_existing_all_cards_empty_cases': sum(r['navigation'][arm]['rrf_all_cards_empty'] for r in items)
           for arm in ('E_plain','F_context')}}


for path, entry in reads.items():
    stat = Path(path).stat()
    assert (stat.st_size, stat.st_mtime_ns) == (entry['bytes'], entry['mtime_ns'])
result = {'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'status': 'PASS_SOURCE_ONLY_DIAGNOSTIC', 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'freeze_sha256': freeze_hash, 'plan_sha256': freeze['plan_sha256'],
    'public_case_projection_sha256': digest(cases),
    'counterfactual': 'If and only if every full-document BM25 score is exactly zero, replace RRF ranking with the existing ColQwen full-page score descending / physical-page ascending tie break. Preserve all nonzero-BM25 cases, budgets, physical reader/prompt order, questions, native source/card logic.',
    'scope': 'Potential retrieval control diagnostic only. Not an innovation claim, accuracy result, causal gain estimate, or correction of frozen T045 results.',
    'counting_units': {'cases': 'Questions; multiple questions may share a physical PDF.',
        'replacements': 'Sum over questions of newly selected page slots relative to RRF; equal to removed slots, not unique physical pages and not symmetric-difference size.',
        'distinct_documents': 'Unique doc_id filenames and physical PDF SHA256 clusters are reported separately.'},
    'read_policy': {'mixed_case_artifact_projection_only': ['sample_id','split','input.question','input.doc_id','pdf_path','pdf_sha256','question_sha256'],
        'GT_or_support_values_accessed': False, 'old_or_current_correctness_accessed': False,
        'legacy_resource_content': 'opaque file hash only; never parsed', 'model_or_encoder_or_API_calls': 0,
        'T045_inputs_or_sources_modified': False, 'outputs': [str(REPORT)]},
    'checks': {'prepared_files_hashed_against_freeze': 664, 'all166_BM25_and_RRF_replayed': True,
        'all166_pool_hashes_reconstructed': True, 'original_colqwen_rank_replayed': True,
        'all_zero_cases_frozen_cards_reproduced': True, 'read_files_stable': True},
    'source_explanation': {'zero_channel': 'src/t039/headroom_retrieve.py:160-165: exactly-zero BM25 gets ranks 1..N and contributes 1/(60+physical_page).',
        'C_input': 'src/t045/retrieval.py:139-142 and runner.py:151-154: top8 selected, then physical order; set change is an actual image-input change.',
        'EF_input': 'src/t045/prepare_inputs.py:26-35 and runner.py:163: top30 cards generated, then physical order with empty strings omitted; rank change alone is not a prompt change.'},
    'summary': {s: summarize([r for r in rows if s == 'all' or r['split'] == s]) for s in ('all','interface','formal')},
    'cases': rows, 'resource_bindings': reads}
REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'report': str(REPORT), 'sha256': hashlib.sha256(REPORT.read_bytes()).hexdigest(),
                  'summary': result['summary']}, ensure_ascii=False, indent=2))
