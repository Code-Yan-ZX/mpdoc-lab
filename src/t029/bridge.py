"""Exact first-pass C/N/O/Q bridge, with an explicit T/I/A reader decomposition.

Old sources remain read-only. This module builds their actual original
navigation/reader requests while making exactly one HTTP attempt per stage.
It never receives answer labels, evidence annotations, or historical grades.
"""
from __future__ import annotations

import base64
import copy
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[2]
DM = Path('/home/yzx/doct/artifacts/DocMemo')
_CURRENT = ContextVar('t029_bridge_context', default=None)


def require(value, message):
    if not value:
        raise ValueError(message)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def factors(arm):
    if arm == 'docmemo_native':
        return dict(C='D', N=1, O=1, Q=1, T=1, I=1, A=1)
    match = re.fullmatch(r'c([01])n([01])o([01])q([01])', arm)
    if match:
        c, n, o, q = map(int, match.groups())
        return dict(C=c, N=n, O=o, Q=q, T=q, I=q, A=q)
    match = re.fullmatch(r'qa_t([01])i([01])a([01])', arm)
    require(match is not None, f'Unknown bridge arm: {arm}')
    t, i, a = map(int, match.groups())
    return dict(C=0, N=1, O=1, Q='split', T=t, I=i, A=a)


def candidates(case, arm):
    level = factors(arm)['C']
    return list(case['docmemo_candidate_pages'] if level == 'D' else
                case['candidate_pages_by_level'][str(level)])


def summary_path(public, config):
    return resolve(config['summary_dirs_by_level']['1']) / (public['doc_id'] + '.json')


def memory_path(public, case, config):
    value = case.get('doc_memory_path')
    return resolve(value) if value else (resolve(config['summary_dirs_by_level']['1']) /
                                        'doc_memory' / (public['doc_id'] + '.json'))


def memory(public, case, config):
    path = memory_path(public, case, config)
    return json.loads(path.read_text()) if path.exists() else {}


def navigation_prompt_path(config, n):
    return resolve(config.get('docmemo_retrieval_prompt', str(DM / 'prompts/page_retrieval_prompt.txt'))
                   if n else config.get('retrieval_prompt', 'prompts/page_retrieval_prompt.txt'))


def qa_prompt_path(config, a):
    return resolve(config.get('docmemo_qa_prompt', str(DM / 'prompts/doc_qa_prompt.txt'))
                   if a else config.get('qa_prompt', 'prompts/doc_qa_prompt.txt'))


def expected_retrieval(public, case, arm, config):
    f = factors(arm)
    pages = json.loads(summary_path(public, config).read_text())['pages']
    subset = {str(p): pages[str(p)] for p in candidates(case, arm) if str(p) in pages}
    values = [(p, data.get('summary', '') if isinstance(data, dict) else '')
              for p, data in sorted(subset.items(), key=lambda item: int(item[0]))]
    template = navigation_prompt_path(config, f['N']).read_text()
    if not f['N']:
        formatted = ''.join(f'Page {p}: {text}\n\n' for p, text in values if text)
        return template.format(PAGE_SUMMARIES=formatted, USER_QUERY=public['question'])
    formatted = '\n\n'.join(f'Page {p}: {text}' for p, text in values if text)
    structure = memory(public, case, config).get('doc_structure', '')
    block = ('Use the following document structure as a navigation aid:\n'
             f'<document_structure>\n{structure}\n</document_structure>\n\n') if structure else ''
    return template.format(PAGE_SUMMARIES=formatted, USER_QUERY=public['question'], DOC_STRUCTURE=block)


def request_context(arm, config, case):
    public = {k: case.get('input', case)[k] for k in ('doc_id', 'question')}
    return dict(max_pages=9, summary_resource_path=str(summary_path(public, config)),
                candidate_pages=candidates(case, arm), factors=factors(arm),
                doc_memory_path=str(memory_path(public, case, config)),
                candidate_source='original_docmemo_first_candidates' if arm == 'docmemo_native'
                                 else 'original_SD_first_candidates' if factors(arm)['C'] == 0
                                 else 'original_local_cached_candidates')


def stage_provider():
    current = _CURRENT.get()
    return current.get('stage') if current else None


def _emit(event, **values):
    from src.t021 import baselines
    baselines._emit(event, **values)


def _tag(raw, name):
    found = re.search(rf'<{name}>(.*?)</{name}>', raw or '', re.DOTALL)
    return found.group(1).strip() if found else ''


def parse_navigation(raw, n, finish_reason):
    if n:
        return [int(x) for x in re.findall(r'\d+', _tag(raw, 'selected_pages'))], _tag(raw, 'document_summary')
    # Exact SimpleDoc module behavior: a length response is discarded before
    # its historical find/slice parser runs, including its missing-close case.
    if finish_reason == 'length' or raw is None:
        return [], ''
    first, last = raw.find('<selected_pages>'), raw.find('</selected_pages>')
    pages = [int(x) for x in re.findall(r'\d+', raw[first + len('<selected_pages>'):last].strip())] if first != -1 else []
    first, last = raw.find('<document_summary>'), raw.find('</document_summary>')
    summary = raw[first + len('<document_summary>'):last].strip() if first != -1 and last != -1 else ''
    return pages, summary


def selected_for_qa(selected, arm, case, candidate_pages):
    f = factors(arm)
    values = list(selected)
    if not values and f['N']:
        values = list(candidate_pages[:9])
    if f['O']:
        scores = case['docmemo_colqwen_scores']
        # Beta mean before feedback is monotonic in normalized ColQwen score.
        # Python's stable sort retains incoming order for posterior ties.
        values = [p for p in values if isinstance(p, int) and 1 <= p <= len(scores)]
        import numpy as np
        normalized = np.asarray(scores, dtype=float)
        alpha = normalized * 5.0 + 1.0
        beta = (1.0 - normalized) * 5.0 + 1.0
        mean = alpha / (alpha + beta)
        values = sorted(values, key=lambda p: mean[p - 1], reverse=True)
        values = sorted(values[:9])
    else:
        values = values[:9]
    return values


@lru_cache(maxsize=1)
def _docmemo_pdf():
    path = DM / 'utils/pdf.py'
    spec = importlib.util.spec_from_file_location('_t029_original_docmemo_pdf', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pixel_signature(part):
    from PIL import Image
    from io import BytesIO
    url = part['image_url']['url']
    require(url.startswith('data:image/png;base64,'), 'Only original PNG page images allowed')
    body = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
    with Image.open(BytesIO(body)) as image:
        value = image.convert('RGB')
        return value.size, hashlib.sha256(value.tobytes()).hexdigest()


def build_qa(public, requested, document_summary, arm, config):
    import fitz
    f = factors(arm)
    pdf_path = ROOT / 'data/MMLongBench/documents' / public['doc_id']
    requested = list(requested)
    with fitz.open(pdf_path) as pdf:
        count = pdf.page_count
    # Page validity/uniqueness belongs to O, before any T/I/A choice. SDP's
    # alignment adapter removes invalid/duplicate labels after take9, without
    # backfilling. DocMemo O1 preserves its prior-ranked, capped, sorted list,
    # including duplicates. I changes only how those decided pages render.
    if not f['O']:
        seen = set()
        indices = []
        for i, page in enumerate(requested):
            if isinstance(page, int) and 1 <= page <= count and page not in seen:
                indices.append(i)
                seen.add(page)
        pages = [requested[i] for i in indices]
    else:
        pages = requested
        indices = list(range(len(requested)))
        invalid = [page for page in pages
                   if not isinstance(page, int) or not 1 <= page <= count]
        if invalid:
            raise ValueError('Known QA input construction failure: DocMemo O1 '
                             f'pages outside actual PDF; doc_id={public["doc_id"]!r}; '
                             f'PDF_page_count={count}; requested_pages={requested!r}; '
                             f'invalid_pages={invalid!r}')
    if f['T']:
        texts = _docmemo_pdf().extract_page_texts(pdf_path, pages)
        per_page_limit = max(1000, 65536 // max(len(pages), 1))
        texts = [value[:per_page_limit] for value in texts]
        text_source = 'original_PDF_PyMuPDF; max(1000,65536//page_count) characters per page'
    else:
        text_path = ROOT / 'data/MMLongBench/text_doc' / public['doc_id'].replace('.pdf', '.txt')
        try:
            data = json.loads(text_path.read_bytes())
            original_texts = [str(data[int(page) - 1]) for page in requested]
        except Exception:
            original_texts = ['' for _ in requested]
        texts = [original_texts[i] if i < len(original_texts) else '' for i in indices]
        per_page_limit = None
        text_source = str(text_path)
    if f['I']:
        encoded_images = _docmemo_pdf().render_pages_base64(pdf_path, pages, 150)
    else:
        with fitz.open(pdf_path) as pdf:
            encoded_images = [base64.b64encode(pdf[p - 1].get_pixmap(dpi=150).tobytes('png')).decode()
                              for p in pages]
    sections = '\n\n'.join(f'--- Page {page} Text ---\n{text}'
                            for page, text in zip(pages, texts) if text.strip())
    summary = document_summary if f['A'] else (document_summary.strip() if document_summary else '')
    prompt = qa_prompt_path(config, f['A']).read_text().format(
        QUESTION=public['question'], DOCUMENT_SUMMARY=summary,
        RETRIEVED_PAGE_NUMBERS=', '.join(map(str, pages)), PAGE_TEXT=sections)
    content = [dict(type='text', text=prompt)]
    content.extend(dict(type='image_url', image_url=dict(url='data:image/png;base64,' + value, detail='high'))
                   for value in encoded_images)
    return dict(pages=pages, requested_pages=requested, texts=texts, content=content,
                text_source=text_source, per_page_character_limit=per_page_limit,
                image_pipeline='DocMemo original render_page max_side1800' if f['I'] else 'SDP original150dpi PNG',
                image_sha256=[hashlib.sha256(base64.b64decode(value)).hexdigest() for value in encoded_images],
                pixel_signatures=[_pixel_signature(part) for part in content if part['type'] == 'image_url'])


def validate_request(payload, stage, public, case, arm, config):
    require(set(public) == {'doc_id', 'question'}, 'Bridge received private benchmark annotations')
    f = factors(arm)
    if stage == 'retrieval':
        require(payload['messages'] == [dict(role='user', content=expected_retrieval(public, case, arm, config))],
                'Actual bridge navigation prompt differs from frozen resources')
        require(payload.get('top_k') == 20 and payload.get('min_p') == 0, 'Navigation sampling extras changed')
    elif stage == 'qa':
        current = _CURRENT.get()
        require(current and current['arm'] == arm and current['public'] == public, 'Unbound bridge QA context')
        require(len(payload['messages']) == 1 and payload['messages'][0]['role'] == 'user', 'QA message shape changed')
        actual = payload['messages'][0]['content']
        expected = current['qa']['content']
        require([p for p in actual if p.get('type') == 'text'] == [p for p in expected if p.get('type') == 'text'],
                'QA text differs from original reader construction')
        images = [p for p in actual if p.get('type') == 'image_url']
        require([_pixel_signature(p) for p in images] == current['qa']['pixel_signatures'],
                'QA image pixels/order changed; lossless PNG canonicalization alone is allowed')
        require(all(p['image_url'].get('detail') == 'high' for p in images), 'Original image detail changed')
        require(payload.get('repetition_penalty') == 1.05, 'QA sampling extras changed')
    else:
        raise ValueError('Unrecognized bridge generation stage')


def _complete(base_url, model, messages, max_tokens, stage, original_stream_field):
    import httpx
    from openai import OpenAI
    extra = dict(top_k=20, min_p=0) if stage == 'retrieval' else dict(repetition_penalty=1.05)
    extra['chat_template_kwargs'] = dict(enable_thinking=False)
    values = dict(model=model, messages=messages, max_tokens=max_tokens,
                  temperature=.6 if stage == 'retrieval' else .1,
                  top_p=.95 if stage == 'retrieval' else .001, extra_body=extra)
    if original_stream_field:
        values['stream'] = False
    with OpenAI(base_url=base_url, api_key='EMPTY', max_retries=0, timeout=600,
                http_client=httpx.Client(trust_env=False, timeout=600)) as client:
        return client.chat.completions.create(**values)


def run_arm(public, arm, config, output_dir, base_url, model, max_tokens, sample_id, seed, case):
    require(set(public) == {'doc_id', 'question'}, 'Only public model inputs are allowed')
    f = factors(arm)
    from src.t021 import baselines
    from src.t021_revision.response import extract_final
    started = time.monotonic()
    baselines._EVENTS = []
    candidate_pages = candidates(case, arm)
    page_summaries = json.loads(summary_path(public, config).read_text())['pages']
    shown = [p for p in candidate_pages if str(p) in page_summaries]
    context = dict(public=public, arm=arm, stage='retrieval')
    token = _CURRENT.set(context)
    try:
        _emit('candidates', candidates=shown, question_used=public['question'],
              candidate_source='historical_docmemo_candidates' if arm == 'docmemo_native' else f"historical_C{f['C']}",
              colqwen_scores=case['docmemo_colqwen_scores'], page_memory_iteration=0,
              feedback_sampling_weight=0.0)
        nav_prompt = expected_retrieval(public, case, arm, config)
        _emit('retrieval_input', question_used=public['question'], candidates=shown,
              document_structure=memory(public, case, config).get('doc_structure', '') if f['N'] else '')
        response = _complete(base_url, model, [dict(role='user', content=nav_prompt)], max_tokens,
                             'retrieval', original_stream_field=not f['N'])
        choice = response.choices[0]
        raw = choice.message.content or ''
        selected, query_summary = parse_navigation(raw, f['N'], choice.finish_reason)
        _emit('retrieval_raw', raw_content=raw, finish_reason=choice.finish_reason)
        _emit('selected_pages', llm_selected_pages=selected, document_summary=query_summary)
        values = selected_for_qa(selected, arm, case, candidate_pages)
        static_summary = memory(public, case, config).get('doc_summary', '') if f['N'] else ''
        document_summary = static_summary or query_summary
        _emit('reader_selection', llm_selected_pages=selected, pages_before_render=values,
              order_factor=f['O'], document_summary_source='static_doc_memory' if static_summary else 'query_navigation',
              static_doc_summary_overrode_query=bool(static_summary),
              document_summary=document_summary, query_summary=query_summary)
        qa = build_qa(public, values, document_summary, arm, config)
        context.update(stage='qa', qa=qa)
        _emit('qa_images', requested_pages=values, pages_for_qa=qa['pages'], image_physical_pages=qa['pages'],
              image_sha256=qa['image_sha256'], image_dpi=150, image_pipeline=qa['image_pipeline'])
        _emit('qa_input', question_used=public['question'], pages_for_qa=qa['pages'],
              image_physical_pages=qa['pages'], image_dpi=150,
              page_text_lengths=list(map(len, qa['texts'])), text_source=qa['text_source'],
              per_page_character_limit=qa['per_page_character_limit'], document_summary_source='static_doc_memory' if static_summary else 'query_navigation')
        response = _complete(base_url, model, [dict(role='user', content=qa['content'])], max_tokens,
                             'qa', original_stream_field=not f['A'])
        choice = response.choices[0]
        raw_qa = choice.message.content or ''
        _emit('qa_raw', raw_content=raw_qa, finish_reason=choice.finish_reason)
        final = extract_final(raw_qa, finish_reason=choice.finish_reason)
        return dict(input=dict(public), method='docmemo_bridge', sample_id=sample_id,
                    final_answer=final['answer'], final_extraction=final, pages_for_qa=qa['pages'],
                    relevant_pages=values, document_summary=document_summary,
                    trace=copy.deepcopy(baselines._EVENTS), seconds=time.monotonic()-started,
                    response_type=final['response_type'],
                    config=dict(source='src/t029/bridge.py; original frozen modules/prompts',
                                bridge_factors=f, summaries_dir=str(summary_path(public, config).parent),
                                doc_memory_path=str(memory_path(public, case, config)),
                                max_pages=9, max_iter=2, max_rounds=2, max_call_retries=1,
                                image_dpi=150, max_tokens_qa=max_tokens, max_tokens_retrieval=max_tokens,
                                native_thinking=False, seed=seed, base_url_qa=base_url,
                                base_url_retrieval=base_url, retrieval_prompt=str(navigation_prompt_path(config, f['N'])),
                                qa_prompt=str(qa_prompt_path(config, f['A'])),
                                text_factor=f['T'], image_factor=f['I'], assessment_factor=f['A'],
                                output_dir=str(output_dir)))
    finally:
        _CURRENT.reset(token)
