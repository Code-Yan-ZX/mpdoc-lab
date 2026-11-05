"""Pinned official algorithms with a separate same-backbone transport layer."""
from __future__ import annotations

import importlib
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path

from .common import ART, ROOT, UPSTREAM, import_upstream, save
from .transport import ChatBackend


def argument_type_error(value, schema, path='arguments'):
    """Reject malformed tool JSON before Python truthiness changes its meaning."""
    expected = schema.get('type')
    valid = {'string': lambda x: isinstance(x, str),
             'boolean': lambda x: type(x) is bool,
             'integer': lambda x: type(x) is int,
             'number': lambda x: type(x) in (int, float),
             'object': lambda x: isinstance(x, dict),
             'array': lambda x: isinstance(x, list),
             'null': lambda x: x is None}
    types = expected if isinstance(expected, list) else [expected]
    if expected and not any(valid[k](value) for k in types if k in valid):
        return f'{path} must have JSON type {expected}'
    if isinstance(value, dict):
        for key in schema.get('required', []):
            if key not in value:
                return f'{path}.{key} is required'
        for key, item in value.items():
            child = schema.get('properties', {}).get(key)
            if child is not None:
                error = argument_type_error(item, child, f'{path}.{key}')
                if error:
                    return error
    if isinstance(value, list) and isinstance(schema.get('items'), dict):
        for index, item in enumerate(value):
            error = argument_type_error(item, schema['items'], f'{path}[{index}]')
            if error:
                return error
    return None


def strict_dispatcher(*args, **kwargs):
    from docatlas.agent.dispatch import SkillDispatcher, SkillResult
    class TypedSkillDispatcher(SkillDispatcher):
        def call(self, name, arguments):
            skill = self._by_name.get(name)
            if skill is not None:
                error = argument_type_error(arguments, skill.parameters_schema)
                if error:
                    return SkillResult(name, False, '[error] ' + error)
            return super().call(name, arguments)
    return TypedSkillDispatcher(*args, **kwargs)


def create_runtime(case, document, recorder):
    import_upstream()
    from docatlas.agent.dispatch import SkillDispatcher
    from docatlas.agent.loop import AgentLoop
    from docatlas.agent.post_note import PostNoteHooks
    from docatlas.prompt_composer import compose_system_prompt, build_tool_schemas
    from docatlas.session import DocEnv, SessionStore
    from docatlas.skill_loader import load_skills
    cfg = recorder.cfg
    skills = load_skills([UPSTREAM / 'docatlas/skills' / name for name in ('search', 'read', 'note', 'review')])
    env = DocEnv(pdf_path=case['pdf_path'], markdown_dir=document['markdown_root'],
                 doc_id=document['doc_stem'], tree_json_path=document['tree_path'])
    session = SessionStore.new(env, question=case['input']['question'],
                              sessions_root=ART / 'sessions', session_id=case['sample_id'])
    dispatcher = strict_dispatcher(skills,
        session_args={'pdf': env.pdf_path, 'markdown_dir': env.markdown_dir, 'doc_id': env.doc_id},
        python_executable=str(ROOT / 'scripts/t054_python.py'), session_file=session.path,
        extra_env={'T054_RUNTIME_PATH': str(recorder.runtime_path), 'T054_SAMPLE_ID': case['sample_id'],
                   'HARNESS_MAX_PAGES_PER_READ': str(cfg['max_read_pages']),
                   'HARNESS_ENABLE_MEMORY': '1', 'HARNESS_ENABLE_TREE_ANNOTATE': '1',
                   'HARNESS_FIGURE_MIN_SIZE': str(cfg['figure_min_size']),
                   'HARNESS_FIGURE_MIN_BYTES': str(cfg['figure_min_bytes'])})
    loop = AgentLoop(backend=ChatBackend(recorder), dispatcher=dispatcher,
         tool_schemas=build_tool_schemas(skills),
         system_prompt=compose_system_prompt(skills, memory_enabled=True, tree_annotate_enabled=True,
                         max_pages_hint=cfg['max_read_pages'], benchmark_mode=True),
         max_turns=cfg['max_turns'], max_input_images=cfg['max_input_images'],
         post_note_hooks=PostNoteHooks(archive_enabled=True, tree_annotate_enabled=True),
         session_store=session)
    return session, loop


def user_message(session, question):
    from docatlas.session.tree import format_toc
    return f'Document: {session.doc_env.doc_id}\n\nTable of contents:\n' + format_toc(
        session.tree, max_lines=80) + f'\n\nQuestion: {question}'


def extract_answer(answer):
    # Use upstream's exact final-answer line; no score/answer-aware repair.
    match = re.search(r'^[ \t]*Final answer:[ \t]*(.*)$', answer or '', flags=re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else (answer or '').strip()


def run_case(case, document, recorder):
    session, loop = create_runtime(case, document, recorder)
    result = loop.run(user_message(session, case['input']['question']))
    session.refresh_from_disk()
    trace = asdict(result)
    trace['session_path'] = str(session.path)
    trace_path = ART / 'traces' / f'{case["sample_id"]}.json'
    save(trace_path, trace)
    return result, trace_path, session.path


def build_tree(document, recorder):
    """Run official PageIndex with existing MinerU OCR as the page source.

    Runtime patching replaces only three generation functions and page-text
    extraction. Every actual request, including summary generation, is recorded.
    """
    import_upstream()
    pi = importlib.import_module('docatlas._vendor.pageindex.page_index')
    utils = importlib.import_module('docatlas._vendor.pageindex.utils')
    md_module = importlib.import_module('docatlas._vendor.pageindex.page_index_md')
    from docatlas._vendor.pageindex.utils import ConfigLoader
    cfg = recorder.cfg
    pages = []
    stem = document['doc_stem']
    for page in range(document['pages']):
        path = Path(document['markdown_root']) / stem / f'{stem}_page{page}' / 'vlm' / f'{stem}_page{page}.md'
        text = path.read_text()
        pages.append((text, utils.count_tokens(text, model='Qwen3.5-9B')))

    def request(model, prompt, api_key=None, chat_history=None, images=None, enable_thinking=None):
        if model not in {None, 'Qwen3.5-9B', cfg['model_alias']}:
            raise ValueError(f'Attempted another tree generation model: {model}')
        messages = list(chat_history or [])
        messages.append({'role': 'user', 'content': utils._build_user_message(prompt, images)})
        return recorder.request(messages, stage='pageindex', max_tokens=cfg['tree_output_tokens'])

    def sync_api(*args, **kwargs):
        return request(*args, **kwargs)['choices'][0]['message'].get('content') or ''

    def finish_api(*args, **kwargs):
        response = request(*args, **kwargs)['choices'][0]
        return response['message'].get('content') or '', ('max_output_reached' if response.get('finish_reason') == 'length' else 'finished')

    async def async_api(*args, **kwargs):
        return sync_api(*args, **kwargs)

    class LocalLogger(utils.JsonLogger):
        def _filepath(self):
            directory = ART / 'pageindex_logs'
            directory.mkdir(parents=True, exist_ok=True)
            return str(directory / self.filename)

        def __init__(self, path):
            # Avoid upstream relative ./logs directory writes.
            self.filename = f'{stem}_{int(time.time())}.json'
            self.log_data = []

    original = []
    patches = {'ChatGPT_API': sync_api, 'ChatGPT_API_async': async_api,
               'ChatGPT_API_with_finish_reason': finish_api, 'JsonLogger': LocalLogger,
               'get_page_tokens': lambda *a, **k: pages}
    try:
        for module in (utils, pi, md_module):
            for key, value in patches.items():
                if hasattr(module, key):
                    original.append((module, key, getattr(module, key)))
                    setattr(module, key, value)
        options = ConfigLoader().load(dict(cfg['tree_config'], model='Qwen3.5-9B', enable_thinking=False))
        tree = pi.page_index_main(document['pdf_path'], options)
    finally:
        for module, key, value in reversed(original):
            setattr(module, key, value)
    nodes = []
    def visit(items):
        for node in items:
            start, end = node.get('start_index'), node.get('end_index')
            if type(start) is not int or type(end) is not int or not 1 <= start <= end <= document['pages']:
                raise ValueError(f'Invalid PageIndex physical range: {start}:{end}')
            nodes.append(node)
            visit(node.get('nodes') or [])
    visit(tree.get('structure') or [])
    if not nodes:
        raise ValueError('PageIndex returned no usable nodes; no silent flat-tree fallback')
    save(document['tree_path'], tree)
    return {'nodes': len(nodes), 'path': document['tree_path']}
